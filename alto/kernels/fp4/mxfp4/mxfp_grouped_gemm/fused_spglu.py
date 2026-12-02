# SPDX-License-Identifier: MIT
"""Split pglu gate fused into the MXFP4 routed-expert MLP (gfx950). Explained in fused_spglu.md.

Per expert e, parameters rho_L, rho_R, b (fp32):  p_L = softplus(rho_L),  p_R = softplus(rho_R),
    gate'(x) = (1 + |x - b|)^-p        p = p_L for x < b,  p_R for x >= b
    gate(x)  = H(x - b) - H(-b)        H(u) = sign(u) ((1 + |u|)^(1-p) - 1) / (1 - p),  p = p_L for u < 0, p_R for u >= 0

Forward kernel, one program per [BLOCK_M, BLOCK_N] tile of h (all rows of a tile belong to one expert):
    g | v = Q(x) . Q(W1_e)^T           fc1 GEMM, fp32 accumulators of the gate half and the value half; stored as y (bf16)
    h = bf16(gate(g) v prob)           from the fp32 accumulators, one rounding
    Q(h) along the features, Q(H h) along the tokens      operands of the fc2 forward / weight-gradient GEMMs
Backward kernel, same tiles:
    dh = Q(dout) . Q(W2_e)             fc2 input-gradient GEMM, fp32 accumulator (not rounded)
    dy_gate = dh prob v gate'(g),  dy_value = dh prob gate(g),  dprob = sum over features of dh gate(g) v
    Q(dy), Q(H dy)                     operands of the fc1 input-gradient / weight-gradient GEMMs
    3 partial sums per tile (dL/dp0, dL/db, dL/dp1); _param_grad_kernel adds them per expert.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..mxfp_dual_quant import _pack_fp4_sr
from ..mxfp_quantization import _calculate_scales, _pack_fp4
from .autotune import ALIGN_SIZE_M

# True: the forward gate reads the fc1 result in fp32 (training). False: it reads the bf16 values that are stored in y,
# which is what the backward kernel reads; the tests use False to compare h with a reference computed from y.
FC1_FP32 = True


# ------------------------------------------------------------------------------------------------- gate math
@triton.jit
def _exp(x):
    """e^x on the hardware exp2: t = fl(x log2(e)), d = the rounding error of that product (one fma, plus the low
    bits of log2(e)), e^x = 2^t (1 + d ln 2). Without d the result loses |x| eps relative."""
    t = x * 1.4426950408889634
    d = tl.fma(x, 1.4426950408889634, -t) + x * 1.925963033500011e-08
    return tl.exp2(t) * (1.0 + d * 0.6931471805599453)


@triton.jit
def _log1p(w):
    """(ln(1 + w), 1 / (1 + w)) on the hardware log, w > -1: with u = fl(1 + w), ln(1 + w) = ln(u) + (w - (u - 1)) / u
    (the second term is the rounding error of u)."""
    u = 1.0 + w
    ru = libdevice.fast_dividef(1.0, u)
    return tl.log(u) + (w - (u - 1.0)) * ru, ru


@triton.jit
def _power(l, q, rq):
    """For l = ln(1 + w), rq = 1 / q:  z = q l,  E = e^z = (1 + w)^q,  G = (E - 1) / q  (= l at q = 0).
    E - 1 cancels for small z, so for |z| < 0.5: G = l (1 + z/2! + ... + z^7/8!), truncation 1.1e-8 relative.
    Returns (z, |z| < 0.5, E, G)."""
    z = q * l
    small = tl.abs(z) < 0.5
    E = _exp(z)
    series = 1.0 + z * (0.5 + z * (0.16666666666666666 + z * (0.041666666666666664 + z * (
        0.008333333333333333 + z * (0.001388888888888889 + z * (0.0001984126984126984 + z * 2.48015873015873e-05))))))
    return z, small, E, tl.where(small, l * series, (E - 1.0) * rq)


@triton.jit
def _dG_dq(l, z, small, E, G, rq):
    """dG/dq = (l E - G) / q; for |z| < 0.5 the series l^2 (1/2 + z/3 + z^2/8 + ...), truncation 1.7e-7 relative
    (it only enters the sums of dL/dp)."""
    series = 0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (
        0.006944444444444444 + z * (0.0011904761904761906 + z * 0.00017361111111111112)))))
    return tl.where(small, (l * l) * series, (l * E - G) * rq)


@triton.jit
def _recip0(q):
    """1 / q, and 0 for q = 0 (not used then: z = q l = 0 is in the series range)."""
    return tl.where(q == 0.0, 0.0, 1.0 / tl.where(q == 0.0, 1.0, q))


@triton.jit
def _coef(rl_ptr, rr_ptr, b_ptr, e):
    """The scalars of expert e. The point x = 0 lies on one side of b; that side has the sign s = sign(0 - b) (+1 for
    b = 0) and the exponent p0 (p_L for b > 0, else p_R); the other side has p1. With B = 1 + |b|, q = 1 - p:
    returns  b, s, s / B, s B^q0, C = H(-b), K = B^-p0 = H'(-b), ln B, dC/dp0, q0, 1/q0, q1, 1/q1."""
    rl = tl.load(rl_ptr + e).to(tl.float32)
    rr = tl.load(rr_ptr + e).to(tl.float32)
    b = tl.load(b_ptr + e).to(tl.float32)
    pl = tl.where(rl > 20.0, rl, _log1p(_exp(rl))[0])                # softplus as torch (identity above 20)
    pr = tl.where(rr > 20.0, rr, _log1p(_exp(rr))[0])
    left = b > 0.0                                                   # x = 0 is left of b
    p0 = tl.where(left, pl, pr)
    q0 = 1.0 - p0
    q1 = 1.0 - tl.where(left, pr, pl)
    rq0 = _recip0(q0)
    s = tl.where(left, -1.0, 1.0)
    ab = tl.abs(b)
    lb = _log1p(ab)[0]
    zb, smallb, Eb, Gb = _power(lb, q0, rq0)                         # B^q0 and (B^q0 - 1) / q0
    dC = -s * _dG_dq(lb, zb, smallb, Eb, Gb, rq0)
    return b, s, s / (1.0 + ab), s * Eb, s * Gb, _exp(-p0 * lb), lb, dC, q0, rq0, q1, _recip0(q1)


@triton.jit
def _cut(n, slot):
    """End a basic block: a store under a condition that is always true at run time (n = Tp > 0) and unknown to the
    compiler. The compiler schedules each basic block by itself, so a value that is not used after the cut does not
    hold a register beyond it. `slot` is rewritten with its real value later."""
    if n > 0:
        tl.store(slot, 0.0)


@triton.jit
def _terms(x, b, s, sB, q0, rq0, q1, rq1, n, slot, CUT: tl.constexpr):
    """What gate(x) and its derivatives share, per element of the fp32 gate input x (both kernels call this):
        same = s (x - b) > 0        x is strictly on the side of b that contains 0: exponent p0, else p1
        w = s x / B (same) or |x - b|,  so that 1 + |x - b| = B (1 + w) (same) or 1 + w
        l = ln(1 + w),  E = (1 + w)^q,  G = (E - 1) / q   with the q of the element's side
    Then gate = s B^q0 G (same) or -s G - C, and gate' = K E / (1 + w) (same) or E / (1 + w).
    CUT (backward kernel): end a basic block after the logarithm.
    Returns (same, 1 / (1 + w), l, z, |z| < 0.5, E, 1 / q, G)."""
    us = (x - b) * s
    same = us > 0.0
    w = tl.where(same, x * sB, -us)
    l, ru = _log1p(w)
    if CUT:
        _cut(n, slot)
    rq = tl.where(same, rq0, rq1)
    z, small, E, G = _power(l, tl.where(same, q0, q1), rq)
    return same, ru, l, z, small, E, rq, G


# ----------------------------------------------------------------------------------------- MXFP4 quantization
@triton.jit
def _quant_store(t, ra, rb, ht, col0, col_end, offs_m, mask_m, m0, Tp, q_ptr, s_ptr, qt_ptr, st_ptr,
                 NC: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, USE_SR: tl.constexpr):
    """Quantize the bf16 tile t (rows offs_m, columns col0.. of a [Tp, NC] tensor; columns >= col_end are not
    stored) for the two GEMMs that read it:
        Q(t) along the columns    -> q  [Tp, NC/2] (two 4-bit values per byte), s  [Tp, NC/32] (one scale per 32)
        Q(H t) along the tokens   -> qt [NC, Tp/2],                             st [NC, Tp/32]
    H (ht = its transpose) rotates each block of 32 tokens. Stochastic rounding with the random numbers ra, rb if
    USE_SR, else round to nearest."""
    QB: tl.constexpr = 32
    offs_c = col0 + tl.arange(0, BLOCK_N)
    offs_c2 = col0 // 2 + tl.arange(0, BLOCK_N // 2)
    offs_cs = col0 // QB + tl.arange(0, BLOCK_N // QB)
    offs_m2 = m0 // 2 + tl.arange(0, BLOCK_M // 2)
    offs_ms = m0 // QB + tl.arange(0, BLOCK_M // QB)
    # along the columns
    sa = _calculate_scales(t, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION="default")
    if USE_SR:
        qa = _pack_fp4_sr(t, sa, ra, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB)
    else:
        qa = _pack_fp4(t, sa, 0, 0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                       USE_SR=False, USE_ASM=True)
    tl.store(q_ptr + offs_m[:, None] * (NC // 2) + offs_c2[None, :], qa,
             mask=mask_m[:, None] & (offs_c2 < col_end // 2)[None, :])
    tl.store(s_ptr + offs_m[:, None] * (NC // QB) + offs_cs[None, :], sa,
             mask=mask_m[:, None] & (offs_cs < col_end // QB)[None, :])
    # rotated, along the tokens (the first pair is stored before this starts: fewer values alive at once)
    r = tl.dot(tl.reshape(tl.trans(t), (BLOCK_N * BLOCK_M // QB, QB)), ht, out_dtype=tl.float32)
    r = tl.reshape(r.to(tl.bfloat16), (BLOCK_N, BLOCK_M))
    sb = _calculate_scales(r, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION="default")
    if USE_SR:
        qb = _pack_fp4_sr(r, sb, rb, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB)
    else:
        qb = _pack_fp4(r, sb, 0, 0, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                       USE_SR=False, USE_ASM=True)
    tl.store(qt_ptr + offs_c[:, None] * (Tp // 2) + offs_m2[None, :], qb,
             mask=(offs_c < col_end)[:, None] & (offs_m2 < Tp // 2)[None, :])
    tl.store(st_ptr + offs_c[:, None] * (Tp // QB) + offs_ms[None, :], sb,
             mask=(offs_c < col_end)[:, None] & (offs_ms < Tp // QB)[None, :])


def _configs(depth, shapes):
    return [triton.Config({"BLOCK_M": m, "BLOCK_N": n, depth: k}, num_warps=w, num_stages=2) for m, n, k, w in shapes]


# ------------------------------------------------------------------------------------------------- forward
@triton.autotune(configs=_configs("BLOCK_K", [
    (64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4), (128, 64, 64, 8),
    (64, 32, 256, 4), (128, 32, 256, 8), (64, 64, 128, 8), (64, 32, 128, 8), (32, 64, 128, 4), (32, 32, 128, 4),
    (64, 64, 128, 2)]), key=["F", "K", "TP_BUCKET", "ROW_MAP", "STORE_H", "FC1_FP32"])
@triton.jit
def _fc1_spglu_quant_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, idx_ptr, p_ptr, rows_ptr, had_ptr, rl_ptr, rr_ptr, b_ptr,
    y_ptr, qa_ptr, sa_ptr, qb_ptr, sb_ptr, h_ptr,
    stride_we, stride_wn, stride_wse, stride_wsn, Tp, TP_BUCKET,
    F: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ROW_MAP: tl.constexpr, STORE_H: tl.constexpr, FC1_FP32: tl.constexpr,
):
    QB: tl.constexpr = 32
    KP: tl.constexpr = K // 2              # packed K
    KS: tl.constexpr = K // QB             # scales along K
    m0 = tl.program_id(0) * BLOCK_M
    n0 = tl.program_id(1) * BLOCK_N
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_m = offs_m < Tp
    mask_n = offs_n < F
    mask_mn = mask_m[:, None] & mask_n[None, :]
    e = tl.load(idx_ptr + m0)              # one expert per tile: segments are 128-aligned, BLOCK_M divides 128

    # ---- fc1 GEMM: gate columns n0.. and value columns F + n0.. of y = Q(x) . Q(W1_e)^T
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_e = w_ptr + e * stride_we
    ws_e = ws_ptr + e * stride_wse
    for k0 in range(0, K, BLOCK_K):
        offs_kp = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        offs_ks = k0 // QB + tl.arange(0, BLOCK_K // QB)
        mask_kp = offs_kp < KP
        mask_ks = offs_ks < KS
        a = tl.load(xq_ptr + offs_m[:, None] * KP + offs_kp[None, :], mask=mask_m[:, None] & mask_kp[None, :], other=0)
        a_s = tl.load(xs_ptr + offs_m[:, None] * KS + offs_ks[None, :], mask=mask_m[:, None] & mask_ks[None, :],
                      other=127)
        bg = tl.load(w_e + offs_n[None, :] * stride_wn + offs_kp[:, None], mask=mask_kp[:, None] & mask_n[None, :],
                     other=0)
        bv = tl.load(w_e + (F + offs_n)[None, :] * stride_wn + offs_kp[:, None],
                     mask=mask_kp[:, None] & mask_n[None, :], other=0)
        bg_s = tl.load(ws_e + (offs_n // QB)[:, None] * stride_wsn + offs_ks[None, :],
                       mask=mask_n[:, None] & mask_ks[None, :], other=127)
        bv_s = tl.load(ws_e + ((F + offs_n) // QB)[:, None] * stride_wsn + offs_ks[None, :],
                       mask=mask_n[:, None] & mask_ks[None, :], other=127)
        acc_g += tl.dot_scaled(a, a_s, "e2m1", bg, bg_s, "e2m1", lhs_k_pack=True, rhs_k_pack=True,
                               out_dtype=tl.float32)
        acc_v += tl.dot_scaled(a, a_s, "e2m1", bv, bv_s, "e2m1", lhs_k_pack=True, rhs_k_pack=True,
                               out_dtype=tl.float32)
    g16 = acc_g.to(tl.bfloat16)
    v16 = acc_v.to(tl.bfloat16)
    tl.store(y_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], g16, mask=mask_mn)        # kept for the backward
    tl.store(y_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], v16, mask=mask_mn)

    # ---- h = bf16(gate(g) v prob)
    if ROW_MAP:      # grouped row m holds token rows[m] (< 0: padding row, prob = 0); probs are in token order
        src = tl.load(rows_ptr + offs_m, mask=mask_m, other=-1)
        p = tl.load(p_ptr + src, mask=src >= 0, other=0.0).to(tl.float32)
    else:
        p = tl.load(p_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    if FC1_FP32:
        g = acc_g
        v = acc_v
    else:
        g = g16.to(tl.float32)
        v = v16.to(tl.float32)
    b, s, sB, sBq, C, _, _, _, q0, rq0, q1, rq1 = _coef(rl_ptr, rr_ptr, b_ptr, e)
    same, _, _, _, _, _, _, G = _terms(g, b, s, sB, q0, rq0, q1, rq1, Tp, y_ptr, False)
    gate = tl.where(same, sBq * G, -s * G - C)
    h = ((gate * v) * p[:, None]).to(tl.bfloat16)
    if STORE_H:      # tests only
        tl.store(h_ptr + offs_m[:, None] * F + offs_n[None, :], h, mask=mask_mn)

    # ---- fc2 operands: Q(h) along F (forward), Q(H h) along the tokens (weight gradient); round to nearest
    hr = tl.arange(0, QB)
    ht = tl.load(had_ptr + hr[None, :] * QB + hr[:, None])
    _quant_store(h, 0, 0, ht, n0, F, offs_m, mask_m, m0, Tp, qa_ptr, sa_ptr, qb_ptr, sb_ptr,
                 NC=F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=False)


def fc1_spglu_quant(xq, xs, wq, ws, expert_indices, probs, hadamard, spglu, src_rows=None, store_h=False):
    """Routed fc1 + split pglu + quantization of the fc2 input, one kernel.

    xq [Tp, K/2] uint8, xs [Tp, K/32] uint8: Q(x) along K; Tp = grouped rows, every expert segment a multiple of 128
    wq [E, 2F, K/2] uint8, ws [E, 2F/32, K/32] uint8: Q(W1) in 32x32 tiles (rows 0..F gate, F..2F value)
    expert_indices [Tp] int32 (ascending); hadamard [32, 32]; spglu = (rho_L, rho_R, b), fp32 [E] each
    probs [Tp] (0 on padding rows); or, with src_rows [Tp] int32 (token of each grouped row, < 0 for padding),
    probs [T] in token order
    Returns y [Tp, 2F] bf16, qa [Tp, F/2], sa [Tp, F/32], qb [Tp/2, F], sb [Tp/32, F] (+ h [Tp, F] bf16 if store_h)."""
    Tp, KP = xq.shape
    E, F2, _ = wq.shape
    F, K, dev = F2 // 2, 2 * KP, xq.device
    assert wq.shape[2] == KP and Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and K % 32 == 0, (xq.shape, wq.shape)
    assert xq.is_contiguous() and xs.is_contiguous() and wq.stride(2) == 1 and ws.stride(2) == 1
    _check(expert_indices, src_rows, spglu, Tp, E)
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    y = torch.empty((Tp, F2), dtype=torch.bfloat16, device=dev)
    qa = torch.empty((Tp, F // 2), dtype=torch.uint8, device=dev)
    sa = torch.empty((Tp, F // 32), dtype=torch.uint8, device=dev)
    qb = torch.empty((F, Tp // 2), dtype=torch.uint8, device=dev)
    sb = torch.empty((F, Tp // 32), dtype=torch.uint8, device=dev)
    h = torch.empty((Tp, F), dtype=torch.bfloat16, device=dev) if store_h else y
    _fc1_spglu_quant_kernel[lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))](
        xq, xs, wq, ws, expert_indices, probs.contiguous(), src_rows if src_rows is not None else expert_indices, h_t,
        *spglu, y, qa, sa, qb, sb, h, wq.stride(0), wq.stride(1), ws.stride(0), ws.stride(1),
        Tp, triton.next_power_of_2(Tp), F=F, K=K, ROW_MAP=src_rows is not None, STORE_H=store_h, FC1_FP32=FC1_FP32)
    return (y, qa, sa, qb.t(), sb.t()) + ((h,) if store_h else ())


# ------------------------------------------------------------------------------------------------- backward
@triton.autotune(configs=_configs("BLOCK_D", [
    (64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4), (128, 64, 64, 8),
    (64, 32, 256, 4), (128, 32, 256, 8), (64, 32, 256, 8), (64, 64, 128, 8), (64, 32, 128, 8), (32, 32, 256, 4),
    (32, 32, 128, 4), (32, 64, 256, 4), (64, 32, 256, 2), (32, 32, 256, 2)]),
    key=["F", "D", "TP_BUCKET", "USE_SR", "ROW_MAP"])
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def _fc2_dgrad_spglu_bwd_kernel(
    dq_ptr, ds_ptr, w_ptr, ws_ptr, idx_ptr, y_ptr, p_ptr, rows_ptr, had_ptr, rl_ptr, rr_ptr, b_ptr,
    gq_ptr, gs_ptr, gqt_ptr, gst_ptr, dpp_ptr, dy_ptr, cg_ptr,
    stride_we, stride_wd, stride_wse, stride_wsd, stride_wsf,
    philox_seed, philox_offset, Tp, TP_BUCKET, T_OUT, NMT,
    F: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_SR: tl.constexpr, ROW_MAP: tl.constexpr, STORE_DY: tl.constexpr,
):
    QB: tl.constexpr = 32
    DP: tl.constexpr = D // 2
    DS: tl.constexpr = D // QB
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_np = n0 // 2 + tl.arange(0, BLOCK_N // 2)
    mask_m = offs_m < Tp
    mask_n = offs_n < F
    mask_mn = mask_m[:, None] & mask_n[None, :]
    e = tl.load(idx_ptr + m0)

    # ---- fc2 input-gradient GEMM: dh = Q(dout) . Q(W2_e), contraction over D; W2 [E, D, F/2] packed along F
    dh = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_e = w_ptr + e * stride_we
    ws_e = ws_ptr + e * stride_wse
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        offs_dp = d0 // 2 + tl.arange(0, BLOCK_D // 2)
        offs_ds = d0 // QB + tl.arange(0, BLOCK_D // QB)
        go = tl.load(dq_ptr + offs_m[:, None] * DP + offs_dp[None, :],
                     mask=mask_m[:, None] & (offs_dp < DP)[None, :], other=0)
        go_s = tl.load(ds_ptr + offs_m[:, None] * DS + offs_ds[None, :],
                       mask=mask_m[:, None] & (offs_ds < DS)[None, :], other=127)
        w = tl.load(w_e + offs_d[:, None] * stride_wd + offs_np[None, :],
                    mask=(offs_d < D)[:, None] & (offs_np < F // 2)[None, :], other=0)
        w_s = tl.load(ws_e + (offs_n // QB)[:, None] * stride_wsf + offs_ds[None, :] * stride_wsd,
                      mask=mask_n[:, None] & (offs_ds < DS)[None, :], other=127)
        dh += tl.dot_scaled(go, go_s, "e2m1", w, w_s, "e2m1", lhs_k_pack=True, rhs_k_pack=False,
                            out_dtype=tl.float32)

    g = tl.load(y_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
    v = tl.load(y_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], mask=mask_mn, other=0.0).to(tl.float32)
    if ROW_MAP:
        src = tl.load(rows_ptr + offs_m, mask=mask_m, other=-1)
        p = tl.load(p_ptr + src, mask=src >= 0, other=0.0)
    else:
        p = tl.load(p_ptr + offs_m, mask=mask_m, other=0.0)

    # ---- gate backward. One basic block per step (_cut), ordered so that inputs die early: the logarithm | gate,
    # gate', dgate/dp (then l, z, E, G are dead) | dprob | dy_value (then dh, gate are dead) | dL/dgate (then v is
    # dead), the two exponent sums (then dgate/dp is dead) | dy_gate, the sum of dL/db.
    #   dgate/db  = K - gate'
    #   dgate/dp0 = -s B^q0 (ln B G + dG/dq) (same)  or  -dC/dp0        (beyond b only H(-b) depends on p0)
    #   dgate/dp1 = 0 (same)                         or  s dG/dq
    # x = b is on the not-same side with w = 0: gate = -C, gate' = 1, dgate/dp1 = 0; correct for either exponent.
    # cg [column tiles, 3, NMT]: this tile's sums of dL/dp0 (slot 0), dL/db (slot 1), dL/dp1 (slot 2).
    b, s, sB, sBq, C, K, lnB, dC, q0, rq0, q1, rq1 = _coef(rl_ptr, rr_ptr, b_ptr, e)
    cg_t = cg_ptr + pid_n * 3 * NMT + pid_m
    same, ru, l, z, small, E, rq, G = _terms(g, b, s, sB, q0, rq0, q1, rq1, Tp, cg_t, True)
    dG = _dG_dq(l, z, small, E, G, rq)
    dgate_dp = tl.where(same, -sBq * (lnB * G + dG), s * dG)      # d/dp0 on the same side, d/dp1 on the other
    gate = tl.where(same, sBq * G, -s * G - C)
    t = E * ru
    gate_d = tl.where(same, K * t, t)                               # gate'(g)
    _cut(Tp, cg_t)
    dpp = tl.sum((gate * v) * dh, axis=1)
    _cut(Tp, cg_t)
    d_out = dh * p[:, None]
    d_val = (d_out * gate).to(tl.bfloat16)
    _cut(Tp, cg_t)
    dL_dgate = d_out * v
    if Tp > 0:
        int_p = dL_dgate * dgate_dp
        tl.store(cg_t + 2 * NMT, tl.sum(tl.where(same, 0.0, int_p)))
        tl.store(cg_t, tl.sum(tl.where(same, int_p, -dC * dL_dgate)))
    dgg = dL_dgate * gate_d
    d_gate = dgg.to(tl.bfloat16)
    if Tp > 0:
        tl.store(cg_t + NMT, tl.sum(K * dL_dgate - dgg))

    if ROW_MAP:
        tl.store(dpp_ptr + pid_n * T_OUT + src, dpp, mask=src >= 0)       # token order
    else:
        tl.store(dpp_ptr + pid_n * Tp + offs_m, dpp, mask=mask_m)
    if STORE_DY:     # tests only
        tl.store(dy_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], d_gate, mask=mask_mn)
        tl.store(dy_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], d_val, mask=mask_mn)

    # ---- fc1 operands: Q(dy) along 2F (input gradient), Q(H dy) along the tokens (weight gradient)
    hr = tl.arange(0, QB)
    ht = tl.load(had_ptr + hr[None, :] * QB + hr[:, None])
    if USE_SR:       # one Philox call: 4 random numbers = one packed pair in each of the 4 quantized outputs
        roffs = philox_offset + (pid_m * tl.num_programs(1) + pid_n) * (BLOCK_M * BLOCK_N // 2) + \
            tl.arange(0, BLOCK_M)[:, None] * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)[None, :]
        r1, r2, r3, r4 = tl.randint4x(philox_seed, roffs)
        r3 = tl.reshape(r3, (BLOCK_N, BLOCK_M // 2))
        r4 = tl.reshape(r4, (BLOCK_N, BLOCK_M // 2))
    else:
        r1 = 0
        r2 = 0
        r3 = 0
        r4 = 0
    _quant_store(d_gate, r1, r3, ht, n0, F, offs_m, mask_m, m0, Tp, gq_ptr, gs_ptr, gqt_ptr, gst_ptr,
                 NC=2 * F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=USE_SR)
    _quant_store(d_val, r2, r4, ht, F + n0, 2 * F, offs_m, mask_m, m0, Tp, gq_ptr, gs_ptr, gqt_ptr, gst_ptr,
                 NC=2 * F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=USE_SR)


@triton.jit
def _first_row_of(idx_ptr, n_rows, e):
    """First grouped row r in [0, n_rows] with expert_indices[r] >= e (binary search; the array is ascending)."""
    lo = e * 0
    hi = lo + n_rows
    for _ in range(0, 26):                          # up to 2^26 rows
        mid = (lo + hi) // 2
        v = tl.load(idx_ptr + tl.minimum(mid, n_rows - 1))
        active = lo < hi
        lo, hi = tl.where(active & (v < e), mid + 1, lo), tl.where(active & (v >= e), mid, hi)
    return lo


@triton.jit
def _param_grad_kernel(cg_ptr, idx_ptr, rl_ptr, rr_ptr, b_ptr, dl_ptr, dr_ptr, db_ptr, n_tiles, NMT, BLOCK_M, n_rows,
                       CHUNK: tl.constexpr):
    """One program per expert: dL/drho_L, dL/drho_R, dL/db = the fp64 sum, in a fixed order, of the expert's tile
    sums cg [n_tiles, 3, NMT] (its rows are the row tiles first_row(e) / BLOCK_M .. first_row(e + 1) / BLOCK_M).
    p0 is p_L for b > 0 and p_R otherwise (_coef); dp/drho = sigmoid(rho)."""
    e = tl.program_id(0)
    t0 = _first_row_of(idx_ptr, n_rows, e) // BLOCK_M
    t1 = _first_row_of(idx_ptr, n_rows, e + 1) // BLOCK_M
    acc_0 = tl.zeros((CHUNK,), dtype=tl.float64)
    acc_b = tl.zeros((CHUNK,), dtype=tl.float64)
    acc_1 = tl.zeros((CHUNK,), dtype=tl.float64)
    for n in range(0, n_tiles):
        for t in range(t0, t1, CHUNK):
            o = t + tl.arange(0, CHUNK)
            acc_0 += tl.load(cg_ptr + n * 3 * NMT + o, mask=o < t1, other=0.0).to(tl.float64)
            acc_b += tl.load(cg_ptr + (n * 3 + 1) * NMT + o, mask=o < t1, other=0.0).to(tl.float64)
            acc_1 += tl.load(cg_ptr + (n * 3 + 2) * NMT + o, mask=o < t1, other=0.0).to(tl.float64)
    s0 = tl.sum(acc_0, axis=0)
    s1 = tl.sum(acc_1, axis=0)
    left = tl.load(b_ptr + e).to(tl.float32) > 0.0
    sig_l = (1.0 / (1.0 + _exp(-tl.load(rl_ptr + e).to(tl.float32)))).to(tl.float64)
    sig_r = (1.0 / (1.0 + _exp(-tl.load(rr_ptr + e).to(tl.float32)))).to(tl.float64)
    tl.store(dl_ptr + e, (tl.where(left, s0, s1) * sig_l).to(tl.float32))
    tl.store(dr_ptr + e, (tl.where(left, s1, s0) * sig_r).to(tl.float32))
    tl.store(db_ptr + e, tl.sum(acc_b, axis=0).to(tl.float32))


def fc2_dgrad_spglu_bwd(dq, ds, w2q, w2s, expert_indices, y, probs, hadamard, spglu, use_sr=True, src_rows=None,
                        store_dy=False):
    """Routed fc2 input gradient + split pglu backward + quantization of the fc1 output gradient, one kernel, and the
    parameter gradients (second kernel).

    dq [Tp, D/2], ds [Tp, D/32]: Q(dout) along D; w2q [E, D, F/2], w2s [E, D/32, F/32]: Q(W2) in 32x32 tiles
    y [Tp, 2F] bf16 (from fc1_spglu_quant); expert_indices, probs, src_rows, hadamard, spglu as in fc1_spglu_quant
    Returns gq [Tp, F], gs [Tp, 2F/32], gq_t [Tp/2, 2F], gs_t [Tp/32, 2F] (the fc1 output gradient dy, quantized
    along 2F and, rotated, along the tokens), dprobs [Tp] (or [T] in token order with src_rows) fp32,
    dL/drho_L, dL/drho_R, dL/db [E] fp32 (+ dy [Tp, 2F] bf16 if store_dy)."""
    Tp, DP = dq.shape
    E, D, FP = w2q.shape
    F, dev = 2 * FP, dq.device
    assert D == 2 * DP and y.shape == (Tp, 2 * F) and Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and D % 32 == 0
    assert dq.is_contiguous() and ds.is_contiguous() and y.is_contiguous() and w2q.stride(2) == 1
    _check(expert_indices, src_rows, spglu, Tp, E)
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    gq = torch.empty((Tp, F), dtype=torch.uint8, device=dev)
    gs = torch.empty((Tp, 2 * F // 32), dtype=torch.uint8, device=dev)
    gqt = torch.empty((2 * F, Tp // 2), dtype=torch.uint8, device=dev)
    gst = torch.empty((2 * F, Tp // 32), dtype=torch.uint8, device=dev)
    t_out = probs.shape[0] if src_rows is not None else Tp
    max_tiles, nmt = triton.cdiv(F, 32), Tp // 32                  # column / row tiles of the smallest tile
    dpp = torch.zeros((max_tiles, t_out), dtype=torch.float32, device=dev)
    cg = torch.empty((max_tiles, 3, nmt), dtype=torch.float32, device=dev)
    dy = torch.empty((Tp, 2 * F), dtype=torch.bfloat16, device=dev) if store_dy else y
    seed = torch.randint(0, 2**31 - 1, (1,)).item()
    offset = torch.randint(0, 2**30 - 1, (1,)).item()
    _fc2_dgrad_spglu_bwd_kernel[lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))](
        dq, ds, w2q, w2s, expert_indices, y, probs.contiguous().float(),
        src_rows if src_rows is not None else expert_indices, h_t, *spglu, gq, gs, gqt, gst, dpp, dy, cg,
        w2q.stride(0), w2q.stride(1), w2s.stride(0), w2s.stride(1), w2s.stride(2),
        seed, offset, Tp, triton.next_power_of_2(Tp), t_out, nmt,
        F=F, D=D, USE_SR=use_sr, ROW_MAP=src_rows is not None, STORE_DY=store_dy)
    cfg = _fc2_dgrad_spglu_bwd_kernel.best_config.kwargs
    n_tiles = triton.cdiv(F, cfg["BLOCK_N"])
    d_l, d_r, d_b = torch.empty((3, E), dtype=torch.float32, device=dev).unbind(0)
    _param_grad_kernel[(E,)](cg, expert_indices, *spglu, d_l, d_r, d_b, n_tiles, nmt, cfg["BLOCK_M"], Tp, CHUNK=256)
    return (gq, gs, gqt.t(), gst.t(), dpp[:n_tiles].sum(0), d_l, d_r, d_b) + ((dy,) if store_dy else ())


def _check(expert_indices, src_rows, spglu, Tp, E):
    assert expert_indices.dtype == torch.int32 and len(spglu) == 3
    assert src_rows is None or (src_rows.shape == (Tp,) and src_rows.dtype == torch.int32 and src_rows.is_contiguous())
    for t in spglu:
        assert t.shape == (E,) and t.dtype == torch.float32 and t.is_contiguous(), (t.shape, t.dtype, E)
