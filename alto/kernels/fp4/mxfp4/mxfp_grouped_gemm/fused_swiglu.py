# SPDX-License-Identifier: MIT
"""Routed-expert fc1 with SwiGLU and the fc2 input quantization in the GEMM epilogue (gfx950, MXFP4).

One kernel computes, for every 128-aligned expert segment of the padded token layout,

    y  = Q(x) · Q_tile(W1_e)ᵀ                      [Tp, 2F]  bf16, gate half | value half (as the unfused GEMM)
    h  = bf16( silu(g) · v · p )                    [Tp, F]   g, v = the bf16 gate / value of y, p = router prob
    qa, sa = Q(h) along F                           fc2 forward operand  (blocks of 32 features)
    qb, sb = Q(H·h) along tokens                    fc2 wgrad operand    (H: 32x32 rotation of each 32-token block)

with round-to-nearest quantization (the forward operands of the alto recipe are not stochastically rounded).
Each program owns a [BLOCK_M, BLOCK_N] tile of h and accumulates the two matching [BLOCK_M, BLOCK_N] tiles
of y (gate columns n.., value columns F+n..), so the activation and both quantizations of h happen in
registers: h is never written to memory, and y is written once (kept for the SwiGLU backward).

The epilogue reuses the scale rule and FP4 packing of the standalone quantizers (_calculate_scales,
_pack_fp4) and the rotation of the fused dual quantization, so qa/sa/qb/sb are bit-identical to
dual_quantize(h) of the same h.

GATE=1 replaces silu(g) by the learnable pglu gate with per-expert parameters (Megatron's exp_gates.ExpPGLU:
p = softplus(rho), b; exp_gates.py is the reference and defines the math):
    gate(g) = F_p(g - b) - F_p(-b),   F_p(u) = sign(u) ((1 + |u|)^(1-p) - 1) / (1-p)
evaluated without cancellation, fp32 from the bf16 g, v to h = bf16(gate · v · p), one rounding. Each program
derives its expert's coefficients from rho[e], b[e] (scalar math, no host-side table). The backward kernel takes
dh in fp32 from the accumulator (no bf16 rounding) and writes one partial sum of dL/dp, dL/db per tile; a small
kernel sums each expert's tiles in a fixed order (deterministic) into dL/drho, dL/db.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..mxfp_quantization import _calculate_scales, _pack_fp4
from .autotune import ALIGN_SIZE_M


# ---- pglu (GATE=1): the formulas of Megatron's megatron/core/exp_gates.py (the reference)
import os as _os
# ALTO_PGLU_FAST: 0 libdevice exp / log1p; 1 compensated hardware exp2; 2 and Goldberg log1p on libdevice log;
# 3 (default) and Goldberg log1p on the hardware log2. Against the fp64 truth at the 5B shape (69M elements):
# bf16 h differs in 780 (0) / 996 (3) elements, d(rho), d(b) within 2e-5 for both; fc1 0.50 -> 0.36 ms,
# backward 0.88 -> 0.76 ms (bench/bench_pglu_kernels.py, job 529998).
PGLU_FAST = int(_os.environ.get("ALTO_PGLU_FAST", "3"))
# ALTO_PGLU_OPT, backward kernel: 1 (default) the reformulated pglu backward (see the kernel); 0 the first one
# (exp_gates._pglu_bwd transcribed).
PGLU_OPT = int(_os.environ.get("ALTO_PGLU_OPT", "1"))
# ALTO_PGLU_ATOMIC (with ALTO_PGLU_OPT >= 1): 1 the backward kernel adds each tile's partial sums of dL/drho, dL/db
# to an fp64 buffer [2, E] with atomic adds instead of the second kernel. Measured and not used: the atomic adds of
# all tiles to 2 E addresses stall on the GPU (routed call 4.36 ms instead of 2.07 ms; dense 1.11 instead of 0.85 ms;
# same results; bench_pglu_host.py, job 532446). 0 (default): per-tile partial sums + _pglu_param_grad_kernel.
PGLU_ATOMIC = int(_os.environ.get("ALTO_PGLU_ATOMIC", "0"))

@triton.jit
def _exprel_series(z):
    """(e^z - 1) / z for |z| < 0.5 (degree 8, truncation < 1e-9 relative)."""
    return 1.0 + z * (0.5 + z * (0.16666666666666666 + z * (0.041666666666666664 + z * (
        0.008333333333333333 + z * (0.001388888888888889 + z * (0.0001984126984126984 + z * (
            2.48015873015873e-05 + z * 2.7557319223985893e-06)))))))


@triton.jit
def _exp(x, FAST: tl.constexpr):
    if FAST >= 1:
        # hardware exp2 (v_exp_f32) with log2(e) split in two (Cody-Waite): t = fl(x log2e) and its rounding error
        # e (one fma), e^x = 2^t (1 + e ln2); the plain exp2(x log2e) loses ~|x| eps relative
        t = x * 1.4426950408889634
        e = tl.fma(x, 1.4426950408889634, -t) + x * 1.925963033500011e-08
        return tl.exp2(t) * (1.0 + e * 0.6931471805599453)
    else:
        return libdevice.exp(x)


@triton.jit
def _log1p(w, FAST: tl.constexpr):
    if FAST >= 2:
        # Goldberg: log(1 + w) with the rounding of 1 + w compensated; FAST 2: libdevice log, 3: hardware log
        u = 1.0 + w
        if FAST == 2:
            lu = libdevice.log(u)
        else:
            lu = tl.log(u)
        return tl.where(u == 1.0, w, lu * libdevice.fast_dividef(w, u - 1.0))
    else:
        return libdevice.log1p(w)


@triton.jit
def _exprel_e(z, FAST: tl.constexpr = 0):
    """exprel(z) = (e^z - 1) / z (exp_gates._exprel) and what phi reuses: (exprel, small, 1/zs, exp(zs)), zs = z
    outside the series range |z| < 0.5 (1 inside). One reciprocal (fast, ~1 ulp) instead of exact divisions."""
    small = tl.abs(z) < 0.5
    zs = tl.where(small, 1.0, z)
    rz = libdevice.fast_dividef(1.0, zs)
    ez = _exp(zs, FAST)
    return tl.where(small, _exprel_series(z), (ez - 1.0) * rz), small, rz, ez


@triton.jit
def _pglu_phi(z, ex, small, rz, ez):
    """phi(z) = (e^z (z - 1) + 1) / z^2 = (e^z - exprel(z)) / z (exp_gates._phi), series for |z| < 0.5."""
    series = 0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (
        0.006944444444444444 + z * (0.0011904761904761906 + z * (0.00017361111111111112
                                                                 + z * 2.204585537918871e-05))))))
    return tl.where(small, series, (ez - ex) * rz)


@triton.jit
def _pglu_coef(rho_ptr, b_ptr, expert):
    """The expert's coefficients from its parameters (exp_gates.pglu_coefficients), fp32 scalars:
    p = softplus(rho), b, C = F_p(-b), s = sign(-b), s / B (B = 1 + |b|), B^(1-p), K = B^-p, ln B, dC/dp."""
    rho = tl.load(rho_ptr + expert).to(tl.float32)
    cb = tl.load(b_ptr + expert).to(tl.float32)
    cpow = tl.where(rho > 20.0, rho, libdevice.log1p(libdevice.exp(rho)))      # torch softplus, threshold 20
    ab = tl.abs(cb)
    clb = libdevice.log1p(ab)
    zb = (1.0 - cpow) * clb
    exb, smallb, rzb, ezb = _exprel_e(zb)
    cs = tl.where(cb > 0.0, -1.0, tl.where(cb < 0.0, 1.0, 0.0))
    cc = cs * clb * exb
    cdc = -cs * clb * clb * _pglu_phi(zb, exb, smallb, rzb, ezb)
    return cpow, cb, cc, cs, cs / (1.0 + ab), zb * exb + 1.0, libdevice.exp(-cpow * clb), clb, cdc


@triton.jit
def _exprel_series7(z):
    """(e^z - 1) / z for |z| < 0.5, degree 7 (truncation < 0.5^8 / 9! = 1.1e-8 relative, 0.09 fp32 eps)."""
    return 1.0 + z * (0.5 + z * (0.16666666666666666 + z * (0.041666666666666664 + z * (
        0.008333333333333333 + z * (0.001388888888888889 + z * (0.0001984126984126984 + z * 2.48015873015873e-05))))))


@triton.jit
def _phi_series6(z):
    """phi(z) = d exprel / dz for |z| < 0.5, degree 6 (truncation < 0.5^7 / (7! 9) = 1.7e-7; only used in the
    dL/dp sum)."""
    return 0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (
        0.006944444444444444 + z * (0.0011904761904761906 + z * 0.00017361111111111112)))))


@triton.jit
def _pglu_coef2(rho_ptr, b_ptr, expert):
    """_pglu_coef for the reformulated backward (PGLU_OPT >= 1): the side sign s is never 0 (b = 0 is treated
    as s = +1 with B = 1, C = 0: F_p(-b) = 0 either way), plus q = 1 - p and 1 / q (0 when q = 0: unused then,
    every |z| = |q l| is in the series range)."""
    cpow, cb, cc, cs0, csb0, cbq, ck, clb, cdc = _pglu_coef(rho_ptr, b_ptr, expert)
    cs = tl.where(cb > 0.0, -1.0, 1.0)
    q = 1.0 - cpow
    rq = tl.where(q == 0.0, 0.0, 1.0 / tl.where(q == 0.0, 1.0, q))
    return cpow, cb, cc, cs, cs / (1.0 + tl.abs(cb)), cbq, ck, clb, cdc, q, rq


@triton.jit
def _pglu_eval(x, cpow, cb, cc, cs, csb, cbq, FAST: tl.constexpr = 0):
    """pglu gate of fp32 x for one expert, without cancellation (exp_gates._pglu_eval): where x - b and -b
    have the same sign s, g(x) = s B^q L exprel(q L), L = ln(1 + s x / B); else sign(x - b) l exprel(q l) - C.
    Both are a l exprel(z) + c0 with a = s B^q or sign(x - b), c0 = 0 or -C.
    Returns (gate, same, a, w, l, z, exprel(z), and _exprel_e's small, 1/zs, exp(zs))."""
    u = x - cb
    su = tl.where(u > 0.0, 1.0, tl.where(u < 0.0, -1.0, 0.0))
    same = (cs != 0.0) & (su == cs)
    w = tl.where(same, x * csb, tl.abs(u))
    l = _log1p(w, FAST)
    z = (1.0 - cpow) * l
    ex, small, rz, ez = _exprel_e(z, FAST)
    a = tl.where(same, cs * cbq, su)
    gate = a * l * ex - tl.where(same, 0.0, cc)
    return gate, same, a, w, l, z, ex, small, rz, ez


def _configs():
    shapes = [(64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4),
              (128, 64, 64, 8), (64, 32, 256, 4), (128, 32, 256, 8),
              (64, 64, 128, 8), (64, 32, 128, 8),           # more warps / smaller tiles: the pglu epilogue's registers
              (32, 64, 128, 4), (32, 32, 128, 4), (64, 64, 128, 2)]
    return [triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, num_warps=w, num_stages=2)
            for m, n, k, w in shapes]


@triton.autotune(configs=_configs(), key=["F", "K", "TP_BUCKET", "STORE_H", "ROW_MAP", "STORE_Y", "GATE", "PGLU_FAST"])
@triton.jit
def _fc1_swiglu_quant_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, idx_ptr, p_ptr, rows_ptr, had_ptr, rho_ptr, gb_ptr,
    y_ptr, qa_ptr, sa_ptr, qb_ptr, sb_ptr, hout_ptr,
    stride_we, stride_wn, stride_wse, stride_wsn,
    Tp, TP_BUCKET,
    F: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SCALE_SELECTION: tl.constexpr, STORE_H: tl.constexpr, ROW_MAP: tl.constexpr,
    STORE_Y: tl.constexpr = True, GATE: tl.constexpr = 0, PGLU_FAST: tl.constexpr = 0,
):
    QB: tl.constexpr = 32
    KP: tl.constexpr = K // 2              # packed K
    KS: tl.constexpr = K // QB             # scales along K
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_m = offs_m < Tp
    mask_n = offs_n < F
    # one expert per tile: segments are ALIGN_SIZE_M-aligned and BLOCK_M divides ALIGN_SIZE_M
    expert = tl.load(idx_ptr + m0)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_ng_s = offs_n // QB               # 32x32 weight tiles: one scale per 32 rows and 32 columns
    offs_nv_s = (F + offs_n) // QB
    w_e = w_ptr + expert * stride_we
    ws_e = ws_ptr + expert * stride_wse
    for k0 in range(0, K, BLOCK_K):
        offs_kp = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        offs_ks = k0 // QB + tl.arange(0, BLOCK_K // QB)
        mask_kp = offs_kp < KP
        mask_ks = offs_ks < KS
        a = tl.load(xq_ptr + offs_m[:, None] * KP + offs_kp[None, :],
                    mask=mask_m[:, None] & mask_kp[None, :], other=0)
        a_s = tl.load(xs_ptr + offs_m[:, None] * KS + offs_ks[None, :],
                      mask=mask_m[:, None] & mask_ks[None, :], other=127)
        bg = tl.load(w_e + offs_n[None, :] * stride_wn + offs_kp[:, None],
                     mask=mask_kp[:, None] & mask_n[None, :], other=0)
        bv = tl.load(w_e + (F + offs_n)[None, :] * stride_wn + offs_kp[:, None],
                     mask=mask_kp[:, None] & mask_n[None, :], other=0)
        bg_s = tl.load(ws_e + offs_ng_s[:, None] * stride_wsn + offs_ks[None, :],
                       mask=mask_n[:, None] & mask_ks[None, :], other=127)
        bv_s = tl.load(ws_e + offs_nv_s[:, None] * stride_wsn + offs_ks[None, :],
                       mask=mask_n[:, None] & mask_ks[None, :], other=127)
        acc_g += tl.dot_scaled(a, a_s, "e2m1", bg, bg_s, "e2m1", lhs_k_pack=True, rhs_k_pack=True,
                               out_dtype=tl.float32)
        acc_v += tl.dot_scaled(a, a_s, "e2m1", bv, bv_s, "e2m1", lhs_k_pack=True, rhs_k_pack=True,
                               out_dtype=tl.float32)

    # ---- y (bf16, as the unfused GEMM writes it), kept for the SwiGLU backward
    g = acc_g.to(tl.bfloat16)
    v = acc_v.to(tl.bfloat16)
    mask_mn = mask_m[:, None] & mask_n[None, :]
    if STORE_Y:      # False: profiling only (cost of keeping y for the backward)
        tl.store(y_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], g, mask=mask_mn)
        tl.store(y_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], v, mask=mask_mn)

    # ---- h = bf16(silu(g) * v * p), fp32 arithmetic from the bf16 g, v (one rounding at the end).
    # silu(g) = g / (1 + exp(-g)) with libdevice exp, exactly as torch.compile (inductor) generates it for
    # Megatron's weighted SwiGLU, so h matches the unfused path bit for bit (g * tl.sigmoid(g) differs in
    # the last fp32 bit for ~6 in 10^6 elements).
    if ROW_MAP:
        # probs in the unpadded token order: grouped row m holds token rows[m] (padding: rows[m] < 0, p = 0)
        src = tl.load(rows_ptr + offs_m, mask=mask_m, other=-1)
        p = tl.load(p_ptr + src, mask=src >= 0, other=0.0).to(tl.float32)
    else:
        p = tl.load(p_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    gf = g.to(tl.float32)
    if GATE == 1:
        # pglu with this tile's expert coefficients; fp32, one rounding of h
        cpow, cb, cc, cs, csb, cbq, _, _, _ = _pglu_coef(rho_ptr, gb_ptr, expert)
        act = _pglu_eval(gf, cpow, cb, cc, cs, csb, cbq, PGLU_FAST)[0]
    else:
        act = gf / (libdevice.exp(-gf) + 1.0)
    h = ((act * v.to(tl.float32)) * p[:, None]).to(tl.bfloat16)
    if STORE_H:
        tl.store(hout_ptr + offs_m[:, None] * F + offs_n[None, :], h, mask=mask_mn)

    # ---- fc2 forward operand: Q(h) along F, round to nearest
    sa = _calculate_scales(h, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION=SCALE_SELECTION)
    qa = _pack_fp4(h, sa, 0, 0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                   USE_SR=False, USE_ASM=True)
    offs_n2 = n0 // 2 + tl.arange(0, BLOCK_N // 2)
    offs_ns = n0 // QB + tl.arange(0, BLOCK_N // QB)
    tl.store(qa_ptr + offs_m[:, None] * (F // 2) + offs_n2[None, :], qa,
             mask=mask_m[:, None] & (offs_n2 < F // 2)[None, :])
    tl.store(sa_ptr + offs_m[:, None] * (F // QB) + offs_ns[None, :], sa,
             mask=mask_m[:, None] & (offs_ns < F // QB)[None, :])

    # ---- fc2 wgrad operand: Q(H·h) along tokens (rotation as in the fused dual quantization)
    hr = tl.arange(0, QB)
    ht = tl.load(had_ptr + hr[None, :] * QB + hr[:, None])               # Hᵀ
    hg = tl.reshape(tl.trans(h), (BLOCK_N * BLOCK_M // QB, QB))          # rows (feature, token group)
    r = tl.dot(hg, ht, out_dtype=tl.float32)
    r = tl.reshape(r.to(tl.bfloat16), (BLOCK_N, BLOCK_M))
    sb = _calculate_scales(r, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION=SCALE_SELECTION)
    qb = _pack_fp4(r, sb, 0, 0, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                   USE_SR=False, USE_ASM=True)
    offs_m2 = m0 // 2 + tl.arange(0, BLOCK_M // 2)
    offs_ms = m0 // QB + tl.arange(0, BLOCK_M // QB)
    tl.store(qb_ptr + offs_n[:, None] * (Tp // 2) + offs_m2[None, :], qb,
             mask=mask_n[:, None] & (offs_m2 < Tp // 2)[None, :])
    tl.store(sb_ptr + offs_n[:, None] * (Tp // QB) + offs_ms[None, :], sb,
             mask=mask_n[:, None] & (offs_ms < Tp // QB)[None, :])


def fc1_swiglu_quant(xq, xs, wq, ws, expert_indices, probs, hadamard, blockscale_selection="default",
                     store_h=False, src_rows=None, store_y=True, pglu=None):
    """Fused routed fc1 + SwiGLU (or pglu: pglu = (rho, b), fp32 [E] each, see the module docstring) + fc2
    input quantization.

    xq [Tp, K/2] uint8, xs [Tp, K/32] uint8: Q(x) along K (Tp = padded rows, segments 128-aligned)
    wq [E, 2F, K/2] uint8, ws [E, 2F/32, K/32] uint8: Q_tile(W1) (gate rows 0..F, value rows F..2F)
    expert_indices [Tp] int32, probs [Tp] (fp32 or bf16; 0 on padding rows), hadamard [32, 32]
    src_rows [Tp] int32 (optional): token of each grouped row (< 0: padding); probs are then given in the
    unpadded token order, probs [T] (no padded copy of the probs is needed)
    Returns y [Tp, 2F] bf16, qa [Tp, F/2], sa [Tp, F/32], qb [Tp/2, F] (view), sb [Tp/32, F] (view),
    and h [Tp, F] bf16 if store_h (tests only)."""
    Tp, KP = xq.shape
    K = 2 * KP
    E, F2, KPw = wq.shape
    assert KPw == KP and F2 % 2 == 0, (wq.shape, xq.shape)
    F = F2 // 2
    assert Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and K % 32 == 0, (Tp, F, K)
    assert xq.is_contiguous() and xs.is_contiguous() and expert_indices.dtype == torch.int32
    assert wq.stride(2) == 1 and ws.stride(2) == 1
    assert probs.shape[0] == Tp if src_rows is None else (src_rows.shape == (Tp,) and src_rows.dtype == torch.int32)
    dev = xq.device
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    y = torch.empty((Tp, F2), dtype=torch.bfloat16, device=dev)
    qa = torch.empty((Tp, F // 2), dtype=torch.uint8, device=dev)
    sa = torch.empty((Tp, F // 32), dtype=torch.uint8, device=dev)
    qb = torch.empty((F, Tp // 2), dtype=torch.uint8, device=dev)
    sb = torch.empty((F, Tp // 32), dtype=torch.uint8, device=dev)
    hout = torch.empty((Tp, F), dtype=torch.bfloat16, device=dev) if store_h else y
    if pglu is not None:
        _check_pglu(pglu, E)
    grid = lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))
    _fc1_swiglu_quant_kernel[grid](
        xq, xs, wq, ws, expert_indices, probs.contiguous(), src_rows if src_rows is not None else expert_indices, h_t,
        *(pglu if pglu is not None else (h_t, h_t)),
        y, qa, sa, qb, sb, hout,
        wq.stride(0), wq.stride(1), ws.stride(0), ws.stride(1),
        Tp, triton.next_power_of_2(Tp),
        F=F, K=K, SCALE_SELECTION=blockscale_selection, STORE_H=store_h, ROW_MAP=src_rows is not None, STORE_Y=store_y,
        GATE=1 if pglu is not None else 0, PGLU_FAST=PGLU_FAST,
    )
    out = (y, qa, sa, qb.t(), sb.t())
    return out + ((hout,) if store_h else ())


# ================= backward: fc2 dgrad + weighted SwiGLU backward + fc1 gradient quantization =================
from ..mxfp_dual_quant import _pack_fp4_sr  # noqa: E402


def _bwd_configs():
    shapes = [(64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4),
              (128, 64, 64, 8), (64, 32, 256, 4), (128, 32, 256, 8),
              (64, 32, 256, 8), (64, 64, 128, 8), (64, 32, 128, 8),   # more warps / smaller tiles (pglu epilogue)
              (32, 32, 256, 4), (32, 32, 128, 4), (32, 64, 256, 4), (64, 32, 256, 2), (32, 32, 256, 2)]
    return [triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_D": d}, num_warps=w, num_stages=2)
            for m, n, d, w in shapes]


@triton.jit
def _quant_pair_store(t, rand_a, rand_b, ht, col0, offs_m, mask_m, m0, n_cols, Tp,
                      q_ptr, s_ptr, qt_ptr, st_ptr, F2: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, USE_SR: tl.constexpr,
                      SCALE_SELECTION: tl.constexpr):
    """One [BLOCK_M, BLOCK_N] bf16 tile t of a [Tp, F2] gradient, columns col0..col0+BLOCK_N: Q(t) along
    the columns into q [Tp, F2/2] / s [Tp, F2/32], and Q(H·t) along tokens into qt [F2, Tp/2] / st [F2, Tp/32],
    stochastically rounded with the given random numbers if USE_SR (else round to nearest)."""
    QB: tl.constexpr = 32
    offs_c = col0 + tl.arange(0, BLOCK_N)
    mask_c = offs_c < col0 + n_cols
    sa = _calculate_scales(t, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION=SCALE_SELECTION)
    if USE_SR:
        qa = _pack_fp4_sr(t, sa, rand_a, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB)
    else:
        qa = _pack_fp4(t, sa, 0, 0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                       USE_SR=False, USE_ASM=True)
    offs_c2 = col0 // 2 + tl.arange(0, BLOCK_N // 2)
    offs_cs = col0 // QB + tl.arange(0, BLOCK_N // QB)
    tl.store(q_ptr + offs_m[:, None] * (F2 // 2) + offs_c2[None, :], qa,
             mask=mask_m[:, None] & (offs_c2 < (col0 + n_cols) // 2)[None, :])
    tl.store(s_ptr + offs_m[:, None] * (F2 // QB) + offs_cs[None, :], sa,
             mask=mask_m[:, None] & (offs_cs < (col0 + n_cols) // QB)[None, :])
    tg = tl.reshape(tl.trans(t), (BLOCK_N * BLOCK_M // QB, QB))
    r = tl.dot(tg, ht, out_dtype=tl.float32)
    r = tl.reshape(r.to(tl.bfloat16), (BLOCK_N, BLOCK_M))
    sb = _calculate_scales(r, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                           USE_DYNAMIC_CLIP=False, SCALE_SELECTION=SCALE_SELECTION)
    if USE_SR:
        qb = _pack_fp4_sr(r, sb, rand_b, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB)
    else:
        qb = _pack_fp4(r, sb, 0, 0, BLOCK_M=BLOCK_N, BLOCK_N=BLOCK_M, QUANT_BLOCK_SIZE=QB, IS_2D_BLOCK=False,
                       USE_SR=False, USE_ASM=True)
    offs_m2 = m0 // 2 + tl.arange(0, BLOCK_M // 2)
    offs_ms = m0 // QB + tl.arange(0, BLOCK_M // QB)
    tl.store(qt_ptr + offs_c[:, None] * (Tp // 2) + offs_m2[None, :], qb,
             mask=mask_c[:, None] & (offs_m2 < Tp // 2)[None, :])
    tl.store(st_ptr + offs_c[:, None] * (Tp // QB) + offs_ms[None, :], sb,
             mask=mask_c[:, None] & (offs_ms < Tp // QB)[None, :])


@triton.autotune(configs=_bwd_configs(), key=["F", "D", "TP_BUCKET", "USE_SR", "ROW_MAP", "GATE", "PGLU_GRADS",
                                                    "PGLU_FAST", "PGLU_OPT", "PGLU_ATOMIC"])
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def _fc2_dgrad_swiglu_bwd_kernel(
    dq_ptr, ds_ptr, w_ptr, ws_ptr, idx_ptr, y_ptr, p_ptr, rows_ptr, had_ptr, rho_ptr, gb_ptr,
    gq_ptr, gs_ptr, gqt_ptr, gst_ptr, dpp_ptr, dy_ptr, cg_ptr,
    stride_we, stride_wd, stride_wse, stride_wsd, stride_wsf,
    philox_seed, philox_offset, Tp, TP_BUCKET, T_OUT, NMT,
    F: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_SR: tl.constexpr, SCALE_SELECTION: tl.constexpr, STORE_DY: tl.constexpr, ROW_MAP: tl.constexpr,
    GATE: tl.constexpr = 0, PGLU_GRADS: tl.constexpr = 3,        # bit 1: dL/dp, bit 0: dL/db; < 3 profiling only
    PGLU_FAST: tl.constexpr = 0, PGLU_OPT: tl.constexpr = 0, PGLU_ATOMIC: tl.constexpr = 0,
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
    expert = tl.load(idx_ptr + m0)

    # ---- dh tile = Q(dy) · Q_tile(W2): contraction over D; W2 [E, D, F/2] packed along F (output dim)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_e = w_ptr + expert * stride_we
    ws_e = ws_ptr + expert * stride_wse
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
        # scales of the 32x32 tiles: [output column // 32, contraction block]
        w_s = tl.load(ws_e + (offs_n // QB)[:, None] * stride_wsf + offs_ds[None, :] * stride_wsd,
                      mask=mask_n[:, None] & (offs_ds < DS)[None, :], other=127)
        acc += tl.dot_scaled(go, go_s, "e2m1", w, w_s, "e2m1", lhs_k_pack=True, rhs_k_pack=False,
                             out_dtype=tl.float32)

    mask_mn = mask_m[:, None] & mask_n[None, :]
    g = tl.load(y_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], mask=mask_mn, other=0.0).to(tl.float32)
    v = tl.load(y_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], mask=mask_mn, other=0.0).to(tl.float32)
    if ROW_MAP:
        src = tl.load(rows_ptr + offs_m, mask=mask_m, other=-1)
        p = tl.load(p_ptr + src, mask=src >= 0, other=0.0)
    else:
        p = tl.load(p_ptr + offs_m, mask=mask_m, other=0.0)
    if GATE == 1 and PGLU_OPT >= 1:
        # ---- pglu backward, reformulated: the function and derivatives of exp_gates._pglu_bwd with fewer
        # instructions (2,577 vector instructions per wave instead of 3,010; SwiGLU 2,220) and fewer values alive
        # at once (152 registers per lane instead of 243-368: 3 waves per SIMD, as SwiGLU). 5B shape, 64x64 tile:
        # 0.57 ms against 0.77 ms (SwiGLU 0.49 ms), bench/bench_pglu_opt.py, job 531776.
        # Per element, with the expert's scalars (s = side sign, never 0; B = 1 + |b|; q = 1 - p; K = B^-p;
        # C = F_p(-b)):
        #   same = s (x - b) > 0;  w = s x / B (same) or |x - b|;  l = ln(1 + w);  z = q l;  E = e^z
        #   G = l exprel(z) = (E - 1) / q                (series for |z| < 0.5: E - 1 cancels there)
        #   gate = s B^q G (same)  or  -s G - C;         gate' = K^[same] E / (1 + w)
        #   dgate/db = K - gate'   (no series: only its sum over the expert is used, and K - gate' has the
        #                           absolute error of the other terms, eps K)
        #   dgate/dp = -s B^q (ln B G + l^2 phi(z)) (same)  or  s l^2 phi(z) - dC/dp,
        #              l^2 phi(z) = (l E - G) / q beyond the series range
        # x = b falls on the not-same side with w = 0: gate = -C, gate' = 1 (also correct on the other side).
        # Two runtime branches that are always taken (Tp > 0) split the code into three blocks; the compiler
        # schedules each block by itself, which bounds what is alive at once:
        #   1. gate evaluation and dgate/dp (then l, z and the series are dead),
        #   2. the outputs d(y_gate), d(y_value), d(prob) and the integrands of the two per-expert sums,
        #   3. the two sums; then the quantization.
        # In one block the operands of the sums stayed alive through the quantization (254 registers).
        dh = acc
        cpow, cb, cc, cs, csb, cbq, ck, clb, cdc, cq, crq = _pglu_coef2(rho_ptr, gb_ptr, expert)
        us = (g - cb) * cs
        same = us > 0.0
        w = tl.where(same, g * csb, -us)
        u1 = 1.0 + w
        ru = libdevice.fast_dividef(1.0, u1)                # 1 / (1 + w): log1p correction and gate'
        if PGLU_FAST >= 3:
            # ln(1 + w) = ln(u1) + ln(1 + d / u1), d = w - (u1 - 1) the rounding error of u1 = fl(1 + w)
            l = tl.log(u1) + (w - (u1 - 1.0)) * ru
        else:
            l = _log1p(w, PGLU_FAST)
        z = cq * l
        small = tl.abs(z) < 0.5
        ez = _exp(z, PGLU_FAST)
        gg = tl.where(small, l * _exprel_series7(z), (ez - 1.0) * crq)
        if PGLU_ATOMIC:
            # cg = fp64 [2 E + 1]: dL/drho[e] at e, dL/db[e] at NMT + e (NMT = E here), a scratch element at 2 NMT
            cg_t = cg_ptr + 2 * NMT
        else:
            cg_t = cg_ptr + pid_n * 2 * NMT + pid_m
        if PGLU_GRADS & 2:
            l2phi = tl.where(small, (l * l) * _phi_series6(z), (l * ez - gg) * crq)
            dg_dp = tl.where(same, -(cs * cbq) * (clb * gg + l2phi), cs * l2phi - cdc)
            if Tp > 0:                                      # block boundary (a store to a slot rewritten below / scratch)
                tl.store(cg_t, 0.0)
        gate = tl.where(same, (cs * cbq) * gg, -cs * gg - cc)
        t = ez * ru
        gp = tl.where(same, ck * t, t)
        d_out = dh * p[:, None]
        dgate = d_out * v                                   # dL/dgate
        dgg = dgate * gp
        if PGLU_GRADS & 2:
            int_p = dgate * dg_dp
        if PGLU_GRADS & 1:
            int_b = ck * dgate - dgg
        dpp = tl.sum((gate * v) * dh, axis=1)
        d_val = (d_out * gate).to(tl.bfloat16)
        d_gate = dgg.to(tl.bfloat16)
        if PGLU_GRADS != 0:
            # this tile's partial sums of dL/dp, dL/db (its rows belong to one expert) -> cg [n_col_tiles, 2, NMT]
            if Tp > 0:                                      # block boundary
                if PGLU_ATOMIC:
                    # one atomic add per sum: a [BLOCK_M] vector whose element 0 carries the tile's sum
                    ar = tl.arange(0, BLOCK_M)
                    first = ar == 0
                    if PGLU_GRADS & 2:
                        rho = tl.load(rho_ptr + expert).to(tl.float32)
                        sig = (1.0 / (1.0 + libdevice.exp(-rho))).to(tl.float64)      # dp / drho
                        sp = tl.sum(tl.sum(int_p, axis=1), axis=0).to(tl.float64) * sig
                        tl.atomic_add(cg_ptr + expert + ar * 0, tl.where(first, sp, 0.0), mask=first)
                    if PGLU_GRADS & 1:
                        sb_ = tl.sum(tl.sum(int_b, axis=1), axis=0).to(tl.float64)
                        tl.atomic_add(cg_ptr + NMT + expert + ar * 0, tl.where(first, sb_, 0.0), mask=first)
                else:
                    if PGLU_GRADS & 2:
                        tl.store(cg_t, tl.sum(tl.sum(int_p, axis=1), axis=0))
                    if PGLU_GRADS & 1:
                        tl.store(cg_t + NMT, tl.sum(tl.sum(int_b, axis=1), axis=0))
    elif GATE == 1:
        # ---- pglu backward (exp_gates._pglu_bwd), fp32 from the accumulator: dh is not rounded
        dh = acc
        cpow, cb, cc, cs, csb, cbq, ck, clb, cdc = _pglu_coef(rho_ptr, gb_ptr, expert)
        gate, same, a, w, l, z, ex, small, rz, ez = _pglu_eval(g, cpow, cb, cc, cs, csb, cbq, PGLU_FAST)
        d_out = dh * p[:, None]
        d_val = (d_out * gate).to(tl.bfloat16)
        dgate = d_out * v                                   # dL/dgate
        # gate'(g) = (1 + |g - b|)^-p = K^[same] e^z / (1 + w)
        gp = tl.where(same, ck, 1.0) * libdevice.fast_dividef(z * ex + 1.0, 1.0 + w)
        d_gate = (dgate * gp).to(tl.bfloat16)
        # this tile's partial sums of dL/dp, dL/db (its rows belong to one expert) -> cg [n_col_tiles, 2, NMT]
        cg_t = cg_ptr + pid_n * 2 * NMT + pid_m
        if PGLU_GRADS & 2:
            phi = _pglu_phi(z, ex, small, rz, ez)
            # dgate/dp = -a l (ln B^[same] exprel(z) + l phi(z)) - dC/dp^[not same]
            dg_dp = -a * l * (tl.where(same, clb, 0.0) * ex + l * phi) - tl.where(same, 0.0, cdc)
            tl.store(cg_t, tl.sum(tl.sum(dgate * dg_dp, axis=1), axis=0))
        if PGLU_GRADS & 1:
            # dgate/db = K - gate'; same side near zp = -p L = 0: -K expm1(zp) by its series
            zp = -cpow * l
            dg_db = tl.where(same & (tl.abs(zp) < 0.5), -ck * zp * _exprel_series(zp), ck - gp)
            tl.store(cg_t + NMT, tl.sum(tl.sum(dgate * dg_db, axis=1), axis=0))
        dpp = tl.sum((gate * v) * dh, axis=1)
    else:
        # ---- weighted SwiGLU backward, the arithmetic torch.compile generates for Megatron's
        # weighted_swiglu_back (dh rounded to bf16 as the unfused dgrad stores it; y = [g | v] bf16; p fp32)
        dh = acc.to(tl.bfloat16).to(tl.float32)
        dhp = dh * p[:, None]
        s = tl.sigmoid(g)
        d_gate = ((dhp * s) * (g * (1.0 - s) + 1.0) * v).to(tl.bfloat16)
        silu = g / (libdevice.exp(-g) + 1.0)
        d_val = (dhp * silu).to(tl.bfloat16)
        # d(prob) partial sum over this tile's columns (summed over the column tiles on the host)
        dpp = tl.sum((silu * v) * dh, axis=1)
    if ROW_MAP:
        tl.store(dpp_ptr + pid_n * T_OUT + src, dpp, mask=src >= 0)       # unpadded token order
    else:
        tl.store(dpp_ptr + pid_n * Tp + offs_m, dpp, mask=mask_m)
    if STORE_DY:
        tl.store(dy_ptr + offs_m[:, None] * (2 * F) + offs_n[None, :], d_gate, mask=mask_mn)
        tl.store(dy_ptr + offs_m[:, None] * (2 * F) + (F + offs_n)[None, :], d_val, mask=mask_mn)

    # ---- fc1 gradient operands: Q_sr(dy1) along 2F (dgrad), Q_sr(H·dy1) along tokens (wgrad)
    hr = tl.arange(0, QB)
    ht = tl.load(had_ptr + hr[None, :] * QB + hr[:, None])
    if USE_SR:
        # one Philox call: 4 random numbers = one packed pair in each of the 4 quantized outputs
        tile_id = pid_m * tl.num_programs(1) + pid_n
        roffs = philox_offset + tile_id * (BLOCK_M * BLOCK_N // 2) + \
            tl.arange(0, BLOCK_M)[:, None] * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)[None, :]
        r1, r2, r3, r4 = tl.randint4x(philox_seed, roffs)
        r3 = tl.reshape(r3, (BLOCK_N, BLOCK_M // 2))
        r4 = tl.reshape(r4, (BLOCK_N, BLOCK_M // 2))
    else:
        r1 = 0
        r2 = 0
        r3 = 0
        r4 = 0
    _quant_pair_store(d_gate, r1, r3, ht, n0, offs_m, mask_m, m0, F, Tp, gq_ptr, gs_ptr, gqt_ptr, gst_ptr,
                      F2=2 * F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=USE_SR, SCALE_SELECTION=SCALE_SELECTION)
    _quant_pair_store(d_val, r2, r4, ht, F + n0, offs_m, mask_m, m0, 2 * F - F, Tp, gq_ptr, gs_ptr, gqt_ptr,
                      gst_ptr, F2=2 * F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=USE_SR,
                      SCALE_SELECTION=SCALE_SELECTION)


def fc2_dgrad_swiglu_bwd(dq, ds, w2q, w2s, expert_indices, y, probs, hadamard, use_sr=True,
                         blockscale_selection="default", store_dy=False, src_rows=None, pglu=None,
                         pglu_row_offsets=None, _pglu_grads=True):
    """Fused routed fc2 dgrad + weighted SwiGLU (or pglu: pglu = (rho, b) as in fc1_swiglu_quant) backward +
    quantization of the fc1 gradient. With pglu, also returns dL/drho, dL/db [E] fp32 (after d(probs), before
    dy1); pglu_row_offsets is no longer used (the expert segments are found from expert_indices).

    dq [Tp, D/2], ds [Tp, D/32]: Q(dout) along D (fc2 output dim); w2q [E, D, F/2], w2s [E, D/32, F/32]:
    Q_tile(W2); y [Tp, 2F] bf16 (fc1 output saved by the forward); probs [Tp] fp32.
    Returns gq [Tp, F] (= 2F/2), gs [Tp, 2F/32], gq_t [Tp/2, 2F] (view), gs_t [Tp/32, 2F] (view):
    the fc1 output gradient dy1 quantized along 2F (fc1 dgrad) and, rotated, along tokens (fc1 wgrad);
    and d(probs) [Tp] fp32; plus dy1 [Tp, 2F] bf16 if store_dy (tests only).
    src_rows [Tp] int32 (optional): token of each grouped row (< 0: padding); probs [T] and d(probs) [T]
    are then in the unpadded token order."""
    Tp, DP = dq.shape
    D = 2 * DP
    E, Dw, FP = w2q.shape
    F = 2 * FP
    assert Dw == D and y.shape == (Tp, 2 * F) and Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and D % 32 == 0
    assert dq.is_contiguous() and ds.is_contiguous() and y.is_contiguous() and w2q.stride(2) == 1
    dev = dq.device
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    gq = torch.empty((Tp, F), dtype=torch.uint8, device=dev)
    gs = torch.empty((Tp, 2 * F // 32), dtype=torch.uint8, device=dev)
    gqt = torch.empty((2 * F, Tp // 2), dtype=torch.uint8, device=dev)
    gst = torch.empty((2 * F, Tp // 32), dtype=torch.uint8, device=dev)
    n_tiles_max = triton.cdiv(F, 32)
    t_out = probs.shape[0] if src_rows is not None else Tp
    if src_rows is not None:
        assert src_rows.shape == (Tp,) and src_rows.dtype == torch.int32 and src_rows.is_contiguous()
    dpp = torch.zeros((n_tiles_max, t_out), dtype=torch.float32, device=dev)
    dy = torch.empty((Tp, 2 * F), dtype=torch.bfloat16, device=dev) if store_dy else y
    nmt = Tp // 32                                  # row tiles (BLOCK_M >= 32)
    atomic = pglu is not None and PGLU_ATOMIC and PGLU_OPT >= 1
    if atomic:
        _check_pglu(pglu, E)
        cg = torch.zeros(2 * E + 1, dtype=torch.float64, device=dev)
        nmt = E
    elif pglu is not None:
        _check_pglu(pglu, E)
        cg = torch.empty((n_tiles_max, 2, nmt), dtype=torch.float32, device=dev)
    seed = torch.randint(0, 2**31 - 1, (1,)).item()
    offset = torch.randint(0, 2**30 - 1, (1,)).item()
    grid = lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))
    _fc2_dgrad_swiglu_bwd_kernel[grid](
        dq, ds, w2q, w2s, expert_indices, y, probs.contiguous().float(),
        src_rows if src_rows is not None else expert_indices, h_t, *(pglu if pglu is not None else (h_t, h_t)),
        gq, gs, gqt, gst, dpp, dy, cg if pglu is not None else dpp,
        w2q.stride(0), w2q.stride(1), w2s.stride(0), w2s.stride(1), w2s.stride(2),
        seed, offset, Tp, triton.next_power_of_2(Tp), t_out, nmt,
        F=F, D=D, USE_SR=use_sr, SCALE_SELECTION=blockscale_selection, STORE_DY=store_dy,
        ROW_MAP=src_rows is not None, GATE=1 if pglu is not None else 0,
        PGLU_GRADS=3 if _pglu_grads is True else (0 if _pglu_grads is False else int(_pglu_grads)),
        PGLU_FAST=PGLU_FAST, PGLU_OPT=PGLU_OPT if pglu is not None else 0, PGLU_ATOMIC=1 if atomic else 0,
    )
    cfg = _fc2_dgrad_swiglu_bwd_kernel.best_config.kwargs
    n_tiles = triton.cdiv(F, cfg["BLOCK_N"])
    out = (gq, gs, gqt.t(), gst.t(), dpp[:n_tiles].sum(0))
    if atomic:
        g = cg.float()
        out = out + (g[:E], g[E:2 * E])
    elif pglu is not None:
        d_rho = torch.empty(E, dtype=torch.float32, device=dev)
        d_b = torch.empty(E, dtype=torch.float32, device=dev)
        _pglu_param_grad_kernel[(E,)](cg, expert_indices, pglu[0], d_rho, d_b, n_tiles, nmt, cfg["BLOCK_M"], Tp,
                                      CHUNK=256)
        out = out + (d_rho, d_b)
    return out + ((dy,) if store_dy else ())


@triton.jit
def _first_row_of(idx_ptr, n_rows, e):
    """First grouped row r in [0, n_rows] with expert_indices[r] >= e (the array is ascending)."""
    lo = e * 0
    hi = lo + n_rows
    for _ in range(0, 26):                          # 2^26 rows
        mid = (lo + hi) // 2
        v = tl.load(idx_ptr + tl.minimum(mid, n_rows - 1))
        active = lo < hi
        less = v < e
        lo, hi = tl.where(active & less, mid + 1, lo), tl.where(active & (v >= e), mid, hi)
    return lo


@triton.jit
def _pglu_param_grad_kernel(cg_ptr, idx_ptr, rho_ptr, drho_ptr, db_ptr, n_tiles, NMT, BLOCK_M_USED, n_rows,
                            CHUNK: tl.constexpr):
    """dL/drho[e], dL/db[e]: the fp64 sum, in a fixed order, of the expert's tile partial sums. Its segment covers
    the row tiles first_row(e) / BLOCK_M .. first_row(e + 1) / BLOCK_M (segments are multiples of 128 rows; found by
    binary search in expert_indices, so the host passes no offsets); dp/drho = sigmoid(rho)."""
    e = tl.program_id(0)
    t0 = _first_row_of(idx_ptr, n_rows, e) // BLOCK_M_USED
    t1 = _first_row_of(idx_ptr, n_rows, e + 1) // BLOCK_M_USED
    acc_p = tl.zeros((CHUNK,), dtype=tl.float64)
    acc_b = tl.zeros((CHUNK,), dtype=tl.float64)
    for n in range(0, n_tiles):
        for t in range(t0, t1, CHUNK):
            o = t + tl.arange(0, CHUNK)
            m = o < t1
            acc_p += tl.load(cg_ptr + n * 2 * NMT + o, mask=m, other=0.0).to(tl.float64)
            acc_b += tl.load(cg_ptr + (n * 2 + 1) * NMT + o, mask=m, other=0.0).to(tl.float64)
    rho = tl.load(rho_ptr + e).to(tl.float32)
    sig = 1.0 / (1.0 + libdevice.exp(-rho))
    tl.store(drho_ptr + e, (tl.sum(acc_p, axis=0) * sig.to(tl.float64)).to(tl.float32))
    tl.store(db_ptr + e, tl.sum(acc_b, axis=0).to(tl.float32))


def _check_pglu(pglu, E):
    rho, b = pglu
    assert rho.shape == (E,) and b.shape == (E,), (rho.shape, b.shape, E)
    assert rho.dtype == b.dtype == torch.float32 and rho.is_contiguous() and b.is_contiguous()
