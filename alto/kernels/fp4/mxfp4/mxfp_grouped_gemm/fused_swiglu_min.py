# SPDX-License-Identifier: MIT
"""SwiGLU fused into the MXFP4 routed-expert MLP (gfx950): the optimized path only. Explained in fused_swiglu_min.md.

    silu(g) = g s,   s = sigmoid(g) = 1 / (1 + e^-g),   silu'(g) = s (1 + g (1 - s))
One exponential (hardware exp2 with a correction term, fused_common._exp) and one fast reciprocal per element give s;
the gate and its derivative both come from that s.

Forward kernel, one program per [BLOCK_M, BLOCK_N] tile of h (all rows of a tile belong to one expert):
    g | v = Q(x) . Q(W1_e)^T           fc1 GEMM, fp32 accumulators of the gate half and the value half; stored as y (bf16)
    h = bf16(silu(g) v prob)           from the fp32 accumulators, one rounding
    Q(h) along the features, Q(H h) along the tokens      operands of the fc2 forward / weight-gradient GEMMs
Backward kernel, same tiles:
    dh = Q(dout) . Q(W2_e)             fc2 input-gradient GEMM, fp32 accumulator (not rounded)
    dy_gate = dh prob v silu'(g),  dy_value = dh prob silu(g),  dprob = sum over features of dh silu(g) v
    Q(dy), Q(H dy)                     operands of the fc1 input-gradient / weight-gradient GEMMs

These are the kernels of fused_swiglu.py with GATE=0 at its defaults (ALTO_SWIGLU_FAST=3, ALTO_FWD_FC1_FP32=1) and
give the same outputs bit for bit. fused_swiglu.py keeps the other arithmetic levels, among them the one that equals
Megatron's unfused SwiGLU bit for bit.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .autotune import ALIGN_SIZE_M
from .fused_common import _exp, _patch_corr, _quant_store, tile_configs


# ------------------------------------------------------------------------------------------------- forward
@triton.autotune(configs=tile_configs("BLOCK_K"), key=["F", "K", "TP_BUCKET", "ROW_MAP", "STORE_H", "ROT_Q"])
@triton.jit
def _fc1_swiglu_quant_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, idx_ptr, p_ptr, rows_ptr, had_ptr,
    y_ptr, qa_ptr, sa_ptr, qb_ptr, sb_ptr, h_ptr,
    stride_we, stride_wn, stride_wse, stride_wsn, Tp, TP_BUCKET,
    F: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ROW_MAP: tl.constexpr, STORE_H: tl.constexpr, ROT_Q: tl.constexpr,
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

    # ---- h = bf16(silu(g) v prob), from the fp32 accumulators
    if ROW_MAP:      # grouped row m holds token rows[m] (< 0: padding row, prob = 0); probs are in token order
        src = tl.load(rows_ptr + offs_m, mask=mask_m, other=-1)
        p = tl.load(p_ptr + src, mask=src >= 0, other=0.0).to(tl.float32)
    else:
        p = tl.load(p_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    en = _exp(-acc_g)
    silu = acc_g * libdevice.fast_dividef(1.0, en + 1.0)
    h = ((silu * acc_v) * p[:, None]).to(tl.bfloat16)
    if STORE_H:      # tests only
        tl.store(h_ptr + offs_m[:, None] * F + offs_n[None, :], h, mask=mask_mn)

    # ---- fc2 operands: Q(h) along F (forward), Q(H h) along the tokens (weight gradient); round to nearest
    hr = tl.arange(0, QB)
    ht = tl.load(had_ptr + hr[None, :] * QB + hr[:, None])
    _quant_store(h, 0, 0, ht, n0, F, offs_m, mask_m, m0, Tp, qa_ptr, sa_ptr, qb_ptr, sb_ptr,
                 NC=F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, USE_SR=False, ROT_Q=ROT_Q)


def fc1_swiglu_quant(xq, xs, wq, ws, expert_indices, probs, hadamard, src_rows=None, store_h=False, rot_q=False):
    """Routed fc1 + SwiGLU + quantization of the fc2 input, one kernel.

    xq [Tp, K/2] uint8, xs [Tp, K/32] uint8: Q(x) along K; Tp = grouped rows, every expert segment a multiple of 128
    wq [E, 2F, K/2] uint8, ws [E, 2F/32, K/32] uint8: Q(W1) in 32x32 tiles (rows 0..F gate, F..2F value)
    expert_indices [Tp] int32 (ascending); hadamard [32, 32]
    probs [Tp] (0 on padding rows); or, with src_rows [Tp] int32 (token of each grouped row, < 0 for padding),
    probs [T] in token order
    rot_q (row correction): qb, sb = Q(H Q(h)) from the rounded values of qa, sa, in place of Q(H h) (_quant_store).
    Returns y [Tp, 2F] bf16, qa [Tp, F/2], sa [Tp, F/32], qb [Tp/2, F], sb [Tp/32, F] (+ h [Tp, F] bf16 if store_h)."""
    Tp, KP = xq.shape
    E, F2, _ = wq.shape
    F, K, dev = F2 // 2, 2 * KP, xq.device
    assert wq.shape[2] == KP and Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and K % 32 == 0, (xq.shape, wq.shape)
    assert xq.is_contiguous() and xs.is_contiguous() and wq.stride(2) == 1 and ws.stride(2) == 1
    _check(expert_indices, src_rows, Tp)
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    y = torch.empty((Tp, F2), dtype=torch.bfloat16, device=dev)
    qa = torch.empty((Tp, F // 2), dtype=torch.uint8, device=dev)
    sa = torch.empty((Tp, F // 32), dtype=torch.uint8, device=dev)
    qb = torch.empty((F, Tp // 2), dtype=torch.uint8, device=dev)
    sb = torch.empty((F, Tp // 32), dtype=torch.uint8, device=dev)
    h = torch.empty((Tp, F), dtype=torch.bfloat16, device=dev) if store_h else y
    _fc1_swiglu_quant_kernel[lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))](
        xq, xs, wq, ws, expert_indices, probs.contiguous(), src_rows if src_rows is not None else expert_indices, h_t,
        y, qa, sa, qb, sb, h, wq.stride(0), wq.stride(1), ws.stride(0), ws.stride(1),
        Tp, triton.next_power_of_2(Tp), F=F, K=K, ROW_MAP=src_rows is not None, STORE_H=store_h, ROT_Q=bool(rot_q))
    return (y, qa, sa, qb.t(), sb.t()) + ((h,) if store_h else ())


# ------------------------------------------------------------------------------------------------- backward
@triton.autotune(configs=tile_configs("BLOCK_D"), key=["F", "D", "TP_BUCKET", "USE_SR", "ROW_MAP", "CORR"])
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def _fc2_dgrad_swiglu_bwd_kernel(
    dq_ptr, ds_ptr, w_ptr, ws_ptr, idx_ptr, y_ptr, p_ptr, rows_ptr, had_ptr,
    gq_ptr, gs_ptr, gqt_ptr, gst_ptr, dpp_ptr, dy_ptr, hq_ptr, hs_ptr,
    stride_we, stride_wd, stride_wse, stride_wsd, stride_wsf,
    philox_seed, philox_offset, Tp, TP_BUCKET, T_OUT,
    F: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    USE_SR: tl.constexpr, ROW_MAP: tl.constexpr, STORE_DY: tl.constexpr, CORR: tl.constexpr,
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

    # ---- SwiGLU backward: s = sigmoid(g) from one exponential and one fast reciprocal
    en = _exp(-g)
    s = libdevice.fast_dividef(1.0, en + 1.0)
    silu = g * s
    if CORR:         # MXFP4_ROW_CORR: dh corrected for the rounding of the fc2 input, per 32 rows x 32 features
        dh = _patch_corr(dh, silu, v, p, hq_ptr, hs_ptr, offs_m, mask_m, n0, Tp, dpp_ptr,
                         F=F, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CUT=False)
    dpp = tl.sum((silu * v) * dh, axis=1)
    dhp = dh * p[:, None]
    d_val = (dhp * silu).to(tl.bfloat16)
    d_gate = ((dhp * s) * (g * (1.0 - s) + 1.0) * v).to(tl.bfloat16)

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


def fc2_dgrad_swiglu_bwd(dq, ds, w2q, w2s, expert_indices, y, probs, hadamard, use_sr=True, src_rows=None,
                         store_dy=False, hq=None, hs=None):
    """Routed fc2 input gradient + SwiGLU backward + quantization of the fc1 output gradient, one kernel.

    dq [Tp, D/2], ds [Tp, D/32]: Q(dout) along D; w2q [E, D, F/2], w2s [E, D/32, F/32]: Q(W2) in 32x32 tiles
    y [Tp, 2F] bf16 (from fc1_swiglu_quant); expert_indices, probs, src_rows, hadamard as in fc1_swiglu_quant
    hq [Tp, F/2], hs [Tp, F/32] (optional; qa, sa of fc1_swiglu_quant): with them dh is corrected for the rounding of
    the fc2 input, one coefficient per 32 rows x 32 features (fused_common._patch_corr), before the SwiGLU backward.
    Returns gq [Tp, F], gs [Tp, 2F/32], gq_t [Tp/2, 2F], gs_t [Tp/32, 2F] (the fc1 output gradient dy, quantized
    along 2F and, rotated, along the tokens), dprobs [Tp] (or [T] in token order with src_rows) fp32
    (+ dy [Tp, 2F] bf16 if store_dy)."""
    Tp, DP = dq.shape
    E, D, FP = w2q.shape
    F, dev = 2 * FP, dq.device
    assert D == 2 * DP and y.shape == (Tp, 2 * F) and Tp % ALIGN_SIZE_M == 0 and F % 32 == 0 and D % 32 == 0
    assert dq.is_contiguous() and ds.is_contiguous() and y.is_contiguous() and w2q.stride(2) == 1
    _check(expert_indices, src_rows, Tp)
    h_t = hadamard.to(device=dev, dtype=torch.bfloat16).contiguous()
    gq = torch.empty((Tp, F), dtype=torch.uint8, device=dev)
    gs = torch.empty((Tp, 2 * F // 32), dtype=torch.uint8, device=dev)
    gqt = torch.empty((2 * F, Tp // 2), dtype=torch.uint8, device=dev)
    gst = torch.empty((2 * F, Tp // 32), dtype=torch.uint8, device=dev)
    t_out = probs.shape[0] if src_rows is not None else Tp
    dpp = torch.zeros((triton.cdiv(F, 32), t_out), dtype=torch.float32, device=dev)   # one row per column tile
    dy = torch.empty((Tp, 2 * F), dtype=torch.bfloat16, device=dev) if store_dy else y
    corr = hq is not None
    assert not corr or (hq.shape == (Tp, F // 2) and hs.shape == (Tp, F // 32) and hq.is_contiguous()
                        and hs.is_contiguous()), (hq.shape, hs.shape)
    seed = torch.randint(0, 2**31 - 1, (1,)).item()
    offset = torch.randint(0, 2**30 - 1, (1,)).item()
    _fc2_dgrad_swiglu_bwd_kernel[lambda M: (triton.cdiv(Tp, M["BLOCK_M"]), triton.cdiv(F, M["BLOCK_N"]))](
        dq, ds, w2q, w2s, expert_indices, y, probs.contiguous().float(),
        src_rows if src_rows is not None else expert_indices, h_t, gq, gs, gqt, gst, dpp, dy,
        hq if corr else dq, hs if corr else ds,
        w2q.stride(0), w2q.stride(1), w2s.stride(0), w2s.stride(1), w2s.stride(2),
        seed, offset, Tp, triton.next_power_of_2(Tp), t_out,
        F=F, D=D, USE_SR=use_sr, ROW_MAP=src_rows is not None, STORE_DY=store_dy, CORR=corr)
    n_tiles = triton.cdiv(F, _fc2_dgrad_swiglu_bwd_kernel.best_config.kwargs["BLOCK_N"])
    return (gq, gs, gqt.t(), gst.t(), dpp[:n_tiles].sum(0)) + ((dy,) if store_dy else ())


def _check(expert_indices, src_rows, Tp):
    assert expert_indices.dtype == torch.int32
    assert src_rows is None or (src_rows.shape == (Tp,) and src_rows.dtype == torch.int32 and src_rows.is_contiguous())
