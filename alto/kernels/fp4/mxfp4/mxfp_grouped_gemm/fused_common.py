# SPDX-License-Identifier: MIT
"""What the fused gate kernels (fused_spglu.py, fused_swiglu_min.py) share: the exponential on the hardware exp2, the
two MXFP4 quantizations of a tile, the correction of the fc2 input gradient for the rounding of the fc2 input, and the
tile shapes the autotuner tries."""
import triton
import triton.language as tl

from ..mxfp_dual_quant import _pack_fp4_sr
from ..mxfp_quantization import _calculate_scales, _pack_fp4, _unpack_fp4


@triton.jit
def _exp(x):
    """e^x on the hardware exp2: t = fl(x log2(e)), d = the rounding error of that product (one fma, plus the low
    bits of log2(e)), e^x = 2^t (1 + d ln 2). Without d the result loses |x| eps relative."""
    t = x * 1.4426950408889634
    d = tl.fma(x, 1.4426950408889634, -t) + x * 1.925963033500011e-08
    return tl.exp2(t) * (1.0 + d * 0.6931471805599453)


@triton.jit
def _quant_store(t, ra, rb, ht, col0, col_end, offs_m, mask_m, m0, Tp, q_ptr, s_ptr, qt_ptr, st_ptr,
                 NC: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, USE_SR: tl.constexpr,
                 ROT_Q: tl.constexpr = False):
    """Quantize the bf16 tile t (rows offs_m, columns col0.. of a [Tp, NC] tensor; columns >= col_end are not
    stored) for the two GEMMs that read it:
        Q(t) along the columns    -> q  [Tp, NC/2] (two 4-bit values per byte), s  [Tp, NC/32] (one scale per 32)
        Q(H t) along the tokens   -> qt [NC, Tp/2],                             st [NC, Tp/32]
    H (ht = its transpose) rotates each block of 32 tokens. Stochastic rounding with the random numbers ra, rb if
    USE_SR, else round to nearest.
    ROT_Q (row correction, forward operands only): the second output is Q(H Q(t)), built from the rounded values the
    forward GEMM multiplies (dequantized in registers), not from t. The weight gradient then contains the forward's
    rounding error of t, which the weight-row correction W_j (m_j . dW_j) / ||W_j||^2 needs to give the row its true
    slope sum_t dY_tj Y_tj."""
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
    if ROT_Q:
        t = _unpack_fp4(qa, sa, tl.bfloat16, BLOCK_M, BLOCK_N, QB, False, True)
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


@triton.jit
def _patch_corr(dh, gate, v, p, hq_ptr, hs_ptr, offs_m, mask_m, n0, n, slot,
                F: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, CUT: tl.constexpr):
    """Correction of the fc2 input gradient dh (fp32 tile, rows offs_m, features n0..) for the rounding of the fc2
    input h = bf16(gate v prob) (MXFP4_ROW_CORR). The quantizer of h scales with its input, so the slope of scaling h is
    Q(h) . dh, and the straight-through dh reports h . dh. One coefficient per patch of 32 grouped rows x 32 features
    (one block of 32 features of 32 rows of one expert):
        dh <- dh + c h,   c = sum over the patch of (Q(h) - h) dh  /  sum over the patch of h h
    Summed over a patch, h . dh then equals Q(h) . dh. Q(h) is the stored fc2 forward operand (hq [Tp, F/2], hs
    [Tp, F/32]); h is recomputed as in the forward, from the gate value, v and prob the backward kernel holds. A patch
    with h = 0 is left unchanged. A tile holds whole patches (BLOCK_M and BLOCK_N are multiples of 32), so no sum
    crosses programs; the per-row form of the correction would need all features of a row, i.e. a second GEMM.
    CUT: end a basic block after the first sum (a store of 0 to `slot` under n > 0, as fused_spglu._cut)."""
    QB: tl.constexpr = 32
    PM: tl.constexpr = BLOCK_M // QB
    PN: tl.constexpr = BLOCK_N // QB
    offs_n2 = n0 // 2 + tl.arange(0, BLOCK_N // 2)
    offs_ns = n0 // QB + tl.arange(0, PN)
    hq = tl.load(hq_ptr + offs_m[:, None] * (F // 2) + offs_n2[None, :],
                 mask=mask_m[:, None] & (offs_n2 < F // 2)[None, :], other=0)
    hs = tl.load(hs_ptr + offs_m[:, None] * (F // QB) + offs_ns[None, :],
                 mask=mask_m[:, None] & (offs_ns < F // QB)[None, :], other=127)
    qh = _unpack_fp4(hq, hs, tl.float32, BLOCK_M, BLOCK_N, QB, False, True)
    s_q = tl.sum(tl.sum(tl.reshape(qh * dh, (PM, QB, PN, QB)), axis=-1), axis=-2)      # Q(h) . dh per patch
    if CUT:
        if n > 0:
            tl.store(slot, 0.0)
    hh = ((gate * v) * p[:, None]).to(tl.bfloat16).to(tl.float32)
    s_h = tl.sum(tl.sum(tl.reshape(hh * dh, (PM, QB, PN, QB)), axis=-1), axis=-2)      # h . dh
    s_2 = tl.sum(tl.sum(tl.reshape(hh * hh, (PM, QB, PN, QB)), axis=-1), axis=-2)      # h . h
    c = tl.where(s_2 > 0.0, (s_q - s_h) / tl.where(s_2 > 0.0, s_2, 1.0), 0.0)
    c = tl.reshape(tl.broadcast_to(tl.expand_dims(tl.expand_dims(c, 1), 3), (PM, QB, PN, QB)), (BLOCK_M, BLOCK_N))
    return dh + c * hh


def tile_configs(depth):
    """The tiles (BLOCK_M rows, BLOCK_N features, depth of one GEMM step, warps) the autotuner tries; depth =
    "BLOCK_K" for the forward kernels, "BLOCK_D" for the backward kernels."""
    shapes = {
        "BLOCK_K": [(64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4),
                    (128, 64, 64, 8), (64, 32, 256, 4), (128, 32, 256, 8), (64, 64, 128, 8), (64, 32, 128, 8),
                    (32, 64, 128, 4), (32, 32, 128, 4), (64, 64, 128, 2)],
        "BLOCK_D": [(64, 32, 128, 4), (64, 64, 128, 4), (128, 32, 128, 4), (128, 64, 128, 8), (64, 64, 64, 4),
                    (128, 64, 64, 8), (64, 32, 256, 4), (128, 32, 256, 8), (64, 32, 256, 8), (64, 64, 128, 8),
                    (64, 32, 128, 8), (32, 32, 256, 4), (32, 32, 128, 4), (32, 64, 256, 4), (64, 32, 256, 2),
                    (32, 32, 256, 2)]}[depth]
    return [triton.Config({"BLOCK_M": m, "BLOCK_N": n, depth: k}, num_warps=w, num_stages=2) for m, n, k, w in shapes]
