# SPDX-License-Identifier: MIT
"""Row correction of the straight-through gradient of MXFP4 GEMM operands (gfx950): the two kernels that work on
whole rows held in memory. (The correction of the fc2 input gradient runs inside the fused gate backward kernel,
fused_spglu.py, per patch of 32 rows x 32 features.)

An MXFP4 quantizer scales with its input: Q(c v) = c Q(v) for a power-of-two c and, on average, for any c. Along the
direction of a whole row v of a GEMM operand the slope of the loss is therefore Q(v) . g, with g the gradient with
respect to the rounded operand. The straight-through estimator reports v . g and so leaves out n . g, n = Q(v) - v.

    row_corr(x, dx):         dx_t <- dx_t + x_t (n_t . dx_t) / ||x_t||^2       n_t = Q_K(x_t) - x_t
        every row t of a GEMM input x [T, K]; Q_K = the forward's rounding of x (blocks of 32 along K, ALTO's default
        scale rule, round to nearest), recomputed in registers with the functions the forward kernels use.
    weight_row_corr_(...):   dW_j <- dW_j + W_j (m_j . dW_j) / ||W_j||^2       m_j = Q(W)_j - W_j
        every row j of every expert's weight [N, K]; Q(W) = the forward's 32x32-tile rounding, read from the packed
        tensors of the step's weight cache; dW is updated in place where it lies (Megatron's main_grad).

Sums are fp32; the result has the gradient's dtype; a zero row is left unchanged.
"""
import torch
import triton
import triton.language as tl

from ..mxfp_quantization import _calculate_scales, _pack_fp4, _unpack_fp4

QB = 32


@triton.jit
def _row_corr_kernel(x_ptr, dx_ptr, out_ptr, T, K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    """One program per BLOCK_T rows. First sweep over the row's K values: a = sum n dx, b = sum x x per row. Second
    sweep: out = dx + x a / b."""
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < T
    a = tl.zeros((BLOCK_T,), dtype=tl.float32)
    b = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for c0 in range(0, K, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask = mask_t[:, None] & (offs_c < K)[None, :]
        x = tl.load(x_ptr + offs_t[:, None] * K + offs_c[None, :], mask=mask, other=0.0)
        dx = tl.load(dx_ptr + offs_t[:, None] * K + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
        s = _calculate_scales(x, BLOCK_M=BLOCK_T, BLOCK_N=BLOCK_C, QUANT_BLOCK_SIZE=32, IS_2D_BLOCK=False,
                              USE_DYNAMIC_CLIP=False, SCALE_SELECTION="default")
        q = _pack_fp4(x, s, 0, 0, BLOCK_M=BLOCK_T, BLOCK_N=BLOCK_C, QUANT_BLOCK_SIZE=32, IS_2D_BLOCK=False,
                      USE_SR=False, USE_ASM=True)
        xq = _unpack_fp4(q, s, tl.float32, BLOCK_T, BLOCK_C, 32, False, True)
        xf = x.to(tl.float32)
        a += tl.sum((xq - xf) * dx, axis=1)
        b += tl.sum(xf * xf, axis=1)
    coef = tl.where(b > 0.0, a / tl.where(b > 0.0, b, 1.0), 0.0)
    for c0 in range(0, K, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask = mask_t[:, None] & (offs_c < K)[None, :]
        x = tl.load(x_ptr + offs_t[:, None] * K + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
        dx = tl.load(dx_ptr + offs_t[:, None] * K + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_t[:, None] * K + offs_c[None, :], (dx + coef[:, None] * x).to(out_ptr.dtype.element_ty),
                 mask=mask)


def row_corr(x: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    """dx_t + x_t (n_t . dx_t) / ||x_t||^2 for every row of x [T, K] bf16 (K a multiple of 32), n = Q_K(x) - x with
    the rounding of an MXFP4 forward GEMM input. dx [T, K] in its own dtype (bf16 or fp32); returns a new tensor."""
    assert x.dim() == 2 and x.shape == dx.shape and x.dtype == torch.bfloat16 and x.shape[1] % QB == 0, (
        x.shape, dx.shape, x.dtype)
    assert dx.dtype in (torch.bfloat16, torch.float32)
    x, dx = x.contiguous(), dx.contiguous()
    T, K = x.shape
    out = torch.empty_like(dx)
    _row_corr_kernel[(triton.cdiv(T, 32),)](x, dx, out, T, K=K, BLOCK_T=32, BLOCK_C=64, num_warps=4)
    return out


@triton.jit
def _weight_row_corr_kernel(w_ptr, wq_ptr, ws_ptr, g_ptrs_ptr, stride_we, stride_wqe, stride_wse, stride_wsn,
                            stride_gn, stride_gk, N: tl.constexpr, K: tl.constexpr, BLOCK_K: tl.constexpr,
                            G_FP32: tl.constexpr):
    """One program per (expert, 32 weight rows): the rows of one row of 32x32 tiles. w [E, N, K] bf16, wq [E, N, K/2]
    (two values per byte along K), ws [E, N/32, K/32]; the gradient of expert e is the [N, K] tensor at address
    g_ptrs[e] (strides stride_gn, stride_gk; fp32 if G_FP32 else bf16), updated in place. Every (expert, row) belongs
    to one program."""
    e = tl.program_id(0)
    n0 = tl.program_id(1) * 32
    offs_n = n0 + tl.arange(0, 32)
    mask_n = offs_n < N
    if G_FP32:
        g_ptr = tl.load(g_ptrs_ptr + e).to(tl.pointer_type(tl.float32))
    else:
        g_ptr = tl.load(g_ptrs_ptr + e).to(tl.pointer_type(tl.bfloat16))
    w_e = w_ptr + e * stride_we
    wq_e = wq_ptr + e * stride_wqe
    ws_e = ws_ptr + e * stride_wse + (n0 // 32) * stride_wsn
    a = tl.zeros((32,), dtype=tl.float32)
    b = tl.zeros((32,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        offs_k2 = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        offs_ks = k0 // 32 + tl.arange(0, BLOCK_K // 32)
        mask = mask_n[:, None] & (offs_k < K)[None, :]
        w = tl.load(w_e + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
        q = tl.load(wq_e + offs_n[:, None] * (K // 2) + offs_k2[None, :],
                    mask=mask_n[:, None] & (offs_k2 < K // 2)[None, :], other=0)
        s = tl.load(ws_e + tl.arange(0, 1)[:, None] * 0 + offs_ks[None, :], mask=(offs_ks < K // 32)[None, :], other=127)
        wr = _unpack_fp4(q, s, tl.float32, 32, BLOCK_K, 32, True, True)
        g = tl.load(g_ptr + offs_n[:, None] * stride_gn + offs_k[None, :] * stride_gk, mask=mask, other=0.0).to(tl.float32)
        a += tl.sum((wr - w) * g, axis=1)
        b += tl.sum(w * w, axis=1)
    coef = tl.where(b > 0.0, a / tl.where(b > 0.0, b, 1.0), 0.0)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = mask_n[:, None] & (offs_k < K)[None, :]
        w = tl.load(w_e + offs_n[:, None] * K + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
        g_ptrs = g_ptr + offs_n[:, None] * stride_gn + offs_k[None, :] * stride_gk
        g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(g_ptrs, (g + coef[:, None] * w).to(g_ptr.dtype.element_ty), mask=mask)


def weight_row_corr_(w: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, grad_ptrs: torch.Tensor,
                     grad_like: torch.Tensor):
    """In place, for every expert e and weight row j:  dW[e]_j += W[e]_j (m_j . dW[e]_j) / ||W[e]_j||^2,
    m = Q(W[e]) - W[e].

    w [E, N, K] bf16 (contiguous); wq [E, N, K/2] uint8, ws [E, N/32, K/32] uint8 = convert_to_mxfp4(w, axis=-1,
    is_2d_block=True), the forward's tiles; grad_ptrs [E] int64 = data_ptr of every expert's gradient, all of the
    shape, dtype (fp32 or bf16) and strides of grad_like [N, K]."""
    E, N, K = w.shape
    assert w.dtype == torch.bfloat16 and w.is_contiguous() and N % QB == 0 and K % QB == 0, (w.shape, w.dtype)
    assert wq.shape == (E, N, K // 2) and ws.shape == (E, N // QB, K // QB), (wq.shape, ws.shape)
    assert wq.stride(2) == 1 and wq.stride(1) == K // 2 and ws.stride(2) == 1
    assert grad_like.shape == (N, K) and grad_like.dtype in (torch.float32, torch.bfloat16)
    assert grad_ptrs.dtype == torch.int64 and grad_ptrs.shape == (E,) and grad_ptrs.is_contiguous()
    _weight_row_corr_kernel[(E, N // QB)](
        w, wq, ws, grad_ptrs, w.stride(0), wq.stride(0), ws.stride(0), ws.stride(1),
        grad_like.stride(0), grad_like.stride(1), N=N, K=K, BLOCK_K=64,
        G_FP32=grad_like.dtype == torch.float32, num_warps=4)
