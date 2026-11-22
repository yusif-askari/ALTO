"""Grouped MXFP4 weight-gradient GEMM over contiguous expert segments (gfx950, Triton tl.dot_scaled).

    dW[e] = dy_eᵀ · x_e        for every expert e, contraction over the tokens of e

Operands are MXFP4, quantized along the token axis (blocks of 32 tokens), packed two tokens per byte:
    dy  [T/2, N] uint8, scales [T/32, N] uint8 (e8m0)
    x   [T/2, K] uint8, scales [T/32, K] uint8
Tokens are grouped by expert in ascending expert order, every segment padded to a multiple of 128 rows
(ALTO's layout); `expert_indices` [T] gives the expert of every row.

Differences to ALTO's `_kernel_mxfp4_grouped_gemm_backward_dw`:
  - each program reads its expert's row range [start, end) from a segment-offset array and loops over
    those rows only (ALTO's kernel scans the token groups of all experts and skips the others);
  - the token count is a runtime argument (ALTO declares it constexpr, so every new token count compiles a
    new kernel);
  - tile sizes are autotuned per (N, K) (ALTO's grouped kernels run with one fixed 128x128x128 config).
The accumulation is the same: fp32, over the expert's rows in ascending order of BLOCK_M-row chunks,
each chunk's product added to the accumulator separately.
"""
import math

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources


def _configs():
    cfgs = []
    for bm in (128, 256):
        for bn, bk in ((128, 128), (128, 256), (256, 128), (256, 256), (64, 128), (128, 64)):
            for warps in (4, 8):
                cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps,
                                          num_stages=2))
    return cfgs


@triton.jit
def _wgrad_seg_body(
    go_ptr, x_ptr, dw_ptr, seg_ptr, gos_ptr, xs_ptr,
    stride_gom, stride_gon, stride_xm, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_gosm, stride_gosn, stride_xsm, stride_xsk,
    N, K, mg_ptrs_ptr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ACCUM: tl.constexpr, MG_FP32: tl.constexpr,
):
    """ACCUM: instead of storing dW[e], add the fp32 accumulator into the tensor at address mg_ptrs[e]
    (Megatron's main_grad of expert e, [N, K] with strides stride_wn, stride_wk; fp32 if MG_FP32 else bf16):
    the gradient-accumulation fusion of TE's GroupedLinear. Every (e, N tile, K tile) is owned by one
    program, so the read-modify-write is race-free and deterministic."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    e = tl.program_id(2)
    start = tl.load(seg_ptr + e)
    end = tl.load(seg_ptr + e + 1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_k = offs_k < K
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m0 in range(start, end, BLOCK_M):
        offs_mp = m0 // 2 + tl.arange(0, BLOCK_M // 2)           # packed rows (2 tokens per byte)
        offs_ms = m0 // 32 + tl.arange(0, BLOCK_M // 32)         # scale rows (32 tokens per scale)
        mmp = offs_mp < end // 2
        mms = offs_ms < end // 32
        # dyᵀ tile [BLOCK_N, BLOCK_M/2], packed along the contraction (token) axis
        go = tl.load(go_ptr + offs_mp[None, :] * stride_gom + offs_n[:, None] * stride_gon,
                     mask=mmp[None, :] & mask_n[:, None], other=0)
        gs = tl.load(gos_ptr + offs_ms[None, :] * stride_gosm + offs_n[:, None] * stride_gosn,
                     mask=mms[None, :] & mask_n[:, None], other=127)
        # x tile [BLOCK_M/2, BLOCK_K], packed along the contraction axis
        xx = tl.load(x_ptr + offs_mp[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                     mask=mmp[:, None] & mask_k[None, :], other=0)
        xs = tl.load(xs_ptr + offs_ms[None, :] * stride_xsm + offs_k[:, None] * stride_xsk,
                     mask=mms[None, :] & mask_k[:, None], other=127)
        # separate add (not dot_scaled(..., acc)): same rounding order as ALTO's kernel, which reproduces
        # the emulation bit for bit; accumulating inside the MFMA changed 2 of 5.8e7 outputs by 1 bf16 ulp
        acc += tl.dot_scaled(go, gs, "e2m1", xx, xs, "e2m1")
    mask_nk = mask_n[:, None] & mask_k[None, :]
    if ACCUM:
        if MG_FP32:
            mg = tl.load(mg_ptrs_ptr + e).to(tl.pointer_type(tl.float32))
        else:
            mg = tl.load(mg_ptrs_ptr + e).to(tl.pointer_type(tl.bfloat16))
        m_ptrs = mg + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        old = tl.load(m_ptrs, mask=mask_nk, other=0.0).to(tl.float32)
        tl.store(m_ptrs, (old + acc).to(mg.dtype.element_ty), mask=mask_nk)
    else:
        w_ptrs = dw_ptr + e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        tl.store(w_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_nk)


@triton.autotune(configs=_configs(), key=["N", "K"])
@triton.jit
def _wgrad_seg_kernel(
    go_ptr, x_ptr, dw_ptr, seg_ptr, gos_ptr, xs_ptr,
    stride_gom, stride_gon, stride_xm, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_gosm, stride_gosn, stride_xsm, stride_xsk,
    N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    _wgrad_seg_body(go_ptr, x_ptr, dw_ptr, seg_ptr, gos_ptr, xs_ptr,
                    stride_gom, stride_gon, stride_xm, stride_xk, stride_we, stride_wn, stride_wk,
                    stride_gosm, stride_gosn, stride_xsm, stride_xsk, N, K, seg_ptr,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, ACCUM=False, MG_FP32=True)


@triton.jit
def _wgrad_seg_accum_kernel(
    go_ptr, x_ptr, seg_ptr, gos_ptr, xs_ptr, mg_ptrs_ptr,
    stride_gom, stride_gon, stride_xm, stride_xk, stride_wn, stride_wk,
    stride_gosm, stride_gosn, stride_xsm, stride_xsk,
    N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, MG_FP32: tl.constexpr,
):
    """In-place variant (not autotuned: the autotuner would apply the update once per trial)."""
    _wgrad_seg_body(go_ptr, x_ptr, go_ptr, seg_ptr, gos_ptr, xs_ptr,
                    stride_gom, stride_gon, stride_xm, stride_xk, 0, stride_wn, stride_wk,
                    stride_gosm, stride_gosn, stride_xsm, stride_xsk, N, K, mg_ptrs_ptr,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, ACCUM=True, MG_FP32=MG_FP32)


_ACCUM_CFG = {}


def best_inplace_config(launch, configs):
    """Fastest config of an in-place kernel, timed with `launch(cfg)` writing into a scratch output.
    Configs that do not fit the hardware (shared memory, registers) are skipped."""
    best, best_t, err = None, float("inf"), None
    for cfg in configs:
        try:
            launch(cfg)
            t = triton.testing.do_bench(lambda: launch(cfg), warmup=3, rep=10)
        except OutOfResources as e:
            err = e
            continue
        if t < best_t:
            best, best_t = cfg, t
    if best is None:
        raise err
    return best


def wgrad_accumulate(grad_output, inputs, expert_indices, go_scales, input_scales, main_grad_ptrs,
                     main_grad_like):
    """main_grad[e] += dyᵀ_e · x_e for every expert e, in fp32, with the operands of
    mxfp4_grouped_gemm_backward_weights (k_pack_go = k_pack_x = True, 1-D scales, trans_weights): the
    gradient-accumulation fusion of TE's GroupedLinear for ALTO's grouped wgrad, no bf16 dW in between.

    main_grad_ptrs [E] int64: data_ptr of every expert's main_grad (all of the shape, dtype and strides of
    main_grad_like [N, K], fp32 or bf16). Tile sizes: the in-place kernel is tuned once per shape on scratch
    outputs (best_inplace_config; it cannot be autotuned on main_grad, each trial would add once more). It
    needs more shared memory than the out-of-place kernel (the fp32 accumulator tile is read back), so the
    out-of-place kernel's best config does not always fit (5B shapes: 256 KiB required, 160 KiB available)."""
    num_experts = main_grad_ptrs.shape[0]
    TP2, N = grad_output.shape
    _, K = inputs.shape
    assert main_grad_like.shape == (N, K) and main_grad_like.dtype in (torch.float32, torch.bfloat16)
    assert main_grad_ptrs.dtype == torch.int64 and main_grad_ptrs.is_contiguous()
    seg = segment_offsets(expert_indices, num_experts)
    mg_fp32 = main_grad_like.dtype == torch.float32
    stride_wn, stride_wk = main_grad_like.stride()

    def launch(cfg, ptrs):
        grid = (triton.cdiv(N, cfg.kwargs["BLOCK_N"]), triton.cdiv(K, cfg.kwargs["BLOCK_K"]), num_experts)
        _wgrad_seg_accum_kernel[grid](
            grad_output, inputs, seg, go_scales, input_scales, ptrs,
            grad_output.stride(0), grad_output.stride(1), inputs.stride(0), inputs.stride(1),
            stride_wn, stride_wk,
            go_scales.stride(0), go_scales.stride(1), input_scales.stride(0), input_scales.stride(1),
            N, K, MG_FP32=mg_fp32, num_warps=cfg.num_warps, num_stages=cfg.num_stages, **cfg.kwargs)

    key = (N, K, mg_fp32, stride_wn, stride_wk)
    if key not in _ACCUM_CFG:
        scratch = [torch.zeros_like(main_grad_like) for _ in range(num_experts)]
        sptrs = torch.tensor([t.data_ptr() for t in scratch], dtype=torch.int64, device=main_grad_ptrs.device)
        _ACCUM_CFG[key] = best_inplace_config(lambda cfg: launch(cfg, sptrs), _configs())
        del scratch
    launch(_ACCUM_CFG[key], main_grad_ptrs)


def segment_offsets(expert_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Row offsets [E+1] of the expert segments from the sorted per-row expert index (no host sync)."""
    probe = torch.arange(num_experts + 1, device=expert_indices.device, dtype=expert_indices.dtype)
    return torch.searchsorted(expert_indices, probe).to(torch.int32)


# ---- load-balanced variant: long expert segments split into chunks ------------------------------------------
# With skewed routing a few experts hold many more rows than the mean; the programs of those experts finish
# last while the other compute units idle. Here an expert with more than CHUNK rows is split into
# ceil(rows / CHUNK) chunks, each its own program writing an fp32 partial tile; a second kernel adds the
# partial tiles of each split expert in chunk order (deterministic). Experts with at most CHUNK rows are
# computed exactly as in _wgrad_seg_kernel (same rows, same order: bit-identical). The work list is derived
# inside the kernel from the segment offsets (no host synchronization, no extra launches); the grid is a
# host-side upper bound and surplus programs exit.

@triton.jit
def _work_split(seg_ptr, CHUNK, NUM_EXPERTS, E_POW2: tl.constexpr):
    ei = tl.arange(0, E_POW2)
    valid = ei < NUM_EXPERTS
    st = tl.load(seg_ptr + ei, mask=valid, other=0)
    en = tl.load(seg_ptr + ei + 1, mask=valid, other=0)
    ln = en - st
    nch = tl.where(valid, tl.where(ln > CHUNK, (ln + CHUNK - 1) // CHUNK, 1), 0)
    spl = tl.where(nch > 1, nch, 0)
    return ei, st, en, nch, spl


@triton.autotune(configs=_configs(), key=["N", "K"])
@triton.jit
def _wgrad_bal_kernel(
    go_ptr, x_ptr, dw_ptr, part_ptr, seg_ptr, gos_ptr, xs_ptr,
    stride_gom, stride_gon, stride_xm, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_gosm, stride_gosn, stride_xsm, stride_xsk,
    N, K, CHUNK, NUM_EXPERTS,
    E_POW2: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    item = tl.program_id(2)
    ei, st, en, nch, spl = _work_split(seg_ptr, CHUNK, NUM_EXPERTS, E_POW2)
    cum = tl.cumsum(nch, axis=0)
    total = tl.sum(nch, axis=0)
    if item < total:
        e = tl.sum((cum <= item).to(tl.int32), axis=0)
        sel = ei == e
        n_e = tl.sum(tl.where(sel, nch, 0), axis=0)
        c = item - tl.sum(tl.where(sel, cum - nch, 0), axis=0)
        start = tl.sum(tl.where(sel, st, 0), axis=0)
        end = tl.sum(tl.where(sel, en, 0), axis=0)
        lo = start + c * CHUNK
        hi = tl.minimum(end, lo + CHUNK)      # unsplit experts have at most CHUNK rows: hi = end

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for m0 in range(lo, hi, BLOCK_M):
            offs_mp = m0 // 2 + tl.arange(0, BLOCK_M // 2)
            offs_ms = m0 // 32 + tl.arange(0, BLOCK_M // 32)
            mmp = offs_mp < hi // 2
            mms = offs_ms < hi // 32
            go = tl.load(go_ptr + offs_mp[None, :] * stride_gom + offs_n[:, None] * stride_gon,
                         mask=mmp[None, :] & mask_n[:, None], other=0)
            gs = tl.load(gos_ptr + offs_ms[None, :] * stride_gosm + offs_n[:, None] * stride_gosn,
                         mask=mms[None, :] & mask_n[:, None], other=127)
            xx = tl.load(x_ptr + offs_mp[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                         mask=mmp[:, None] & mask_k[None, :], other=0)
            xs = tl.load(xs_ptr + offs_ms[None, :] * stride_xsm + offs_k[:, None] * stride_xsk,
                         mask=mms[None, :] & mask_k[:, None], other=127)
            acc += tl.dot_scaled(go, gs, "e2m1", xx, xs, "e2m1")
        mask_nk = mask_n[:, None] & mask_k[None, :]
        if n_e == 1:
            w_ptrs = dw_ptr + e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
            tl.store(w_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_nk)
        else:
            cs = tl.cumsum(spl, axis=0)
            slot = tl.sum(tl.where(sel, cs - spl, 0), axis=0) + c
            p_ptrs = part_ptr + slot.to(tl.int64) * N * K + offs_n[:, None] * K + offs_k[None, :]
            tl.store(p_ptrs, acc, mask=mask_nk)


@triton.jit
def _wgrad_reduce_kernel(
    dw_ptr, part_ptr, seg_ptr, stride_we, stride_wn, stride_wk, N, K, CHUNK, NUM_EXPERTS,
    E_POW2: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    e = tl.program_id(2)
    ei, st, en, nch, spl = _work_split(seg_ptr, CHUNK, NUM_EXPERTS, E_POW2)
    sel = ei == e
    n_e = tl.sum(tl.where(sel, nch, 0), axis=0)
    if n_e > 1:
        cs = tl.cumsum(spl, axis=0)
        slot0 = tl.sum(tl.where(sel, cs - spl, 0), axis=0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_nk = (offs_n < N)[:, None] & (offs_k < K)[None, :]
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for c in range(0, n_e):                 # chunk order: deterministic
            p_ptrs = part_ptr + (slot0 + c).to(tl.int64) * N * K + offs_n[:, None] * K + offs_k[None, :]
            acc += tl.load(p_ptrs, mask=mask_nk, other=0.0)
        w_ptrs = dw_ptr + e * stride_we + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        tl.store(w_ptrs, acc.to(dw_ptr.dtype.element_ty), mask=mask_nk)


def balanced_chunk(total_rows: int, num_experts: int) -> int:
    """Rows per chunk: twice the mean segment length, rounded up to 256 (a multiple of every BLOCK_M), so that
    with balanced routing no expert is split."""
    mean = total_rows / max(num_experts, 1)
    return max(256, int(math.ceil(2 * mean / 256)) * 256)
