# SwiGLU kernels for the MXFP4 expert MLP (AMD MI350X, gfx950)

`fused_swiglu_min.py` holds the two GPU kernels that run the routed expert MLP with the SwiGLU gate in MXFP4, in the
optimized arithmetic only. They are the SwiGLU kernels of `fused_swiglu.py` at its default settings, moved to a file
of their own without the other gates and without the switches.

This document is short on purpose. The parts that are the same for every gate are explained in
[fused_spglu.md](fused_spglu.md): MXFP4 quantization and why a tensor is quantized twice (its section 3), tiles and
row maps (section 3), registers and waves per SIMD (section 6).

## 1 Files

| Repository | File | Content |
|---|---|---|
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_swiglu_min.py` | The two kernels and their Python entry points (257 lines). |
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_common.py` | Shared with the split PGLU kernels (74 lines): `_exp`, `_quant_store`, the list of tiles. |
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_swiglu.py` | The file these kernels come from: four gates and every measured variant (1,228 lines). Still needed for the other arithmetic levels (section 5). |
| Megatron | `megatron/core/mxfp4_alto.py` | Calls the kernels; uses this file when the kernel settings are the defaults (`_swiglu_min`). |
| Megatron | `tests/unit_tests/test_mxfp4_fused_swiglu.py`, `test_mxfp4_fused_dense.py` | Unit tests of the routed and the dense MLP. |
| optional-project | `amd-mi355x-mxfp4/train/bench/bench_swiglu_min.py`, `train/run_bench_swiglu_min.sbatch` | Comparison with `fused_swiglu.py` and its job script; results in `train/bench/swiglu_min.<job>.json`. |

## 2 What the kernels compute

Row `n` (one routed token) has the fc1 output `y_n = [g_n | v_n]` (gate half and value half, `F` features each) and a
router probability `π_n`. With `s = sigmoid(g) = 1 / (1 + e^-g)`:

$$h_n = \operatorname{silu}(g_n)\, v_n\, \pi_n, \qquad \operatorname{silu}(g) = g\,s, \qquad \operatorname{silu}'(g) = s\,(1 + g\,(1 - s)).$$

**Forward kernel** `_fc1_swiglu_quant_kernel`:

| Step | Computation | Stored |
|---|---|---|
| 1 | fc1 GEMM for a tile: `acc_g`, `acc_v` = `Q(input) · Q(W1_e)ᵀ`, fp32 | `y = [g \| v]` in bf16, kept for the backward |
| 2 | `h = bf16(silu(acc_g) · acc_v · π)`, in fp32 from the fp32 GEMM result, one rounding | nothing (`h` stays in registers) |
| 3 | `Q(h)` along features and `Q(H·h)` along tokens | `qa, sa` (fc2 forward operand), `qb, sb` (fc2 weight-gradient operand) |

**Backward kernel** `_fc2_dgrad_swiglu_bwd_kernel`:

| Step | Computation | Stored |
|---|---|---|
| 1 | fc2 input-gradient GEMM for a tile: `dh = Q(dout) · Q(W2_e)`, fp32, not rounded | nothing |
| 2 | `dy_value = dh π silu(g)`, `dy_gate = dh π v silu'(g)`, `dπ = Σ_f dh silu(g) v`, with `g`, `v` from the stored `y` | `dπ` per token |
| 3 | `Q(dy)` along the `2F` features and `Q(H·dy)` along tokens, stochastic rounding | `gq, gs` (fc1 input-gradient operand), `gq_t, gs_t` (fc1 weight-gradient operand) |

SwiGLU has no parameters, so there are no per-expert sums and no third kernel. The backward kernel needs no block cuts:
it compiles to 156 registers, below the limit of 168 for 3 waves per SIMD.

## 3 The gate arithmetic

Megatron's unfused SwiGLU, as `torch.compile` generates it, is the reference point. The kernels here differ from it in
four places:

| | Megatron's unfused SwiGLU | These kernels |
|---|---|---|
| `silu(g)` in the forward | `g / (1 + e^-g)`: library exponential, full division | `g · s`, `s` from the hardware `exp2` (`_exp`, with a correction term) and one fast reciprocal (1 instruction, about 1 ulp) |
| backward | `sigmoid(g)` and `silu(g)` computed separately: 2 exponentials, 2 full divisions | both from the same `s`: 1 exponential, 1 fast reciprocal |
| gate input in the forward | the fc1 result after rounding to bf16 | the fc1 result in fp32 (`y` is still stored in bf16 for the backward) |
| `dh` in the backward | rounded to bf16 | fp32 from the GEMM accumulator |

`_exp` is described in `fused_spglu.md`, section 4.3.

## 4 Code map and use

| Lines | Function | Role |
|---|---|---|
| 31–98 | `_fc1_swiglu_quant_kernel` | forward kernel |
| 101–128 | `fc1_swiglu_quant` | Python entry point of the forward kernel |
| 131–217 | `_fc2_dgrad_swiglu_bwd_kernel` | backward kernel |
| 220–257 | `fc2_dgrad_swiglu_bwd`, `_check` | Python entry point of the backward kernel |

```python
from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm.fused_swiglu_min import fc1_swiglu_quant, fc2_dgrad_swiglu_bwd

y, qa, sa, qb, sb = fc1_swiglu_quant(xq, xs, w1q, w1s, expert_indices, probs, hadamard, src_rows=src_rows)
gq, gs, gq_t, gs_t, dprobs = fc2_dgrad_swiglu_bwd(dq, ds, w2q, w2s, expert_indices, y, probs, hadamard,
                                                  src_rows=src_rows)
```

The dense MLP and the shared expert use the same kernels as one expert that holds all rows, with `probs` = 1 and no
row map.

Checks (optional-project; the MXFP4 GEMM compiles for gfx950 only):

```
python amd-mi355x-mxfp4/train/bench/compile_regs.py <cache dir> sw bwd     # registers, no GPU time
sbatch amd-mi355x-mxfp4/train/run_bench_swiglu_min.sbatch                  # comparison and unit tests, one MI350X
```

## 5 Relation to fused_swiglu.py

`fused_swiglu.py` selects the SwiGLU arithmetic with two switches. This file is the combination (3, 1), the default.

| Switch | Values in `fused_swiglu.py` | In this file |
|---|---|---|
| `ALTO_SWIGLU_FAST` | 0: Megatron's unfused arithmetic · 1: one fast reciprocal · 2: and fp32 `dh` · 3: and hardware `exp2` · 4: level 1 with the exponential of level 3 | 3 |
| `ALTO_FWD_FC1_FP32` | 0: forward gate reads bf16 · 1: reads fp32, `y` stored in bf16 · 2: reads fp32, `y` stored in fp32 | 1 |

With (0, 0) the fused MLP of `fused_swiglu.py` equals Megatron's unfused path (ALTO GEMM, Megatron's SwiGLU, ALTO
quantizer) bit for bit; the unit tests use that setting for their bitwise comparisons. So Megatron calls this file
only when the settings are (3, 1), and `fused_swiglu.py` for every other setting.

## 6 Results

All measurements are on one MI350X. Job 584491 (26 min 48 s, node `k007-005-v8`, 0.08 charged hours) ran the
comparison benchmark and the three unit tests; result files are in optional-project,
`amd-mi355x-mxfp4/train/bench/swiglu_min.584491*.json`.

### 6.1 Same outputs as fused_swiglu.py

Same operands through both files, same tile. Compared: `y`, `h`, the four quantized tensors of `h`, the four
quantized tensors of `dy`, `dy` and `dπ`.

| Case | Round to nearest | Stochastic rounding, same seed |
|---|---|---|
| routed MLP, 5B shape (640 inputs, `F` = 704, 64 experts, 98,304 rows, row map) | 0 differing elements | 0 |
| routed MLP, 1.5B shape (384 inputs, `F` = 448, 16 experts, 12,211 rows, row map) | 0 | 0 |
| dense MLP, 5B shape (1,280 inputs, `F` = 704, one expert, 16,384 rows, no row map) | 0 | 0 |

So every result measured on `fused_swiglu.py` at its default settings also holds for this file (6.4, 6.5).

### 6.2 Kernel cost

5B routed shape, one call of each kernel's Python entry point, both files compiled with the same tile (64 rows x 64
features, depth 128; forward 2 warps, backward 4 warps). Time: median of 5 interleaved rounds of 20 calls, smallest and
largest round in brackets.

| Kernel | File | Registers | Waves per SIMD | Vector instructions | Time per call (ms) |
|---|---|---|---|---|---|
| forward | `fused_swiglu.py` | 150 | 3 | 1,023 | 0.317 [0.315, 0.341] |
| forward | this file | 150 | 3 | 1,024 | 0.310 [0.310, 0.322] |
| backward | `fused_swiglu.py` | 158 | 3 | 1,609 | 0.462 [0.455, 0.508] |
| backward | this file | 156 | 3 | 1,609 | 0.451 [0.450, 0.468] |

With each file's autotuned tile (both files choose 128x64 with 8 warps for the forward and 64x64 with 4 warps for the
backward): forward 0.333 against 0.318 ms, backward 0.468 against 0.459 ms.

This file is 0.007 to 0.015 ms faster per call. The kernels have the same instruction counts, so the kernel code does
not explain it. The entry points of this file pass fewer arguments to the launch; that this is the cause is my
assumption and was not measured.

For comparison, the split PGLU kernels of `fused_spglu.py` on the same node in the same job: forward 0.338 ms (150
registers, 1,965 instructions), backward 0.558 ms (163 registers, 2,579 instructions).

### 6.3 Unit tests

`test_mxfp4_fused_swiglu.py` (routed MLP) and `test_mxfp4_fused_dense.py` (shared expert and dense MLP) pass. At the
default settings Megatron's MLP runs on this file; the bitwise comparisons with the unfused path run on
`fused_swiglu.py` with the settings (0, 0).

- **Row maps against padded copies, this file:** output and all gradients bit-identical (1.5B and 5B shapes).
- **This file against Megatron's unfused path** (relative L2, 1.5B / 5B shape): output 3.1e-2 / 3.1e-2, input
  gradient 2.2e-2 / 2.4e-2, fc1 weight gradient 2.5e-2 / 2.6e-2, fc2 weight gradient 3.1e-2 / 3.1e-2, `dπ` 1.7e-3 /
  1.8e-3. These are differences between two valid roundings, seen through 4-bit quantization: a change in the last
  bf16 bit of `h` or `dy` can move a value across a quantization step. For scale, in the same test stochastic rounding
  changes the input gradient by 0.31 relative to round to nearest, in the fused and in the unfused path alike. The
  comparison that decides which arithmetic is more accurate is 6.4.
- **Whole MLP time** (median of CUDA-event times, routed MLP, this file through Megatron's autograd function):

| Shape | Path | Forward (ms) | Forward + backward (ms) |
|---|---|---|---|
| 5B, 98,304 rows, 64 experts | fused, this file | 0.703 | 2.304 |
| | unfused MXFP4 (ALTO GEMMs, Megatron's SwiGLU, ALTO quantizer) | 0.915 | 3.286 |
| | bf16 MLP on Transformer Engine's grouped linear | 2.465 | 8.105 |
| 1.5B, 131,072 rows | fused, this file | 0.547 | 2.239 |
| | unfused MXFP4 | 0.762 | 2.752 |
| | bf16 MLP on Transformer Engine's grouped linear | 1.860 | 7.190 |

  Dense paths, forward + backward: shared expert at 5B 0.82 ms fused against 1.16 ms unfused; shared expert at 1.5B
  0.81 against 1.10 ms; dense MLP at 1.5B 0.92 against 1.30 ms.

### 6.4 Accuracy against an fp64 reference

Measured on `fused_swiglu.py` (jobs 549253, 549363, 549415; `bench_swiglu_vs_fp64.py`); by 6.1 the row "these
kernels" is this file. The reference takes the fp32 GEMM results and computes everything after them in fp64. 5B shape,
69.2M elements, round to nearest. Numbers are relative L2 errors; 1.66e-3 is the smallest error a bf16 output can have.

| Arithmetic | `h` | `dy_gate` | `dy_value` | Kernel time, forward / backward (ms, job 549253) |
|---|---|---|---|---|
| Megatron's unfused SwiGLU (same numbers: `fused_swiglu.py` with settings (0, 0)) | 3.14e-3 | 3.01e-3 | 3.14e-3 | 0.427 / 0.759 as separate kernels; 0.367 / 0.508 fused |
| these kernels, but forward gate reading bf16 (settings (3, 0)) | 3.14e-3 | 2.45e-3 | 2.60e-3 | 0.330 / 0.470 |
| these kernels (settings (3, 1)) | 1.66e-3 | 2.45e-3 | 2.60e-3 | forward unchanged within 0.002 ms |
| `y` stored in fp32 (settings (3, 2), not in this file) | 1.66e-3 | 1.66e-3 | 1.66e-3 | +0.09 / +0.03 |

### 6.5 Training step

Measured on `fused_swiglu.py` at the 5B model, 8 MI350X, median of steps 10 to 30:

- settings (3, 0) against (0, 0): 22 ms faster per step (job 546243);
- settings (3, 1) against (3, 0): no measurable change (job 549416).

Not measured: a training run with Megatron calling this file. What exists is the equality of the outputs (6.1) and
the unit tests of Megatron's MLP on this file (6.3).

## 7 Limits

- **Forward and backward read different roundings of the gate input**: fp32 in the forward, the stored bf16 `y` in the
  backward. Storing `y` in fp32 (`ALTO_FWD_FC1_FP32=2` in `fused_swiglu.py`) removes the difference (6.4) and costs
  +0.09 / +0.03 ms per call and 5.4 GB more peak memory at 5B.
- **Scope.** No bias, tensor-parallel size 1, expert segments padded to multiples of 128 rows, `F` and the fc1 input
  size multiples of 32. The MXFP4 GEMM (`tl.dot_scaled`) compiles for gfx950 only.
