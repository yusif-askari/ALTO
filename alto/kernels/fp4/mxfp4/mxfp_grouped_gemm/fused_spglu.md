# Split PGLU kernels for the MXFP4 expert MLP (AMD MI350X, gfx950)

`fused_spglu.py` holds the two GPU kernels that run the routed expert MLP with the split PGLU gate in MXFP4, plus a
small third kernel for the gate's parameter gradients. This document explains what the kernels compute, how the code
is organised, and what was measured.

Contents: [1 Files](#1-files) · [2 The gate](#2-the-gate) · [3 What each kernel computes](#3-what-each-kernel-computes) ·
[4 How the gate is evaluated](#4-how-the-gate-is-evaluated) · [5 The backward pass](#5-the-backward-pass) ·
[6 Registers and block cuts](#6-registers-and-block-cuts) · [7 Code map](#7-code-map) · [8 How to run](#8-how-to-run) ·
[9 Results](#9-results) · [10 What was removed](#10-what-was-removed-from-the-first-version) ·
[11 Limits and open points](#11-limits-and-open-points)

## 1 Files

The work is spread over three repositories. This file and the kernels are in ALTO; the gate module, the caller and
the unit test are in Megatron; the benchmarks and their results are in optional-project.

| Repository | File | Content |
|---|---|---|
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_spglu.py` | The kernels (427 lines). |
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_common.py` | What these kernels share with the SwiGLU kernels of `fused_swiglu_min.py` (74 lines): `_exp`, `_quant_store`, the list of tiles. Imports only ALTO's MXFP4 quantization primitives. |
| ALTO | `alto/kernels/fp4/mxfp4/mxfp_grouped_gemm/fused_spglu.md` | This document. |
| Megatron | `megatron/core/exp_gates.py`, class `ExpPGLUSplit` | The gate in PyTorch (fp32), `--exp-gate exp_pglu_split`. Reference implementation, and the path without fused kernels. |
| Megatron | `megatron/core/mxfp4_alto.py` | Calls the two kernels inside the autograd function of the expert MLP. |
| Megatron | `tests/unit_tests/test_mxfp4_fused_pglu_split.py` | Unit test: gate math, kernels and MLP against an fp64 reference. |
| optional-project | `amd-mi355x-mxfp4/train/bench/bench_spglu_min.py`, `train/run_bench_spglu_min.sbatch` | Benchmark and its job script; results in `train/bench/spglu_min.<job>.json`. |
| optional-project | `amd-mi355x-mxfp4/train/bench/check_spglu_gate_math.py` | The gate math of `fused_spglu.py` alone against fp64; needs only PyTorch and Triton, runs on any AMD GPU. |
| optional-project | `amd-mi355x-mxfp4/train/bench/compile_regs.py` | Compiles the kernels for gfx950 without running them and prints register and instruction counts (section 6). |

The first version of the split PGLU kernels is one of four gates inside `fused_swiglu.py` (selected with `GATE=3`,
1,228 lines for all four gates and all measured variants). `fused_spglu.py` is that code reduced to the split PGLU gate
at the settings that were kept. Section 10 lists what was removed.

## 2 The gate

Per expert there are three learned scalars, `rho_L`, `rho_R` and `b`:

$$p_L = \operatorname{softplus}(\rho_L), \qquad p_R = \operatorname{softplus}(\rho_R).$$

The slope of the gate is 1 at `x = b` and decays as a power law on each side, with its own exponent per side:

$$g'(x) = \begin{cases} (1 + (b - x))^{-p_L}, & x < b \\ (1 + (x - b))^{-p_R}, & x \ge b \end{cases}$$

The gate is the integral of the slope with `g(0) = 0`:

$$F_p(u) = \operatorname{sign}(u)\,\frac{(1 + |u|)^{1-p} - 1}{1 - p}, \qquad
H(u) = \begin{cases} F_{p_L}(u), & u < 0 \\ F_{p_R}(u), & u \ge 0 \end{cases}, \qquad g(x) = H(x - b) - H(-b).$$

For `p = 1` the fraction is `ln(1 + |u|)`. With `p_L = p_R` the gate is the PGLU gate.

The MLP uses it as a gated linear unit. Row `n` (one routed token) has the fc1 output `y_n = [x_n | v_n]` (gate half and
value half, `F` features each) and a router probability `π_n`:

$$h_n = g_{e(n)}(x_n)\; v_n\; \pi_n .$$

Names in the code: `g` is the gate input `x_n`, `v` the value input, `p` or `prob` the router probability, `h` the
output, `dh` the gradient `δ_n = ∂L/∂h_n`. (`x` in the code is the input of the whole MLP.)

## 3 What each kernel computes

The MLP of one expert is `out = fc2(h)`, `h = g(x) v π`, `[x | v] = fc1(input)`. In MXFP4 training every GEMM reads
operands quantized to 4-bit values with one shared scale per 32 values. So every tensor that a later GEMM reads has to
be quantized, and a tensor that two GEMMs read along different axes has to be quantized twice:

- the GEMM that contracts over the features (fc2 forward for `h`, fc1 input gradient for `dy`) reads it with blocks
  of 32 along the feature axis;
- the weight-gradient GEMM, which contracts over the tokens, reads it with blocks of 32 along the token axis, after a
  32x32 rotation `H` of each block of 32 tokens.

Without fusion this is a chain of kernels with full-size bf16 tensors written to memory between them. The two fused
kernels do the GEMM, the gate and both quantizations in one pass, and the intermediate tensor stays in registers.

**Forward kernel** `_fc1_spglu_quant_kernel` (one call per MLP forward):

| Step | Computation | Stored |
|---|---|---|
| 1 | fc1 GEMM for a tile: `acc_g`, `acc_v` = `Q(input) · Q(W1_e)ᵀ`, gate half and value half, fp32 | `y = [g \| v]` in bf16, kept for the backward |
| 2 | `h = bf16(gate(acc_g) · acc_v · π)`, gate evaluated in fp32 from the fp32 GEMM result, one rounding | nothing (`h` stays in registers) |
| 3 | `Q(h)` along features and `Q(H·h)` along tokens | `qa, sa` (fc2 forward operand), `qb, sb` (fc2 weight-gradient operand) |

**Backward kernel** `_fc2_dgrad_spglu_bwd_kernel` (one call per MLP backward):

| Step | Computation | Stored |
|---|---|---|
| 1 | fc2 input-gradient GEMM for a tile: `dh = Q(dout) · Q(W2_e)`, fp32, not rounded | nothing |
| 2 | Gate backward from `dh`, the stored `y` and `π` (section 5): `dy_gate`, `dy_value`, `dπ` | `dπ` per token |
| 3 | `Q(dy)` along the `2F` features and `Q(H·dy)` along tokens, stochastic rounding | `gq, gs` (fc1 input-gradient operand), `gq_t, gs_t` (fc1 weight-gradient operand) |
| 4 | This tile's partial sums of `∂L/∂p0`, `∂L/∂b`, `∂L/∂p1` | 3 numbers per tile |

**Parameter-gradient kernel** `_param_grad_kernel` (one program per expert): adds the partial sums of the expert's
tiles in fp64 in a fixed order and writes `∂L/∂rho_L`, `∂L/∂rho_R`, `∂L/∂b`.

A *tile* is `BLOCK_M` rows by `BLOCK_N` features (64 by 64 at the 5B shape). The rows are grouped by expert, and
every expert's segment is padded to a multiple of 128 rows, so all rows of a tile belong to one expert: each program
loads its expert's weights and its expert's three gate parameters once. The caller can pass a row map (`src_rows`)
instead of padded copies: grouped row `m` then reads the probability of token `src_rows[m]`, and `dπ` is written in
token order.

## 4 How the gate is evaluated

### 4.1 The cancellation problem and the side of zero

`g(x) = H(x - b) - H(-b)` subtracts two numbers that are almost equal when `|x|` is small compared with `1 + |b|`:
the result is about `x`, while each term is about `H(-b)`, so the relative error of the difference in fp32 grows as
`|H(-b)| / |x|`. (Arithmetic example, not a measurement: for `b = 6`, `p = 1`, `x = 0.01` the two terms are -1.9445
and -1.9459, their difference is 0.0014, and about 4 of the 7 fp32 digits remain.) Also `g(0)` should be exactly 0.

The point `x = 0` lies on one side of `b`. Call that side's exponent `p0` and the other side's exponent `p1`:

| | `b > 0` | `b <= 0` |
|---|---|---|
| side that contains 0 | left of `b` | right of `b` |
| `s` = sign of `x - b` on that side | `-1` | `+1` |
| `p0` | `p_L` | `p_R` |
| `p1` | `p_R` | `p_L` |

With `B = 1 + |b|` and `q = 1 - p`, every element falls in one of two cases:

**`same`: `s (x - b) > 0`, the element is strictly on the side of 0.** Both terms use `p0`. Because
`1 + |x - b| = B (1 + w)` with `w = s x / B`, the difference factors:

$$g(x) = s\,B^{q_0}\,\frac{(1 + w)^{q_0} - 1}{q_0}.$$

There is no subtraction of nearly equal numbers left, and `g(0) = 0` exactly.

**Otherwise: the element is on the other side of `b`, or `x = b`.** `H(x - b)` uses `p1` and `H(-b)` uses `p0`, and the
two terms have opposite signs, so adding them is safe. With `w = |x - b|`:

$$g(x) = -s\,\frac{(1 + w)^{q_1} - 1}{q_1} - C, \qquad C = H(-b) = s\,\frac{B^{q_0} - 1}{q_0}.$$

At `x = b` (`w = 0`) the value, the slope and the exponent derivative of `F_p(0)` do not depend on `p`, so it does not
matter which exponent is used there.

### 4.2 One building block

Both cases need the same quantity for an element: with `l = ln(1 + w)` and the `q` of the element's side,

$$z = q\,l, \qquad E = e^{z} = (1 + w)^{q}, \qquad G = \frac{E - 1}{q}.$$

`_power(l, q, 1/q)` returns `z, E, G`. Then

| | `same` | otherwise |
|---|---|---|
| gate | `s B^q0 · G` | `-s G - C` |
| slope `g'(x) = (1 + \|x - b\|)^-p` | `K · E / (1 + w)`, `K = B^-p0` | `E / (1 + w)` |

`E - 1` cancels when `z` is small (exponent close to 1, or `w` close to 0). For `|z| < 0.5` the code uses the series
`G = l (1 + z/2! + … + z⁷/8!)` (truncation 1.1e-8 relative, below fp32 rounding); at `q = 0` this gives `G = l`, the
`p = 1` case, with no special branch.

### 4.3 Exponential and logarithm

The kernels use the GPU's `exp2` and `log` instructions with a correction term each, instead of the library functions
(`libdevice.exp`, `libdevice.log1p`), which expand to many instructions:

- `_exp(x)`: `t = fl(x · log2 e)`; the rounding error `d` of that product is recovered with one fused multiply-add;
  `e^x = 2^t · (1 + d · ln 2)`. Without `d` the relative error grows as `|x| · 6e-8`.
- `_log1p(w)`: `u = fl(1 + w)`; `ln(1 + w) = ln(u) + (w - (u - 1)) / u`. The second term restores what the rounding
  of `1 + w` lost. The reciprocal `1 / u` is reused for the slope.

### 4.4 Per-expert scalars

`_coef` computes, once per program, everything that depends only on the expert: `p_L, p_R` (softplus), `s`, `s/B`,
`s B^q0`, `C`, `K`, `ln B`, `dC/dp0`, `q0, 1/q0, q1, 1/q1`. It calls the same `_exp`, `_log1p`, `_power` and `_dG_dq`
as the per-element code: `B^q0` and `C` are `E` and `s·G` of `_power(ln B, q0)`.

This code runs in every wave, so its cost matters: with the library functions in the scalar code the forward kernel
needed 421 more vector instructions and 47 more registers (section 9.6).

## 5 The backward pass

With `δ = ∂L/∂h` (the kernel's `dh`), per element:

$$\frac{\partial L}{\partial v} = \delta\,\pi\,g(x), \qquad \frac{\partial L}{\partial x} = \delta\,\pi\,v\,g'(x), \qquad
\frac{\partial L}{\partial \pi} = \sum_f \delta\,g(x)\,v .$$

The first two are the two halves of `dy`; the kernel quantizes them and never stores them in bf16 (except in tests).

Parameter gradients are sums over all elements of an expert of `d · ∂g/∂(parameter)`, `d = δ v π`:

| Derivative | `same` | otherwise |
|---|---|---|
| `∂g/∂b` | `K - g'(x)` | `K - g'(x)` |
| `∂g/∂p0` | `-s B^q0 (ln B · G + dG/dq)` | `-dC/dp0` (beyond `b` only `H(-b)` depends on `p0`) |
| `∂g/∂p1` | `0` | `s · dG/dq` |

`dG/dq = (l E - G) / q` (`_dG_dq`), with the series `l² (1/2 + z/3 + z²/8 + …)` for `|z| < 0.5`.

The sums are formed in two stages so that the result does not depend on the order in which the GPU schedules programs:

1. Each program of the backward kernel sums its own tile (fp32) and writes 3 numbers to `cg[column tile, slot, row tile]`.
2. `_param_grad_kernel` runs one program per expert. It finds the expert's rows by binary search in
   `expert_indices`, adds that expert's tile sums in fp64 in a fixed order, maps `(p0, p1)` back to `(p_L, p_R)`
   (swapped when `b <= 0`) and multiplies by `dp/drho = sigmoid(rho)`.

Atomic adds from every tile into one fp64 slot per expert were measured for PGLU and are 2.1 times slower for the
whole call, because all tiles of an expert contend for the same address (job 532446).

## 6 Registers and block cuts

A gfx950 SIMD unit has 512 vector registers per lane, shared by the waves that run on it. Registers are allocated in
steps of 8. A kernel that needs at most 168 registers runs 3 waves per SIMD unit; with 169 to 256 it runs 2. The
SwiGLU and PGLU backward kernels need 158 and 146. For the split PGLU backward kernel the difference between 2 and 3
waves was measured twice: 0.688 against 0.592 ms per call (176 against 164 registers, first version, job 579098) and
0.666 against 0.555 ms (169 against 163 registers, this file, jobs 584330 and 584391).

The backward kernel produces six results from the same inputs (two halves of `dy`, `dπ`, three sums). The compiler
schedules each basic block by itself, and inside one block it tends to compute several results before it frees their
common inputs. With the three blocks that are enough for the PGLU kernel, the split PGLU kernel needs 176 registers.
So the kernel ends a block after each step with `_cut`: a store of 0 under the condition `Tp > 0`, which is always
true at run time but unknown at compile time. Values that are not used after a cut do not hold registers beyond it.
The order of the blocks is chosen so that inputs die early:

```
ln(1 + w)                                   | cut
gate, slope, dgate/dp      (l, z, E, G die) | cut
dπ                                          | cut
dy_value                   (dh, gate die)   | cut
dL/dgate, sums of dL/dp0 and dL/dp1 (v, dgate/dp die)
dy_gate, sum of dL/db
```

Three more rules came out of the measurements:

- Each sum is reduced in the block that forms its integrand.
- Each sum is one reduction over both axes of the tile (`tl.sum(x)`), not a reduction over columns followed by one
  over rows.
- In `_quant_store` the first quantized pair is packed and stored before the rotation for the second pair is
  computed. Computing both pairs first and storing at the end costs 6 registers (169 instead of 163).

The margin is 5 registers, so any edit of the backward kernel should be followed by a register check.
`compile_regs.py` (optional-project, `train/bench/`) compiles the kernels for gfx950 without running them and prints
the counts; it takes 15 seconds and needs no GPU time.

## 7 Code map

| Lines (`fused_spglu.py` unless named) | Function | Role |
|---|---|---|
| `fused_common.py` 12–18 | `_exp` | exponential on the hardware `exp2` (4.3) |
| `fused_common.py` 21–60 | `_quant_store` | both MXFP4 quantizations of one bf16 tile; used for `h` and for each half of `dy` |
| `fused_common.py` 63–74 | `tile_configs` | the tiles the autotuner tries |
| 33–40 | `_log1p` | logarithm on the hardware `log` (4.3) |
| 42–68 | `_power`, `_dG_dq`, `_recip0` | `E`, `G`, `dG/dq` with their series (4.2, 5) |
| 70–91 | `_coef` | per-expert scalars (4.4) |
| 93–100 | `_cut` | block boundary (6) |
| 102–120 | `_terms` | per-element terms shared by gate and derivatives; called by both kernels, so both evaluate the same function |
| 124–197 | `_fc1_spglu_quant_kernel` | forward kernel |
| 199–226 | `fc1_spglu_quant` | Python entry point of the forward kernel |
| 231–340 | `_fc2_dgrad_spglu_bwd_kernel` | backward kernel |
| 342–380 | `_first_row_of`, `_param_grad_kernel` | parameter-gradient kernel |
| 382–427 | `fc2_dgrad_spglu_bwd`, `_check` | Python entry point of the backward and parameter-gradient kernels |

Both kernels are autotuned over a list of tile shapes per problem shape (Triton `autotune`). At the 5B shape the
chosen tiles are 64x64 rows by features, depth 128, 2 warps (forward) and 4 warps (backward).

`FC1_FP32` (module variable, default `True`): the forward gate reads the fc1 result in fp32. `False` makes it read the
bf16 values stored in `y`; the tests use this so that `h` can be compared element by element with a reference computed
from `y`.

## 8 How to run

Python entry points (shapes in the docstrings):

```python
from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm.fused_spglu import fc1_spglu_quant, fc2_dgrad_spglu_bwd

y, qa, sa, qb, sb = fc1_spglu_quant(xq, xs, w1q, w1s, expert_indices, probs, hadamard,
                                    spglu=(rho_L, rho_R, b), src_rows=src_rows)
gq, gs, gq_t, gs_t, dprobs, d_rho_L, d_rho_R, d_b = fc2_dgrad_spglu_bwd(
    dq, ds, w2q, w2s, expert_indices, y, probs, hadamard, spglu=(rho_L, rho_R, b), src_rows=src_rows)
```

In Megatron the gate is selected with `--exp-gate exp_pglu_split` together with the MXFP4 `alto` backend;
`megatron/core/mxfp4_alto.py` then calls these two functions.

Checks, from the cheapest to the full one (the MXFP4 GEMM compiles for gfx950 only, so the last one needs an MI350X):

```
# reference gate in PyTorch against fp64, any machine (Megatron checkout)
python tests/unit_tests/test_mxfp4_fused_pglu_split.py --math-only cpu
# gate math of fused_spglu.py against fp64, any AMD GPU (optional-project, 1 minute on an MI210)
sbatch amd-mi355x-mxfp4/train/run_check_spglu_gate_math.sbatch
# register and instruction counts, no GPU time (optional-project)
python amd-mi355x-mxfp4/train/bench/compile_regs.py <cache dir> sp bwd
# benchmark, then the unit test, one MI350X, 10 minutes (optional-project)
sbatch amd-mi355x-mxfp4/train/run_bench_spglu_min.sbatch
```

## 9 Results

All measurements are on one GPU, at the shape of the 5B model unless stated: 640 inputs, `F` = 704 features, 64
experts on the GPU, 98,304 routed rows per call. "First version" is the split PGLU path of `fused_swiglu.py`
(`GATE=3`); "this file" is `fused_spglu.py`.

### 9.1 Jobs

| Job | GPU | Content | Duration |
|---|---|---|---|
| 584341 | MI210 | gate math of this file alone against fp64 (`check_spglu_gate_math.py`) | 49 s |
| 584330 | MI350X | benchmark and unit test, with the backward kernel at 169 registers (before the fix of section 6) | 9 min 51 s |
| 584391 | MI350X | benchmark and unit test, final state of this file; all numbers below are from this job unless another job is named | 9 min 55 s |
| 584334 | MI350X | 5B training steps for SwiGLU, PGLU, split PGLU; cancelled during the first split PGLU run | 29 min 29 s |
| 584491, 584494 | MI350X, MI210 | after `_exp`, `_quant_store` and the tile list moved to `fused_common.py`: unit test, cost part of the benchmark, gate-math check | 26 min 48 s (with the SwiGLU checks), 40 s |

The first three MI350X jobs ran on the same node (`k007-005-v5`) and cost 0.14 charged hours together. Job 584491
confirms the numbers below for the file as it is now: same register and instruction counts (forward 150 / 1,965,
backward 163 / 2,579), forward 0.338 ms and backward 0.558 ms per call, the same mismatch counts in the unit test
(202 of `h`, 477 of `dy`), the same differences against the first version. Result files are in
optional-project, `amd-mi355x-mxfp4/train/bench/`: `spglu_min.<job>.json` (benchmark), `spglu_min.<job>.test.json`
(unit test), `spglu_gate_math.584341.json`.

### 9.2 Kernel cost

One call of each kernel's Python entry point, all kernels compiled with the same tile (64 rows x 64 features, depth
128; forward 2 warps, backward 4 warps), forward gate reading fp32. Time: median of 5 interleaved rounds of 20 calls,
with the smallest and largest round in brackets.

| Forward kernel | Registers | Waves per SIMD | Vector instructions | Time per call (ms) |
|---|---|---|---|---|
| SwiGLU | 150 | 3 | 1,023 | 0.320 [0.316, 0.335] |
| PGLU | 150 | 3 | 2,147 | 0.342 [0.339, 0.354] |
| split PGLU, first version | 150 | 3 | 1,975 | 0.338 [0.337, 0.347] |
| split PGLU, this file | 150 | 3 | 1,965 | 0.336 [0.332, 0.339] |

| Backward kernel | Registers | Waves per SIMD | Vector instructions | Time per call (ms) |
|---|---|---|---|---|
| SwiGLU | 158 | 3 | 1,609 | 0.475 [0.461, 0.540] |
| PGLU | 146 | 3 | 2,344 | 0.549 [0.543, 0.577] |
| split PGLU, first version | 164 | 3 | 2,594 | 0.559 [0.557, 0.571] |
| split PGLU, this file | 163 | 3 | 2,579 | 0.555 [0.550, 0.562] |

The backward time includes the parameter-gradient kernel for PGLU and split PGLU.

Reading: this file is as fast as the first version (the differences, 0.002 and 0.004 ms, are smaller than the spread
between rounds) and as fast as PGLU within that spread. Against SwiGLU the split PGLU gate costs 0.016 ms in the
forward kernel (5 %) and 0.080 ms in the backward kernel (17 %).

A second measurement in the same job (unit test, each kernel with its autotuned tile, 3 rounds of 50 calls, forward
gate reading the bf16 values) gives the same order: forward 0.306 / 0.334 / 0.333 / 0.328 ms and backward
0.454 / 0.552 / 0.571 / 0.558 ms for SwiGLU / PGLU / first version / this file.

### 9.3 Fused MLP time

The whole expert MLP through Megatron's autograd function: quantization of the input, the forward kernel and the fc2
forward GEMM; in the backward the backward kernel and the three remaining gradient GEMMs. Forward gate reading the
bf16 values (the unit test's setting). Median of 3 rounds of 20 calls, range in brackets.

| Gate | Forward (ms) | Forward + backward (ms) |
|---|---|---|
| SwiGLU | 0.664 [0.661, 0.669] | 2.057 [2.011, 2.062] |
| PGLU | 0.688 [0.683, 0.698] | 2.151 [2.128, 2.176] |
| split PGLU, this file | 0.680 [0.674, 0.689] | 2.178 [2.167, 2.207] |

Split PGLU costs 0.12 ms per MLP call more than SwiGLU (5.9 %) and 0.03 ms more than PGLU for forward + backward.
The 5B model makes 208 such calls per training step per GPU when it runs on 8 GPUs.

### 9.4 Accuracy against an fp64 reference

The reference evaluates the formulas of section 2 in fp64 with autograd, from the same inputs the kernels read (the
stored bf16 `y`, the fp32 `dh`, the fp32 parameters). `h` and `dy` are bf16, so they are compared with the reference
rounded to bf16, and a *mismatch* is an element whose bf16 value differs from that. The relative L2 error of `h` and
`dy` against the unrounded reference is 1.66e-3 in every case, which is the error of rounding to bf16 itself.

**Unit test, part B.** 16 experts with 0 to 4,000 rows each (12,211 rows), exponents from 0.05 to 4 including 1,
1.0001 and 0.999, shifts `b` from -2 to 6 including 0. Errors of the parameter gradients are relative L2 errors over
the 16 experts, with the largest error of a single expert in brackets.

| Case | `h` mismatches (of 8,596,544) | `dy` mismatches (of 17,193,088) | `dπ` | `∂L/∂rho_L` | `∂L/∂rho_R` | `∂L/∂b` |
|---|---|---|---|---|---|---|
| parameters as listed | 202 | 477 | 1.6e-7 | 3.0e-7 (3.2e-5) | 2.3e-7 (5.4e-7) | 1.9e-7 (2.8e-5) |
| all `b` negated | 129 | 278 | 1.4e-7 | 1.7e-7 (6.7e-7) | 1.6e-7 (4.9e-7) | 1.8e-7 (7.1e-6) |
| `rho_R = rho_L` | 155 | 458 | 1.4e-7 | 3.0e-7 (3.2e-5) | 2.5e-7 (8.1e-7) | 1.8e-7 (1.1e-4) |

For the first case the first version has 1,763 `h` mismatches and 2,179 `dy` mismatches (job 579271). With
`rho_R = rho_L` the function is PGLU; against the PGLU kernels this file differs in 1,721 elements of `h`, 2,152 of
`dy`, and by 2.0e-7 in `∂L/∂rho_L + ∂L/∂rho_R` against PGLU's `∂L/∂rho`.

**Exponent sweep.** 64 experts = 16 values of `p_L` (0.001, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5,
0.999, 1, 1.0001, 1.5, 2.5, 4) x 4 shifts, another of the 16 values as `p_R`, two sets of shifts, three ranges of the
gate input; 11,534,336 elements of `h` per case.

| Gate input | Shifts `b` | `h` mismatches, this file / first version | `dy` mismatches, this file / first version | `∂L/∂rho_L`, `∂L/∂rho_R` | `∂L/∂b` | `∂L/∂b`, worst expert |
|---|---|---|---|---|---|---|
| as the fc1 GEMM gives it | 1, 0, -0.7, 3 | 195 / 296 | 346 / 491 | 2.0e-7, 2.7e-7 | 2.3e-7 | 2.2e-5 |
| as the fc1 GEMM gives it | 0.25, -2, 6, 0.05 | 227 / 412 | 394 / 655 | 2.2e-7, 1.5e-7 | 2.3e-7 | 3.5e-5 |
| rows scaled by 2^-6 … 2^7 | 1, 0, -0.7, 3 | 233 / 321 | 551 / 675 | 3.7e-7, 5.2e-7 | 3.2e-7 | 1.5e-5 |
| rows scaled by 2^-6 … 2^7 | 0.25, -2, 6, 0.05 | 244 / 409 | 514 / 770 | 3.5e-7, 5.2e-7 | 3.3e-7 | 2.4e-5 |
| all rows scaled by 2^-6 | 1, 0, -0.7, 3 | 180 / 282 | 327 / 468 | 1.8e-7, 1.8e-7 | 2.8e-6 | 2.0e-2 |
| all rows scaled by 2^-6 | 0.25, -2, 6, 0.05 | 213 / 419 | 393 / 595 | 2.5e-7, 1.2e-7 | 2.7e-6 | 1.1e-2 |

No output contains a non-finite value in any case. Largest error of a single expert's `∂L/∂rho` over all six cases:
1.3e-4.

The last column is the limit described in section 11: one expert's `∂L/∂b` at small exponents or small inputs.
Largest relative error of one expert's `∂L/∂b`, by the expert's `p_L`:

| `p_L` | 0.001 | 0.01 | 0.03 | 0.05 | 0.1 | 0.3 | 1 | 4 |
|---|---|---|---|---|---|---|---|---|
| gate input as the fc1 GEMM gives it | 2e-5 | 1e-6 | 5e-6 | 2e-5 | 5e-6 | 3e-6 | 2e-6 | 3e-6 |
| all rows scaled by 2^-6 (\|x\| up to 0.16) | 2e-2 | 5e-3 | 2e-3 | 3e-3 | 2e-4 | 2e-5 | 8e-6 | 2e-6 |

**MLP level (unit test, part C), at the 1.5B shape (384 inputs, `F` = 448) and the 5B shape, 16 experts, round to
nearest.**

- Kernel backward against the PyTorch reference backward on the same fp32 `dh`: the MLP output is identical; the
  input gradient differs by 6.6e-6 / 4.2e-6 (relative L2, 1.5B / 5B), the fc1 weight gradient by 4.0e-4 / 3.4e-4,
  the three parameter gradients by at most 7.6e-7.
- Row maps against padded copies: every output and every gradient is bit-identical.
- Against the unfused path (ALTO GEMMs with the PyTorch gate, which rounds `dh` to bf16): output 1.4e-5 / 7.7e-6,
  input gradient 2.2e-2 / 2.3e-2, fc1 weight gradient 2.5e-2 / 2.6e-2. These are reported, not required to match.

**Gate math alone (job 584341, MI210).** `_coef`, `_terms`, `_dG_dq` called from a small kernel, 128 experts (the 16
exponents x 8 shifts) x 4,096 inputs, three input scales (2, 2^-6, 64). Largest error of one element against fp64,
relative to the reference value (with a floor of 1e-6 of the largest value of its expert): gate 1.1e-6, slope 2.1e-6,
exponent derivatives 1.2e-6; the medians are 1.4e-7 or below. `gate(0) = 0` exactly, and at `x = b` the slope is
exactly 1.

### 9.5 This file against the first version

Same operands through both versions, same tile, round to nearest, default settings (forward gate reading fp32).

| Output | Differing elements | Of |
|---|---|---|
| `y` | 0 | 144,179,200 |
| `h` | 132 | 72,089,600 |
| quantized `h`: values `qa`, `qb` | 2, 7 | 36,044,800 each |
| quantized `h`: scales `sa`, `sb` | 0, 0 | 2,252,800 each |
| `dy` | 325 | 144,179,200 |
| quantized `dy`: values `gq`, `gq_t` | 3, 23 | 72,089,600 each |
| quantized `dy`: scales `gs`, `gs_t` | 0, 1 | 4,505,600 each |

`dπ` differs by 6.1e-8 (relative L2), `∂L/∂rho_L` by 7.8e-8, `∂L/∂rho_R` by 1.3e-7, `∂L/∂b` by 1.5e-7. The
differences come from the per-expert scalars (section 10); against the fp64 reference this file has fewer mismatches
than the first version in every case of 9.4.

### 9.6 Variants measured on the first version and not kept

Backward kernel, fixed 64x64 tile with 4 warps. Times are comparable within a job only.

| Variant | Registers | Waves per SIMD | Vector instructions | Time (ms) | Job |
|---|---|---|---|---|---|
| layout of section 6 (kept) | 164 | 3 | 2,594 | 0.592 | 579098 |
| three blocks, as the PGLU kernel | 176 | 2 | 2,609 | 0.688 | 579098 |
| layout of section 6 without the cut after the logarithm | 170 | 2 | 2,612 | 0.712 | 579068 |
| layout of section 6 with one more cut before gate and slope | 173 | 2 | 2,704 | 0.719 | 579068 |
| layout of section 6 with each sum reduced over columns, then rows | 166 | 3 | 2,615 | 0.577 (kept layout in that job: 0.569) | 579068 |
| library `exp` / `log1p` in the per-expert scalars | 165 | 3 | 2,924 | 0.597 (hardware functions in that job: 0.577) | 579068 |
| series form of `∂g/∂b` | 180 | 2 | 2,769 | 0.713 (without: 0.578) | 579271 |
| without the three sums (profiling only) | 140 | 3 | 2,213 | 0.534 | 579098 |
| this file with `_quant_store` storing both pairs at the end | 169 | 2 | 2,579 | 0.666 (first version in that job: 0.563) | 584330 |

Forward kernel, fixed 64x64 tile with 2 warps, job 579068: with the library `exp` / `log1p` in the per-expert scalars
197 registers, 2 waves per SIMD, 2,396 instructions, 0.384 ms; with the hardware functions 150 registers, 3 waves,
1,975 instructions, 0.338 ms.

### 9.7 Training

Job 584334 ran the 5B model on one MI350X (128 micro-batches per step, 1,664 routed-MLP calls per step), 20 steps per
run, and was cancelled during the first split PGLU run.

| Run | Step time, median of steps 10–20 | Loss at step 1 | Loss at step 10 |
|---|---|---|---|
| SwiGLU | 26,329 ms | 12.6934 | 6.3617 |
| PGLU | 26,577 ms | 12.6943 | 6.3614 |
| split PGLU, this file | not measured (5 steps completed) | 12.6944 | not reached |

The split PGLU run completed 5 steps on the kernels of this file without error; its loss went from 12.6944 at step 1
to 7.5499 at step 5. At step 1 it equals the PGLU loss to 5 digits, as expected: with the initial parameters
(`p_L = p_R = 1`, `b = 1`) the two gates are the same function. There is one run per gate, so the step times carry no
estimate of the spread between runs.

## 10 What was removed from the first version

The first version (`fused_swiglu.py`, `GATE=3`) shares two kernels with SwiGLU, PGLU and BGLU and carries every
variant that was measured, each behind a switch. `fused_spglu.py` keeps one path:

| Removed | Kept instead |
|---|---|
| `ALTO_PGLU_FAST` levels 0–2 (library `exp` / `log1p`, partly compensated forms) | level 3 only: hardware `exp2` and `log` with corrections |
| `ALTO_SPGLU_OPT=0` (three-block layout, 176 registers, 2 waves per SIMD) | the layout of section 6 |
| `ALTO_PGLU_DB_SERIES=1` (series form of `∂g/∂b`; 180 registers for split PGLU, 2 waves per SIMD) | `K - g'(x)` (see 11) |
| `ALTO_FWD_FC1_FP32=2` (fc1 result stored in fp32) | bf16 `y`; fp32 or bf16 gate input in the forward (`FC1_FP32`) |
| profiling switches (`STORE_Y`, `PGLU_GRADS`), the `blockscale_selection` argument | none |
| second set of series (degree 8 for the scalars, degree 7 for the elements) and two forms of `log1p` | one series per function and one `log1p`, used by scalars and elements |
| separate quantization code in the forward kernel | `_quant_store` for `h` and for both halves of `dy` |
| the code of the three other gates | none |

Three things differ in the numbers the two versions produce:

- **Per-expert scalars.** The first version computed them with its own series and its own form of `log1p`; this file
  computes them with the functions of the per-element code. The scalars change in their last bits. The per-element
  code is the same. Effect: section 9.5.
- **`sigmoid(rho)` in the parameter-gradient kernel** uses `_exp` instead of the library `exp`.
- **Store masks of the quantized outputs.** In the first version the masks of the two halves of `dy` are only correct
  when `F` is a multiple of the tile width `BLOCK_N` (found by reading the code; `F` = 448 and 704 with tiles of 32 or
  64 satisfy it, so no measured result is affected). `_quant_store` takes the last valid column explicitly.

`fused_swiglu.py` still contains its `GATE=3` path. Megatron's MLP no longer calls it. It is called by the unit test
and by `bench_spglu_min.py` for the comparison of the two versions, and by the two benchmarks that compare layouts
(`bench_spglu_opt.py`, `bench_pglu_coef.py`).

## 11 Limits and open points

- **`∂L/∂b` at small exponents.** `K - g'(x)` is a difference of two numbers that are close when `p` is small or
  `|x|` is small, so one expert's `∂L/∂b` loses relative accuracy there (section 9.4). The sum over all experts is not
  affected. A series form without this loss exists in the first version (`ALTO_PGLU_DB_SERIES=1`) but needs 180
  registers in the split PGLU backward kernel (2 waves per SIMD, 0.713 against 0.578 ms, job 579271), so it is not in
  this file.
- **Forward and backward read different roundings of the gate input.** The forward gate reads the fp32 fc1 result;
  the backward reads the bf16 `y`. Storing `y` in fp32 removes the difference at the cost of twice the memory for `y`
  (measured for SwiGLU only: +0.09 / +0.03 ms per call, +5.4 GB peak at 5B).
- **Not measured:** the 5B training step time with split PGLU, and any training run with split PGLU beyond 5 steps
  on one GPU (section 9.7).
- **Scope.** No bias, tensor-parallel size 1, expert segments padded to multiples of 128 rows, `F` and the fc1 input
  size multiples of 32. The MXFP4 GEMM (`tl.dot_scaled`) compiles for gfx950 only.
