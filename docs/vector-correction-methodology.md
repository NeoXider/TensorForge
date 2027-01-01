# Vector codebooks with shared rank-128 corrections

## Research hypothesis

The previous weight-only rank-128 experiments substantially reduced expert
payload and could damage next-token predictions. A full-size but low-rate base
matrix can preserve information that a truncated rank-128 factor cannot express.
For each expert `e` in a group `g`, the experimental representation is

```
W_e ≈ Q_e + C_e B_g
```

`Q_e` is a vector-quantized full-shape matrix, `B_g` is a shared basis of rank 128,
and `C_e` contains expert-specific coefficients. Both factors are INT4 packed.
The two orderings compare fitting the VQ base first and applying a calibrated
low-rank correction to its error, versus fitting calibrated factors first and
vector-quantizing the remaining weights. All expert IDs and routing semantics
are retained. The model still runs only the experts selected by its existing
router. The hypothesis requires direct model-level verification.

## Related work

- [CALDERA, Saha et al. (2024)](https://arxiv.org/abs/2405.18886) formulates a
  quantized matrix plus quantized low-rank factors with an activation-weighted
  objective. Its joint optimization and quantization choices are richer than
  our sequential fit. [Reference repository](https://github.com/pilancilab/caldera).
- [AQLM, Egiazarian et al. (2024)](https://arxiv.org/abs/2401.06118) uses additive
  codebooks learned with input-aware objectives and jointly optimizes within
  transformer blocks, with specialized CPU and GPU kernels. Our codebooks use
  a simple deterministic sampled fit shared across one projection bank.
  [Reference repository](https://github.com/Vahe1994/AQLM).
- [QuIP#, Tseng et al. (2024)](https://arxiv.org/abs/2402.04396) uses randomized
  Hadamard incoherence, structured lattice codebooks and finetuning. Our initial
  codebook experiment works in weight-block coordinates.
  [Reference repository](https://github.com/Cornell-RelaxML/quip-sharp).
- [LQER, Zhang et al. (2024)](https://arxiv.org/abs/2402.02446) reconstructs
  quantization errors with activation-scaled low-rank approximation. This
  motivates evaluating calibration-aware corrections.
- [FLUTE, Guo et al. (2024)](https://arxiv.org/abs/2407.10960) studies fused
  table-based matrix multiplication as a path to fast low-bit inference.
  [Reference repository](https://github.com/HanGuo97/flute).

Implementation comparisons informed the independently authored PyTorch codec
and benchmark. The AQLM codebase contains input-adaptive codebook fitting,
beam-search and block finetuning implementations, while QuIP# provides lattice
codebook and incoherence kernels and CALDERA references QuIP# as a submodule.
These upstream implementations are research references. Their techniques and
published quality results do not establish the performance of this prototype.

## Fixed configurations

Every experiment includes original FP32, an exact identity adapter control,
and conventional per-expert groupwise INT4. All modes preserve FP32 router,
attention, embedding/head and other nonexpert weights. The codebook base uses
FP16 scales per 64 input values, FP16 dictionary entries, 256 centroids and
uint8 indices. It fits on source weights with a deterministic seed 0, 4,096
sample blocks, 6 iterations and chunks of 4,096 blocks. All shared correction
and QR factors use rank 128, groups of four consecutive experts, INT4 group
size 64, ridge 0.01 and orthonormalization.

| Mode | Purpose | Ideal VQ index b/w (before scales and dictionary) |
|---|---|---:|
| `fp32` | Original reference and teacher | — |
| `identity_custom` | Routing and activation control | — |
| `expert_int4` | Conventional scalar quantization baseline | — |
| `qr_rank128` | Calibrated shared basis baseline | — |
| `vq1x8` | One-stage codebook, blocks of eight | 1 |
| `vq1x4` | One-stage codebook, blocks of four | 2 |
| `hybrid_base_first_vq1x8` | VQ1x8 base with rank-128 correction | 1 |
| `hybrid_factor_first_vq1x8` | Rank-128 factors with a VQ1x8 residual | 1 |
| `hybrid_base_first_vq1x4` (optional) | Higher-rate VQ base and correction | 2 |
| `vq2x8` (optional) | Two additive VQ stages of eight | 2 |

The ideal rates count indices only. For a full 3D bank `[E,out,in]`, one VQ
stage stores `E × out × ceil(in / block_size)` uint8 indices and one FP16
`256 × block_size` dictionary. Scales store `E × out × ceil(in / 64)` FP16
values shared across stages. For aligned dimensions a single VQ1x8 base thus
has an asymptotic index-plus-scale rate of 1.25 bits/weight, plus dictionary
cost. Its paired factors add payload and file overhead. The benchmark counts
actual bytes and makes no assumption that these rates will preserve quality.

## Data and reproducibility

The benchmark uses the existing pinned TinyMoE checkpoint and verified official
WikiText-2 raw train and validation files. The first 1,024 tokens from each of
eight train partitions (8,192 input tokens total) form the same calibration set
authenticated in previous experiments. A deterministic capped reservoir keeps
up to 768 paired activation samples per expert with seed 1701. The original
teacher supplies calibration activations. No optimizer or validation-based
parameter fitting is performed.

For validation, each of four row partitions is tokenized independently with
row separators. Prior model experiments consumed token spans at offsets
0–512 inclusive, and 513–769 inclusive. The new evaluation starts at offset
770 and uses two windows per partition at offsets 770 and 898. Each window
contains 128 prediction targets and one preceding context token. Adjacent
windows share only that context token, for 1,024 total scored targets. The
first 32 tokens of the first validation window serve as the common timing
prompt. The report stores partition boundaries, positions and SHA-256 token
hashes, model and dataset revisions, pinned train/validation artifact hashes
and fixed experiment settings. This experiment does not access the official
test split; the earlier locked test results remain a separate evaluation.

## Reproduction

Run in the existing TensorForge checkout. The required model and dataset files
must already be present in their ignored project caches. The benchmark is
CPU-only, resolves both artifacts locally, verifies their hashes and refuses
insufficient host RAM or temporary disk capacity. Begin when other CPU timing
workloads are idle.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_vector_correction --approve-load --threads 2 --repeats 3 --modes qr_rank128,vq1x8,vq1x4,hybrid_base_first_vq1x8,hybrid_factor_first_vq1x8,hybrid_base_first_vq1x4,vq2x8 --out results/benchmark_vector_correction_cpu.json
```

The core default is the eight required/control/primary comparison modes above.
If CPU time is limited, a fixed first-pass subset compares QR rank128, VQ1x8
and base-first VQ1x8 hybrid, always including both FP32 controls and INT4. The
remaining predeclared configurations can be measured in another run with their
own report path. All runs use the same calibration and evaluation windows.

```powershell
py -3.13 -B -m benchmarks.benchmark_vector_correction --approve-load --threads 2 --modes qr_rank128,vq1x8,hybrid_base_first_vq1x8 --out results/benchmark_vector_correction_shortlist_cpu.json
```

Optional modes can be explicitly selected with `--modes` and a new output
path. No model or dataset download takes place. Keep all reports, including
partial failures, and compare the fixed predeclared configurations rather
than using validation to adjust their settings silently.

## Activation-sensitive matched-rate study

The second experiment learns vector dictionaries with a diagonal approximation
of the input activation covariance. For expert `e` and input coordinate `j`,
let `d_ej = E[X_ej²] / mean_j(E[X_ej²]) + 0.01`. For a normalized block with
value `v_j`, stored FP16 row-group scale `s_j` and candidate codeword `c_j`, its
weighted distance is `sum_j s_j² d_ej (v_j - c_j)²`. Padding receives zero
importance. Missing, empty or zero activation samples use unit importance. If
all experts lack activation data, the existing weight-space VQ encoder is used
exactly. We learn weighted per-coordinate centroid means, assign indices
against the actual stored FP16 dictionary, and retain the zero codeword as a
fallback. The trained dictionary has the same storage and runtime fields as
ordinary VQ. The diagonal proxy omits cross-coordinate activation covariance.
This draws on the activation-aware objective explored in AQLM and LQER, with an
independently authored reference fitting procedure.

This study uses fresh validation offsets 1,027 and 1,155 in each of the same
four partitions. The earlier vector-codebook evaluation consumed offsets
770–1,026 inclusive, so these windows are position-disjoint. The calibration
remains the authenticated 8,192 train tokens and the fixed paired reservoir.
The report records the new validation hash and 1,024 prediction targets.
The previous official locked test evaluation remains separate and these runs
do not access its test artifact.

The `--activation-study` flag selects the fresh validation offsets and a fixed
set of nine configurations: FP32 original, identity control, groupwise INT4,
and three pairs of weight-space and activation-sensitive VQ.

| Weight-space baseline | Activation-sensitive variant |
|---|---|
| `vq1x4` | `act_vq1x4` |
| `hybrid_base_first_vq1x8` | `act_hybrid_base_first_vq1x8` |
| `hybrid_base_first_vq1x4` | `act_hybrid_base_first_vq1x4` |

Both modes in each hybrid pair use the same train-calibrated shared-factor
method with rank 128. Only the VQ dictionary-fitting objective changes. The
experiment uses the fixed seed, dictionary size, scale group, sample count,
iterations and factor settings stated above. Actual independent packed expert
payload, full-model payload and the measured serialized sizes must match their
paired baseline. The report records both byte counts, quality deltas and a
failure if storage differs. CPU throughput and fit durations are measured
separately for every configuration.

```powershell
py -3.13 -B -m benchmarks.benchmark_vector_correction --approve-load --activation-study --threads 2 --repeats 3 --out results/benchmark_vector_correction_activation_cpu.json
```

The existing CLI without `--activation-study` retains its original eight-mode
default and earlier validation offsets. Activated modes are accepted only
with the new flag. Explicit `--modes` subsets automatically include the three
required baseline controls and each selected activated mode's matching
weight-space baseline.

## Measurement scope

Quality is measured on identical next-token targets with perplexity, NLL,
mean teacher-to-student KL divergence and top-1 teacher agreement. Identity
must reproduce FP32 outputs within the existing tolerance. Resident expert
payload is counted twice, by independent unique backing storage and codec
metadata. Actual codec serialization sizes are measured on disk, including
headers. The unchanged nonexpert weights are counted and serialized once with
unique backing storage, including tied input/output tables only once.
The sum of these weight files excludes an executable model archive manifest.

Fit duration and sampled process RSS are included; the model original weights,
calibration reservoirs and teacher logits remain in memory. Sampled RSS can
miss temporary peaks. Timed prefill and four cached one-token decode steps
use identical fixed inputs, with cache construction excluded from each decode
timer. Defaults use one warmup and three measured repetitions, two CPU threads.
Reference implementations may unpack the selected experts for each projection;
specialized fused CPU/GPU throughput needs separate measurement. These English
Wikipedia validation results cannot establish reasoning, coding or multilingual
capability, and the same experiment does not validate transfer to larger models.
