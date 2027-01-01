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
