# Mixed basis orientation across full-model expert projections

## Research objective

Previous low-rate hybrid studies used an input-side shared basis for both
expert projection directions. Actual quantization experiments on Nano exposed
a useful geometric distinction. Its `w1` bank is tall (`out=4096`, `in=768`),
while `w2` is wide (`out=768`, `in=4096`). The existing TinyMoE checkpoint has
the same tall/wide pattern with fused gate/up and down projections. We compare
sharing the taller output dimension for the gate/up bank and keeping the
input-side basis for down. The quality question is whether the freed payload
can fund a higher-rate vector base on the more sensitive projection while
preserving every expert and the router.

## Fixed representation

For an expert matrix `W_e[O,I]`, the ordinary hybrid has a vector-quantized base
`Q_e` and input-side correction `A_e B_g`, where `B_g[r,I]` is shared by one
group and `A_e[O,r]` is private to the expert. The output-oriented hybrid instead
uses `U_g C_e`, with shared `U_g[O,r]` and private `C_e[r,I]`. For a group of `E`
experts, the corresponding unquantized factor element counts are:

```
input orientation:   r*I + E*O*r
output orientation:  O*r + E*r*I
```

Sharing the larger matrix dimension reduces repeated per-expert storage for
this tall/wide geometry. The actual packed byte count also depends on row-group
padding, scales and dictionary entries.

All bases use the ordinary deterministic vector dictionary on the original
weights. Factors fit the residual against the actual stored VQ base. The
output-oriented gate/up fitter uses a streamed randomized output subspace with
oversampling 32, one power iteration, seed 0 and row chunk 128. Its objective
uses the train activation covariance per expert, normalized and regularized
with ridge 0.01. Missing or zero samples use the weight-space metric. Coefficients
are fitted against the actual encoded output basis. The down bank uses the
existing activation-aware input-side basis and coefficient fit with
orthonormalization. Both use requested rank 128, groups of four experts, INT4
factor group size 64. Different basis-fitting implementations are part of this
configured comparison, so the results measure the complete representation and
fitting method.

The VQ base uses the fixed one-stage K256 dictionary, FP16 scales per 64 input
values, FP16 codewords, uint8 indices, seed 0, 4,096 sampled blocks, six fitting
iterations and chunk size 4,096. Only the block length and gate/up correction
orientation differ from the ordinary base-first hybrid.

Every run includes original FP32, custom identity, packed INT4 nonexpert
weights with original FP32 experts, conventional whole-weight INT4, and the
ordinary input-oriented VQ16 hybrid control. All compressed variants reuse the
exact same packed nonexpert objects/content and preserve the original router.
The mixed modes are predeclared:

| Mode | Gate/up base and correction | Down base and correction |
|---|---|---|
| `nonexpert_int4_hybrid_base_first_vq1x16` | VQ16, input rank 128 | VQ16, input rank 128 |
| `oriented_vq16_vq16` | VQ16, output rank 128 | VQ16, input rank 128 |
| `oriented_vq8_vq16` | VQ8, output rank 128 | VQ16, input rank 128 |
| `oriented_vq16_vq8` | VQ16, output rank 128 | VQ8, input rank 128 |
| `oriented_vq8_vq8` | VQ8, output rank 128 | VQ8, input rank 128 |

The report verifies each projection's stored codec type, logical shape, expert
IDs, group dimensions, actual clamped ranks and basis/coefficient orientation.
Per-projection backing-storage bytes, VQ and correction bytes are aggregated
by bank and checked against the complete actual independent payload. Separate
safetensors file sizes are measured. All nonexpert objects and content hashes
are verified before and after each mode. The comparison reports actual
resident and serialized byte deltas against the input-oriented VQ16 baseline,
including whole-model bytes. It records whether each configuration is at or
below the baseline's whole-weight payload. A change in storage is visible even
when approximate budgets are close.

## Nano arithmetic (separate sizing estimate)

With the previous Nano geometry of 16 experts per group, 28 routed layers with
32 groups each, rank 128, ordinary VQ base and a fixed 5,466,821,280-byte text
remainder, exact format-size arithmetic gives the following text-weight
estimates. Each uses actual scale-group padding arithmetic for the factor
shapes and VQ index, scale and dictionary bytes. Values exclude new archive
headers and runtime buffers.

| Configuration | Paired w1/w2 group bytes | Estimated text weights (GB, decimal) |
|---|---:|---:|
| Input orientation, VQ16/VQ16 | 15,076,352 | 18.975 |
| Output w1, input w2, VQ16/VQ16 | 11,681,792 | 15.934 |
| Output w1, input w2, VQ8/VQ16 | 14,823,424 | 18.749 |
| Output w1, input w2, VQ16/VQ8 | 14,823,424 | 18.749 |
| Output w1, input w2, VQ8/VQ8 | 17,965,056 | 21.564 |

These are arithmetic estimates for the known Nano matrix geometry. The TinyMoE
model experiment below supplies actual quality and actual weight byte counts
for a different architecture. It cannot establish full Nano quality, memory
or inference speed. Equal hypothetical Nano budgets can prioritize different
projections, motivating both eight-coordinate allocation directions.

## Fixed corpus and comparison scope

Use the existing pinned TinyMoE checkpoint and verified official WikiText-2
raw train and validation files. The original FP32 teacher supplies held-out
next-token logits before packing nonexperts. The same authenticated 8,192
train input tokens form activation calibration (eight partitions, 1,024 tokens
per partition). Capture the paired gate/up and down activation reservoirs on
the identically packed nonexpert transformer backbone, without the output
head, capped at 768 pairs per expert with seed 1701. The calibrated fitting
methods receive those paired train samples only.

For the new exploratory validation use four row partitions with windows at
offsets 2,055 and 2,183. The prior QAT validation experiment consumed through
position 2,054 inclusive. Each evaluation window has 129 tokens, yielding 128
next-token targets with one preceding context token. Adjacent windows share
only that context token, for 1,024 total scored targets. The report includes
model and dataset revisions, pinned artifact hashes, train/validation token
hashes, row partition bounds and window positions. The previous locked
official test results are separate. No test artifact or validation-dependent
parameter fit is used by this experiment.

## Reproduction

Run in the existing TensorForge checkout. The required model and dataset files
must already exist in their ignored local caches. Both are loaded locally and
checked against pinned digests. CPU threading is restricted to two Torch
intra-op threads and one inter-op thread; the preflight requires at least 5 GiB
available host RAM and 2 GiB free project/temporary disk. Another check before
each variant requires 3 GiB available RAM. No model or dataset download or GPU
execution occurs in this benchmark.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_oriented_full_weight --out results/benchmark_oriented_full_weight_cpu.json
```

The default runs all nine configurations. An explicit fixed subset of the four
mixed modes is available with `--modes`; all five required controls, including
the ordinary input-oriented VQ16 hybrid, are still included. Use a distinct
new report path for each run. For the predeclared Nano-target allocation:

```powershell
py -3.13 -B -m benchmarks.benchmark_oriented_full_weight --modes oriented_vq8_vq16 --out results/benchmark_oriented_vq8_vq16_cpu.json
```

Progress is recorded after each completed projection pair and full model mode.
Fit timings record actual expert construction time separately from inference.
Several complete model evaluations and four mixed factor-fitting passes may
take minutes on the CPU reference environment; the first real measurement
establishes actual time.

## Measurements and limitations

Quality is compared against the same original teacher and fixed targets using
NLL, perplexity, teacher KL and top-1 agreement. The identity control must
reproduce teacher logits within the existing FP32 tolerance. Every mode
measures prefill and four true cached one-token decode steps on the same fixed
32-token prompt, using one warmup and three measured repetitions. The initial
cache prefill is excluded from reported decode time. These are eager CPU
reference timings, not measurements of specialized native kernels.

Stored payload counts unique underlying tensor buffers, including tied
embedding/output head weights only once. Serialized totals count actual
separate weight files and headers; they exclude a runnable model manifest and
runtime buffers. Sampled process RSS includes retained original experts,
teacher logits, activation reservoirs and conversion scratch. Transient peaks
can be missed. These exploratory validation results on English Wikipedia prose
cannot establish general reasoning, coding or multilingual performance.
