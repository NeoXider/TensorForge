# Granite vector-codebook transfer experiment

## Objective

Evaluate the existing vector-codebook and grouped correction codecs on a
second MoE architecture without changing its router. The prior Granite
reference run compared ordinary INT4 and rank-128 factorization across all
layers, while these experiments can replace a fixed subset of expert layers.
A partial-layer run measures the impact of that specific replacement in the
full language model. Replacing every layer is a separate experiment.

The existing verified model is IBM Granite 3.0 1B-a400m instruct, revision
`ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`. The selected pinned files total
2,673,985,163 bytes. The checkpoint has 24 decoder layers, 32 experts per layer,
8 active experts per token, hidden width 1,024 and expert intermediate width
512. Its loaded BF16 expert banks have gate/up shape `[32, 1024, 1024]` and
down shape `[32, 1024, 512]`. The host's attention, router, activation,
residual scaling, embeddings and output head are retained.

## Fixed model configurations

Choose exactly one layer selection before running an experiment.

| `--layers` | Expert layers replaced |
|---|---|
| `0` (default) | First layer only |
| `0,6,12,18` | Four fixed layers distributed through the model |
| `all` | All 24 layers |

Every mode compares against the BF16 original. The identity adapter retains
raw weights and checks the routing and activation implementation. INT4 experts
use ordinary groupwise quantization (64 input values per group). The default
also compares `vq1x4` (one codebook stage, four-coordinate blocks) and
`hybrid_base_first_vq1x4` (that codebook plus a train-calibrated rank-128
shared correction). VQ uses 256 FP16 codewords, uint8 indices, FP16 scales per
64 input values, seed 0, 4,096 sampled blocks, six fitting iterations and
chunk size 4,096. The shared correction uses groups of four experts, INT4
group size 64, ridge 0.01 and basis orthonormalization.

Optional `vq1x8` and `hybrid_base_first_vq1x8` evaluate the eight-coordinate
base and its correction. Optional activation-sensitive variants
`act_vq1x4`, `act_hybrid_base_first_vq1x4`, and
`act_hybrid_base_first_vq1x8` include their matched ordinary baseline
configuration automatically. They use the same stored geometry and the
activation-weighted dictionary-fitting method in
[Vector correction methodology](vector-correction-methodology.md). The report
checks actual selected and whole-model payload and separate serialized size
for each matched pair. No validation-dependent fit or mode selection is used.

## Data and calibration

Read the existing hash-verified official WikiText-2 raw train and validation
files using the Granite tokenizer. Each of eight train row partitions supplies
128 initial input tokens, or 1,024 total. Each of four validation row
partitions supplies two consecutive 33-token input windows at offsets 0 and
32. Only their 32 next-token targets are scored per window, for 256 total
validation targets. Adjacent windows share one context token. The report
records token SHA-256 hashes, row partition bounds, offsets, token counts, the
model revision and train/validation artifact hashes. These are exploratory
validation results. A prior TinyMoE locked test evaluation remains separate
and this benchmark never reads the official test artifact.

The original BF16 model supplies the train activations. Hooks are installed
only on selected expert layers and removed after capture. The pre-existing
router dispatch is used, with the padding sentinel ignored. Gate/up
activations and actual BF16 gated intermediate inputs are paired using the
original expert weights, then copied into deterministic FP32 calibration
reservoirs. Each expert retains up to 128 pairs with seed 1701 plus an offset
for its actual layer index. Missing-expert handling is inherited from the
calibrated codec. The report includes routed and retained rows per selected
layer, coverage, capture size and capture time.

## Reproduction

Run from the existing checkout after other CPU measurement tasks finish and
available resources have been checked. The benchmark is intentionally
CPU-only and local-only. It verifies the cached checkpoint's pinned digests
and refuses missing train/validation files. No model or dataset download is
implemented by this entry point.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_granite_vector --approve-load --threads 2 --layers 0 --out results/benchmark_granite_vector_layer0_cpu.json
```

The same fixed default configurations can be run on four layers or all
layers, with distinct output files.

```powershell
py -3.13 -B -m benchmarks.benchmark_granite_vector --approve-load --threads 2 --layers 0,6,12,18 --out results/benchmark_granite_vector_layers4_cpu.json
```

To compare activation-sensitive pairs, select the named optional modes. The
original, identity, INT4 and selected modes' ordinary partners are always
included.

```powershell
py -3.13 -B -m benchmarks.benchmark_granite_vector --approve-load --threads 2 --layers 0 --modes act_vq1x4,act_hybrid_base_first_vq1x4 --out results/benchmark_granite_vector_activation_layer0_cpu.json
```

The benchmark requires 8 GiB available host RAM and at least 5 GiB free on
both project and temporary disks before starting. It checks for 4 GiB free
RAM before every variant. Two Torch intra-op threads and one inter-op thread
bound CPU threading. The baseline model and its selected original experts are
retained during each replacement. Capture still runs the full model on the
1,024 train tokens. Fitting and conversion scale with the number of selected
layers. A 24-layer run requires substantially more time and memory than a
single-layer smoke. The report is updated after each configuration and
reports failures rather than replacing an existing output file.

## Measurements and interpretation

The identity control compares teacher and custom logits, requiring maximum
absolute difference at most 0.125 and mean teacher KL at most 0.0001. Quality
uses the same targets for all variants, with NLL, perplexity, teacher KL and
top-1 teacher agreement. Prefill and four true cached one-token steps use the
identical first 32 validation tokens as their prompt. Initial cache prefill is
excluded from the decode timer. There is one warmup and three measured
repetitions, and fit time is measured separately.

Selected expert bytes are independently counted from backing storage and
codec metadata. Unselected expert weights and all nonexpert weight bytes
remain original BF16 and are included in whole-model payload size. Shared
input/output storage is counted once. Serialization size includes actual
separate selected weight files and headers. The sum of untouched raw weights
plus serialized selected experts is size accounting rather than a runnable
combined model archive. RSS is sampled across build and evaluation, including
retained originals and calibration buffers. It does not give the peak memory
of an independently loaded compressed deployment.

A successful one-layer result can establish whether the experimental codec
works in another architecture, and provide an initial quality and size
measurement. It cannot establish the quality of compressing all layers or the
performance of a production fused CPU/GPU kernel. The fixed English Wikipedia
validation target subset is too small to establish general reasoning or coding
performance.
