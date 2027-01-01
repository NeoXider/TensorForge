# Nano MXFP4 routed-expert slice methodology

## Source and scope

This experiment uses the original packed weights for layer 5, routed experts
0–15, from Mistral AI's pinned official
[NemoChonk Nano checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18).
The two banks are `w1`, shape `[16,4096,768]`, and `w2`, shape
`[16,768,4096]`. Their combined packed source payload is 53,477,376 bytes.
The source receipt records each selected logical tensor name, exact range,
tensor hash, index hash, shard header hash and local archive hash. The
benchmark validates the existing local receipt and packed tensors, without
downloading files or loading a language model.

MXFP4 decoding follows the FP4 and shared-scale format described in the
[OCP Microscaling Formats (MX) specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=10).
The local decoder interprets E2M1 nibbles with E8M0 scales shared across 32
values. It decodes the official matrix values into FP32. Every approximation
is evaluated against those decoded MXFP4 values; the original higher-
precision prequantization weights are unavailable to this experiment.

## Fixed representations

| Mode | Stored weight representation |
|---|---|
| `source_mxfp4` | Original packed MXFP4 values and original scale bytes |
| `int4_group64` | Per-expert groupwise scalar INT4, group 64 |
| `shared_random_rank128_g16` | INT4 shared factors, rank 128, one group of 16 experts |
| `hybrid_vq16_random_rank128_g16` | VQ16 base plus rank-128 shared residual factors |
| `hybrid_vq8_random_rank128_g16` (optional) | VQ8 base plus rank-128 shared residual factors |

The randomized factor fitter uses rank 128, oversampling 32, one power
iteration, seed 0, and a 512-row processing chunk. It avoids materializing a
full input covariance for truncated-rank fits and encodes the resulting
factors with the ordinary TensorForge INT4 codec. The vector codebook uses
one stage, 256 FP16 entries, FP16 scale per 64 input values, seed 0, up to
4,096 sampled blocks, six fitting iterations and a 4,096-block chunk. The
hybrid fits the vector dictionary on the original decoded weights and the
shared factors on the residual against the actual stored VQ base.

Both projections are processed separately. One decoded FP32 bank is held
during its fits and measurements, then released before the next projection.
The reported payload is the independent unique backing-storage byte count,
including actual dictionary, index, scale and factor data, cross-checked
against each codec's `nbytes`. Separate weight files are actually serialized
and reloaded, and their loaded tensor bytes must match the fitted codec.
Exact file sizes are summed with their safetensors headers.

## Low-memory streamed fitting

The explicit `--streamed` mode uses exactly the same pinned `w1` and `w2`
expert IDs and the same compression variants and stored formats. It keeps both
original packed source banks and decodes each requested row tile from MXFP4
using `mxfp4_row_source`. The streamed INT4 fit assembles only one selected
expert at a time. For shared factors the randomized range finder passes over
row tiles with the same rank 128, group size 16, oversampling 32, one power
iteration and seed 0. For the hybrid, streamed codebook fitting preserves the
ordinary global sampled-block and assignment order, and the factor fitter
reads `source - decoded VQ` directly as a residual row source. Both use a
128-row chunk in this mode. Different numerical accumulation order can cause
floating-point differences in fitted factors. The exact compressed geometry
and on-disk weight sizes are measured independently in both modes.

Neither a full decoded bank nor a full dense residual bank is allocated in
streamed fitting. A decoded real FP32 bank would contain 201,326,592 bytes,
while one selected expert contains 12,582,912 bytes. A 128-row source tile is
393,216 bytes for `w1` and 2,097,152 bytes for `w2`. Reference synthetic
outputs are computed from one assembled expert at a time; the outputs are
retained and that selected matrix released. Weight SSE is accumulated in FP64
row tiles while at most one decoded compact expert is retained. It is released
before direct codec application, which may decode that expert again as part of
the unchanged reference timing method.

The report includes the major numerical storage component estimates for
decoded expert, row/residual/SSE tiles, reference probe outputs, narrow
randomized basis and Gram matrices, one full private coefficient, VQ sample/
assignment chunks and maximum distance-table dimensions. It separately records
actual fitted compact payload and the two compact payloads temporarily present
when verifying the serialization roundtrip. These explicit component sizes
describe the intended bounded working set; PyTorch internals, temporary
operations and allocator overhead still contribute to process memory. Sampled
minimum free host RAM and maximum RSS are recorded per projection, mode and
complete run. The report's verified source receipt contains only the named
public model, tensor, range and hash fields from the authenticated local receipt.

The streamed path monitors available system memory periodically during row
reads and between all fitting, roundtrip, metric and timing phases. It checks
between experts in non-timed native equivalence checks. Actual timed expert
sweeps have no resource polling in their inner loops. A sampled memory-pressure
failure aborts the remaining modes and preserves completed progress in the
checkpoint report. The initial resource gate is 2 GiB free host RAM, with a
1.5 GiB floor before and during processing. Both modes require 2 GiB free on the
temporary disk. The default dense path keeps its original 5/3 GiB gates.

## Metrics and measurement

The comparison uses all selected expert IDs and the same seeded Gaussian
FP32 probe rows per projection. Weight relative SSE is the sum of squared
weight errors divided by the summed source weight energy. Projection
relative SSE is the same ratio for 32 synthetic input rows per expert,
with source decoded matrix products as the reference. Direct compact
projection is also checked against a reconstruction of its actual stored
weights. These metrics characterize local matrix error; they do not measure
language-model intelligence, routing, task accuracy or inference quality.

Reference timing sweeps every expert using the same inputs, one warmup and
three measured repetitions, with batches of one and eight rows per expert.
The optional `--batch32` adds 32 rows per expert. Measurements report the
median complete selected-expert sweep and rows per second using two CPU
threads. MXFP4 and ordinary INT4 paths decode the selected matrix before
multiplying. Shared factors execute directly in rank space; the vector
reference expands selected output-row tiles. There is no model prefill,
token-by-token generation or routing in this slice test.

An optional explicit `--native-library PATH` supplies a trusted local
lookup/INT4 library. The native reference uses real INT4 projection for
the per-expert baseline and both shared factor projections, and adds a
native vector lookup projection for each hybrid. Its fallback is disabled;
unsupported or failed calls are recorded as failures. Native timing uses
one CPU thread and the same inputs. Its workspace fields count maximum
explicit per-kernel numerical scratch and separate intermediate and returned
buffer sizes; these are neither measured peak RSS nor whole-model memory.
Native and two-thread reference rates are reported separately.

## Reproduce

After the selected checkpoint files and manifest have been cached and
verified locally, from the project checkout:

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m benchmarks.benchmark_nano_slice
```

The default writes a new `results/benchmark_nano_slice_cpu.json`. To include
VQ8 and the larger batch, add `--include-vq8 --batch32`. Supply
`--native-library` only for an explicitly trusted existing library. A new
`--out` JSON path within `results/` is required for subsequent runs.
The benchmark has no fetch mode or GPU path. It requires at least 5 GiB
free host RAM at startup, 3 GiB before each fit, and 2 GiB free temporary
disk for actual serialization. Results are checkpointed after each mode.
Sampled process RSS includes the original packed weights, one decoded
projection and temporary fitting/serialization storage.

For the lower-memory streamed fit, with the same four mandatory representations:

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_slice --streamed --out results/benchmark_nano_slice_streamed_cpu.json
```

A streamed run may also include the same optional VQ8 and native timing:

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_slice --streamed --include-vq8 --native-library .cache/native-lookup/Release/tensorforge_native_lookup.dll --out results/benchmark_nano_slice_streamed_native_cpu.json
```

Use a new report path for each run. Fitting duration may increase because the
streamed fit makes multiple passes over decoded source or residual tiles. The
same stored representations use the existing reference/native operators and
identical seeded probe/selected-expert timings. This is a local matrix-slice
comparison under bounded fitting memory. Full-model quality, memory and
inference remain separate measurements.

## Input/output factor orientation study

The tall `w1` projection has 4,096 output features and 768 input features.
Sharing an output-side basis offers a different parameter budget from sharing
an input-side basis. The optional fixed study fits both orientations on `w1`
and retains input-side factors on `w2` (which has the smaller input-side
coefficient cost for this expert geometry). For the input orientation,
`W_e ≈ Q_e + A_e B`, with shared `B[rank,in]` and private `A_e[out,rank]`.
For the output orientation, `W_e ≈ Q_e + U C_e`, with shared `U[out,rank]`
and private `C_e[rank,in]`. Native output-factor execution applies `C_e` first
and `U` second. Both orientations fit their residual after decoding the same
ordinary streamed VQ representation. The report hashes the actual stored
VQ tensor state and verifies exact equality of each matched `w1` pair.

| Projection | Fixed compared modes |
|---|---|
| `w1` | Source MXFP4, INT4, input VQ16 + rank128, input VQ8 + rank128, output VQ16 + rank128, output VQ8 + rank128 |
| `w2` | Source MXFP4, INT4, input VQ16 + rank128, input VQ8 + rank128 |

The orientation study uses the same rank, expert group, VQ dictionary
settings, source receipt, synthetic inputs and timing protocol as the
streamed comparison. The new output-side covariance product is streamed in
row intervals, with `out × sketch_width` range vectors, one
`in × sketch_width` intermediate per expert, a small projected Gram and one
`rank × in` private coefficient scratch matrix. These sizes are explicit
numerical components, not peak memory estimates. No decoded bank or residual
bank is retained.

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_slice --streamed --orientation-study
```

The default orientation study report is
`results/benchmark_nano_slice_orientation_cpu.json`. It includes VQ8 and
VQ16 automatically. An optional trusted `--native-library PATH` uses the
same one-thread native lookup/INT4 timing protocol for both orientations.
The report records modes separately for `w1` and `w2`; actual stored tensor
bytes, error, timings and rank metadata remain directly inspectable for
each configuration.

Its additional mixed-orientation arithmetic scenarios pair `w1` output-side
VQ16 or VQ8 with `w2` input-side VQ16 or VQ8, multiplying the measured paired
group bytes by 32 × 28 and adding the same fixed text remainder. The scenario
estimates are storage arithmetic from measured slice sizes and make no
assertion about full-model accuracy or throughput.

The report's arithmetic extrapolation uses each measured paired 16-expert
payload multiplied by 32 groups across 28 main routed layers, then adds
the unchanged 5,466,821,280-byte text GGUF remainder from the
[previous header sizing calculation](research.md#text-only-gguf-budget).
It assumes one independently stored dictionary per group and does not
include new container metadata. This is a size estimate only; full Nano
conversion, quality, memory and inference speed must be evaluated separately.

## Independent depth replication

The identical orientation study was repeated for experts 0–15 of main routed layer 66. Select the corresponding verified local cache explicitly. The source and result receipts remain independent of layer 5.

```powershell
py -3.13 -B -m benchmarks.nano_mxfp4_source --fetch --layer 66 --cache-dir .cache/nano-mxfp4-l66-e0-15
py -3.13 -B -m benchmarks.benchmark_nano_slice --streamed --orientation-study --layer 66 --cache-dir .cache/nano-mxfp4-l66-e0-15 --native-library .cache/native-lookup/Release/tensorforge_native_lookup.dll --out results/benchmark_nano_slice_orientation_layer66_cpu.json
```
