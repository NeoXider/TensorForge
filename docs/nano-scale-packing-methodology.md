# Lossless indexed VQ scale packing on Nano expert slices

## Objective and source

A row group's VQ scale is stored as FP16. Many of the exact scale bit patterns
repeat when fitting the ordinary vector base on already quantized MXFP4
weights. A dictionary of the distinct FP16 bit patterns and packed unsigned
indices can preserve those values exactly while reducing storage. The existing
vector codebooks, vector assignment codes, expert IDs and INT4 correction
factors remain unchanged. The method is a lossless representation change of
the fitted codec and includes the dictionary/index overhead in measured size.

This benchmark verifies the change on two real, separately cached slices of
Mistral AI's pinned official
[Nano checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18).
The selected layers are 5 and 66, experts 0–15 in each layer. Each has the
ordinary `w1` bank `[16,4096,768]` and `w2` bank `[16,768,4096]`. The existing
verified local cached packed tensors are used. The public report includes the
pinned model/revision, selected layer/IDs, receipt and archive hashes, public
shard-header hashes and selected logical tensor hashes. No cache directories
or raw tensors are published.

Each bank uses the actual same predeclared streamed VQ8 hybrid fitting method
as the orientation study. `w1` uses shared output-side correction factors
and `w2` uses shared input-side correction factors, with rank 128, group size
16 and packed INT4 correction group 64. The ordinary VQ base uses a single
K256 FP16 dictionary, uint8 vector codes, FP16 scales per 64 input values and
eight-coordinate blocks. The streamed fitting options and row chunk 128
remain identical to the existing Nano slice methodology. The original weights
in every source SSE measurement are the actual decoded official MXFP4 values.
No model, router, activations or language task is loaded.

## Indexed scale representation

For `N` stored scales with `U` distinct FP16 bit patterns, the ordinary payload
is `2N` bytes. Exact indexed packing stores `2U` bytes of scale dictionary
and `ceil(N * ceil(log2(U)) / 8)` bytes of packed assignments. A single scale
value needs no assignment bits. The encoder retains the original codec object
when the exact indexed representation would fail to save payload bytes.

The preceding scale-distribution audit predicts the following results on the
same source geometry. Each bank has 786,432 ordinary FP16 scale entries. These
are prior arithmetic expectations; the new experiment reports the actual
fitted codebook scale-table count, bit width, measured storage and whether
these expectations match.

| Layer | Projection | Expected unique scale values | Expected index bits | Expected scale bytes saved |
|---:|---|---:|---:|---:|
| 5 | w1 output | 43 | 6 | 982,954 |
| 5 | w2 input | 7 | 3 | 1,277,938 |
| 66 | w1 output | 23 | 5 | 1,081,298 |
| 66 | w2 input | 12 | 4 | 1,179,624 |

The prior paired savings estimates are 2,260,892 bytes for layer 5 and
2,260,922 bytes for layer 66. The benchmark independently counts actual codec
tensor backing storage and verifies that the hybrid's byte reduction is
exactly the measured difference in scale bytes. It also measures separately
serialized safetensors payload files including headers, and loads their
ordinary and indexed codec types to verify roundtrip tensor bytes.

## Exact preservation and numerical proof

Before serialization the indexed hybrid must refer to the same original
correction object. The loaded correction must have the same tensor bytes and
metadata hash. The vector dictionary and original vector-code assignments
must be bit-identical, and their hashes must remain equal. Decode each
selected expert's FP16 scales using the indexed representation and compare
all bits to the original scales. The report hashes the ordered sequence of
selected expert scales and verifies exact equality before and after the
serialization roundtrip.

For quality equivalence, assemble one FP32 source expert from streamed row
tiles and calculate its reference responses to the same 32 seeded synthetic
FP32 input rows. The benchmark computes actual original-hybrid weight SSE
against source row tiles. It then proves that original and indexed-scale
reconstructed FP32 matrix bytes are identical, by hashing the selected expert
matrix from each representation separately. The packed weight SSE is exactly
the same measured oracle because the decoded weight bits are proven identical.
Actual direct reference projections are evaluated for both representations
and compared to the same MXFP4 source outputs. Their parity is checked by
bitwise equality and a tight relative SSE tolerance of `1e-10` for allowed
floating-point reduction differences, and the direct operations are checked
against their own stored reconstructed matrices.

The comparison keeps at most one full decoded selected expert matrix plus
row/metric scratch at a time. Fitting uses existing bounded streamed row and
residual sources, rather than a full FP32 source bank. Both packed source banks
of one layer may be present while fitting them sequentially. The later layer
is loaded after releasing the earlier layer's packed tensors and fitted
codecs. Separate stored files are temporary and actual file statistics are
reported, not the weight files themselves.

## Reference and optional native timing

Use the same all-16-expert sweeps, fixed probe prefixes, batches of one and
eight rows per expert, one warmup and three measured repetitions for both
representations. Ordinary reference timing uses two CPU threads. It includes
the selected-scale unpacking needed by the indexed reference path.

The optional trusted local native library uses the original direct hybrid
native operator for the ordinary codec. For an indexed base, unpack only the
selected expert's scale values to an ordinary one-expert VQ view. The native
lookup executes expert index zero of that view and adds the native correction
projection. Output-side factors use private `C_e[r,I]` first and shared
`U[O,r]` second, while input-side factors use the opposite storage orientation.
Fallback is disabled. Compare both native results to their actual equivalent
reference outputs with the existing relative SSE tolerance, and check original
versus packed native parity strictly with `1e-10` relative SSE tolerance and
report bitwise equality. Native timing uses one CPU thread for both codecs and
includes the additional selected-scale decode/view creation. Workspace reports
separate explicit per-kernel numerical scratch, selected decoded FP16 scale
view, factor intermediate and returned output bytes. These fields are not a
complete allocator memory or RSS bound. No claim of faster indexed execution
is made before measuring the actual native timings.

## Completed selected-view native measurements

The [actual two-layer report](../results/benchmark_nano_scale_packing_cpu.json)
confirms the prior scale audit on all four fitted banks, with codebooks, vector
indices, selected FP16 scales, correction tensors, reconstructed FP32 weights,
reference projections and native outputs preserved exactly. Both ordinary and
indexed codecs were serialized and read back with exact tensor bytes.

| Layer and projection | Ordinary payload (bytes) | Indexed payload (bytes) | Source relative weight SSE (unchanged) | Selected-view native / ordinary median, B1 | B8 |
|---|---:|---:|---:|---:|---:|
| 5, w1 | 8,982,528 | 7,999,574 | 0.33318 | 3.28× | 1.29× |
| 5, w2 | 8,982,528 | 7,704,590 | 0.31315 | 2.55× | 1.26× |
| 66, w1 | 8,982,528 | 7,901,230 | 0.33280 | 3.03× | 1.33× |
| 66, w2 | 8,982,528 | 7,802,904 | 0.33123 | 2.61× | 1.23× |

The paired savings were 2,260,892 and 2,260,922 bytes for layers 5 and 66,
matching the audit. Using the fixed Nano group geometry and remainder gives
text-weight arithmetic estimates of 19,537,752,224 and 19,537,725,344 bytes
versus 21,563,511,456 bytes for ordinary oriented VQ8/VQ8. The actual run's
minimum sampled free RAM was 15,796,133,888 bytes, and its maximum sampled
combined RSS was 370,851,840 bytes. These observations characterize the local
streamed slice fit and measurement, rather than full-model deployment.

## Direct indexed native comparison

The explicit `--native-indexed` ablation requires the trusted local library to
provide the optional indexed-scale native ABI export. It preserves the ordinary
hybrid path and the historical selected FP16 scale-view path as matched native
references. The new path calls the indexed base kernel directly with packed
scale indices and the FP16 scale table, then executes the unchanged native
correction in its stored orientation. No Python-selected dense FP16 scale
view is materialized by this path. The native kernel may use its own decoded
FP32 scale scratch.

One fit and scale repack are used for all three paths. All experts receive the
same seeded probes in the same order. Ordinary native, selected-view native
and direct indexed native each use one CPU thread, batches 1 and 8, one warmup
and three measured repetitions. The direct output is checked against both
native references (bitwise equality is recorded, with relative SSE tolerance
`1e-10`) and against the actual packed reference projection (the established
`1e-6` tolerance). Missing symbols, unsupported indexed codecs and failed
numerical checks are errors; the direct path has no fallback.

The historical report field `packed` continues to denote the selected-view
native path. The optional third path is recorded as `indexed_direct` with its
own measured median, direct-over-original and direct-over-selected-view
ratios, and the corresponding speedups. Explicit direct workspace components
include native scale validation/decoding scratch, contiguous copies if needed,
intermediate/output buffers and zero additional Python-selected FP16 scale
view bytes. The completed direct indexed run compares ordinary and
selected-view native operators in the same measurement.

## Completed direct indexed native measurements

The [actual direct indexed report](../results/benchmark_nano_scale_packing_fused_cpu.json)
completes this matched ablation on both layers and both projections. Every
indexed-direct output is bitwise equal to the ordinary native and selected-view
native outputs. The fitted and repacked storage sizes match the earlier paired
savings. The relative times below divide the direct kernel's median sweep time
by the ordinary kernel's time. A speedup divides the selected-view time by
the direct time. Batch size is per selected expert.

| Layer, projection | Direct / ordinary B1 | Speedup over selected view B1 | Direct / ordinary B8 | Speedup over selected view B8 |
|---|---:|---:|---:|---:|
| 5, w1 | 1.214× | 2.66× | 0.971× | 1.35× |
| 5, w2 | 1.073× | 2.49× | 1.03× | 1.14× |
| 66, w1 | 1.191× | 2.79× | 1.123× | 1.19× |
| 66, w2 | 1.188× | 2.10× | 0.973× | 1.54× |

The direct indexed kernel removes much of the selected-view overhead; at
batch 1 the ordinary native kernel remains faster on all four projections.
Batch 8 medians are close to the ordinary kernel. The direct path eliminates
98,304 bytes of Python-selected FP16 scale view for each selected expert
call. Its explicit native kernel scratch is 307,200 bytes for w1 and 733,184
bytes for w2, including the extra 4,096-byte table-validation bitmap. No
contiguous packed scale, codebook or index copies were needed in these
measurements. Maximum sampled combined RSS for the streamed fit/measurement
was 368,148,480 bytes. The report records the actual ABI1 library SHA-256.

Exact text-weight arithmetic remains 19,537,752,224 bytes from layer 5 and
19,537,725,344 bytes from layer 66 over the hypothetical uniform full routed
layout. The measured comparison covers selected source matrices and
synthetic projections. Complete Nano inference remains unmeasured.

## Reproduction

Run in the existing TensorForge checkout. Use the ignored local `temp/`
directory for disposable scratch if needed. The default logical cache paths
are `.cache/nano-mxfp4` for layer 5 and `.cache/nano-mxfp4-l66-e0-15` for layer
66. Both must already contain the authenticated selected-tensor archive and
receipt. The loader verifies them offline. The entry point has no source
fetch or network option. It uses two CPU threads and retains the existing
streamed gates of 2 GiB free RAM at startup, 1.5 GiB during processing and
2 GiB free temporary disk. Resource samples are taken periodically during
source row reads, outside native/reference timed expert sweeps, and between
fit, serialization and quality stages. A memory-pressure failure checkpoints
available completed work and stops the benchmark.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m benchmarks.benchmark_nano_scale_packing --out results/benchmark_nano_scale_packing_cpu.json
```

For the matched optional native reference comparison with the explicitly built
trusted library:

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_scale_packing --native-library .cache/native-lookup/Release/tensorforge_native_lookup.dll --out results/benchmark_nano_scale_packing_native_cpu.json
```

For the optional direct indexed native path and both matched native references:

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_scale_packing --native-library .cache/native-lookup-indexed/Release/tensorforge_native_lookup.dll --native-indexed --out results/benchmark_nano_scale_packing_fused_cpu.json
```

The supplied library must have the optional indexed-scale native export;
the benchmark checks its availability before opening the cached weights.
Without `--native-indexed`, the original two-path native timing remains the
default and reproduces the historical comparison.
Use a new report path inside `results/` each time. The CLI `--early-cache` and
`--late-cache` can select other explicit locations of the same two verified
receipts. The benchmark checkpoints each completed projection and layer.

## Text weight arithmetic and limitations

For each measured layer, sum its actual original/packed `w1` and `w2` payload
bytes, multiply by the 896 main routed groups across the 28 routed Nano
layers, then add the unchanged 5,466,821,280-byte text-weight remainder from
previous sizing work. Applying the prior audit's expected savings to the
17,965,056-byte ordinary oriented VQ8/VQ8 pair gives approximately 19.53775 GB
(decimal) of text weights, versus 21.56351 GB before scale indexing. The
experiment uses its actual encoded pair sizes for both estimates, and explicitly
reports whether those measured savings agree with the audit. New container
metadata beyond the separate files is outside this arithmetic assumption.

A hash/equality proof on these two selected expert groups establishes lossless
codec repacking on those actual stored weights. The synthetic projection errors
are local matrix metrics against the source MXFP4 weights. This does not
establish full Nano quality, reasoning, memory/VRAM usage, model inference
speed, or the distribution of scale values across all 896 routed groups.
