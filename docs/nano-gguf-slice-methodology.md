# Nano GGUF rank-128 slice comparison

## Source and objective

The benchmark compares TensorForge codecs against the decoded values already
stored in a complete local quantized NemoChonk GGUF. It uses the existing
[bounded GGUF row-source API](gguf-row-source.md) with official pinned
llama.cpp `gguf-py` decoding. The GGUF is opened read-only and each fitting or
metric operation requests only selected expert rows. No language model,
router, activation capture, full decoded expert bank, or checkpoint copying
is involved.

The fixed selections are main routed layers 3 and 37, experts 0–15. The
complete Nano bank geometry is `ffn_up_exps.weight` `[512,4096,768]` and
`ffn_down_exps.weight` `[512,768,4096]` in canonical expert/output/input order.
The actual selected tensors are named `blk.3.ffn_up_exps.weight`,
`blk.3.ffn_down_exps.weight`, `blk.37.ffn_up_exps.weight` and
`blk.37.ffn_down_exps.weight`. The existing complete NemoChonk uncensored
GSQ-RCO IQ3_XXS GGUF was previously verified by the row-source inspection. It
is actually mixed quantization, including IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and
IQ3_S among its 56 routed bank tensors. The benchmark reports each selected
bank's actual stored quantization type from the file header.

The local metric teacher is the decoded GGUF row weight matrix, not the
unavailable original higher-precision weights or model output distributions.
The benchmark evaluates the fidelity of a second compression representation
of those stored matrices. It cannot establish language-model quality.

## Fixed comparison

For each of the four selected banks, compare the following representations:

| Representation | Fitting and storage |
|---|---|
| Original selected GGUF | Exact raw packed selected bytes and official decoded matrix baseline |
| Conventional INT4 | Groupwise INT4 from the same decoded rows, one selected expert at a time, group size 64 |
| Oriented VQ8 + rank128 | Ordinary VQ8 base; output-side shared rank128 correction on up, input-side rank128 on down; group of 16 experts |
| Lossless indexed scales | Same hybrid dictionary, code indices and correction factors, with exact FP16 scale dictionary packing when it saves actual bytes |

Streamed fitting uses the existing Nano slice implementations, with rank 128,
oversampling 32, one power iteration, seed 0 and 128-row chunks for shared
factors. The ordinary VQ base uses a shared one-stage K256 FP16 dictionary,
8-coordinate blocks, FP16 scales per 64 input values, uint8 vector indices,
4,096 sampled blocks, six fitting iterations and chunk size 4,096. Shared
factors are stored in INT4 groups of 64. These are the same weight-space
streamed hyperparameters as the previous MXFP4-oriented slice comparison.
The residual reader obtains source rows minus the actual stored VQ base
without decoding a full residual matrix bank.

Indexed scale packing is an exact storage change after fitting. It keeps the
original hybrid when there is no strict actual payload saving. Otherwise it
stores selected FP16 scales using exact bit-pattern dictionaries and packed
assignments, with ordinary codebook/code indices and correction object
unchanged. Both the ordinary hybrid and selected indexed representation are
serialized and reloaded to verify actual stored tensor bytes.

## Exact source receipt and metrics

Before fitting each bank, record its logical name, GGUF quantization type,
full/selected shape, ordered selected expert IDs, raw bytes per output row,
full tensor raw payload and exact selected raw payload bytes. SHA-256 hashes
only the selected raw rows in expert/row order, streamed in bounded chunks.
An anonymized header inventory records architecture, named tensor count,
all routed bank descriptors and quantization-type totals, original complete
file bytes, summed tensor payload and nonrouted payload. The input's local path
and raw weights are not published.

The experiment calculates reference projections from the original decoded GGUF
weights using 32 deterministic Gaussian FP32 rows (seed 1701) per bank. An
assembled selected expert is released after generating its reference outputs.
Weight SSE is summed in row tiles against the source reader, and projection
relative SSE is summed against those reference outputs. The INT4 codec and
ordinary/packed hybrid direct operations are also checked against their own
reconstructed stored weights. Exact indexed-scale weight reconstruction is
proven by the FP32 decoded weight bits, with actual reference projections
checked for bitwise equality or the established tight relative SSE tolerance.
The packed result's source SSE is the same actual oracle when the decoded
weights are proven identical.

Actual independent stored tensor bytes and temporary safetensors file sizes
are measured for conventional INT4 and both hybrid representations. The
original GGUF source bytes are the actual raw selected tensor span, excluding
GGUF header/alignment, with no reserialization of the original source.

## Timing and memory scope

Two-thread CPU reference timing sweeps all 16 selected experts at fixed
batches of 1 and 8 input rows per expert, with one warmup and three measured
repetitions. The original GGUF baseline uses Python selected-row decoding,
reader file-stability checks, FP32 matrix assembly and matrix multiplication.
It characterizes that local reference path and not optimized IQ kernel
inference. The report compares its measured time with the reference INT4 and
selected hybrid paths on identical probes.

An optional explicitly trusted indexed-capable native library adds matched
one-thread native INT4 and hybrid measurements. Hybrid timing includes the
ordinary and historical selected-scale-view native baselines, and the direct
indexed native path when indexed storage actually saves bytes. The selected
native path is labeled `direct_indexed` or `ordinary_no_index_saving`. There
is no hidden native fallback. All kernels are checked against their actual
stored-weight reference outputs. The hybrid factors retain their correct
input/output orientation and native multiplication order. Native ratios
compare the actual selected hybrid execution against conventional native
INT4; no native ratio is claimed against the Python-decoded GGUF reference.
Explicit scratch/copy and selected-scale view bytes are reported by existing
workspace helpers. They do not measure allocation peaks or full model memory.

The resource monitor requires 2 GiB free host RAM at startup, 1.5 GiB during
processing and 2 GiB free temporary disk. It checks periodically during
untimed fitting/metric source reads and outside timed expert sweeps. The base
GGUF source still checks original file metadata stability whenever it reads.
Each bank retains at most one selected full FP32 expert for reference
assembly/metric reconstruction and bounded row/factor scratch. Actual
sampled free RAM and process RSS are recorded. No full dense bank or entire
model is decoded or copied.

## Text-weight arithmetic

For each measured layer, sum the actual observed up/down selected group
payloads and hypothetically multiply by the 896 routed groups (28 layers with
512 experts each, groups of 16). Add the actual nonrouted named tensor payload
from the same GGUF header. The previously inspected complete mixed IQ3_XXS
source has 37,211,627,104 total file bytes, 32,740,737,024 routed raw tensor
bytes and 4,451,637,820 nonrouted named tensor payload bytes. Its header and
alignment padding total 19,252,260 bytes. This source-specific fixed remainder
is distinguished from the different fixed remainder used in earlier Nano
text-container arithmetic.

The extrapolation reports selected-source, conventional INT4, ordinary
oriented hybrid and losslessly indexed hybrid estimates per measured layer.
It assumes that the measured selected pair's payload represents every routed
group and preserves the actual nonrouted tensor weights. It excludes future
container metadata/alignment unless separately measured. The actual whole
source GGUF file size and actual routed payload are reported independently.
Neither these arithmetic estimates nor synthetic projection SSE establish the
quality, memory, throughput or actual GGUF file size of a full converted Nano.

## Reproduction

The path must explicitly select a complete local `.gguf` using the existing
pinned llama.cpp b13880 gguf-py on the process's `PYTHONPATH`. Partial download
paths such as `.gguf.part` are rejected. No source fetch option exists. Run
from the existing TensorForge checkout using the configured local temporary
environment:

```powershell
. .local/tensorforge-temp.ps1
$env:PYTHONPATH = "$(Get-Location)/.cache/llama-b13880/source/gguf-py;$(Get-Location)"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m benchmarks.benchmark_nano_gguf_slice --gguf 'C:/path/to/complete-nano.gguf' --out results/benchmark_nano_gguf_slice_cpu.json
```

To add the actual matched native INT4/lookup/factor measurements, specify the
existing explicitly trusted indexed-capable native library and a new result
path:

```powershell
py -3.13 -B -m benchmarks.benchmark_nano_gguf_slice --gguf 'C:/path/to/complete-nano.gguf' --native-library .cache/native-lookup/Release/tensorforge_native_lookup.dll --out results/benchmark_nano_gguf_slice_native_cpu.json
```

The benchmark refuses existing result paths. It checkpoints the source
inventory, each complete projection and each paired-layer result. A resource
failure or unsupported source/codec records failure without initiating any
full-model conversion. Temporary codec files are removed when the run exits.
The optional model-free tests require the same locally supplied gguf-py and
otherwise skip when unavailable:

```powershell
py -3.13 -B -m pytest -q -p no:cacheprovider tests/test_nano_gguf_slice.py
```

They exercise synthetic IQ3_S and IQ3_XXS block inputs, exact selected row
hash/bytes, bounded row reads, actual codec serialization, lossless indexed
packing, no-saving fallback, reference/native dispatch and arithmetic. No
active download, user model weights or network is needed for these tests.
