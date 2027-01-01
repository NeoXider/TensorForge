# Native CPU lookup

TensorForge includes an optional C++17 shared library that evaluates the
stored vector-codebook projection using activation-dependent lookup tables.
Each table entry is the inner product between a token block and one FP16
codeword. Selected expert rows gather entries by their packed indices, sum
within scale groups and apply the stored group scale. The operation keeps a
single-token lookup table, transposed FP32 codewords and the selected group's
scales. The decoded expert matrix is unnecessary for this aligned path.

The native library requires CPU FP32 inference, aligned scale groups and no
active reverse- or forward-mode gradients, autocast, lazy-negative views or
conservative numerical range violations. `NativeLookup.apply` offers decoded
reference fallback for supported fallback cases. The benchmark uses strict
`fallback=False` during native-eligible projections. An explicit workspace cap
(default 64 MiB) includes numerical native scratch and selected input/codec
copies. Returned tensors, allocator overhead and internal runtime allocations
are outside that estimate. The native implementation runs on one CPU thread.

## Build locally

From the repository root with CMake and a C++17 compiler already available,
build in the ignored cache. The build requires no package download or system
installation.

Windows with Visual Studio 2022 (PowerShell)

```powershell
cmake -S native -B .cache/native-lookup-indexed -G "Visual Studio 17 2022" -A x64
cmake --build .cache/native-lookup-indexed --config Release --parallel 2
$env:TENSORFORGE_NATIVE_LOOKUP = (Resolve-Path .cache/native-lookup-indexed/Release/tensorforge_native_lookup.dll).Path
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
py -3.13 -m pytest -q tests/test_native_lookup.py tests/test_native_indexed_scale_lookup.py tests/test_native_int4.py tests/test_codebook_lookup.py tests/test_native_model.py
```

Linux

```bash
cmake -S native -B .cache/native-lookup-indexed -DCMAKE_BUILD_TYPE=Release
cmake --build .cache/native-lookup-indexed --parallel 2
export TENSORFORGE_NATIVE_LOOKUP="$PWD/.cache/native-lookup-indexed/libtensorforge_native_lookup.so"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_native_lookup.py tests/test_native_indexed_scale_lookup.py tests/test_native_int4.py tests/test_codebook_lookup.py tests/test_native_model.py
```

Only load trusted machine code from an explicitly selected path. The Python
wrapper checks the native C ABI version and required exports. Tests requiring
the actual native library skip unless `TENSORFORGE_NATIVE_LOOKUP` is set.

## Direct indexed-scale lookup (optional ABI1 export)

The optional `tf_lookup_indexed_fp32` export decodes bit-packed scale IDs
inside the C++ kernel. It uses the same FP32 token LUT and accumulation as
the ordinary ABI1 lookup. The shared FP16 scale table and packed ID bytes
stay compressed in storage. A call reads the selected expert's logical
scale interval into the existing FP32 scale scratch, including intervals
that start at non-byte-aligned offsets and zero-bit constant scales. The
wrapper does not construct a Python `selected_vector_view` or materialize
FP16 scales before the native operation.

```python
from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook, pack_indexed_scales
from tensorforge.native_lookup import NativeLookup, native_indexed_workspace_bytes

native = NativeLookup(".cache/native-lookup-indexed/Release/tensorforge_native_lookup.dll")
indexed = pack_indexed_scales(codec)
if isinstance(indexed, IndexedScaleVectorCodebook) and native.supports_indexed_scales:
    y = native.apply_indexed(indexed, expert_idx, x, fallback=False)
    workspace = native_indexed_workspace_bytes(indexed, expert_idx, x)
```

`supports_indexed_scales` indicates whether the loaded trusted ABI1 library
provides the optional indexed export. Earlier ABI1 builds continue to support
ordinary `NativeLookup.apply`. Strict indexed calls require the new symbol;
`fallback=True` uses the indexed codec's reference operator for declared
unsupported, resource-limit or numerical-range cases. Malformed packed IDs,
noncanonical bit width, table values, capacity/offset errors and tail padding
are rejected. A new build directory keeps previous binary receipts intact.

Workspace accounting includes the normal FP32 transposed dictionary, selected
FP32 scales and one-token LUT, a 4 KiB fixed scale-table validation bitmap,
and any required contiguous copies of selected VQ codes, packed scale IDs,
scale table, dictionary or input. The component sum bounds explicit scratch;
it is not a measured peak RSS. Contiguous indexed payloads need no Python
scale copy. The underlying indexed representation preserves the actual FP16
scale values; native indexed and ordinary native execution share the same
floating accumulation.
## Reproduce projection and model timings

Use the verified local TinyMoE checkpoint and pinned WikiText-2 train and
validation artifacts described in the research documentation. Both commands
are offline and require a new result filename. The model command additionally
requires 5 GiB free physical RAM, available CPU capacity and explicit local
load approval.

```powershell
py -3.13 -m benchmarks.benchmark_codebook_lookup --native-library $env:TENSORFORGE_NATIVE_LOOKUP --native-int4 --out results/benchmark_native_lookup_reproduced.json
py -3.13 -m benchmarks.benchmark_native_model --approve-load --native-library $env:TENSORFORGE_NATIVE_LOOKUP --native-int4 --native-factors --out results/benchmark_native_model_reproduced.json
```

The projection benchmark uses all eight experts from the first layer's down
projection bank and common fixed synthetic probes (batch sizes 1, 8 and 32).
It compares FP32, expert INT4, one- and two-stage VQ with block widths 4 and 8,
PyTorch row decode, PyTorch LUT and native LUT. `--native-int4` includes the
portable direct packed INT4 operator as a matched single-thread native kernel
baseline. It records actual payload and
serialized bytes, projection error, decoded-equivalence diagnostics, reference
speed and explicit workspace components. The LUT and decoded projection have
algebraically equivalent weights, with possible FP32 rounding differences.

The model benchmark retains the original FP32 backbone/router, evaluates
FP32, routing identity and expert INT4 controls, then fits each codec once
(VQ1x4, base-first VQ1x4 + rank-128 correction). Each pair uses the identical
stored codec objects. Both paired paths use the same expert implementation;
the native path dispatches selected expert projections with up to eight input
rows to the native base operator, preserving the same correction projection
for hybrid codecs. `--native-int4` additionally pairs the reference and native
INT4 operators with the same stored INT4 expert buffers and native dispatch
threshold. `--native-factors` also runs a third matched hybrid mode using two
native INT4 projections of the original packed basis and selected coefficient.
It preserves the same rank, VQ and correction weights. Factor-call counts
are recorded separately (two for each eligible hybrid projection). Omitting
`--native-factors` retains the native-base-only hybrid comparison; omitting
`--native-int4` retains the reference INT4 control alone. Larger
batches use reference row decoding. Dispatch
counts are collected inside actual projection calls with equal instrumentation
for both paired paths. Measurements use three repetitions with one warmup,
a fixed 32-token prompt, and four cached one-token forward passes timed
separately from the initial cache prefill. The report records the native ABI
and binary SHA-256, and actual payload/serialized bytes for the shared objects.

The held-out corpus for comparing execution is the already evaluated
activation-study validation subset (partitions 0–3, offsets 1027 and 1155),
with the pinned validation token hash. Fitting/calibration uses only the
existing pinned official training windows. PPL, teacher KL and top-1 measure
both execution paths on these same validation windows; direct row-vs-native
logit error and top-1 also expose FP32 rounding and potential changes to close
router decisions. No test split access or new quality selection is involved.
RSS samples include experiment-owned original weights, retained teacher/row
logits and captured activations, and can miss transient peaks. These timings
characterize the reference implementation on the measured CPU workload.
