# Bounded GGUF row source

TensorForge can read individual rows of a selected matrix or routed expert
bank from a complete local GGUF file. It uses the optional official llama.cpp
`gguf-py` reader and its quantization-specific decoder. The reader is opened
in read-only memory-map mode, and TensorForge passes only the requested
contiguous output-row interval to the decoder. The complete file is mapped
into virtual address space, while source weights are accessed through bounded
row slices. A full decoded tensor bank or model is not allocated.

## Local setup and API

GGUF support is optional. In an isolated Python environment with TensorForge,
install the pinned official PyPI package through the extra:

```sh
python -m pip install -e ".[gguf]"
```

For the offline CPU test suite, install `.[eval,test,gguf]`. The GitHub CPU
workflow uses this extra so the GGUF adapter tests exercise the actual
reader and decoder. The default TensorForge installation requires only Torch
and safetensors.

For exact reproduction of the recorded GGUF benchmark environment, use the
existing local llama.cpp b13880 `gguf-py` source (package version `0.19.0`).
No global package installation or model download is required. From the
TensorForge checkout, in PowerShell:

```powershell
. .local/tensorforge-temp.ps1
$env:PYTHONPATH = "$(Get-Location)/.cache/llama-b13880/source/gguf-py;$(Get-Location)"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m pytest -q -p no:cacheprovider tests/test_gguf_source.py
```

The `gguf` dependency is imported only when `GGUFSource` opens a file. Local
tests skip GGUF-specific cases if the optional package is absent. A separate
compatibility verification against the official PyPI `gguf==0.19.0` in a local
isolated dependency directory passed 34 GGUF source, slice, container and
group-evaluator tests in 12.90 seconds. This verifies the adapter with the
published package on the synthetic test fixtures.

Python API:

```python
from tensorforge.gguf_source import GGUFSource

with GGUFSource("C:/path/to/complete.gguf") as source:
    name = "blk.3.ffn_down_exps.weight"
    info = source.tensor_info(name)
    print(info.gguf_shape, info.bank_shape, info.quant_type)

    bank = source.row_source(name, expert_ids=[0, 15])
    rows = bank.read_rows(1, 1, 3)  # Stored expert 15, two output rows.
    print(rows.shape, rows.dtype)

    # Exact encoded payload of both selected experts, excluding alignment.
    source_bytes = source.selected_payload_bytes(name, [0, 15])

    # Hash only the raw bytes of the two requested rows of stored expert 15.
    row_hash = source.selected_raw_sha256(name, [15], row_start=1, row_stop=3)
```

`tensor_names()`, `tensor_info(name)`, and `tensor_infos()` expose immutable
metadata descriptors only. Each descriptor records the original GGUF shape,
reversed logical shape, quantization type, encoded bytes, absolute GGUF data
offset, bytes per output row and whether row decoding is supported. The source
also exposes architecture, complete file size, aggregate tensor payload bytes
and tensor data offset. These metadata descriptors do not retain payload
views.

The canonical `RowSource` shape is `[experts, out, in]`. A stored 3D GGUF
shape `[in, out, experts]` reverses to that order. A 2D GGUF matrix `[in, out]`
is exposed as a one-expert bank `[1, out, in]`. Caller-provided expert IDs
must be a nonempty collection of distinct valid integers. Their order is
preserved. RowSource expert indices are relative to that selected order.
Other tensor ranks remain inspectable as descriptors but cannot be used as a
row source.

`selected_payload_bytes` counts original raw encoded data for selected IDs,
optionally a specified nonempty output-row interval per expert. This count
excludes the GGUF header and alignment padding. `selected_raw_sha256` hashes
the exact original raw bytes in caller expert order and ascending output-row
order, using at most `rows_per_chunk` rows per hashing iteration (default 128).
The hash covers selected payload bytes only and does not include tensor names,
shape fields or metadata. A future receipt should store the tensor descriptor,
selection order, row interval and selected byte count alongside the hash.

## Validation and scope

The source accepts only complete local `.gguf` regular files (including a
resolved target with `.gguf` suffix). Files with `.part` and other partial
suffixes are rejected before the optional GGUF reader is opened. The caller
must supply a completed stable file. The file's device/inode, size, modification
time and creation/change time are snapshotted at opening and verified before
and after selected reads. This detects ordinary replacement and concurrent
writes; it is a metadata stability guard, not a full-file rehash.

GGUF tensor metadata is checked for positive dimensions, duplicate names,
original GGUF order, row/block alignment, exact raw storage dtype and shape,
file-offset alignment, encoded byte count, containment within the file, and
non-overlapping tensor payloads. Row decoding requires native little-endian
file order. Supported row formats are F32, F16 and quantization types with a
decoder in the installed official gguf-py registry, including IQ3_XXS and
IQ3_S in the pinned b13880 library. Unsupported quantization types and ranks
fail before row decoding. Integer/scalar tensors can still be inspected as
metadata when the official reader supports their storage.

The selected raw rows remain a read-only mmap view. After official decoding,
TensorForge returns independent finite CPU FP32 storage. A returned tensor stays
valid after the source closes; a row source cannot read further once its owner
has closed. Context-manager exit releases the read-only mapping. No writable
mapping, full decoded bank, model execution, model copy or network access is
performed by this API. Compression, quality evaluation and GGUF writing are
separate tasks.

## Measured metadata from the completed Nano source

The local complete NemoChonk Nano uncensored GSQ-RCO IQ3_XXS GGUF was inspected
through the pinned official reader. It is a mixed-quantization file, despite
its filename. These are header-derived facts and a small row-access check.

| Quantity | Measured value |
|---|---:|
| Architecture | `nemochonk` |
| Complete GGUF bytes | 37,211,627,104 |
| Sum of named tensor payload bytes | 37,192,374,844 |
| Tensor data offset | 19,246,784 |
| Named tensors | 1,048 |
| Named routed expert banks | 56 |
| Routed expert payload | 32,740,737,024 bytes |
| Nonrouted named tensor payload | 4,451,637,820 bytes |
| File remainder after routed payload, including header/padding | 4,470,890,080 bytes |

There are 28 routed layer indices (`3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15,
17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37`). Each
contains two named banks: `ffn_up_exps.weight` with canonical shape
`[512,4096,768]` and `ffn_down_exps.weight` with canonical shape
`[512,768,4096]`. The 56 routed descriptors are all supported by the local row
decoder. They contain the following stored types:

| GGUF quantization type | Routed banks | Routed source bytes |
|---|---:|---:|
| IQ3_XXS | 21 | 12,947,816,448 |
| IQ3_S | 13 | 8,996,782,080 |
| IQ2_S | 13 | 6,706,692,096 |
| IQ2_XS | 7 | 3,258,974,208 |
| IQ2_XXS | 2 | 830,472,192 |

Two actual selected row reads exercised the new API:

| Tensor | Selected source expert | Rows | Raw bytes read | Decoded shape |
|---|---:|---|---:|---|
| `blk.3.ffn_down_exps.weight` (IQ3_XXS) | 15 | `[1,3)` | 3,136 | `[2,4096]` FP32, finite |
| `blk.10.ffn_up_exps.weight` (IQ3_S) | 15 | `[1,3)` | 660 | `[2,768]` FP32, finite |

Both checks also computed raw SHA-256 for just the two selected rows and the
source context closed successfully. The full 37.2 GB file was not decoded or
copied. The separate active Heretic IQ3_S GGUF partial download was not
opened. These metadata and selected row checks establish access geometry and
a working bounded decoder, not a conversion of all experts or a full-model
quality, memory or inference benchmark.
