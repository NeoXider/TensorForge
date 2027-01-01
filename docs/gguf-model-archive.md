# Portable GGUF structural model archive (v1)

TensorForge can create a physical, resumable weight artifact directly from
an existing complete local GGUF. This extends the structural tensor codecs
to an ordered expert-group inventory. The artifact is a **directory model
container**; the stock GGUF loader and Strata cannot execute this new
container without an architecture/runtime integration. Its selected linear
accessor provides a reference for that integration.

## Source, layout and byte accounting

The source is read through the local GGUF row adapter and official gguf-py
metadata/decoders. The converter uses each tensor's real quantization type
and raw row width, so a filename such as IQ3_XXS does not imply one uniform
weight type. It never downloads a model. `source-header.bin` contains the
original GGUF file bytes from offset zero to its tensor-data offset,
including typed metadata, tensor information and any header padding. These
bytes are preserved exactly. Original tensor offsets in this header refer
to the original source, so the header is not a standalone GGUF checkpoint.
The typed tensor catalog is bound to the verified complete source during
conversion and revalidated against it on resume. A standalone full-archive
reader checks the recorded header hash and strict catalog/receipt geometry;
it does not re-derive tensor descriptors from the truncated source header.

The model directory has a strict format/version, source and plan receipt,
original logical tensor catalog, and the following artifacts:

- `source-header.bin`, with its exact SHA-256 and byte count.
- `groups/g000000.safetensors`, etc., one file per planned projection and
  contiguous ordered expert group. Each receipt binds the original tensor
  name, selected global expert IDs, exact source offset/length/hash, actual
  orientation, requested/effective rank, codec shape/type, payload bytes,
  serialized file bytes, and SHA-256. Group payloads are ordinary existing
  input/output VQ hybrids, or their exact indexed-scale representation when
  it strictly saves storage.
- `backbone.bin` for full conversion only. Every tensor outside the replaced
  tensor set is copied as its original raw quantized bytes, in source header
  order with 32-byte alignment between tensors. Each record includes original
  and backbone offsets, raw length, quantization type, logical/GGUF dimensions,
  and SHA-256. This retains original nonrouted data, such as the router, shared
  weights, mixer/attention, embedding/head, and other unchanged tensors.
- `manifest.json`, a committed checkpoint and final inventory; `.writer.lock`,
  a one-byte persistent advisory lock file. Physical serialized byte totals
  include the actual header, backbone padding, group files, manifest and
  lock file. Stored group tensor payload bytes are reported separately.

An **overlay** contains only the header and explicitly selected compressed
groups. For unconverted expert projections and raw tensors, its reference
reader needs the original completed GGUF supplied explicitly. It verifies
the source basename, size, header SHA-256, catalog and selected group raw
payload hashes. Untouched overlay tensors remain in that source file; their
individual raw hashes are not stored by overlay conversion. Treat the source
as immutable during use. A **full** archive requires complete expert
coverage of every tensor in its explicit plan and copies every other tensor
exactly into the backbone blob. The Nano CLI additionally verifies that all
28 main up/down routed pairs are present. Full conversion streams one full
source-file SHA-256 at startup and on each resume, and does not require the
source for reading the completed artifact.

## Atomic checkpoints and resume

Writers refuse an existing output directory unless `--resume` is explicit.
An operating-system advisory lock prevents multiple writers; closing the
process releases the lock even after termination. A persistent lock byte
avoids an unlink/recreate race. Each artifact is first written to its own
temporary file, verified, and paired with an atomic pending receipt. The
temporary file is renamed to its final relative path and the manifest
checkpoint is atomically replaced. Pending receipts allow verification and
recovery following an interruption between these two operations. Resume
checks the exact source identity and plan, already accepted files, metadata,
raw tensor/group hashes, geometry, sizes and ordered coverage before skipping
completed groups. Accepted corrupted files or unrelated/untracked artifacts
are refused rather than overwritten. Only known uncommitted temporary files
are discarded on resume: stale plain temporary names are unlinked, then
created exclusively, avoiding truncation of an existing hardlink. If the
initial manifest was interrupted before any accepted payload, resume can
initialize the requested plan in the exact empty staging layout (empty
`groups`, lock and optional initial manifest part). Unknown files or
directories are refused. A reader refuses an unfinished archive.

Manifest readers validate the supported version, strict record fields,
logical shapes, contiguous nonoverlapping expert groups, raw source and
backbone byte intervals, known relative filenames and actual file sizes.
Reparse points are rejected on archive paths. Lazy selected-group access
verifies the file digest and actual codec geometry/bytes before execution.
Full raw-backbone access checks the tensor's stored receipt hash before
streaming its raw bytes. These are integrity receipts; the container has no
external cryptographic signature or hostile-filesystem race protection.

## Conversion and selected projection

Activate the project-local temporary-directory settings and the existing
verified gguf-py cache. Use an explicitly completed source GGUF (no partial
downloads) and a new output path. The examples keep work under the physical
ignored repository `temp/` directory.

```powershell
. .\.local\tensorforge-temp.ps1
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m benchmarks.pack_nano_gguf --gguf <completed-source.gguf> --out temp/nano-overlay-block3-group0 --layer 3 --group 0
```

`--layer` names an actual routed GGUF block ID. Omitting `--group` converts
all 32 groups of that one layer. `--full` covers all 28 main routed layer
pairs, 896 paired groups or 1,792 projection codec files. The default plan
uses 16 experts per group, rank 128, VQ8 with output-side `w1` factors and
input-side `w2` factors, and exact indexed scales when smaller. Neither the
decoded source bank nor a dense residual bank is allocated during fitting.
The converter reports progress and actual committed bytes; there is no
silent rank/rate change to meet a size target. A full conversion can take
many hours. The final file sizes and actual quality on the chosen source
must be measured, rather than inferred from the prior slice arithmetic.

The [completed actual Nano GGUF paired-group overlay](../results/benchmark_nano_gguf_overlay_cpu.json)
from the 37,211,627,104-byte mixed IQ3 source stored 17,297,840 bytes of
hybrid tensor payload, 17,305,448 bytes of group files and 36,875,877 bytes
for the entire overlay, including its exact 19,246,784-byte original GGUF
header. Selected archive projections matched the corresponding exported
codec projections bitwise. Resume verified the committed files and completed
the same plan without refitting. This proves a physical compressed paired
group and reader, not full-model execution or quality.

### Explicit 5–10 GB size-budget experiments

`--up-block-size` and `--down-block-size` accept 8, 16, 32 or 64.
`--scale-group-size` accepts 64, 128 or 256 (default 64), aligning with
both vector block widths and the corresponding Nano input dimensions.
`--up-stages` and `--down-stages` select one or two vector-quantization
stages independently. These settings are part of the exact committed plan
and must match on resume. The defaults retain the original VQ8, scale64,
one-stage plan.

The measured nonrouted payload of the completed IQ3 mixed source is
4,451,637,820 bytes. At rank 128, the oriented factors cost 1,114,112 bytes
per bank in the existing size model. Using that fixed nonrouted payload and
the actual routed geometry, the following **text-weight arithmetic** uses
one dictionary per group, 256 codewords, one VQ stage and ordinary FP16
scales, before optional exact scale indexing and new container overhead:

| Routed configuration | Calculated total weight bytes |
| --- | ---: |
| VQ32 / scale group 256 + rank128 | 10,000,702,012 |
| VQ64 / scale group 256 + rank128 | 8,620,775,996 |
| Rank128 factors alone (no VQ base) | 6,448,126,524 |

The factor-only row is a lower-size arithmetic scenario, outside the current
hybrid CLI. The new extreme rates require actual conversions and evaluation;
scale cardinality and resulting indexed savings are source dependent. A
5 GB target leaves little room after retaining 4.45 GB of nonrouted weights
and would require a further representation or nonrouted compression study.
The research acceptance target is at least 70% of the exact source model's
task score on the same held-out task suite. Neither byte arithmetic nor
synthetic matrix error establishes that quality threshold.

Matched baseline and 10 GB-rate paired-group experiments on the same
completed GGUF:

```powershell
py -3.13 -B -m benchmarks.pack_nano_gguf --gguf <completed-source.gguf> --out temp/nano-vq8-g64-block3-group0 --layer 3 --group 0
py -3.13 -B -m benchmarks.pack_nano_gguf --gguf <completed-source.gguf> --out temp/nano-vq32-g256-block3-group0 --layer 3 --group 0 --up-block-size 32 --down-block-size 32 --scale-group-size 256 --up-stages 1 --down-stages 1
```

The VQ64-rate alternative uses the same command with separate output and
`--up-block-size 64 --down-block-size 64`. Additional two-stage studies
require explicit `--up-stages 2` and/or `--down-stages 2` and a new output;
the single-stage arithmetic above does not apply to those fits. The
source must be a completed GGUF, never an active partial download.

```powershell
py -3.13 -B -m benchmarks.pack_nano_gguf --gguf <completed-source.gguf> --out temp/nano-overlay-block3-group0 --layer 3 --group 0 --resume
```

```python
from tensorforge.gguf_model_archive import GGUFModelArchive

with GGUFModelArchive("temp/nano-overlay-block3-group0") as arc:
    y = arc.apply_linear("blk.3.ffn_up_exps.weight", 0, x)  # x has input width 768
    print(arc.serialized_bytes)
```

Supply `source_path=...` when opening an overlay to access missing expert
groups or original raw tensors. Each selected call loads only its group and
uses the codec's selected-expert operator. The reference overlay fallback
decodes only bounded rows for the requested original expert. For a full
archive, `iter_raw_tensor(name)` streams unchanged packed bytes without
decoding them; `read_raw_tensor` allocates one complete requested raw tensor
and is intended for small tensors. Full-model routing, graph execution,
KV/cache and GPU/Strata integration remain separate work.
