# TensorForge structural archive format (v1)

`tensorforge/archive.py` defines a versioned, architecture-independent container
for named tensors. It is a **structural converter and lazy tensor/linear
accessor only**. It does not infer or construct models, layer stacks, routers,
configs, or tokenizers, and it does not add architecture-specific runtime
support. `Archive.apply_linear` is a direct projection over stored matrices or
factors; wiring it into a model remains the caller's responsibility.

## Scope and safety

- Sources: a local single `.safetensors` file, or a local directory containing
  `model.safetensors.index.json` with a `weight_map`. No downloads, no pickle,
  no `torch.load`; only JSON and safetensors bytes are read.
- Source paths, index files, indexed shard parents, archive roots/manifests,
  payloads and output parents must not traverse symlinks or Windows reparse
  points. Copy or materialize a symlink-based checkpoint cache before packing.
- Output: a **new** directory. Existing output is never overwritten, and the
  input path must be separate from the output path (neither may contain the
  other). Payloads and the manifest are written into a sibling temporary
  directory and renamed into place only after complete success; any failure
  removes the temporary directory. Windows rename fails if the destination
  exists. On other platforms, concurrent creation of the target directory
  by another process is unsupported.
- Tied/identical logical tensor names are stored as **distinct** payloads. There
  is no deduplication, alias table, or tied-weight equivalence guarantee.
- `manifest.json` payload paths are restricted to `payloads/<safe-filename>`
  (ASCII alphanumeric plus `.`, `_`, `-`, with `.safetensors` suffix;
  no separators, `..`, absolute paths, drive letters, Windows reserved
  device names, or noncanonical spellings) and are verified to resolve inside
  the archive directory. Duplicate physical path spellings are rejected.
  The manifest version, byte counts, ownership, optional SHA-256 digests, and
  format-specific fields are validated on open. Treat the archive as immutable
  while in use; checks reject static traversal and ordinary payload changes,
  but a hostile filesystem racing validation and subsequent file opens is
  outside the supported threat model.

## Manifest (`manifest.json`, version 1)

```json
{
  "format": "tensorforge-archive",
  "version": 1,
  "source": {"kind": "safetensors-file"},
  "options": {"rank": 128, "group_size": 4, "quant_group_size": 64,
              "quantize": true, "compute_sha256": true, "rules": []},
  "payloads": [
    {"id": "p0000", "path": "payloads/p0000.safetensors",
     "representation": "packed_int4", "bytes": 42,
     "sha256": "<64 hex chars or null>", "tensors": ["layer.weight"]}
  ],
  "tensors": [
    {"name": "layer.weight", "shape": [8, 16], "dtype": "float32",
     "representation": "packed_int4", "payload": "p0000",
     "details": {"group_size": 64, "view_shape": [8, 16]}}
  ],
  "payload_bytes": 42,
  "manifest_bytes": 512,
  "serialized_bytes": 554
}
```

`payloads` is the ordered list of physical files; `tensors` lists logical
names in source order, each pointing at one payload id. `payload_bytes` is the
sum of actual payload file sizes (including safetensors headers, INT4 scales,
and padding), and `serialized_bytes = payload_bytes + manifest_bytes` is the
total serialized file bytes in the archive (filesystem allocation and directory
metadata are excluded). The root must contain exactly `manifest.json` and
`payloads/`, and the payload directory must contain exactly the listed files;
unlisted files and extra directories are rejected so that the byte total is
complete. The `sha256` field is mandatory for each payload: by default the
digest is computed, while `compute_sha256=False` / `--no-sha256` writes
an explicit null and disables checksum validation.

Representations:

| Representation | Payload format | `details` |
| --- | --- | --- |
| `raw` | safetensors tensor under its logical name, original dtype/shape | optional `raw_reason`, optional `view_shape` |
| `packed_int4` | `PackedInt4.save` (`tensorforge-int4-v1`) | `group_size`, `view_shape` |
| `shared_basis` | `SharedBasis.save` (`tensorforge-shared-basis-v1`) | `view_shape`, `rank`, `group_size`, `quantize`, `quant_group_size`, `actual_ranks` |

`view_shape` is the 2D `[out,in]` or 3D `[E,out,in]` layout used for
compression/projection; it equals `shape` unless an explicit reshape was
requested.

## Encoding policy

By default **all tensors are stored raw**. Compression requires an explicit
`Rule` (fullmatch regex on the logical name), via `pack(rules=[...])`,
`rank128(pattern, ...)`, or `int4(pattern, ...)`, or via the CLI `--int4`,
`--rank128`, and `--dims3` flags. Rules are tested in order; the first match
wins. Convenient defaults: `rank=128` for shared basis, `group_size=4` experts
per shared basis group, `quant_group_size=64` for INT4 groups; each rule can
override them, and `quantize=False` (CLI `--fp16-factors`) stores FP16 factors
instead of INT4.

Eligibility and raw fallback (recorded as `details.raw_reason`):

- Supported nonfloating tensors, scalars and zero-element tensors are always
  preserved raw. Unrecognized safetensors dtypes are rejected explicitly.
- Only 2D `[out,in]` and 3D `[E,out,in]` floating tensors are compressed; all
  other ranks remain raw (`unsupported_dims`).
- 3D `shared_basis` requires the user to declare `dims=3` (CLI `--dims3 REGEX`)
  to acknowledge explicit expert-stack semantics `[E,out,in]`; otherwise the
  tensor is preserved raw (`requires_explicit_dims3`). There is no inference of
  expert axes from arbitrary 3D weights.
- `quantize` on shared basis uses `factorize_group`, which clamps the requested
  rank to `min(rank, in, group_experts * out)`; the effective per-group ranks
  are recorded in `actual_ranks`.

Generic rank-2+ reshape: `pack(..., reshape={pattern: [E, out, in]})` (CLI
`--reshape REGEX=E,OUT,IN`) reshapes a selected tensor of rank >= 2 into an
explicit 3D view before `shared_basis` factorization. It is allowed only when
the element count is identical (`reshape_numel_mismatch` otherwise) and the
target has three positive dimensions. `read_tensor` restores the original
shape and dtype; `apply_linear` operates on the reshaped view. This is an
explicit view transformation, not a layout inference.

## Lazy access

```python
from tensorforge.archive import open_archive

with open_archive("my_archive") as arc:
    print(arc.payload_bytes, arc.serialized_bytes)
    w = arc.read_tensor("layer.weight")              # original shape/dtype
    y = arc.apply_linear("experts", x, expert_idx=2) # direct factor projection
```

Opening reads the manifest and validates payload sizes and optional digests
by reading file bytes. Payload tensors are loaded only on demand (no payload
cache). Each `read_tensor` / `apply_linear` rechecks its payload path, size,
and optional digest before loading; loaded shapes, codec parameters and raw
dtypes must agree with the manifest before reconstruction.

- `raw`: exact tensor copy; `apply_linear` uses the raw matrix.
- `packed_int4`: `PackedInt4.load` + `dequantize` cast to the original floating
  dtype; the reference `apply_linear` dequantizes an entire encoded bank
  before selecting the matrix. It is not a fused or per-expert INT4 kernel.
- `shared_basis`: `SharedBasis.load`; `apply_linear` calls `SharedBasis.apply`
  on the factors (no full expert weight materialization). `read_tensor`
  reconstructs an approximation in the original shape/dtype; for 3D banks it
  materializes every expert, so prefer `apply_linear` for execution.

`inspect_archive(path)` returns a JSON-serializable manifest summary without
loading payload tensors. The CLI provides `pack`, `inspect`, and `unpack`.

## Unpack limits

`unpack(archive, output.safetensors)` reconstructs **all** logical tensors into
a single new safetensors file outside the source archive, intended for small
fixtures only. It publishes the completed temporary file with an exclusive
same-volume hard link (requires filesystem support) and refuses to overwrite
existing files. It bounds the sum of output tensor bytes by
`max_unpack_bytes` (default 64 MiB). Peak process RAM during unpack can be
roughly 2-3x the reconstructed output size because factors and the assembled
tensor dictionary coexist; choose a small limit on memory-constrained hosts.
