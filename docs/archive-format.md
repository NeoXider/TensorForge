# TensorForge structural archive format (v1, v2, v3 and v4)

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

## Manifest (`manifest.json`)

Archives using only raw, INT4 and shared-basis rules retain the original
version 1 layout. An archive requested with an input-side vector codebook or
hybrid rule uses version 2, including archives whose new rules select only
raw fallbacks. Any output-oriented rule selects version 3, including raw-only
fallbacks from that rule. An indexed-scale opt-in on any vector-codebook or
hybrid rule selects version 4, including ordinary or raw-only fallbacks.
Readers accept all four versions and validate the
representation allowlist for each version, including rule metadata on
raw-only archives. Version 3 supports mixed output-oriented and existing
representations. Version 4 adds the exact indexed FP16 scale payloads below.
Earlier readers reject archive versions they do not support. The historical
`FORMAT_VERSION` constant continues to denote version 2.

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
| `vector_codebook` (v2) | `VectorCodebook.save` (`tensorforge-vector-codebook-v1`) | `view_shape`, `block_size`, `scale_group_size`, `codebook_size`, `stages` |
| `quantized_correction` (v2) | `QuantizedCorrection.save` (`tensorforge-quantized-correction-v1`) | vector codebook and shared-basis fields, plus `order`; `quantize` is true |
| `output_shared_basis` (v3) | `OutputSharedBasis.save` (`tensorforge-output-shared-basis-v1`) | shared-basis fields, `orientation="output"`, `stored_nbytes` |
| `output_quantized_correction` (v3) | `OutputQuantizedCorrection.save` (`tensorforge-output-vq-correction-v1`) | vector codebook and shared-basis fields, `orientation="output"`, `order="base-first"`, `stored_nbytes`, `base_nbytes`, `correction_nbytes`; `quantize` is true |
| `indexed_scale_vector_codebook` (v4) | `IndexedScaleVectorCodebook.save` (`tensorforge-indexed-scale-vector-codebook-v1`) | vector fields, `scale_bits`, `scale_table_count`, `scale_table_nbytes`, `scale_index_nbytes`, `stored_nbytes` |
| `indexed_scale_correction` (v4) | `IndexedScaleCorrection.save` (`tensorforge-indexed-scale-correction-v1`) | indexed vector fields, shared-basis fields, `orientation="input"`, `order`, `base_nbytes`, `correction_nbytes`; `quantize` is true |
| `output_indexed_scale_correction` (v4) | `IndexedScaleCorrection.save` (`tensorforge-indexed-scale-correction-v1`) | same hybrid fields, `orientation="output"`, `order="base-first"`; `quantize` is true |

`view_shape` is the 2D `[out,in]` or 3D `[E,out,in]` layout used for
compression/projection; it equals `shape` unless an explicit reshape was
requested. Version 3 output codecs and version 4 indexed-scale codecs record actual stored tensor payload bytes
separately from file bytes. The hybrid records both component sizes. The
reader validates expected bytes from the stored factor and VQ geometry, then
checks decoded codec metadata and actual packed bytes on lazy access.

## Encoding policy

By default **all tensors are stored raw**. Compression requires an explicit
`Rule` (fullmatch regex on the logical name), via `pack(rules=[...])`,
`rank128(pattern, ...)`, `int4(pattern, ...)`, `vector_codebook(pattern, ...)`,
`quantized_correction(pattern, ...)`, `output_rank128(pattern, ...)`, or
`output_quantized_correction(pattern, ...)`. CLI selection uses `--int4`,
`--rank128`, `--vector-codebook`, `--quantized-correction`,
`--output-rank128`, `--output-quantized-correction`, and `--dims3`.
Rules are tested in order; the first match
wins. Convenient defaults: `rank=128` for shared basis, `group_size=4` experts
per shared basis group, `quant_group_size=64` for INT4 groups; each rule can
override them, and `quantize=False` (CLI `--fp16-factors`) stores FP16 factors
instead of INT4.

Eligibility and raw fallback (recorded as `details.raw_reason`):

- Supported nonfloating tensors, scalars and zero-element tensors are always
  preserved raw. Unrecognized safetensors dtypes are rejected explicitly.
- Only 2D `[out,in]` and 3D `[E,out,in]` floating tensors are compressed; all
  other ranks remain raw (`unsupported_dims`).
- 3D input/output shared-basis, vector-codebook and hybrid rules require the user to
  declare `dims=3` (CLI `--dims3 REGEX` using the same regex as the selection)
  to acknowledge explicit expert-stack semantics `[E,out,in]`; otherwise the
  tensor is preserved raw (`requires_explicit_dims3`). There is no inference of
  expert axes from arbitrary 3D weights.
- `quantize` on shared basis uses `factorize_group`, which clamps the requested
  rank to `min(rank, in, group_experts * out)`; the effective per-group ranks
  are recorded in `actual_ranks`. The hybrid uses the same rank layout with
  packed INT4 correction factors.
- Output-side v3 bases store shared U `[out,rank]` and private C `[rank,in]`
  directly in their deployed orientation. Rank clamps to
  `min(rank, out, group_experts * in)`. The output hybrid fits VQ on original
  weights and output-side factors on its actual decoded residual. Output
  shared bases support FP16 or INT4; output hybrids use INT4 factors.

New vector-codebook rules default to block size 8, scale-group size 64,
256 entries, one quantization stage, seed 0, 4096 sampled blocks, six
Lloyd iterations and 4096-block fitting/assignment chunks. Override these
through the rule or the corresponding CLI options. Inputs with partial
blocks or scale groups retain their exact logical shape. The hybrid defaults
to `order="base-first"` (fit VQ on original weights then shared factors on
its actual decoded residual); `order="factor-first"` reverses the fitting
order. Archive conversion uses weight-space fitting only and needs no
activation calibration data. The hybrid always stores INT4 factors; the
`--fp16-factors` option applies to both nonhybrid shared-basis orientations.
Fit options are recorded in v2/v3/v4 rule metadata, and the actual stored
geometry is recorded in each payload's `details`.

### Exact scale indexing (v4)

Set `index_scales=True` on `vector_codebook`, `quantized_correction` or
`output_quantized_correction` rules, or use `--index-scales` on the CLI
alongside a selected vector or hybrid rule. The ordinary codec is fitted
first. The exact FP16 bit patterns of its VQ scales are then collected into
a unique dictionary and their indices packed with canonical width
`(unique_count - 1).bit_length()`. For `N` scale groups, scale storage costs
`2 * unique_count + ceil(N * scale_bits / 8)` bytes. If this cost is at
least `2 * N`, the ordinary fitted representation is retained. The original
codewords, code indices, factor values, factor orientation and decoded
scale bit patterns remain identical. A successful indexed payload therefore
uses strictly fewer tensor storage bytes for the same projections; file
headers can make the measured serialized-size difference smaller.

```python
pack("weights.safetensors", "indexed", rules=[
    vector_codebook(r"projection\.weight", block_size=8, index_scales=True),
    output_quantized_correction(r"experts\.gate_up_proj", dims=3, rank=128,
                                block_size=8, index_scales=True),
])
```

The v4 CLI option applies to all selected vector or hybrid rules:

```text
python -m tensorforge.archive pack weights.safetensors indexed --output-quantized-correction "experts\.gate_up_proj" --dims3 "experts\.gate_up_proj" --block-size 8 --index-scales
```

Version 4 records `index_scales` explicitly on every rule and uses the
first matching rule for validation. The new payload representations require
an applicable opt-in rule; direct selection of those payload names is not
a supported rule. If a fit falls back to raw or to the ordinary VQ/hybrid
payload, the archive still records the opt-in in version 4. Strict manifest
checks derive the dictionary and packed-index bytes from logical geometry
and verify actual component storage sizes against the file sizes. Lazy
payload loading checks the representation, geometry, scale dictionary and
component metadata against the manifest.

```python
from tensorforge.archive import pack, vector_codebook, quantized_correction

pack("weights.safetensors", "compressed", rules=[
    vector_codebook(r"projection\.weight", block_size=8, codebook_size=128),
    quantized_correction(r"experts\.down_proj", dims=3, rank=128,
                         group_size=4, codebook_size=128, order="base-first"),
])
```

Equivalent CLI selection for the hybrid expert bank (one command):

```text
python -m tensorforge.archive pack weights.safetensors compressed --quantized-correction "experts\.down_proj" --dims3 "experts\.down_proj" --rank 128 --group-size 4 --block-size 8 --scale-group-size 64 --codebook-size 128 --stages 1 --correction-order base-first
```

Output-side archive conversion uses the streamed weight-space fitter on the
explicit tensor view. The randomized sketch uses oversample 32, one power
iteration, seed 0, and 128-row source chunks by default. These settings are
recorded in each output rule. The existing per-tensor archive source loads
the current weight tensor before constructing its row source; v3 does not
introduce a full-model runtime. Output-oriented compression is experimental,
and its model quality depends on the selected weights and calibration method.

```python
from tensorforge.archive import pack, output_rank128, output_quantized_correction

pack("weights.safetensors", "output_compressed", rules=[
    output_rank128(r"projection\.weight", rank=128, group_size=4),
    output_quantized_correction(r"experts\.gate_up_proj", dims=3,
                                rank=128, group_size=16, block_size=8),
])
```

```text
python -m tensorforge.archive pack weights.safetensors output_compressed --output-quantized-correction "experts\.gate_up_proj" --dims3 "experts\.gate_up_proj" --rank 128 --group-size 16 --block-size 8 --output-oversample 32 --output-power-iterations 1 --output-row-chunk 128
```

Additional fit controls are `--vq-seed`, `--vq-sample-size`,
`--vq-iterations` and `--vq-chunk-size`. The seed also controls the output
basis sketch. Output hybrids always use base-first fitting; the original
`--correction-order` controls the input-side hybrid. A standalone `--dims3 REGEX` retains
the original meaning of selecting a 3D shared-basis rule. The CLI orders
INT4, input shared-basis, vector-codebook, input hybrid, output shared-basis and output hybrid rules before standalone
`--dims3` rules; API rules are evaluated in supplied order.

Generic rank-2+ reshape: the global `pack(..., reshape={pattern: shape})`
mapping (CLI `--reshape REGEX=OUT,IN` or `--reshape REGEX=E,OUT,IN`) supports
explicit 2D and 3D views before encoding a selected tensor of rank >= 2.
The dimensions must be positive and the element count must match
(`reshape_numel_mismatch` otherwise). Other requested ranks preserve the
original raw tensor (`unsupported_dims`). A per-rule `reshape` specifies an
explicit 3D `[E,out,in]` expert view. Expert-aware codecs also require
`dims=3` for any 3D view. `read_tensor` restores the original shape and dtype;
`apply_linear` operates on the reshaped view. The mapping explicitly
specifies the layout.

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
- `vector_codebook`: loads the packed codebooks, indices and scales lazily.
  `apply_linear` calls `VectorCodebook.apply`, decoding only selected expert
  output-row tiles in the reference implementation.
- `quantized_correction`: lazily loads both namespaced components and checks
  their actual shapes, rank, group settings, vector geometry and fitting order
  against the manifest. `apply_linear` adds the selected vector projection
  and direct shared-factor projection. `read_tensor` reconstructs all experts.
- `output_shared_basis`: loads the separate output-side format and executes
  `x @ C.T @ U.T` for a selected expert via the actual deployed factors.
- `output_quantized_correction`: loads namespaced VQ and output factors,
  validates geometry and component bytes, and adds their direct selected
  projections. `read_tensor` can reconstruct the full logical weight bank.
- `indexed_scale_vector_codebook`: uses the actual indexed FP16 scale
  dictionary and selected output-row tiles for lazy vector projection.
- `indexed_scale_correction` and `output_indexed_scale_correction`: load
  the indexed VQ component and unchanged input/output factors, then apply
  both selected projections directly. `read_tensor` can reconstruct the
  full logical weight bank.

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
