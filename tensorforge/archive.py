"""Architecture-independent, versioned structural neural weight archive.

This module stores a named set of tensors from local safetensors files with a
versioned JSON manifest and per-tensor payload files. It is a *structural*
container and tensor accessor only: it does not infer, download, construct, or
execute architecture-specific models (no config.json, no layers, no router).
``Archive.apply_linear`` is a direct matrix/expert projection over lazy-loaded
factors, not a model runtime.

Representations:
  * ``raw``: exact original tensor bytes/dtype/shape.
  * ``packed_int4``: :class:`tensorforge.codec.PackedInt4` payload.
  * ``shared_basis``: :class:`tensorforge.codec.SharedBasis` payload.
  * ``vector_codebook``: full-rank shared vector dictionary payload.
  * ``quantized_correction``: vector dictionary plus shared-rank correction.

Only JSON and safetensors are read/written; pickle and ``torch.load`` are never
used. Tied/identical logical tensor names are stored as separate payloads with
no deduplication or alias guarantee.

CLI: ``python -m tensorforge.archive pack|inspect|unpack ...``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

from .codec import PackedInt4, SharedBasis, factorize_group, pack_int4
from .quantized_correction import QuantizedCorrection, fit_quantized_correction
from .vector_codebook import VectorCodebook, pack_vector_codebook

FORMAT_NAME = "tensorforge-archive"
LEGACY_FORMAT_VERSION = 1
FORMAT_VERSION = 2
MANIFEST_NAME = "manifest.json"
PAYLOADS_DIR = "payloads"
LEGACY_REPRESENTATIONS = ("raw", "packed_int4", "shared_basis")
VECTOR_REPRESENTATIONS = ("vector_codebook", "quantized_correction")
REPRESENTATIONS = (*LEGACY_REPRESENTATIONS, *VECTOR_REPRESENTATIONS)
DEFAULT_RANK = 128
DEFAULT_GROUP_SIZE = 4
DEFAULT_QUANT_GROUP_SIZE = 64
DEFAULT_BLOCK_SIZE = 8
DEFAULT_SCALE_GROUP_SIZE = 64
DEFAULT_CODEBOOK_SIZE = 256
DEFAULT_STAGES = 1
DEFAULT_VQ_SEED = 0
DEFAULT_VQ_SAMPLE_SIZE = 4096
DEFAULT_VQ_ITERATIONS = 6
DEFAULT_VQ_CHUNK_SIZE = 4096
DEFAULT_VQ_ORDER = "base-first"
DEFAULT_UNPACK_BYTES = 64 * 1024 * 1024  # small fixtures only
_SAFE_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_DTYPES: dict[str, torch.dtype] = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_DTYPE_NAMES = {dtype: name for name, dtype in _DTYPES.items()}
# safetensors slice dtype codes (as returned by get_slice().get_dtype()).
_SAFE_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


class ArchiveError(ValueError):
    """Invalid archive manifest, payload, or encoding request."""


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ArchiveError(f"{name} must be a positive integer")
    return value


def _bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ArchiveError(f"{name} must be a boolean")
    return value


def _validate_vector_geometry(block_size: object, scale_group_size: object,
                              codebook_size: object, stages: object) -> None:
    for value, name in ((block_size, "block_size"), (scale_group_size, "scale_group_size"),
                        (codebook_size, "codebook_size"), (stages, "stages")):
        _positive_int(value, name)
    if codebook_size > 256 or stages not in (1, 2):
        raise ArchiveError("vector codebook supports K <= 256 and one or two stages")


def _shape(value: object, name: str = "shape") -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ArchiveError(f"{name} must be a non-empty list of dimensions")
    out = tuple(_positive_int(dim, f"{name} dimension") for dim in value)
    return out


def _tensor_shape(value: object) -> tuple[int, ...]:
    """Raw safetensors may legitimately contain scalars and empty tensors."""
    if not isinstance(value, (list, tuple)) or any(
        type(dim) is not int or dim < 0 for dim in value
    ):
        raise ArchiveError("tensor shape must contain non-negative integers")
    return tuple(value)


def _dtype_name(dtype: torch.dtype) -> str:
    try:
        return _DTYPE_NAMES[dtype]
    except KeyError as exc:
        raise ArchiveError(f"unsupported safetensors dtype: {dtype}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ArchiveError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_reparse(path: Path) -> bool:
    """Detect symlinks and Windows junctions/reparse points without following them."""
    if path.is_symlink():
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(os.stat_result, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _reject_reparse_chain(path: Path, label: str) -> None:
    """Check lexical components before resolution can erase link evidence."""
    absolute = path.absolute()
    if any(_is_reparse(part) for part in (absolute, *absolute.parents)):
        raise ArchiveError(f"{label} must not traverse a symlink or junction: {path}")


def _new_output(path: Path) -> None:
    if path.exists() or _is_reparse(path):
        raise FileExistsError(f"output already exists: {path}")
    _reject_reparse_chain(path.parent, "output parent")


def _safe_component(name: str) -> bool:
    # Avoid Windows device names (even with extensions), alternate streams,
    # dot aliases, and trailing dots that Windows normalizes away.
    stem = name.split(".", 1)[0].upper()
    return (
        bool(_SAFE_FILE.fullmatch(name))
        and not name.endswith(".")
        and stem not in {"CON", "PRN", "AUX", "NUL"}
        and re.fullmatch(r"(?:COM|LPT)[1-9]", stem) is None
    )


def _resolve_within(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved = target.resolve()
    try:
        resolved.relative_to(resolved_base)
    except ValueError as exc:
        raise ArchiveError(f"path escapes {resolved_base}: {target}") from exc
    return resolved


def _safe_payload_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel:
        raise ArchiveError(f"unsafe payload path: {rel!r}")
    posix = PurePosixPath(rel)
    if (posix.is_absolute() or len(posix.parts) != 2 or posix.parts[0] != PAYLOADS_DIR
            or posix.as_posix() != rel):
        raise ArchiveError(f"payload path must be '{PAYLOADS_DIR}/<file>': {rel!r}")
    if not _safe_component(posix.parts[1]) or posix.suffix != ".safetensors":
        raise ArchiveError(f"unsafe payload filename: {rel!r}")
    base = root / PAYLOADS_DIR
    if _is_reparse(base):
        raise ArchiveError("payloads directory must not be a symlink or junction")
    lexical = base / posix.parts[1]
    if _is_reparse(lexical):
        raise ArchiveError(f"payload path escapes archive or is a symlink or junction: {rel!r}")
    path = _resolve_within(root, lexical)
    if path.parent != base:
        raise ArchiveError(f"payload path escapes archive: {rel!r}")
    return path


def _safe_index_filename(name: object) -> str:
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ArchiveError(f"unsafe index filename: {name!r}")
    parts = PurePosixPath(name).parts
    posix = PurePosixPath(name)
    if (posix.is_absolute() or posix.as_posix() != name or posix.suffix != ".safetensors"
            or any(not _safe_component(p) for p in parts)):
        raise ArchiveError(f"unsafe index filename: {name!r}")
    return name


@dataclass(frozen=True)
class Rule:
    """Explicit regex selection of tensors to compress.

    Rules are tested in order with ``re.fullmatch`` on the logical tensor name;
    the first match wins. A selected tensor that is nonfloating or has
    unsupported dimensions is preserved raw (with ``raw_reason`` recorded).
    """

    pattern: str
    representation: str
    rank: int = DEFAULT_RANK
    group_size: int = DEFAULT_GROUP_SIZE
    quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE
    quantize: bool = True
    dims: int | None = None
    reshape: tuple[int, ...] | None = None
    block_size: int = DEFAULT_BLOCK_SIZE
    scale_group_size: int = DEFAULT_SCALE_GROUP_SIZE
    codebook_size: int = DEFAULT_CODEBOOK_SIZE
    stages: int = DEFAULT_STAGES
    seed: int = DEFAULT_VQ_SEED
    sample_size: int = DEFAULT_VQ_SAMPLE_SIZE
    iterations: int = DEFAULT_VQ_ITERATIONS
    chunk_size: int = DEFAULT_VQ_CHUNK_SIZE
    order: str = DEFAULT_VQ_ORDER

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str) or not self.pattern:
            raise ArchiveError("rule pattern must be a non-empty regex string")
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ArchiveError(f"invalid rule regex: {exc}") from exc
        if self.representation not in REPRESENTATIONS[1:]:
            raise ArchiveError(f"invalid rule representation: {self.representation!r}")
        _positive_int(self.rank, "rank")
        _positive_int(self.group_size, "group_size")
        _positive_int(self.quant_group_size, "quant_group_size")
        _bool(self.quantize, "quantize")
        if self.dims is not None and (type(self.dims) is not int or self.dims not in (2, 3)):
            raise ArchiveError("rule dims must be 2 or 3")
        if self.reshape is not None and len(_shape(self.reshape, "reshape")) != 3:
            raise ArchiveError("reshape must be a 3D [experts,out,in] shape")
        if self.representation in VECTOR_REPRESENTATIONS:
            _validate_vector_geometry(self.block_size, self.scale_group_size, self.codebook_size, self.stages)
            if type(self.seed) is not int:
                raise ArchiveError("vector seed must be an integer")
            for value, name in ((self.sample_size, "sample_size"), (self.iterations, "iterations"),
                                (self.chunk_size, "chunk_size")):
                _positive_int(value, name)
        if self.representation == "quantized_correction":
            if self.order not in ("base-first", "factor-first"):
                raise ArchiveError("quantized correction order must be base-first or factor-first")
            if not self.quantize:
                raise ArchiveError("quantized correction uses packed INT4 factors")

    def matches(self, name: str) -> bool:
        return re.fullmatch(self.pattern, name) is not None

    def resolved(self, *, rank: int, group_size: int, quant_group_size: int,
                 quantize: bool) -> Rule:
        return replace(
            self,
            rank=rank if self.rank == DEFAULT_RANK else self.rank,
            group_size=group_size if self.group_size == DEFAULT_GROUP_SIZE else self.group_size,
            quant_group_size=(
                quant_group_size if self.quant_group_size == DEFAULT_QUANT_GROUP_SIZE
                else self.quant_group_size
            ),
            quantize=self.quantize if self.representation in VECTOR_REPRESENTATIONS else quantize and self.quantize,
        )


def rank128(pattern: str, *, group_size: int = DEFAULT_GROUP_SIZE,
            quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE,
            quantize: bool = True, dims: int | None = None,
            reshape: tuple[int, ...] | None = None) -> Rule:
    """Convenience rule: rank-128 (clamped) shared-basis factorization."""
    return Rule(pattern, "shared_basis", rank=DEFAULT_RANK, group_size=group_size,
                quant_group_size=quant_group_size, quantize=quantize, dims=dims,
                reshape=reshape)


def int4(pattern: str, *, quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE) -> Rule:
    """Convenience rule: groupwise packed INT4."""
    return Rule(pattern, "packed_int4", quant_group_size=quant_group_size)


def vector_codebook(pattern: str, *, block_size: int = DEFAULT_BLOCK_SIZE,
                    scale_group_size: int = DEFAULT_SCALE_GROUP_SIZE,
                    codebook_size: int = DEFAULT_CODEBOOK_SIZE, stages: int = DEFAULT_STAGES,
                    seed: int = DEFAULT_VQ_SEED, sample_size: int = DEFAULT_VQ_SAMPLE_SIZE,
                    iterations: int = DEFAULT_VQ_ITERATIONS, chunk_size: int = DEFAULT_VQ_CHUNK_SIZE,
                    dims: int | None = None, reshape: tuple[int, ...] | None = None) -> Rule:
    """Explicit full-rank vector codebook rule."""
    return Rule(pattern, "vector_codebook", dims=dims, reshape=reshape, block_size=block_size,
                scale_group_size=scale_group_size, codebook_size=codebook_size, stages=stages,
                seed=seed, sample_size=sample_size, iterations=iterations, chunk_size=chunk_size)


def quantized_correction(pattern: str, *, rank: int = DEFAULT_RANK,
                         group_size: int = DEFAULT_GROUP_SIZE, quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE,
                         order: str = DEFAULT_VQ_ORDER, block_size: int = DEFAULT_BLOCK_SIZE,
                         scale_group_size: int = DEFAULT_SCALE_GROUP_SIZE,
                         codebook_size: int = DEFAULT_CODEBOOK_SIZE, stages: int = DEFAULT_STAGES,
                         seed: int = DEFAULT_VQ_SEED, sample_size: int = DEFAULT_VQ_SAMPLE_SIZE,
                         iterations: int = DEFAULT_VQ_ITERATIONS, chunk_size: int = DEFAULT_VQ_CHUNK_SIZE,
                         dims: int | None = None, reshape: tuple[int, ...] | None = None) -> Rule:
    """Full-rank VQ plus weight-space shared factors; no calibration required."""
    return Rule(pattern, "quantized_correction", rank=rank, group_size=group_size,
                quant_group_size=quant_group_size, order=order, dims=dims, reshape=reshape,
                block_size=block_size, scale_group_size=scale_group_size, codebook_size=codebook_size,
                stages=stages, seed=seed, sample_size=sample_size, iterations=iterations, chunk_size=chunk_size)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    representation: str
    payload: str
    details: Mapping[str, object]


class _Source:
    """Lazy reader over a single safetensors file or an indexed directory."""

    def __init__(self, path: Path) -> None:
        from safetensors import safe_open

        _reject_reparse_chain(path, "source path")
        self.path = path
        self._closed = False
        self._handles: dict[str, object] = {}
        self._names: list[str] = []
        self._index: Mapping[str, str] | None = None
        if path.is_dir():
            index_path = path / "model.safetensors.index.json"
            _reject_reparse_chain(index_path, "source index")
            if not index_path.is_file():
                raise ArchiveError(
                    "directory source requires model.safetensors.index.json "
                    "(single-file sources are supported directly)"
                )
            index = json.loads(index_path.read_text(encoding="utf-8"),
                               object_pairs_hook=_strict_pairs)
            if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
                raise ArchiveError("invalid safetensors index: missing weight_map")
            self._index = dict(index["weight_map"])
            for name, filename in self._index.items():
                if not isinstance(name, str) or not name:
                    raise ArchiveError("invalid tensor name in index")
                _safe_index_filename(filename)
                shard = _resolve_within(path, path / filename)
                _reject_reparse_chain(path / filename, "source shard")
                if not shard.is_file():
                    raise ArchiveError(f"indexed file missing: {filename}")
                self._names.append(name)
        elif path.is_file() and path.suffix == ".safetensors":
            self._handles[""] = safe_open(str(path), framework="pt", device="cpu")
            self._names = list(self._handles[""].keys())  # type: ignore[attr-defined]
        else:
            raise ArchiveError(f"source does not exist: {path}")

    def names(self) -> list[str]:
        return list(self._names)

    def _handle_for(self, name: str) -> object:
        from safetensors import safe_open

        key = "" if self._index is None else self._index[name]
        if key not in self._handles:
            path = self.path / key
            _resolve_within(self.path, path)
            _reject_reparse_chain(path, "source shard")
            self._handles[key] = safe_open(str(path), framework="pt", device="cpu")
        return self._handles[key]

    def metadata(self, name: str) -> tuple[tuple[int, ...], torch.dtype]:
        handle = self._handle_for(name)
        shape = tuple(handle.get_slice(name).get_shape())  # type: ignore[attr-defined]
        code = str(handle.get_slice(name).get_dtype())  # type: ignore[attr-defined]
        if code not in _SAFE_DTYPES:
            raise ArchiveError(f"unsupported dtype in source: {code}")
        return shape, _SAFE_DTYPES[code]

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._handle_for(name).get_tensor(name)  # type: ignore[attr-defined]

    def close(self) -> None:
        if not self._closed:
            for handle in self._handles.values():
                close = getattr(handle, "__exit__", None)
                if close is not None:
                    close(None, None, None)
            self._handles.clear()
            self._closed = True

    def __enter__(self) -> _Source:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _select_rule(name: str, rules: Sequence[Rule]) -> Rule | None:
    for rule in rules:
        if rule.matches(name):
            return rule
    return None


def _vector_options(rule: Rule) -> dict[str, int]:
    keys = ("block_size", "scale_group_size", "codebook_size", "stages",
            "seed", "sample_size", "iterations", "chunk_size")
    return {key: getattr(rule, key) for key in keys}


def _shared_details(shared: SharedBasis) -> dict[str, object]:
    return {"rank": shared.rank, "group_size": shared.group_size, "quantize": shared.quantize,
            "quant_group_size": shared.quant_group_size, "actual_ranks": list(shared.ranks)}


def _vector_details(vector: VectorCodebook) -> dict[str, object]:
    return {"block_size": vector.block_size, "scale_group_size": vector.scale_group_size,
            "codebook_size": vector.codebook_size, "stages": vector.stages}


def _rule_record(rule: Rule) -> dict[str, object]:
    record = {"pattern": rule.pattern, "representation": rule.representation,
              "rank": rule.rank, "group_size": rule.group_size,
              "quant_group_size": rule.quant_group_size, "quantize": rule.quantize,
              "dims": rule.dims, "reshape": list(rule.reshape) if rule.reshape else None}
    if rule.representation in VECTOR_REPRESENTATIONS:
        record.update(_vector_options(rule))
    if rule.representation == "quantized_correction":
        record["order"] = rule.order
    return record


def _encode_tensor(
    tensor: torch.Tensor, rule: Rule | None, name: str,
    reshape: Mapping[str, Sequence[int]] | None = None,
) -> tuple[str, object, Mapping[str, object]]:
    """Return representation, saved object, and format-specific manifest details."""
    if rule is None:
        return "raw", tensor, {}
    requested_reshape = rule.reshape or (reshape or {}).get(name) or (reshape or {}).get(rule.pattern)
    view_shape = tuple(requested_reshape) if requested_reshape is not None else tuple(tensor.shape)
    if not tensor.is_floating_point():
        return "raw", tensor, {"raw_reason": "nonfloating"}
    if requested_reshape is not None and tensor.numel() != math.prod(view_shape):
        return "raw", tensor, {"raw_reason": "reshape_numel_mismatch"}
    if len(view_shape) not in (2, 3) or tensor.ndim < 2 or tensor.numel() == 0:
        return "raw", tensor, {"raw_reason": "unsupported_dims"}
    if rule.dims is not None and len(view_shape) != rule.dims:
        return "raw", tensor, {"raw_reason": "dims_mismatch"}
    if rule.representation == "packed_int4":
        packed = pack_int4(tensor.detach().reshape(view_shape), rule.quant_group_size)
        return "packed_int4", packed, {
            "group_size": rule.quant_group_size, "view_shape": list(view_shape),
        }
    # Each expert-aware codec requires an explicit 3D expert-stack declaration.
    if len(view_shape) == 3 and rule.dims != 3:
        return "raw", tensor, {"raw_reason": "requires_explicit_dims3"}
    weights = tensor.detach().reshape(view_shape)
    if rule.representation == "vector_codebook":
        vector = pack_vector_codebook(weights, **_vector_options(rule))
        return "vector_codebook", vector, {"view_shape": list(view_shape), **_vector_details(vector)}
    if rule.representation == "quantized_correction":
        hybrid = fit_quantized_correction(weights, rank=rule.rank, group_size=rule.group_size,
                                          quant_group_size=rule.quant_group_size, order=rule.order,
                                          **_vector_options(rule))
        return "quantized_correction", hybrid, {
            "view_shape": list(view_shape), **_vector_details(hybrid.base),
            **_shared_details(hybrid.correction), "order": hybrid.order,
        }
    shared = factorize_group(
        weights,
        rank=rule.rank,
        group_size=rule.group_size,
        quantize=rule.quantize,
        quant_group_size=rule.quant_group_size,
    )
    return "shared_basis", shared, {
        "view_shape": list(view_shape), **_shared_details(shared),
    }


def _separate_paths(source: Path, output: Path) -> None:
    src = source.resolve()
    dst = output.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ArchiveError("input and output paths must be separate")


def pack(
    source: str | PathLike[str],
    output: str | PathLike[str],
    *,
    rules: Sequence[Rule] = (),
    rank: int = DEFAULT_RANK,
    group_size: int = DEFAULT_GROUP_SIZE,
    quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE,
    quantize: bool = True,
    compute_sha256: bool = True,
    reshape: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, object]:
    """Encode local safetensors into a new archive directory atomically.

    By default all tensors are preserved raw. Compression happens only for
    names matching an explicit :class:`Rule`; unsupported/nonfloating tensors
    remain raw. ``output`` must not exist. ``reshape`` maps a name or pattern
    to an explicit 2D or 3D view with identical element count.
    Returns the manifest dictionary.
    """
    src_path = Path(source)
    out_path = Path(output)
    _reject_reparse_chain(src_path, "source path")
    _separate_paths(src_path, out_path)
    _new_output(out_path)
    # Resolve once so subsequent writes cannot accidentally target a relative
    # spelling different from the one checked above.
    src_path, out_path = src_path.resolve(), out_path.resolve()
    _positive_int(rank, "rank")
    _positive_int(group_size, "group_size")
    _positive_int(quant_group_size, "quant_group_size")
    _bool(quantize, "quantize")
    _bool(compute_sha256, "compute_sha256")
    resolved_rules = tuple(
        rule.resolved(rank=rank, group_size=group_size,
                      quant_group_size=quant_group_size, quantize=quantize)
        for rule in rules
    )
    for rule in resolved_rules:
        if rule.reshape is not None:
            _shape(rule.reshape, "reshape")
    if reshape:
        for key, dims in reshape.items():
            if not isinstance(key, str) or not key:
                raise ArchiveError("reshape keys must be non-empty names or patterns")
            _shape(dims, "reshape")

    parent = out_path.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tensorforge-pack-", dir=parent))
    try:
        (tmp / PAYLOADS_DIR).mkdir()
        with _Source(src_path) as src:
            names = src.names()
            if len(set(names)) != len(names):
                raise ArchiveError("duplicate tensor names in source")
            tensor_records: list[dict[str, object]] = []
            payload_records: list[dict[str, object]] = []
            payload_bytes = 0
            for idx, name in enumerate(names):
                shape, dtype = src.metadata(name)
                rule = _select_rule(name, resolved_rules)
                # Load data only for the current tensor (one at a time).
                tensor = src.get_tensor(name)
                representation, obj, details = _encode_tensor(tensor, rule, name, reshape)
                payload_id = f"p{idx:04d}"
                rel = f"{PAYLOADS_DIR}/{payload_id}.safetensors"
                dest = _safe_payload_path(tmp, rel)
                if representation == "raw":
                    from safetensors.torch import save_file

                    save_file({name: obj.detach().cpu().contiguous()}, str(dest))
                else:
                    obj.save(dest)
                size = dest.stat().st_size
                payload_bytes += size
                record: dict[str, object] = {
                    "id": payload_id,
                    "path": rel,
                    "representation": representation,
                    "bytes": size,
                    "sha256": _sha256(dest) if compute_sha256 else None,
                    "tensors": [name],
                }
                payload_records.append(record)
                tensor_records.append({
                    "name": name,
                    "shape": list(shape),
                    "dtype": _dtype_name(dtype),
                    "representation": representation,
                    "payload": payload_id,
                    "details": details,
                })
        manifest = {
            "format": FORMAT_NAME,
            "version": (FORMAT_VERSION if any(r.representation in VECTOR_REPRESENTATIONS for r in resolved_rules)
                        else LEGACY_FORMAT_VERSION),
            "source": {"kind": "indexed-dir" if src_path.is_dir() else "safetensors-file"},
            "options": {
                "rank": rank,
                "group_size": group_size,
                "quant_group_size": quant_group_size,
                "quantize": quantize,
                "compute_sha256": compute_sha256,
                "rules": [_rule_record(r) for r in resolved_rules],
            },
            "payloads": payload_records,
            "tensors": tensor_records,
            "payload_bytes": payload_bytes,
        }
        manifest["manifest_bytes"] = 0
        manifest["serialized_bytes"] = payload_bytes
        for _ in range(8):
            text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
            size = len(text.encode("utf-8"))
            total = payload_bytes + size
            if manifest["manifest_bytes"] == size and manifest["serialized_bytes"] == total:
                break
            manifest["manifest_bytes"] = size
            manifest["serialized_bytes"] = total
        else:
            raise ArchiveError("manifest byte accounting did not converge")
        (tmp / MANIFEST_NAME).write_bytes(text.encode("utf-8"))
        _new_output(out_path)
        os.rename(tmp, out_path)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _validate_manifest(root: Path) -> tuple[dict[str, object], dict[str, TensorInfo], dict[str, dict]]:
    manifest_path = root / MANIFEST_NAME
    _reject_reparse_chain(manifest_path, "archive manifest")
    if not manifest_path.is_file():
        raise ArchiveError(f"missing {MANIFEST_NAME}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"),
                          object_pairs_hook=_strict_pairs)
    if not isinstance(manifest, dict):
        raise ArchiveError("manifest must be a JSON object")
    if manifest.get("format") != FORMAT_NAME:
        raise ArchiveError("not a TensorForge archive (wrong format)")
    version = manifest.get("version")
    if type(version) is not int or version not in (LEGACY_FORMAT_VERSION, FORMAT_VERSION):
        raise ArchiveError(f"unsupported archive version: {version!r}")
    allowed_representations = LEGACY_REPRESENTATIONS if version == LEGACY_FORMAT_VERSION else REPRESENTATIONS
    payloads = manifest.get("payloads")
    tensors = manifest.get("tensors")
    if not isinstance(payloads, list) or not isinstance(tensors, list):
        raise ArchiveError("manifest requires 'payloads' and 'tensors' lists")
    payload_dir = root / PAYLOADS_DIR
    if _is_reparse(payload_dir):
        raise ArchiveError("payloads directory must not be a symlink or junction")
    if not payload_dir.is_dir():
        raise ArchiveError("archive payloads directory missing")
    if {entry.name for entry in root.iterdir()} != {MANIFEST_NAME, PAYLOADS_DIR}:
        raise ArchiveError("archive contains unexpected root files or directories")
    manifest_size = manifest_path.stat().st_size
    if type(manifest.get("payload_bytes")) is not int or manifest["payload_bytes"] < 0:
        raise ArchiveError("payload_bytes must be a non-negative integer")
    for key in ("manifest_bytes", "serialized_bytes"):
        _positive_int(manifest.get(key), key)

    payload_map: dict[str, dict] = {}
    seen_paths: set[str] = set()
    expected_names: set[str] = set()
    total = 0
    for entry in payloads:
        if not isinstance(entry, dict):
            raise ArchiveError("invalid payload entry")
        pid = entry.get("id")
        if not isinstance(pid, str) or not pid or pid in payload_map:
            raise ArchiveError(f"invalid or duplicate payload id: {pid!r}")
        rel = entry.get("path")
        path = _safe_payload_path(root, rel)  # type: ignore[arg-type]
        canonical = os.path.normcase(str(path))
        if canonical in seen_paths:
            raise ArchiveError(f"duplicate payload path: {rel}")
        seen_paths.add(canonical)
        expected_names.add(PurePosixPath(rel).name)
        if entry.get("representation") not in allowed_representations:
            raise ArchiveError(f"invalid payload representation: {rel}")
        size = _positive_int(entry.get("bytes"), "payload bytes")
        try:
            if not path.is_file():
                raise OSError("not a file")
            actual_size = path.stat().st_size
        except OSError as exc:
            raise ArchiveError(f"payload file missing: {rel}") from exc
        if actual_size != size:
            raise ArchiveError(f"payload size mismatch: {rel}")
        total += size
        # A null explicitly disables validation. An omitted field is invalid
        # rather than silently becoming null and failing on lazy access.
        if "sha256" not in entry:
            raise ArchiveError(f"missing sha256 field for {rel}")
        digest = entry["sha256"]
        if digest is not None:
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ArchiveError(f"invalid sha256 for {rel}")
            if _sha256(path) != digest:
                raise ArchiveError(f"sha256 mismatch: {rel}")
        owner_names = entry.get("tensors")
        if not isinstance(owner_names, list) or len(owner_names) != 1 or any(
            not isinstance(n, str) or not n for n in owner_names
        ):
            raise ArchiveError(f"invalid tensor owners for {rel}")
        payload_map[pid] = entry

    if {entry.name for entry in payload_dir.iterdir()} != expected_names:
        raise ArchiveError("archive contains unlisted/orphan payload files or directories")

    info_map: dict[str, TensorInfo] = {}
    for entry in tensors:
        if not isinstance(entry, dict):
            raise ArchiveError("invalid tensor entry")
        name = entry.get("name")
        if not isinstance(name, str) or not name or name in info_map:
            raise ArchiveError(f"invalid or duplicate logical tensor name: {name!r}")
        shape = _tensor_shape(entry.get("shape"))
        dtype_name = entry.get("dtype")
        if not isinstance(dtype_name, str) or dtype_name not in _DTYPES:
            raise ArchiveError(f"invalid dtype for {name}: {dtype_name!r}")
        dtype = _DTYPES[dtype_name]
        rep = entry.get("representation")
        if rep not in allowed_representations:
            raise ArchiveError(f"invalid representation for {name}: {rep!r}")
        pid = entry.get("payload")
        if not isinstance(pid, str) or pid not in payload_map:
            raise ArchiveError(f"unknown payload id for {name}: {pid!r}")
        if payload_map[pid]["representation"] != rep:
            raise ArchiveError(f"payload representation mismatch for {name}")
        details = entry.get("details", {})
        if not isinstance(details, dict):
            raise ArchiveError(f"invalid details for {name}")
        view_shape = _shape(details["view_shape"], "view_shape") if "view_shape" in details else shape
        if math.prod(view_shape) != math.prod(shape):
            raise ArchiveError(f"view_shape element count mismatch for {name}")
        if rep != "raw":
            if not dtype.is_floating_point:
                raise ArchiveError(f"compressed tensor {name} must have a floating dtype")
            if len(view_shape) not in (2, 3) or any(dim <= 0 for dim in view_shape):
                raise ArchiveError(f"compressed tensor {name} must be 2D or 3D")
            if "view_shape" not in details:
                raise ArchiveError(f"compressed tensor {name} requires view_shape")
        if rep == "packed_int4":
            _positive_int(details.get("group_size"), "group_size")
        if rep in VECTOR_REPRESENTATIONS:
            fields = {"view_shape", "block_size", "scale_group_size", "codebook_size", "stages"}
            if rep == "quantized_correction":
                fields |= {"rank", "group_size", "quantize", "quant_group_size", "actual_ranks", "order"}
                if details.get("order") not in ("base-first", "factor-first"):
                    raise ArchiveError(f"invalid quantized correction order for {name}")
                if details.get("quantize") is not True:
                    raise ArchiveError(f"quantized correction must use INT4 factors for {name}")
            if set(details) != fields:
                raise ArchiveError(f"invalid vector representation details for {name}")
            _validate_vector_geometry(details["block_size"], details["scale_group_size"],
                                      details["codebook_size"], details["stages"])
        if rep in ("shared_basis", "quantized_correction"):
            for key in ("rank", "group_size", "quant_group_size"):
                _positive_int(details.get(key), key)
            _bool(details.get("quantize"), "quantize")
            actual = details.get("actual_ranks")
            if not isinstance(actual, list) or not actual or any(
                type(r) is not int or r <= 0 for r in actual
            ):
                raise ArchiveError(f"invalid actual_ranks for {name}")
            experts, out, inp = (1, *view_shape) if len(view_shape) == 2 else view_shape
            group_size = details["group_size"]
            n_groups = (experts + group_size - 1) // group_size
            if len(actual) != n_groups or any(
                r != min(details["rank"], inp, min(group_size, experts - i * group_size) * out)
                for i, r in enumerate(actual)
            ):
                raise ArchiveError(f"actual_ranks do not match shape/options for {name}")
        info_map[name] = TensorInfo(name, shape, dtype, rep, pid, details)
    for pid, entry in payload_map.items():
        expected = [info.name for info in info_map.values() if info.payload == pid]
        if expected != entry["tensors"]:
            raise ArchiveError(f"payload {pid} tensor ownership mismatch")
    if manifest["manifest_bytes"] != manifest_size:
        raise ArchiveError("manifest byte count does not match file")
    if total != manifest["payload_bytes"]:
        raise ArchiveError("payload_bytes does not match actual payload files")
    if total + manifest_size != manifest["serialized_bytes"]:
        raise ArchiveError("serialized_bytes does not match actual archive size")
    return manifest, info_map, payload_map


class Archive:
    """Lazy structural tensor archive; no architecture-specific runtime is added."""

    def __init__(self, root: str | PathLike[str]) -> None:
        _reject_reparse_chain(Path(root), "archive root")
        self.root = Path(root).resolve()
        self.manifest, self._info, self._payloads = _validate_manifest(self.root)

    @property
    def payload_bytes(self) -> int:
        """Sum of actual payload file sizes in bytes (excludes manifest)."""
        return int(self.manifest["payload_bytes"])

    @property
    def manifest_bytes(self) -> int:
        return int(self.manifest["manifest_bytes"])

    @property
    def serialized_bytes(self) -> int:
        """Total archive size on disk: payload bytes plus manifest bytes."""
        return int(self.manifest["serialized_bytes"])

    @property
    def version(self) -> int:
        return int(self.manifest["version"])

    def names(self) -> list[str]:
        return list(self._info)

    def tensor_info(self, name: str) -> TensorInfo:
        return self._info[name]

    def _payload_path(self, name: str) -> Path:
        info = self._info[name]
        entry = self._payloads[info.payload]
        path = _safe_payload_path(self.root, entry["path"])
        # Lazy access must reject a payload replaced after opening the archive.
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ArchiveError(f"payload size mismatch: {entry['path']}")
        if entry["sha256"] is not None and _sha256(path) != entry["sha256"]:
            raise ArchiveError(f"sha256 mismatch: {entry['path']}")
        return path

    @staticmethod
    def _raw(path: Path, info: TensorInfo) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {info.name}:
                raise ArchiveError(f"raw payload ownership does not match manifest for {info.name}")
            meta = handle.get_slice(info.name)
            if (tuple(meta.get_shape()) != info.shape
                    or _SAFE_DTYPES.get(str(meta.get_dtype())) != info.dtype):
                raise ArchiveError(f"raw payload does not match manifest for {info.name}")
            return handle.get_tensor(info.name)

    @staticmethod
    def _packed(path: Path, info: TensorInfo, device: torch.device | str) -> PackedInt4:
        packed = PackedInt4.load(path, device=device)
        if (tuple(packed.shape) != tuple(info.details["view_shape"])
                or packed.group_size != info.details["group_size"]):
            raise ArchiveError(f"packed_int4 payload does not match manifest for {info.name}")
        return packed

    @staticmethod
    def _check_shared(shared: SharedBasis, info: TensorInfo) -> None:
        view = tuple(info.details["view_shape"])
        expected = (1, *view) if len(view) == 2 else view
        if tuple(shared.shape) != expected or any(info.details[key] != value for key, value in _shared_details(shared).items()):
            label = "shared_basis payload" if info.representation == "shared_basis" else "quantized_correction shared factor payload"
            raise ArchiveError(f"{label} does not match manifest for {info.name}")

    @staticmethod
    def _check_vector(vector: VectorCodebook, info: TensorInfo) -> None:
        view = tuple(info.details["view_shape"])
        expected = (1, *view) if len(view) == 2 else view
        if tuple(vector.shape) != expected or any(info.details[key] != value for key, value in _vector_details(vector).items()):
            raise ArchiveError(f"{info.representation} vector payload does not match manifest for {info.name}")

    def _expert_codec(self, path: Path, info: TensorInfo, device: torch.device | str) -> SharedBasis | VectorCodebook | QuantizedCorrection:
        if info.representation == "shared_basis":
            shared = SharedBasis.load(path, device=device)
            self._check_shared(shared, info)
            return shared
        if info.representation == "vector_codebook":
            try:
                vector = VectorCodebook.load(path, device=device)
            except ValueError as exc:
                raise ArchiveError(f"invalid vector_codebook payload for {info.name}") from exc
            self._check_vector(vector, info)
            return vector
        if info.representation == "quantized_correction":
            try:
                hybrid = QuantizedCorrection.load(path, device=device)
            except ValueError as exc:
                raise ArchiveError(f"invalid quantized_correction payload for {info.name}") from exc
            self._check_vector(hybrid.base, info)
            self._check_shared(hybrid.correction, info)
            if hybrid.order != info.details["order"]:
                raise ArchiveError(f"quantized_correction payload order does not match manifest for {info.name}")
            return hybrid
        raise ArchiveError(f"unexpected expert codec representation for {info.name}")

    def read_tensor(self, name: str, *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Reconstruct logical tensor in its original shape and dtype.

        Raw tensors are exact; encoded tensors are floating-point
        approximations cast to the original floating dtype. Reconstructing
        a 3D bank materializes all experts; use ``apply_linear`` for direct
        selected-expert execution instead.
        """
        if name not in self._info:
            raise KeyError(f"unknown tensor: {name}")
        info = self._info[name]
        path = self._payload_path(name)
        if info.representation == "raw":
            return self._raw(path, info).to(device)
        if info.representation == "packed_int4":
            packed = self._packed(path, info, device)
            tensor = packed.dequantize(torch.float32).to(dtype=info.dtype)
        else:
            codec = self._expert_codec(path, info, device)
            view = _shape(info.details["view_shape"], "view_shape")
            if len(view) == 2:
                tensor = codec.expert_weight(0, dtype=info.dtype)
            else:
                tensor = torch.stack(
                    [codec.expert_weight(i, dtype=info.dtype) for i in range(view[0])]
                )
        if tuple(tensor.shape) != info.shape:
            tensor = tensor.reshape(info.shape)
        return tensor

    def apply_linear(
        self, name: str, x: torch.Tensor, expert_idx: int = 0
    ) -> torch.Tensor:
        """Direct projection ``x @ W.T`` for a 2D weight or one 3D expert.

        Shared-basis, vector and hybrid codecs execute the selected expert
        using their own ``apply``. The VQ reference may reconstruct one
        selected weight temporarily. The packed INT4 path dequantizes the
        bank before selecting a matrix.
        """
        if name not in self._info:
            raise KeyError(f"unknown tensor: {name}")
        info = self._info[name]
        view = _shape(info.details["view_shape"], "view_shape") if "view_shape" in info.details else info.shape
        if len(view) not in (2, 3):
            raise ArchiveError(f"apply_linear requires a 2D or 3D view for {name}")
        if not info.dtype.is_floating_point:
            raise ArchiveError(f"apply_linear requires floating weights for {name}")
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != view[-1]:
            raise ValueError("input must be floating point with the encoded input dimension")
        experts = view[0] if len(view) == 3 else 1
        if type(expert_idx) is not int or not 0 <= expert_idx < experts:
            raise IndexError("expert index outside the encoded bank")
        path = self._payload_path(name)
        if info.representation in ("shared_basis", *VECTOR_REPRESENTATIONS):
            codec = self._expert_codec(path, info, x.device)
            return codec.apply(expert_idx, x)
        if info.representation == "packed_int4":
            packed = self._packed(path, info, x.device)
            weight = packed.dequantize(x.dtype).reshape(view)
        else:
            weight = self._raw(path, info).reshape(view)
        if len(view) == 3:
            weight = weight[expert_idx]
        return F.linear(x, weight.to(device=x.device, dtype=x.dtype))

    def __enter__(self) -> Archive:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def open_archive(path: str | PathLike[str]) -> Archive:
    """Open an existing archive for lazy tensor and linear access."""
    return Archive(path)


def inspect_archive(path: str | PathLike[str]) -> dict[str, object]:
    """Return a JSON-serializable summary without loading payload tensors."""
    archive = open_archive(path)
    return {
        "format": FORMAT_NAME,
        "version": archive.version,
        "names": archive.names(),
        "payload_bytes": archive.payload_bytes,
        "manifest_bytes": archive.manifest_bytes,
        "serialized_bytes": archive.serialized_bytes,
        "tensors": [
            {
                "name": info.name,
                "shape": list(info.shape),
                "dtype": str(info.dtype).removeprefix("torch."),
                "representation": info.representation,
                "payload": archive._payloads[info.payload]["path"],
                "bytes": archive._payloads[info.payload]["bytes"],
                "details": dict(info.details),
            }
            for info in (archive.tensor_info(n) for n in archive.names())
        ],
    }


def unpack(
    archive_path: str | PathLike[str],
    output: str | PathLike[str],
    *,
    max_unpack_bytes: int = DEFAULT_UNPACK_BYTES,
) -> dict[str, object]:
    """Reconstruct all tensors into one new safetensors file (small fixtures only).

    Peak RAM can be roughly 2-3x the reconstructed payload because factors are
    dequantized before assembly; ``max_unpack_bytes`` bounds the sum of output
    tensor bytes, not process peak memory.
    """
    _positive_int(max_unpack_bytes, "max_unpack_bytes")
    out_path = Path(output)
    if out_path.suffix != ".safetensors" or out_path.exists() or _is_reparse(out_path):
        raise ArchiveError("output must be a new .safetensors file")
    _separate_paths(Path(archive_path), out_path)
    _new_output(out_path)
    out_path = out_path.resolve()
    with open_archive(archive_path) as archive:
        total = sum(
            math.prod(archive.tensor_info(n).shape) * archive.tensor_info(n).dtype.itemsize
            for n in archive.names()
        )
        if total > max_unpack_bytes:
            raise ArchiveError(
                f"unpacked tensors need {total} bytes (> {max_unpack_bytes}); "
                "unpack is intended for small fixtures only"
            )
        tensors = {n: archive.read_tensor(n).contiguous() for n in archive.names()}
    parent = out_path.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".tensorforge-unpack-", dir=parent))
    tmp = tmp_dir / "out.safetensors"
    try:
        from safetensors.torch import save_file

        save_file(tensors, str(tmp))
        _new_output(out_path)
        # A same-volume hard link publishes a complete file exclusively;
        # unlike rename on POSIX it cannot overwrite a racing destination.
        os.link(tmp, out_path)
        return {
            "path": str(out_path),
            "bytes": out_path.stat().st_size,
            "tensors": len(tensors),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TensorForge architecture-independent structural weight archive"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pack", help="encode a local safetensors file or indexed directory")
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--int4", action="append", default=[], metavar="REGEX",
                   help="pack_int4 fullmatch regex (repeatable)")
    p.add_argument("--rank128", action="append", default=[], metavar="REGEX",
                   help="rank-128 shared_basis fullmatch regex (repeatable)")
    p.add_argument("--vector-codebook", action="append", default=[], metavar="REGEX",
                   help="full-rank vector codebook fullmatch regex (repeatable)")
    p.add_argument("--quantized-correction", action="append", default=[], metavar="REGEX",
                   help="VQ plus shared factors fullmatch regex (repeatable)")
    p.add_argument("--rank", type=int, default=DEFAULT_RANK)
    p.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE,
                   help="experts per shared basis group")
    p.add_argument("--quant-group-size", type=int, default=DEFAULT_QUANT_GROUP_SIZE,
                   help="INT4 quantization group size")
    p.add_argument("--fp16-factors", action="store_true",
                   help="store shared_basis factors in FP16 instead of INT4")
    p.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE, help="vector codebook block width")
    p.add_argument("--scale-group-size", type=int, default=DEFAULT_SCALE_GROUP_SIZE, help="vector scale group width")
    p.add_argument("--codebook-size", type=int, default=DEFAULT_CODEBOOK_SIZE, help="uint8 codebook entries (1..256)")
    p.add_argument("--stages", type=int, choices=(1, 2), default=DEFAULT_STAGES, help="vector quantization stages")
    p.add_argument("--vq-seed", type=int, default=DEFAULT_VQ_SEED)
    p.add_argument("--vq-sample-size", type=int, default=DEFAULT_VQ_SAMPLE_SIZE)
    p.add_argument("--vq-iterations", type=int, default=DEFAULT_VQ_ITERATIONS)
    p.add_argument("--vq-chunk-size", type=int, default=DEFAULT_VQ_CHUNK_SIZE)
    p.add_argument("--correction-order", choices=("base-first", "factor-first"), default=DEFAULT_VQ_ORDER)
    p.add_argument("--dims3", action="append", default=[], metavar="REGEX",
                   help="explicit 3D [E,out,in] for the same selected regex; alone selects shared_basis")
    p.add_argument("--reshape", action="append", default=[], metavar="REGEX=DIMS",
                   help="explicit 2D [out,in] or 3D [E,out,in] view with unchanged element count")
    p.add_argument("--no-sha256", action="store_true")

    i = sub.add_parser("inspect", help="print the manifest summary")
    i.add_argument("archive")

    u = sub.add_parser("unpack", help="reconstruct to one safetensors file (small fixtures)")
    u.add_argument("archive")
    u.add_argument("output")
    u.add_argument("--max-unpack-bytes", type=int, default=DEFAULT_UNPACK_BYTES)

    args = parser.parse_args(argv)
    if args.command == "pack":
        explicit = set(args.dims3)
        vector_options = dict(block_size=args.block_size, scale_group_size=args.scale_group_size,
                              codebook_size=args.codebook_size, stages=args.stages, seed=args.vq_seed,
                              sample_size=args.vq_sample_size, iterations=args.vq_iterations, chunk_size=args.vq_chunk_size)
        selected = set(args.rank128) | set(args.vector_codebook) | set(args.quantized_correction)
        rules = [int4(pattern) for pattern in args.int4]
        rules += [rank128(pattern, dims=3 if pattern in explicit else None) for pattern in args.rank128]
        rules += [vector_codebook(pattern, dims=3 if pattern in explicit else None, **vector_options)
                  for pattern in args.vector_codebook]
        rules += [quantized_correction(pattern, dims=3 if pattern in explicit else None,
                                       order=args.correction_order, **vector_options)
                  for pattern in args.quantized_correction]
        rules += [rank128(pattern, dims=3) for pattern in args.dims3 if pattern not in selected]
        reshape: dict[str, tuple[int, ...]] = {}
        for item in args.reshape:
            pattern, separator, dims = item.partition("=")
            try:
                if not separator or not pattern:
                    raise ValueError("requires REGEX=OUT,IN or REGEX=E,OUT,IN")
                reshape[pattern] = tuple(int(v) for v in dims.split(","))
            except ValueError as exc:
                raise ArchiveError(f"invalid reshape {item!r}") from exc
        result = pack(
            args.source, args.output, rules=rules, rank=args.rank,
            group_size=args.group_size, quant_group_size=args.quant_group_size,
            quantize=not args.fp16_factors, compute_sha256=not args.no_sha256,
            reshape=reshape,
        )
        print(json.dumps({"payload_bytes": result["payload_bytes"],
                          "serialized_bytes": result["serialized_bytes"],
                          "tensors": len(result["tensors"])}, sort_keys=True))
    elif args.command == "inspect":
        print(json.dumps(inspect_archive(args.archive), indent=2, sort_keys=True))
    else:
        print(json.dumps(unpack(args.archive, args.output,
                                max_unpack_bytes=args.max_unpack_bytes), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
