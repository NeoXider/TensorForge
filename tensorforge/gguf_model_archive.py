"""Resumable GGUF structural model container, independent of an inference engine.

The container holds exact raw nonrouted bytes (full mode) and standard
TensorForge group codecs. An overlay leaves all unconverted tensors in the
matching original GGUF. The preserved source header is metadata, not a
standalone GGUF checkpoint. No full decoded expert bank is constructed.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Iterator

import torch
from torch.nn import functional as F

from .archive import ArchiveError, _reject_reparse_chain, _separate_paths, _strict_pairs
from .gguf_source import GGUFSource
from .indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from .output_basis import OutputQuantizedCorrection, fit_output_correction_streamed
from .quantized_correction import QuantizedCorrection
from .row_source import RowSource, residual_row_source
from .streamed_basis import factorize_group_randomized_streamed
from .streamed_codebook import pack_vector_codebook_streamed


FORMAT = "tensorforge-gguf-model"
VERSION = 1
ALIGNMENT = 32
COPY_CHUNK = 1024 * 1024
MANIFEST = "manifest.json"
HEADER = "source-header.bin"
BACKBONE = "backbone.bin"
PENDING = "pending.json"
LOCK = ".writer.lock"
GROUPS = "groups"


def _positive(value, name) -> int:
    if type(value) is not int or value <= 0:
        raise ArchiveError(f"{name} must be a positive integer")
    return value


def _nonnegative(value, name) -> int:
    if type(value) is not int or value < 0:
        raise ArchiveError(f"{name} must be a nonnegative integer")
    return value


def _digest(value) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ArchiveError("invalid SHA256 receipt")
    return value


def _json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _json_digest(value) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _read_json(path: Path) -> dict:
    _reject_reparse_chain(path, "model archive metadata")
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_pairs)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ArchiveError(f"invalid model archive metadata: {path.name}") from exc
    if not isinstance(data, dict):
        raise ArchiveError("model archive metadata must be an object")
    return data


def _remove_plain_part(path: Path) -> None:
    """Unlink only a known temporary name, without truncating a hardlinked target."""
    _reject_reparse_chain(path, "model archive temporary artifact")
    if path.exists():
        if not path.is_file():
            raise ArchiveError("invalid uncommitted model archive temporary file")
        path.unlink()


def _atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".part")
    _reject_reparse_chain(path, "model archive metadata")
    _remove_plain_part(temporary)
    with temporary.open("xb") as handle:
        handle.write(_json_bytes(data))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _stat_identity(path: Path) -> tuple:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _iter_range(path: Path, start: int, length: int, chunk_size: int = COPY_CHUNK) -> Iterator[bytes]:
    _reject_reparse_chain(path, "model archive raw file")
    with path.open("rb") as handle:
        handle.seek(start)
        remaining = length
        while remaining:
            block = handle.read(min(chunk_size, remaining))
            if not block:
                raise ArchiveError("truncated raw tensor or source header")
            remaining -= len(block)
            yield block


def _range_hash(path: Path, start: int, length: int) -> str:
    digest = hashlib.sha256()
    for block in _iter_range(path, start, length):
        digest.update(block)
    return digest.hexdigest()


def _file_hash(path: Path) -> str:
    return _range_hash(path, 0, path.stat().st_size)


def _copy_range(source: Path, start: int, length: int, output, guard=None) -> str:
    digest = hashlib.sha256()
    for block in _iter_range(source, start, length):
        if guard is not None:
            guard()
        output.write(block)
        digest.update(block)
    return digest.hexdigest()


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass(frozen=True)
class GroupPlan:
    tensor_name: str
    expert_ids: tuple[int, ...]
    orientation: str
    rank: int = 128
    block_size: int = 8
    scale_group_size: int = 64
    codebook_size: int = 256
    stages: int = 1
    quant_group_size: int = 64
    oversample: int = 32
    power_iterations: int = 1
    seed: int = 0
    sample_size: int = 4096
    iterations: int = 6
    chunk_size: int = 4096
    row_chunk: int = 128
    index_scales: bool = True

    def __post_init__(self):
        if not isinstance(self.tensor_name, str) or not self.tensor_name:
            raise ArchiveError("group plan requires a logical tensor name")
        if not isinstance(self.expert_ids, (list, tuple)) or not self.expert_ids:
            raise ArchiveError("group requires ordered contiguous expert IDs")
        ids = tuple(self.expert_ids)
        if any(type(idx) is not int or idx < 0 for idx in ids) or any(b != a + 1 for a, b in zip(ids, ids[1:])):
            raise ArchiveError("group requires ordered contiguous expert IDs")
        object.__setattr__(self, "expert_ids", ids)
        if self.orientation not in ("input", "output"):
            raise ArchiveError("group orientation must be input or output")
        for key in ("rank", "block_size", "scale_group_size", "codebook_size", "stages", "quant_group_size",
                    "sample_size", "iterations", "chunk_size", "row_chunk"):
            _positive(getattr(self, key), key)
        if self.codebook_size > 256 or self.stages not in (1, 2):
            raise ArchiveError("group VQ supports at most 256 entries and one or two stages")
        for key in ("oversample", "power_iterations"):
            _nonnegative(getattr(self, key), key)
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64 or type(self.index_scales) is not bool:
            raise ArchiveError("invalid group seed or scale indexing policy")

    def record(self) -> dict:
        result = asdict(self)
        result["expert_ids"] = list(self.expert_ids)
        return result


@dataclass(frozen=True)
class ModelPlan:
    mode: str
    groups: tuple[GroupPlan, ...]

    def __post_init__(self):
        if self.mode not in ("overlay", "full"):
            raise ArchiveError("model archive mode must be overlay or full")
        if not isinstance(self.groups, (tuple, list)) or not self.groups or any(not isinstance(g, GroupPlan) for g in self.groups):
            raise ArchiveError("model archive requires an explicit group plan")
        object.__setattr__(self, "groups", tuple(self.groups))

    def record(self) -> dict:
        return {"mode": self.mode, "groups": [group.record() for group in self.groups]}

    @classmethod
    def from_record(cls, record: dict) -> ModelPlan:
        if not isinstance(record, dict) or set(record) != {"mode", "groups"} or not isinstance(record["groups"], list):
            raise ArchiveError("invalid model archive plan")
        fields = set(GroupPlan.__dataclass_fields__)
        if any(not isinstance(item, dict) or set(item) != fields for item in record["groups"]):
            raise ArchiveError("invalid model archive group plan fields")
        return cls(record["mode"], tuple(GroupPlan(**item) for item in record["groups"]))


def _tensor_records(source: GGUFSource) -> list[dict]:
    return [{"name": info.name, "quant_type": info.quant_type, "gguf_shape": list(info.gguf_shape),
             "logical_shape": list(info.logical_shape), "payload_bytes": info.payload_bytes,
             "data_offset": info.data_offset, "row_bytes": info.row_bytes, "row_supported": info.row_supported}
            for info in source.tensor_infos()]


def _validate_catalog(records, header_bytes, file_bytes) -> dict[str, dict]:
    if not isinstance(records, list) or not records:
        raise ArchiveError("model archive tensor catalog is missing")
    fields = {"name", "quant_type", "gguf_shape", "logical_shape", "payload_bytes", "data_offset", "row_bytes", "row_supported"}
    catalog = {}
    intervals = []
    for record in records:
        if not isinstance(record, dict) or set(record) != fields:
            raise ArchiveError("invalid model tensor record fields")
        name, shape, logical = record["name"], record["gguf_shape"], record["logical_shape"]
        if (not isinstance(name, str) or not name or name in catalog or not isinstance(record["quant_type"], str)
                or not record["quant_type"]
                or not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape)
                or not isinstance(logical, list) or any(type(n) is not int or n <= 0 for n in logical)
                or logical != list(reversed(shape)) or type(record["row_supported"]) is not bool):
            raise ArchiveError("invalid model tensor name, type or shape")
        payload = _positive(record["payload_bytes"], "tensor payload bytes")
        row_bytes = _positive(record["row_bytes"], "tensor row bytes")
        offset = _nonnegative(record["data_offset"], "tensor data offset")
        if payload != math.prod(logical[:-1]) * row_bytes or offset < header_bytes or offset + payload > file_bytes:
            raise ArchiveError("GGUF tensor raw bounds or row geometry mismatch")
        catalog[name] = record
        intervals.append((offset, offset + payload))
    ordered = sorted(intervals)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ArchiveError("source tensor payload intervals overlap")
    return catalog


def _bank_shape(record) -> tuple[int, int, int]:
    shape = record["logical_shape"]
    if not record["row_supported"] or len(shape) not in (2, 3):
        raise ArchiveError("planned tensor requires supported GGUF matrix-bank row decoding")
    return (1, *shape) if len(shape) == 2 else tuple(shape)


def _validate_plan(plan: ModelPlan, catalog: dict[str, dict]) -> set[str]:
    covered: dict[str, set[int]] = {}
    for group in plan.groups:
        if group.tensor_name not in catalog:
            raise ArchiveError("planned tensor absent from source inventory")
        experts, _, _ = _bank_shape(catalog[group.tensor_name])
        seen = covered.setdefault(group.tensor_name, set())
        if group.expert_ids[-1] >= experts or seen.intersection(group.expert_ids):
            raise ArchiveError("group plan overlaps or references nonexistent experts")
        seen.update(group.expert_ids)
    if plan.mode == "full" and any(len(ids) != _bank_shape(catalog[name])[0] for name, ids in covered.items()):
        raise ArchiveError("full conversion requires complete coverage of every planned expert bank")
    return set(covered)


def _source_receipt(source: GGUFSource, mode: str) -> dict:
    header_bytes, file_bytes = source.data_offset, source.file_size_bytes
    if not 0 < header_bytes <= file_bytes:
        raise ArchiveError("invalid source GGUF header length")
    return {"basename": source.path.name, "file_size_bytes": file_bytes, "data_offset": header_bytes,
            "architecture": source.architecture, "header_sha256": _range_hash(source.path, 0, header_bytes),
            "full_sha256": _file_hash(source.path) if mode == "full" else None}


@contextmanager
def _writer_lock(root: Path):
    """Persistent one-byte advisory lock; OS release allows resume following a crashed writer."""
    path = root / LOCK
    _reject_reparse_chain(path, "model archive writer lock")
    try:
        with path.open("xb") as created:
            created.write(b"\0")
            created.flush()
    except FileExistsError:
        pass
    with path.open("r+b") as handle:
        if path.stat().st_size != 1:
            raise ArchiveError("invalid writer lock file")
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ArchiveError("another model archive writer is active") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _group_path(index: int) -> str:
    return f"{GROUPS}/g{index:06d}.safetensors"


def _artifact(root: Path, relative: str) -> Path:
    path = root / relative
    _reject_reparse_chain(path, "model archive payload")
    if not path.resolve().is_relative_to(root):
        raise ArchiveError("model archive payload escapes its directory")
    return path


def _group_geometry(group: GroupPlan, catalog: dict[str, dict]) -> tuple[tuple[int, int, int], int, int]:
    record = catalog[group.tensor_name]
    _, out, inp = _bank_shape(record)
    size = len(group.expert_ids) * out * record["row_bytes"]
    offset = record["data_offset"] + group.expert_ids[0] * out * record["row_bytes"]
    return (len(group.expert_ids), out, inp), offset, size


def _codec_kind(codec) -> str:
    if isinstance(codec, IndexedScaleCorrection):
        return "output_indexed_scale_correction" if codec.orientation == "output" else "indexed_scale_correction"
    if isinstance(codec, OutputQuantizedCorrection):
        return "output_quantized_correction"
    if isinstance(codec, QuantizedCorrection):
        return "quantized_correction"
    raise ArchiveError("unsupported model archive group codec")


_CODECS = {"indexed_scale_correction": IndexedScaleCorrection, "output_indexed_scale_correction": IndexedScaleCorrection,
           "quantized_correction": QuantizedCorrection, "output_quantized_correction": OutputQuantizedCorrection}


def _validate_codec(codec, group: GroupPlan, shape: tuple[int, int, int]) -> None:
    kind = _codec_kind(codec)
    output = kind.startswith("output_")
    if (output != (group.orientation == "output") or codec.shape != shape or codec.order != "base-first"
            or (isinstance(codec, IndexedScaleCorrection) and not group.index_scales)):
        raise ArchiveError("group codec orientation, shape or storage policy changed")
    vq, factors = codec.base, codec.correction
    for key in ("block_size", "scale_group_size", "codebook_size", "stages"):
        if getattr(vq, key) != getattr(group, key):
            raise ArchiveError("stored VQ geometry does not match group plan")
    experts, out, inp = shape
    dimension, other = (out, inp) if output else (inp, out)
    actual_rank = min(group.rank, dimension, experts * other)
    if (factors.rank != group.rank or factors.group_size != experts or factors.quant_group_size != group.quant_group_size
            or factors.quantize is not True or factors.ranks != (actual_rank,)):
        raise ArchiveError("stored correction geometry does not match group plan")
    if isinstance(codec, IndexedScaleCorrection):
        count = experts * out * ((inp + vq.scale_group_size - 1) // vq.scale_group_size)
        if 2 * vq.scale_table.numel() + vq.scale_codes.numel() >= 2 * count:
            raise ArchiveError("indexed group scales do not strictly save storage")
    base_tensors, _ = vq.tensor_state()
    factor_tensors, _ = factors.tensor_state()
    actual = sum(t.numel() * t.element_size() for t in (*base_tensors.values(), *factor_tensors.values()))
    if actual != codec.nbytes:
        raise ArchiveError("group codec payload byte accounting differs from stored tensors")


@torch.no_grad()
def fit_group(rows: RowSource, group: GroupPlan):
    """Stream one planned group into the existing input/output VQ hybrid format."""
    common = dict(block_size=group.block_size, scale_group_size=group.scale_group_size,
                  codebook_size=group.codebook_size, stages=group.stages, seed=group.seed,
                  sample_size=group.sample_size, iterations=group.iterations, chunk_size=group.chunk_size,
                  row_chunk=group.row_chunk)
    if group.orientation == "output":
        hybrid = fit_output_correction_streamed(rows, rank=group.rank, group_size=len(group.expert_ids),
                                                quant_group_size=group.quant_group_size,
                                                oversample=group.oversample, power_iterations=group.power_iterations,
                                                **common)
    else:
        base = pack_vector_codebook_streamed(rows, **common)
        factors = factorize_group_randomized_streamed(
            residual_row_source(rows, base), rank=group.rank, group_size=len(group.expert_ids),
            quant_group_size=group.quant_group_size, oversample=group.oversample,
            power_iterations=group.power_iterations, seed=group.seed, row_chunk=group.row_chunk,
        )
        hybrid = QuantizedCorrection(base, factors)
    return pack_hybrid_scales(hybrid) if group.index_scales else hybrid


def _totals(manifest: dict, manifest_bytes: int) -> dict:
    header = manifest["header"]
    backbone = manifest["backbone"]
    groups = manifest["groups"]
    result = {"source_header_bytes": header["bytes"] if header else 0,
              "backbone_payload_bytes": sum(item["bytes"] for item in backbone["tensors"]) if backbone else 0,
              "backbone_file_bytes": backbone["bytes"] if backbone else 0,
              "group_payload_bytes": sum(item["payload_bytes"] for item in groups),
              "group_serialized_bytes": sum(item["serialized_bytes"] for item in groups),
              "manifest_bytes": manifest_bytes, "lock_bytes": 1}
    result["serialized_bytes"] = (result["source_header_bytes"] + result["backbone_file_bytes"]
                                  + result["group_serialized_bytes"] + manifest_bytes + 1)
    return result


def _save_manifest(root: Path, manifest: dict) -> None:
    for _ in range(12):
        size = len(_json_bytes(manifest))
        totals = _totals(manifest, size)
        if manifest.get("totals") == totals:
            _atomic_json(root / MANIFEST, manifest)
            return
        manifest["totals"] = totals
    raise ArchiveError("model manifest byte accounting did not converge")


def _check_file(path: Path, size: int, sha: str, *, verify_hash: bool) -> None:
    _reject_reparse_chain(path, "model archive payload")
    if not path.is_file() or path.stat().st_size != size:
        raise ArchiveError(f"model archive payload size or file mismatch: {path.name}")
    if verify_hash and _file_hash(path) != sha:
        raise ArchiveError(f"model archive payload SHA256 mismatch: {path.name}")


def _verify_header(root, receipt, source_record, *, path=None):
    if (not isinstance(receipt, dict) or set(receipt) != {"path", "bytes", "sha256"}
            or receipt["path"] != HEADER or type(receipt["bytes"]) is not int or receipt["bytes"] != source_record["data_offset"]
            or receipt["sha256"] != source_record["header_sha256"]):
        raise ArchiveError("source header receipt does not match original GGUF metadata")
    _check_file(path or _artifact(root, HEADER), receipt["bytes"], receipt["sha256"], verify_hash=True)


def _verify_backbone(root, receipt, catalog, replaced, *, verify_hash, source=None, path=None):
    expected_names = [name for name in catalog if name not in replaced]
    if (not isinstance(receipt, dict) or set(receipt) != {"path", "bytes", "sha256", "tensors"}
            or receipt["path"] != BACKBONE or not isinstance(receipt["tensors"], list)
            or len(receipt["tensors"]) != len(expected_names)):
        raise ArchiveError("invalid raw backbone receipt")
    size = _nonnegative(receipt["bytes"], "backbone file bytes")
    _digest(receipt["sha256"])
    offset = 0
    for item, name in zip(receipt["tensors"], expected_names, strict=True):
        original = catalog[name]
        if not isinstance(item, dict) or set(item) != {"name", "source_offset", "offset", "bytes", "sha256", "quant_type",
                                                       "gguf_shape", "logical_shape"}:
            raise ArchiveError("invalid raw backbone tensor receipt")
        expected = {"name": name, "source_offset": original["data_offset"], "offset": _align(offset),
                    "bytes": original["payload_bytes"], "quant_type": original["quant_type"],
                    "gguf_shape": original["gguf_shape"], "logical_shape": original["logical_shape"]}
        if any(item[key] != value for key, value in expected.items()):
            raise ArchiveError("raw backbone tensor offset, shape or source mismatch")
        if (any(type(item[key]) is not int for key in ("source_offset", "offset", "bytes"))
                or any(not isinstance(item[key], list) or any(type(n) is not int for n in item[key])
                       for key in ("gguf_shape", "logical_shape"))):
            raise ArchiveError("invalid raw backbone tensor integer fields")
        _digest(item["sha256"])
        if source is not None and _range_hash(source.path, item["source_offset"], item["bytes"]) != item["sha256"]:
            raise ArchiveError("raw backbone receipt differs from original GGUF payload")
        offset = item["offset"] + item["bytes"]
    if offset != size:
        raise ArchiveError("raw backbone byte total does not match exact aligned tensor intervals")
    path = path or _artifact(root, BACKBONE)
    _check_file(path, size, receipt["sha256"], verify_hash=verify_hash)
    if verify_hash:
        previous = 0
        for item in receipt["tensors"]:
            if any(any(block) for block in _iter_range(path, previous, item["offset"] - previous)):
                raise ArchiveError("raw backbone alignment padding is not zero")
            if _range_hash(path, item["offset"], item["bytes"]) != item["sha256"]:
                raise ArchiveError("raw backbone tensor SHA256 mismatch")
            previous = item["offset"] + item["bytes"]


def _verify_group(root, receipt, plan, index, catalog, *, verify_hash, source=None, path=None, device="cpu"):
    group = plan.groups[index]
    shape, source_offset, source_bytes = _group_geometry(group, catalog)
    fields = {"index", "path", "tensor_name", "expert_ids", "orientation", "order", "shape", "codec_type", "rank",
              "actual_ranks", "source_offset", "source_payload_bytes", "source_sha256", "payload_bytes",
              "serialized_bytes", "sha256", "fit_seconds"}
    if not isinstance(receipt, dict) or set(receipt) != fields:
        raise ArchiveError("invalid model archive group receipt fields")
    dimension, other = (shape[1], shape[2]) if group.orientation == "output" else (shape[2], shape[1])
    expected = {"index": index, "path": _group_path(index), "tensor_name": group.tensor_name,
                "expert_ids": list(group.expert_ids), "orientation": group.orientation, "order": "base-first",
                "shape": list(shape), "rank": group.rank, "actual_ranks": [min(group.rank, dimension, shape[0] * other)],
                "source_offset": source_offset, "source_payload_bytes": source_bytes}
    if any(receipt[key] != value for key, value in expected.items()):
        raise ArchiveError("group receipt does not match source/plan geometry")
    if (any(type(receipt[key]) is not int for key in ("index", "rank", "source_offset", "source_payload_bytes"))
            or any(not isinstance(receipt[key], list) or any(type(n) is not int for n in receipt[key])
                   for key in ("expert_ids", "shape", "actual_ranks"))):
        raise ArchiveError("invalid group receipt integer fields")
    kind = receipt["codec_type"]
    if (not isinstance(kind, str) or kind not in _CODECS or kind.startswith("output_") != (group.orientation == "output")
            or ("indexed" in kind and not group.index_scales)):
        raise ArchiveError("group receipt codec type does not match plan")
    payload = _positive(receipt["payload_bytes"], "group payload bytes")
    size = _positive(receipt["serialized_bytes"], "group serialized bytes")
    if size <= payload or type(receipt["fit_seconds"]) not in (float, int) or not math.isfinite(receipt["fit_seconds"]) or receipt["fit_seconds"] < 0:
        raise ArchiveError("group receipt payload or timing is invalid")
    _digest(receipt["source_sha256"])
    _digest(receipt["sha256"])
    if source is not None:
        if (source.selected_payload_bytes(group.tensor_name, group.expert_ids) != source_bytes
                or source.selected_raw_sha256(group.tensor_name, group.expert_ids, rows_per_chunk=group.row_chunk) != receipt["source_sha256"]):
            raise ArchiveError("group raw source hash differs from receipt")
    artifact = path or _artifact(root, receipt["path"])
    _check_file(artifact, size, receipt["sha256"], verify_hash=verify_hash)
    if not verify_hash:
        return None
    codec = _CODECS[kind].load(artifact, device=device)
    _validate_codec(codec, group, shape)
    if _codec_kind(codec) != kind or codec.nbytes != payload or list(codec.correction.ranks) != receipt["actual_ranks"]:
        raise ArchiveError("loaded group codec disagrees with receipt")
    return codec


def _validate_manifest(root, manifest, *, allow_building=False, verify_payloads=False, source=None):
    required = {"format", "version", "status", "source", "catalog", "plan", "plan_sha256", "header", "backbone", "groups", "totals"}
    if (not isinstance(manifest, dict) or set(manifest) != required or manifest["format"] != FORMAT
            or type(manifest["version"]) is not int or manifest["version"] != VERSION
            or manifest["status"] not in ("building", "complete")):
        raise ArchiveError("invalid model archive manifest format or fields")
    if manifest["status"] != "complete" and not allow_building:
        raise ArchiveError("model archive conversion is incomplete")
    record = manifest["source"]
    if not isinstance(record, dict) or set(record) != {"basename", "file_size_bytes", "data_offset",
                                                       "architecture", "header_sha256", "full_sha256"}:
        raise ArchiveError("invalid model archive source receipt")
    basename = record["basename"]
    if (not isinstance(basename, str) or not basename or any(char in basename for char in "/\\:")
            or Path(basename).suffix.lower() != ".gguf"
            or (record["architecture"] is not None and not isinstance(record["architecture"], str))):
        raise ArchiveError("invalid GGUF source basename or architecture")
    header_bytes = _positive(record["data_offset"], "source header bytes")
    file_bytes = _positive(record["file_size_bytes"], "source file bytes")
    if header_bytes > file_bytes:
        raise ArchiveError("source header exceeds file size")
    _digest(record["header_sha256"])
    catalog = _validate_catalog(manifest["catalog"], header_bytes, file_bytes)
    plan = ModelPlan.from_record(manifest["plan"])
    if manifest["plan_sha256"] != _json_digest(plan.record()):
        raise ArchiveError("model archive plan SHA256 mismatch")
    replaced = _validate_plan(plan, catalog)
    if plan.mode == "full":
        _digest(record["full_sha256"])
    elif record["full_sha256"] is not None or manifest["backbone"] is not None:
        raise ArchiveError("overlay must not contain a full source hash or duplicated backbone")
    groups = manifest["groups"]
    if not isinstance(groups, list) or len(groups) > len(plan.groups):
        raise ArchiveError("invalid completed group list")
    if ((groups or manifest["status"] == "complete") and manifest["header"] is None
            or (plan.mode == "full" and (groups or manifest["status"] == "complete") and manifest["backbone"] is None)
            or (manifest["status"] == "complete" and len(groups) != len(plan.groups))):
        raise ArchiveError("model archive missing required header, backbone or group coverage")
    if manifest["header"] is not None:
        _verify_header(root, manifest["header"], record)
    if manifest["backbone"] is not None:
        _verify_backbone(root, manifest["backbone"], catalog, replaced, verify_hash=verify_payloads, source=source)
    for index, receipt in enumerate(groups):
        _verify_group(root, receipt, plan, index, catalog, verify_hash=verify_payloads, source=source)
    _check_file(_artifact(root, LOCK), 1, "", verify_hash=False)
    totals = manifest["totals"]
    if (not isinstance(totals, dict) or any(type(value) is not int or value < 0 for value in totals.values())
            or totals != _totals(manifest, (root / MANIFEST).stat().st_size)):
        raise ArchiveError("model archive byte totals differ from committed files")
    return plan, catalog, replaced


def _inventory(root, manifest):
    expected = {MANIFEST, LOCK, GROUPS}
    if manifest["header"] is not None:
        expected.add(HEADER)
    if manifest["backbone"] is not None:
        expected.add(BACKBONE)
    directory = _artifact(root, GROUPS)
    if not directory.is_dir() or {path.name for path in root.iterdir()} != expected:
        raise ArchiveError("unexpected model archive root files or directories")
    if {path.name for path in directory.iterdir()} != {Path(item["path"]).name for item in manifest["groups"]}:
        raise ArchiveError("untracked or missing model archive group files")


def _unit_path(kind, record):
    if kind == "header":
        return HEADER
    if kind == "backbone":
        return BACKBONE
    if kind == "group" and isinstance(record, dict) and type(record.get("index")) is int and record["index"] >= 0:
        return _group_path(record["index"])
    raise ArchiveError("invalid model archive pending unit")


def _incorporate(manifest, kind, record):
    if kind in ("header", "backbone"):
        if manifest[kind] is not None and manifest[kind] != record:
            raise ArchiveError("pending receipt conflicts with committed artifact")
        manifest[kind] = record
        return
    index = record["index"]
    groups = manifest["groups"]
    if index < len(groups):
        if groups[index] != record:
            raise ArchiveError("pending group conflicts with committed receipt")
    elif index == len(groups):
        groups.append(record)
    else:
        raise ArchiveError("pending group breaks ordered plan coverage")


def _commit_unit(root, manifest, kind, record, temporary):
    final = _artifact(root, _unit_path(kind, record))
    if final.exists() or (root / PENDING).exists():
        raise ArchiveError("refusing to overwrite an existing or pending model archive artifact")
    _atomic_json(root / PENDING, {"kind": kind, "record": record})
    os.rename(temporary, final)
    _incorporate(manifest, kind, record)
    _save_manifest(root, manifest)
    (root / PENDING).unlink()


def _recover_pending(root, manifest, plan, catalog, replaced, source):
    pending_path = _artifact(root, PENDING)
    if not pending_path.exists():
        return
    pending = _read_json(pending_path)
    if set(pending) != {"kind", "record"} or manifest["status"] == "complete":
        raise ArchiveError("invalid pending model archive receipt")
    kind, record = pending["kind"], pending["record"]
    final = _artifact(root, _unit_path(kind, record))
    temporary = _artifact(root, _unit_path(kind, record) + ".part")
    if final.exists() and temporary.exists() or not final.exists() and not temporary.exists():
        raise ArchiveError("pending model archive artifact is missing or ambiguous")
    path = final if final.exists() else temporary
    if kind == "header":
        if manifest["groups"] or manifest["backbone"] is not None:
            raise ArchiveError("pending header is out of order")
        _verify_header(root, record, manifest["source"], path=path)
    elif kind == "backbone":
        if plan.mode != "full" or manifest["header"] is None or manifest["groups"]:
            raise ArchiveError("pending backbone is out of order")
        _verify_backbone(root, record, catalog, replaced, verify_hash=True, source=source, path=path)
    else:
        index = record["index"]
        if (index >= len(plan.groups) or index > len(manifest["groups"]) or manifest["header"] is None
                or (plan.mode == "full" and manifest["backbone"] is None)):
            raise ArchiveError("pending group is out of order")
        _verify_group(root, record, plan, index, catalog, verify_hash=True, source=source, path=path)
    if not final.exists():
        os.rename(temporary, final)
    _incorporate(manifest, kind, record)
    _save_manifest(root, manifest)
    pending_path.unlink()


def _cleanup_parts(root, manifest, plan):
    # Only known, uncommitted temporary filenames are discarded on resume.
    # Untracked final artifacts or unrelated files are always rejected.
    paths = [MANIFEST + ".part", PENDING + ".part"]
    if manifest["header"] is None:
        paths.append(HEADER + ".part")
    if plan.mode == "full" and manifest["backbone"] is None:
        paths.append(BACKBONE + ".part")
    if len(manifest["groups"]) < len(plan.groups):
        paths.append(_group_path(len(manifest["groups"])) + ".part")
    for relative in paths:
        _remove_plain_part(_artifact(root, relative))


def _recover_empty_start(root):
    """Recover only initial staging before any manifest or accepted payload existed."""
    group_dir = _artifact(root, GROUPS)
    names = {path.name for path in root.iterdir()}
    if (names not in ({GROUPS, LOCK}, {GROUPS, LOCK, MANIFEST + ".part"})
            or not group_dir.is_dir() or any(group_dir.iterdir())):
        raise ArchiveError("initial model archive staging is not empty or contains unknown artifacts")
    _remove_plain_part(_artifact(root, MANIFEST + ".part"))


def _ensure_source(path: Path, identity: tuple) -> None:
    if _stat_identity(path) != identity:
        raise ArchiveError("GGUF source changed during conversion")


def _write_header(root, manifest, source, guard):
    temporary = _artifact(root, HEADER + ".part")
    size = manifest["source"]["data_offset"]
    with temporary.open("xb") as handle:
        sha = _copy_range(source.path, 0, size, handle, guard)
        handle.flush()
        os.fsync(handle.fileno())
    record = {"path": HEADER, "bytes": size, "sha256": sha}
    _verify_header(root, record, manifest["source"], path=temporary)
    _commit_unit(root, manifest, "header", record, temporary)


def _write_backbone(root, manifest, source, catalog, replaced, guard):
    temporary = _artifact(root, BACKBONE + ".part")
    records = []
    offset = 0
    with temporary.open("xb") as handle:
        for name, item in catalog.items():
            if name in replaced:
                continue
            aligned = _align(offset)
            handle.write(b"\0" * (aligned - offset))
            size = item["payload_bytes"]
            sha = _copy_range(source.path, item["data_offset"], size, handle, guard)
            records.append({"name": name, "source_offset": item["data_offset"], "offset": aligned, "bytes": size,
                            "sha256": sha, "quant_type": item["quant_type"], "gguf_shape": item["gguf_shape"],
                            "logical_shape": item["logical_shape"]})
            offset = aligned + size
        handle.flush()
        os.fsync(handle.fileno())
    receipt = {"path": BACKBONE, "bytes": offset, "sha256": _file_hash(temporary), "tensors": records}
    _verify_backbone(root, receipt, catalog, replaced, verify_hash=True, path=temporary)
    _commit_unit(root, manifest, "backbone", receipt, temporary)


def _write_group(root, manifest, source, plan, catalog, index, fitter, guard):
    group = plan.groups[index]
    shape, offset, source_bytes = _group_geometry(group, catalog)
    if source.selected_payload_bytes(group.tensor_name, group.expert_ids) != source_bytes:
        raise ArchiveError("source group payload bytes disagree with plan geometry")
    raw_hash = source.selected_raw_sha256(group.tensor_name, group.expert_ids, rows_per_chunk=group.row_chunk)
    rows = source.row_source(group.tensor_name, group.expert_ids)
    if guard is not None:
        original = rows

        def reader(expert, start, stop):
            guard()
            return original.read_rows(expert, start, stop)

        rows = RowSource(original.shape, original.device, reader)
    started = time.perf_counter()
    codec = fitter(rows, group)
    fit_seconds = time.perf_counter() - started
    _validate_codec(codec, group, shape)
    temporary = _artifact(root, _group_path(index) + ".part")
    if temporary.exists():
        raise ArchiveError("group temporary file already exists")
    # Codec save APIs accept paths and may overwrite them. Serialize in a
    # new private scratch directory, then exclusively create the deterministic
    # archive part and copy bounded raw chunks; never truncate a fixed part.
    with tempfile.TemporaryDirectory(prefix="tensorforge-group-") as scratch:
        serialized = Path(scratch) / "codec.safetensors"
        codec.save(serialized)
        with temporary.open("xb") as handle:
            _copy_range(serialized, 0, serialized.stat().st_size, handle, guard)
            handle.flush()
            os.fsync(handle.fileno())
    receipt = {"index": index, "path": _group_path(index), "tensor_name": group.tensor_name,
               "expert_ids": list(group.expert_ids), "orientation": group.orientation, "order": codec.order,
               "shape": list(shape), "codec_type": _codec_kind(codec), "rank": group.rank,
               "actual_ranks": list(codec.correction.ranks), "source_offset": offset,
               "source_payload_bytes": source_bytes, "source_sha256": raw_hash,
               "payload_bytes": codec.nbytes, "serialized_bytes": temporary.stat().st_size,
               "sha256": _file_hash(temporary), "fit_seconds": fit_seconds}
    del codec
    _verify_group(root, receipt, plan, index, catalog, verify_hash=True, path=temporary)
    _commit_unit(root, manifest, "group", receipt, temporary)
    return receipt


def pack_gguf_model(source: GGUFSource, output: str | os.PathLike[str], plan: ModelPlan, *,
                    resume: bool = False, phase_guard: Callable[[], None] | None = None,
                    progress: Callable[[dict], None] | None = None, fitter=fit_group) -> dict:
    """Create or resume a portable, complete model/overlay group archive.

    The caller owns the already-open source. Full mode replaces every expert
    of each planned tensor and copies all other tensor bytes exactly. Overlay
    mode preserves only the original header and selected codecs. All accepted
    artifacts are verified before resume; source identity and plan must match.
    """
    if not isinstance(plan, ModelPlan) or type(resume) is not bool:
        raise ArchiveError("expected explicit ModelPlan and boolean resume policy")
    source_path = Path(source.path)
    output_path = Path(output)
    _reject_reparse_chain(source_path, "GGUF source")
    _reject_reparse_chain(output_path, "model archive output")
    _separate_paths(source_path, output_path)
    root = output_path.resolve()
    if resume:
        if not root.is_dir():
            raise ArchiveError("resume requires an existing model archive directory")
    elif root.exists():
        raise ArchiveError("model archive output must be a new directory")
    identity = _stat_identity(source_path)
    if phase_guard is not None:
        phase_guard()
    source_record = _source_receipt(source, plan.mode)
    _ensure_source(source_path, identity)
    tensor_records = _tensor_records(source)
    catalog = _validate_catalog(tensor_records, source_record["data_offset"], source_record["file_size_bytes"])
    replaced = _validate_plan(plan, catalog)
    if not resume:
        root.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir()
        (root / GROUPS).mkdir()
    with _writer_lock(root):
        if resume and (root / MANIFEST).exists():
            manifest = _read_json(root / MANIFEST)
            if (manifest.get("source") != source_record or manifest.get("catalog") != tensor_records
                    or manifest.get("plan") != plan.record()):
                raise ArchiveError("resume source fingerprint, tensor inventory or plan differs")
            _validate_manifest(root, manifest, allow_building=True, verify_payloads=True, source=source)
            _recover_pending(root, manifest, plan, catalog, replaced, source)
            _cleanup_parts(root, manifest, plan)
            _inventory(root, manifest)
            if manifest["status"] == "complete":
                return manifest
        else:
            if resume:
                _recover_empty_start(root)
            manifest = {"format": FORMAT, "version": VERSION, "status": "building", "source": source_record,
                        "catalog": tensor_records, "plan": plan.record(), "plan_sha256": _json_digest(plan.record()),
                        "header": None, "backbone": None, "groups": [], "totals": {}}
            _save_manifest(root, manifest)
        if manifest["header"] is None:
            _write_header(root, manifest, source, phase_guard)
            _ensure_source(source_path, identity)
        if plan.mode == "full" and manifest["backbone"] is None:
            if progress is not None:
                progress({"phase": "backbone", "tensors": len(catalog) - len(replaced)})
            _write_backbone(root, manifest, source, catalog, replaced, phase_guard)
            _ensure_source(source_path, identity)
        for index in range(len(manifest["groups"]), len(plan.groups)):
            _ensure_source(source_path, identity)
            if phase_guard is not None:
                phase_guard()
            group = plan.groups[index]
            if progress is not None:
                progress({"phase": "fit", "index": index, "total_groups": len(plan.groups),
                          "tensor_name": group.tensor_name, "expert_ids": list(group.expert_ids)})
            receipt = _write_group(root, manifest, source, plan, catalog, index, fitter, phase_guard)
            _ensure_source(source_path, identity)
            if progress is not None:
                progress({"phase": "committed", "completed_groups": len(manifest["groups"]),
                          "total_groups": len(plan.groups), "index": index, "tensor_name": group.tensor_name,
                          "fit_seconds": receipt["fit_seconds"], "group_payload_bytes": receipt["payload_bytes"],
                          "archive_committed_bytes": manifest["totals"]["serialized_bytes"]})
        _ensure_source(source_path, identity)
        manifest["status"] = "complete"
        _save_manifest(root, manifest)
        _validate_manifest(root, manifest, verify_payloads=False)
        _inventory(root, manifest)
        return manifest


class GGUFModelArchive:
    """Lazy selected-group and exact raw-tensor accessor for a complete archive."""

    def __init__(self, root: str | os.PathLike[str], *, source_path: str | os.PathLike[str] | None = None,
                 verify_payloads: bool = False):
        _reject_reparse_chain(Path(root), "model archive root")
        self.root = Path(root).resolve(strict=True)
        self.manifest = _read_json(self.root / MANIFEST)
        self.plan, self._catalog, _ = _validate_manifest(self.root, self.manifest, verify_payloads=verify_payloads)
        _inventory(self.root, self.manifest)
        self._groups = {}
        for receipt in self.manifest["groups"]:
            for local, expert in enumerate(receipt["expert_ids"]):
                self._groups[receipt["tensor_name"], expert] = (receipt, local)
        self._raw = {record["name"]: record for record in (self.manifest["backbone"] or {}).get("tensors", ())}
        self._source = None
        self._source_identity = None
        if source_path is not None:
            if self.plan.mode != "overlay":
                raise ArchiveError("full model archive does not require an original source")
            source = GGUFSource(source_path)
            try:
                identity = _stat_identity(source.path)
                if _source_receipt(source, "overlay") != self.manifest["source"] or _tensor_records(source) != self.manifest["catalog"]:
                    raise ArchiveError("overlay source does not match original GGUF fingerprint")
                for index, receipt in enumerate(self.manifest["groups"]):
                    group = self.plan.groups[index]
                    if source.selected_raw_sha256(group.tensor_name, group.expert_ids, rows_per_chunk=group.row_chunk) != receipt["source_sha256"]:
                        raise ArchiveError("overlay source selected group hash differs from receipt")
                _ensure_source(source.path, identity)
            except BaseException:
                source.close()
                raise
            self._source, self._source_identity = source, identity

    @property
    def serialized_bytes(self) -> int:
        return self.manifest["totals"]["serialized_bytes"]

    def _overlay_source(self) -> GGUFSource:
        if self._source is None:
            raise ArchiveError("missing overlay tensor requires the matching original GGUF source")
        _ensure_source(self._source.path, self._source_identity)
        return self._source

    @torch.no_grad()
    def apply_linear(self, tensor_name: str, expert_id: int, x: torch.Tensor) -> torch.Tensor:
        """Apply only the selected expert's stored group, or an uncovered overlay source row interval."""
        record = self._catalog.get(tensor_name)
        if record is None:
            raise KeyError(tensor_name)
        experts, out, inp = _bank_shape(record)
        if type(expert_id) is not int or not 0 <= expert_id < experts:
            raise IndexError("expert ID outside model tensor")
        if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != inp:
            raise ValueError("linear input must match the encoded feature width")
        entry = self._groups.get((tensor_name, expert_id))
        if entry is not None:
            receipt, local = entry
            codec = _verify_group(self.root, receipt, self.plan, receipt["index"], self._catalog,
                                  verify_hash=True, device=x.device)
            return codec.apply(local, x)
        if self.plan.mode != "overlay":
            raise ArchiveError("unchanged backbone tensor requires the original architecture runtime")
        source = self._overlay_source()
        rows = source.row_source(tensor_name, [expert_id])
        return torch.cat([F.linear(x, rows.read_rows(0, start, min(out, start + 128)).to(x.device, x.dtype))
                          for start in range(0, out, 128)], dim=-1)

    def iter_raw_tensor(self, tensor_name: str, *, chunk_size: int = COPY_CHUNK) -> Iterator[bytes]:
        """Stream original raw bytes. Full-mode backbone range hash is checked before yielding."""
        _positive(chunk_size, "raw read chunk size")
        if tensor_name not in self._catalog:
            raise KeyError(tensor_name)
        if self.plan.mode == "overlay":
            source = self._overlay_source()
            record = self._catalog[tensor_name]
            yield from _iter_range(source.path, record["data_offset"], record["payload_bytes"], chunk_size)
            _ensure_source(source.path, self._source_identity)
            return
        if tensor_name not in self._raw:
            raise ArchiveError("replaced expert bank has no original raw payload in the full archive")
        item = self._raw[tensor_name]
        path = _artifact(self.root, BACKBONE)
        if _range_hash(path, item["offset"], item["bytes"]) != item["sha256"]:
            raise ArchiveError("raw backbone tensor SHA256 mismatch")
        yield from _iter_range(path, item["offset"], item["bytes"], chunk_size)

    def raw_tensor_sha256(self, tensor_name: str) -> str:
        digest = hashlib.sha256()
        for chunk in self.iter_raw_tensor(tensor_name):
            digest.update(chunk)
        return digest.hexdigest()

    def read_raw_tensor(self, tensor_name: str) -> bytes:
        """Explicitly allocate one whole raw tensor; use iter_raw_tensor for large tensors."""
        return b"".join(self.iter_raw_tensor(tensor_name))

    def close(self):
        if self._source is not None:
            self._source.close()
            self._source = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
