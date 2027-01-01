"""Bounded, read-only row access to complete local GGUF quantized tensors.

The optional llama.cpp gguf-py library interprets file metadata and performs
quantization-specific decoding. TensorForge supplies only the selected input
blocks for a contiguous interval of output rows. No tensor-wide decoded bank
or writable GGUF mapping is created.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import threading

import torch

from .row_source import RowSource


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Immutable GGUF descriptor, with no reference to the underlying mapping."""

    name: str
    quant_type: str
    gguf_shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    n_elements: int
    payload_bytes: int
    data_offset: int
    row_bytes: int
    row_supported: bool

    @property
    def bank_shape(self) -> tuple[int, int, int] | None:
        if len(self.logical_shape) == 2:
            return (1, *self.logical_shape)
        if len(self.logical_shape) == 3:
            return self.logical_shape
        return None


def _file_identity(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _optional_dependencies():
    """Do not require or install gguf-py on TensorForge's default import path."""
    try:
        import gguf
        import numpy as np
        from gguf import quants
    except ImportError as error:
        raise RuntimeError("GGUFSource requires a local gguf-py on PYTHONPATH (see docs/gguf-row-source.md)") from error
    return gguf, np, quants


def _close_reader(reader) -> None:
    """Drop internal GGUF views and deterministically release the owned memmap."""
    if reader is None:
        return
    mapping = getattr(reader, "data", None)
    reader.tensors.clear()
    reader.fields.clear()
    handle = getattr(mapping, "_mmap", None)
    if handle is not None:
        handle.close()


class GGUFSource:
    """Context-managed GGUF metadata and selected-expert row access.

    Use a complete local `.gguf` only, with the llama.cpp gguf-py reader on
    the process's Python path. Logical shape is the reverse of the stored GGUF
    dimensions. A 3D `[in,out,experts]` tensor is exposed as `[experts,out,in]`;
    a 2D `[in,out]` tensor is exposed as `[1,out,in]`. Other ranks can be
    inspected as descriptors but cannot be used as a row source.

    Consumers receive independent finite CPU FP32 values for the requested
    rows. Row sources remain valid until this source is closed. Calls and close
    are serialized on the owned read-only mapping.
    """

    def __init__(self, path: str | os.PathLike[str]):
        requested = Path(path)
        if requested.suffix.lower() != ".gguf":
            raise ValueError("GGUFSource requires a complete .gguf file, not a partial download")
        resolved = requested.resolve(strict=True)
        if resolved.suffix.lower() != ".gguf" or not resolved.is_file():
            raise ValueError("GGUFSource requires a complete local .gguf file")
        self.path = resolved
        self._identity = _file_identity(resolved)
        if self._identity[2] <= 0:
            raise ValueError("empty GGUF file")
        self._lock = threading.RLock()
        self._reader = None
        self._tensors = {}
        self._infos = {}
        self._architecture = None
        self._data_offset = 0
        self._gguf, self._np, self._quants = _optional_dependencies()
        try:
            self._reader = self._gguf.GGUFReader(resolved, mode="r")
            self._validate_reader()
            self._ensure_open_stable()
        except BaseException:
            self.close()
            raise

    def _ensure_open_stable(self) -> None:
        if self._reader is None:
            raise RuntimeError("GGUF source is closed")
        if _file_identity(self.path) != self._identity:
            raise RuntimeError("GGUF source file metadata changed while open")

    def _validate_reader(self) -> None:
        reader, np = self._reader, self._np
        if reader.byte_order != "I" or sys.byteorder != "little":
            raise ValueError("GGUF row decoding requires little-endian native-order data")
        if reader.data.flags.writeable or reader.data.nbytes != self._identity[2]:
            raise ValueError("GGUF reader must map exact complete file read-only")
        data_offset, alignment = int(reader.data_offset), int(reader.alignment)
        if data_offset < 0 or data_offset > self._identity[2] or alignment <= 0 or data_offset % alignment:
            raise ValueError("invalid GGUF data offset or alignment")
        self._data_offset = data_offset
        field = reader.get_field("general.architecture")
        if field is not None:
            architecture = field.contents()
            if not isinstance(architecture, str) or not architecture:
                raise ValueError("invalid GGUF architecture metadata")
            self._architecture = architecture
        typed = {"F16": np.dtype(np.float16), "F32": np.dtype(np.float32), "F64": np.dtype(np.float64),
                 "I8": np.dtype(np.int8), "I16": np.dtype(np.int16), "I32": np.dtype(np.int32), "I64": np.dtype(np.int64)}
        intervals = []
        for tensor in reader.tensors:
            name = tensor.name
            if not isinstance(name, str) or not name or name in self._infos:
                raise ValueError("duplicate or invalid logical GGUF tensor name")
            shape = tuple(int(dimension) for dimension in tensor.shape)
            if not shape or any(dimension <= 0 for dimension in shape):
                raise ValueError(f"invalid GGUF tensor shape: {name}")
            logical = tuple(reversed(shape))
            qtype = tensor.tensor_type
            block, type_bytes = self._gguf.GGML_QUANT_SIZES[qtype]
            if block <= 0 or type_bytes <= 0 or shape[0] % block:
                raise ValueError(f"GGUF tensor input width is not aligned to its quantization block: {name}")
            row_bytes = shape[0] // block * type_bytes
            elements = math.prod(shape)
            expected_bytes = math.prod(shape[1:]) * row_bytes
            offset = int(tensor.data_offset)
            if (tensor.n_elements != elements or tensor.n_bytes != expected_bytes or offset < data_offset
                    or (offset - data_offset) % alignment or offset + expected_bytes > self._identity[2]):
                raise ValueError(f"GGUF tensor payload geometry or file bounds mismatch: {name}")
            expected_dtype = typed.get(qtype.name, np.dtype(np.uint8))
            expected_shape = logical if qtype.name in typed else (*logical[:-1], row_bytes)
            if (tensor.data.dtype != expected_dtype or tensor.data.shape != expected_shape
                    or tensor.data.nbytes != expected_bytes or not tensor.data.flags.c_contiguous
                    or tensor.data.flags.writeable):
                raise ValueError(f"GGUF tensor raw mapping shape/dtype/size mismatch: {name}")
            intervals.append((offset, offset + expected_bytes))
            # Official gguf-py supports only its implemented decoder registry
            # and direct FP32/FP16. Header inspection remains universal.
            supported = (qtype.name in ("F32", "F16") or qtype in self._quants._type_traits) and len(shape) in (2, 3)
            self._infos[name] = GGUFTensorInfo(name, qtype.name, shape, logical, elements, expected_bytes,
                                               offset, row_bytes, supported)
            self._tensors[name] = tensor
        ordered = sorted(intervals)
        if any(first[1] > second[0] for first, second in zip(ordered, ordered[1:])):
            raise ValueError("overlapping GGUF tensor payloads")

    @property
    def closed(self) -> bool:
        return self._reader is None

    @property
    def architecture(self) -> str | None:
        return self._architecture

    @property
    def file_size_bytes(self) -> int:
        return self._identity[2]

    @property
    def data_offset(self) -> int:
        return self._data_offset

    @property
    def tensor_payload_bytes(self) -> int:
        return sum(info.payload_bytes for info in self._infos.values())

    def tensor_names(self) -> tuple[str, ...]:
        """Logical GGUF tensor names in header order."""
        return tuple(self._infos)

    def tensor_info(self, tensor_name: str) -> GGUFTensorInfo:
        return self._infos[tensor_name]

    def tensor_infos(self) -> tuple[GGUFTensorInfo, ...]:
        return tuple(self._infos.values())

    def _selection(self, tensor_name: str, expert_ids: Sequence[int] | None):
        info = self.tensor_info(tensor_name)
        if not info.row_supported or info.bank_shape is None:
            raise ValueError(f"GGUF tensor does not have supported 2D/3D row decoding: {tensor_name} ({info.quant_type})")
        experts, out, inp = info.bank_shape
        ids = tuple(range(experts)) if expert_ids is None else tuple(expert_ids)
        if (not ids or any(type(index) is not int or not 0 <= index < experts for index in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("expert_ids must be distinct valid expert integers in desired order")
        return info, ids, out, inp

    @staticmethod
    def _row_interval(out: int, start: int, stop: int | None) -> tuple[int, int]:
        end = out if stop is None else stop
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= out:
            raise ValueError("row interval outside GGUF tensor")
        return start, end

    def _raw_rows(self, info: GGUFTensorInfo, expert: int, start: int, stop: int):
        tensor = self._tensors[info.name]
        raw = tensor.data[start:stop] if len(info.gguf_shape) == 2 else tensor.data[expert, start:stop]
        if not raw.flags.c_contiguous or raw.flags.writeable or raw.nbytes != (stop - start) * info.row_bytes:
            raise RuntimeError("GGUF selected row mapping changed geometry or read-only state")
        return raw

    def row_source(self, tensor_name: str, expert_ids: Sequence[int] | None = None) -> RowSource:
        """Expose a fixed ordered subset of one tensor with bounded row decoding."""
        with self._lock:
            self._ensure_open_stable()
            info, ids, out, inp = self._selection(tensor_name, expert_ids)

        def reader(expert: int, start: int, stop: int) -> torch.Tensor:
            with self._lock:
                self._ensure_open_stable()
                raw = self._raw_rows(info, ids[expert], start, stop)
                decoded = self._quants.dequantize(raw, self._tensors[tensor_name].tensor_type)
                if decoded.shape != (stop - start, inp) or decoded.dtype != self._np.dtype(self._np.float32):
                    raise ValueError("official GGUF decoder returned an unexpected row shape or dtype")
                if not self._np.isfinite(decoded).all():
                    raise ValueError("nonfinite decoded GGUF rows")
                # F32 dequantization can return the original read-only mmap
                # view. Always give callers owned, writable row storage that
                # remains safe after the source context closes.
                owned = self._np.array(decoded, dtype=self._np.float32, copy=True, order="C")
                self._ensure_open_stable()
                return torch.from_numpy(owned).detach()

        return RowSource((len(ids), out, inp), "cpu", reader)

    def selected_payload_bytes(self, tensor_name: str, expert_ids: Sequence[int] | None = None, *,
                               row_start: int = 0, row_stop: int | None = None) -> int:
        """Raw selected tensor bytes, excluding GGUF header and alignment padding."""
        with self._lock:
            self._ensure_open_stable()
            info, ids, out, _ = self._selection(tensor_name, expert_ids)
            start, stop = self._row_interval(out, row_start, row_stop)
            return len(ids) * (stop - start) * info.row_bytes

    def selected_raw_sha256(self, tensor_name: str, expert_ids: Sequence[int] | None = None, *,
                            row_start: int = 0, row_stop: int | None = None, rows_per_chunk: int = 128) -> str:
        """Hash exact raw selected row bytes, in caller expert order and ascending row order."""
        if type(rows_per_chunk) is not int or rows_per_chunk <= 0:
            raise ValueError("rows_per_chunk must be a positive integer")
        with self._lock:
            self._ensure_open_stable()
            info, ids, out, _ = self._selection(tensor_name, expert_ids)
            start, stop = self._row_interval(out, row_start, row_stop)
            digest = hashlib.sha256()
            for expert in ids:
                for first in range(start, stop, rows_per_chunk):
                    self._ensure_open_stable()
                    raw = self._raw_rows(info, expert, first, min(stop, first + rows_per_chunk))
                    digest.update(memoryview(raw.view(self._np.uint8).reshape(-1)))
            self._ensure_open_stable()
            return digest.hexdigest()

    def close(self) -> None:
        with self._lock:
            reader, self._reader = self._reader, None
            self._tensors.clear()
            _close_reader(reader)

    def __enter__(self):
        with self._lock:
            self._ensure_open_stable()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
