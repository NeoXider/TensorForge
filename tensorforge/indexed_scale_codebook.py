"""Lossless indexed representation of an existing VQ scale tensor.

The original FP16 scale bits are stored once in a dictionary. Logical scale
IDs use a fixed number of little-endian contiguous bits in row-major
[expert,out,scale_group] order, with zero padding in the final byte. No dense
scale bank is retained by the indexed codec. This transformation preserves
all codewords, VQ indices and decoded weights of the supplied VectorCodebook.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from os import PathLike

import torch
import torch.nn.functional as F

from .codec import _check_scales, _load_safetensors, _positive_int, _save_safetensors, _shape_tuple
from .vector_codebook import VectorCodebook, _APPLY_TILE_ELEMENTS, _ceildiv


_FORMAT = "tensorforge-indexed-scale-vector-codebook-v1"
_INDEX_CHUNK = 1 << 18


def _index_bytes(count: int, bits: int) -> int:
    return (count * bits + 7) // 8


def _pack_scale_ids(count: int, bits: int, reader: Callable[[int, int], torch.Tensor]) -> torch.Tensor:
    """Pack CPU IDs with bounded integer scatter, without an N×bits array."""
    result = torch.zeros(_index_bytes(count, bits), dtype=torch.uint8)
    if bits == 0:
        return result
    for start in range(0, count, _INDEX_CHUNK):
        stop = min(start + _INDEX_CHUNK, count)
        ids = reader(start, stop).long()
        if ids.shape != (stop - start,) or ids.device.type != "cpu" or (ids < 0).any().item() or (ids >= 1 << bits).any().item():
            raise ValueError("invalid scale IDs for bit packing")
        positions = torch.arange(start, stop, dtype=torch.int64) * bits
        byte = positions // 8
        shifted = ids << (positions % 8)
        # Each contribution covers disjoint bits of a byte. Integer addition
        # is therefore exactly OR, including overlaps across chunk boundaries.
        for offset in range(3):
            targets = byte + offset
            values = ((shifted >> (8 * offset)) & 255).to(torch.uint8)
            valid = targets < result.numel()
            result.index_add_(0, targets[valid], values[valid])
    return result


def _read_scale_ids(codes: torch.Tensor, bits: int, start: int, stop: int) -> torch.Tensor:
    """Decode one contiguous ID interval from at most three bytes per ID."""
    if bits == 0:
        return torch.zeros(stop - start, dtype=torch.long, device=codes.device)
    positions = torch.arange(start, stop, dtype=torch.int64, device=codes.device) * bits
    indices = positions // 8
    word = codes[indices].long()
    for offset in (1, 2):
        targets = indices + offset
        valid = targets < codes.numel()
        values = codes[targets.clamp_max(codes.numel() - 1)].long()
        word |= torch.where(valid, values << (8 * offset), 0)
    return (word >> (positions % 8)) & ((1 << bits) - 1)


@dataclass(frozen=True)
class IndexedScaleVectorCodebook:
    """Existing VQ dictionaries/indices with exact dictionary-coded FP16 scales."""

    shape: tuple[int, int, int]
    block_size: int
    scale_group_size: int
    codebooks: torch.Tensor
    codes: torch.Tensor
    scale_table: torch.Tensor
    scale_codes: torch.Tensor
    scale_bits: int

    def __post_init__(self) -> None:
        experts, out, inp = _shape_tuple(self.shape, ndim=3)
        object.__setattr__(self, "shape", (experts, out, inp))
        _positive_int(self.block_size, "block_size")
        _positive_int(self.scale_group_size, "scale_group_size")
        values = (self.codebooks, self.codes, self.scale_table, self.scale_codes)
        if any(not isinstance(value, torch.Tensor) or value.layout != torch.strided for value in values):
            raise ValueError("indexed scale payload members must be strided tensors")
        if self.codebooks.dtype != torch.float16 or self.codebooks.ndim != 3:
            raise ValueError("codebooks must be FP16 [stages,K,block_size]")
        stages, size, width = self.codebooks.shape
        if stages not in (1, 2) or not 1 <= size <= 256 or width != self.block_size:
            raise ValueError("invalid codebook geometry")
        if self.codes.dtype != torch.uint8 or tuple(self.codes.shape) != (stages, experts, out, _ceildiv(inp, self.block_size)):
            raise ValueError("VQ codes must have matching uint8 block dimensions")
        if self.scale_table.dtype != torch.float16 or self.scale_table.ndim != 1 or not self.scale_table.numel():
            raise ValueError("scale table must be a nonempty flat FP16 tensor")
        if self.scale_codes.dtype != torch.uint8 or self.scale_codes.ndim != 1:
            raise ValueError("scale codes must be flat packed uint8")
        if any(value.device != self.codebooks.device for value in values):
            raise ValueError("indexed scale payload tensors must use the same device")
        if not torch.isfinite(self.codebooks).all().item():
            raise ValueError("codebook values must be finite")
        if torch.count_nonzero(self.codebooks[:, 0]).item():
            raise ValueError("codeword zero must be an exact zero vector")
        if size < 256 and self.codes.max().item() >= size:
            raise ValueError("VQ code index outside the dictionary")
        _check_scales(self.scale_table)
        table_bits = self.scale_table.contiguous().view(torch.int16)
        unique = table_bits.numel()
        if torch.unique(table_bits).numel() != unique:
            raise ValueError("scale table must contain unique FP16 bit patterns")
        expected_bits = (unique - 1).bit_length()
        if type(self.scale_bits) is not int or self.scale_bits != expected_bits or not 0 <= self.scale_bits <= 15:
            raise ValueError("scale bit width must match the unique FP16 dictionary size")
        count = experts * out * self.scale_shape[-1]
        if self.scale_codes.numel() != _index_bytes(count, self.scale_bits):
            raise ValueError("packed scale code length does not match shape and bit width")
        used = count * self.scale_bits % 8
        if used and int(self.scale_codes[-1].item()) >> used:
            raise ValueError("unused tail padding bits must be zero")
        # Verify directly on packed indices in bounded chunks. No dense FP16
        # scale tensor is built during construction or loading.
        if self.scale_bits and unique != 1 << self.scale_bits:
            for start in range(0, count, _INDEX_CHUNK):
                ids = _read_scale_ids(self.scale_codes, self.scale_bits, start, min(start + _INDEX_CHUNK, count))
                if (ids >= unique).any().item():
                    raise ValueError("packed scale index outside the scale dictionary")

    @property
    def scale_shape(self) -> tuple[int, int, int]:
        experts, out, inp = self.shape
        return experts, out, _ceildiv(inp, self.scale_group_size)

    @property
    def stages(self) -> int:
        return self.codebooks.shape[0]

    @property
    def codebook_size(self) -> int:
        return self.codebooks.shape[1]

    @property
    def nbytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in
                   (self.codebooks, self.codes, self.scale_table, self.scale_codes))

    def _check_index(self, idx: int) -> None:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the indexed scale bank")

    def selected_scales(self, idx: int, start: int = 0, stop: int | None = None) -> torch.Tensor:
        """Reconstruct exact FP16 scale bits for only requested expert rows."""
        self._check_index(idx)
        _, out, groups = self.scale_shape
        if stop is None:
            stop = out
        if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= out:
            raise IndexError("row interval outside the indexed scale bank")
        first = (idx * out + start) * groups
        last = (idx * out + stop) * groups
        result = torch.empty(last - first, dtype=torch.float16, device=self.scale_table.device)
        if self.scale_bits == 0:
            result.copy_(self.scale_table[0].expand_as(result))
        else:
            for begin in range(first, last, _INDEX_CHUNK):
                end = min(begin + _INDEX_CHUNK, last)
                ids = _read_scale_ids(self.scale_codes, self.scale_bits, begin, end)
                if (ids >= self.scale_table.numel()).any().item():
                    raise ValueError("packed scale index outside the scale dictionary")
                result[begin - first:end - first] = self.scale_table[ids]
        return result.reshape(stop - start, groups)

    def selected_vector_view(self, idx: int) -> VectorCodebook:
        """Expose transient ordinary E=1 codec for selected native execution."""
        self._check_index(idx)
        return VectorCodebook((1, *self.shape[1:]), self.block_size, self.scale_group_size,
                              self.codebooks, self.codes[:, idx:idx + 1], self.selected_scales(idx).unsqueeze(0))

    def _decode_rows(self, idx: int, start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
        inp = self.shape[-1]
        rows = stop - start
        blocks = _ceildiv(inp, self.block_size)
        decoded = torch.zeros((rows, blocks, self.block_size), dtype=torch.float32, device=self.codes.device)
        for stage in range(self.stages):
            labels = self.codes[stage, idx, start:stop].long()
            decoded.add_(self.codebooks[stage][labels].float())
        values = decoded.reshape(rows, -1)[:, :inp]
        column_groups = torch.arange(inp, device=self.scale_table.device) // self.scale_group_size
        scales = self.selected_scales(idx, start, stop).index_select(-1, column_groups).float()
        return (values * scales).to(dtype)

    def _tile_rows(self) -> int:
        padded = _ceildiv(self.shape[-1], self.block_size) * self.block_size
        return max(1, min(self.shape[1], _APPLY_TILE_ELEMENTS // padded))

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        self._check_index(idx)
        if not dtype.is_floating_point:
            raise TypeError("expert_weight requires a floating-point dtype")
        tile = self._tile_rows()
        return torch.cat([self._decode_rows(idx, start, min(start + tile, self.shape[1]), dtype)
                          for start in range(0, self.shape[1], tile)], dim=0)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        self._check_index(idx)
        if (not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0
                or x.shape[-1] != self.shape[-1] or x.device != self.codes.device):
            raise ValueError("indexed scale input geometry or device mismatch")
        tile = self._tile_rows()
        return torch.cat([F.linear(x, self._decode_rows(idx, start, min(start + tile, self.shape[1]), x.dtype))
                          for start in range(0, self.shape[1], tile)], dim=-1)

    def to(self, device: torch.device | str) -> IndexedScaleVectorCodebook:
        return IndexedScaleVectorCodebook(self.shape, self.block_size, self.scale_group_size,
                                          self.codebooks.to(device), self.codes.to(device), self.scale_table.to(device),
                                          self.scale_codes.to(device), self.scale_bits)

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        return {"codebooks": self.codebooks, "codes": self.codes, "scale_table": self.scale_table, "scale_codes": self.scale_codes}, {
            "format": _FORMAT, "shape": self.shape, "block_size": self.block_size,
            "scale_group_size": self.scale_group_size, "scale_bits": self.scale_bits,
        }

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], metadata: dict) -> IndexedScaleVectorCodebook:
        if not isinstance(tensors, dict) or set(tensors) != {"codebooks", "codes", "scale_table", "scale_codes"}:
            raise ValueError("invalid indexed scale tensor state")
        expected = {"format", "shape", "block_size", "scale_group_size", "scale_bits"}
        if not isinstance(metadata, dict) or set(metadata) != expected or metadata["format"] != _FORMAT:
            raise ValueError("invalid indexed scale metadata")
        return cls(_shape_tuple(metadata["shape"], ndim=3), metadata["block_size"], metadata["scale_group_size"],
                   tensors["codebooks"], tensors["codes"], tensors["scale_table"], tensors["scale_codes"], metadata["scale_bits"])

    def save(self, path: str | PathLike[str]) -> None:
        tensors, metadata = self.tensor_state()
        _save_safetensors(path, tensors, metadata)

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> IndexedScaleVectorCodebook:
        tensors, metadata = _load_safetensors(path)
        return cls.from_tensor_state(tensors, metadata).to(device)


@torch.no_grad()
def pack_indexed_scales(codec: VectorCodebook) -> IndexedScaleVectorCodebook | VectorCodebook:
    """Compress exactly the FP16 scale bits when strictly smaller than FP16.

    CPU fitting sorts unique raw bit patterns, then builds packed IDs in
    bounded chunks. The returned codec shares the existing VQ codebook and
    indices; no source scale bank is retained. The ordinary codec is returned
    unchanged if storing the dictionary and IDs would provide no savings.
    """
    if not isinstance(codec, VectorCodebook) or codec.codes.device.type != "cpu":
        raise ValueError("indexed scale packing requires a CPU VectorCodebook")
    flat_bits = codec.scales.contiguous().view(torch.int16).reshape(-1)
    unique = torch.unique(flat_bits, sorted=True)
    count, size = flat_bits.numel(), unique.numel()
    bits = (size - 1).bit_length()
    if size * 2 + _index_bytes(count, bits) >= count * 2:
        return codec
    scale_codes = _pack_scale_ids(count, bits, lambda start, stop: torch.searchsorted(unique, flat_bits[start:stop]))
    return IndexedScaleVectorCodebook(codec.shape, codec.block_size, codec.scale_group_size,
                                      codec.codebooks, codec.codes, unique.view(torch.float16), scale_codes, bits)
