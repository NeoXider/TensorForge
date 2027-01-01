"""Inference-only packed embeddings and output projections.

Packed rows share the existing INT4 codec: nibbles are laid out globally in
row-major order, even when the padded row width is odd. Quantization scales
and codes are buffers, so a tied input/output table can be shared as the
same module without duplicating any encoded bytes.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .codec import PackedInt4, pack_int4


def unique_storage_nbytes(tensors: Iterable[torch.Tensor]) -> int:
    """Actual bytes of distinct backing tensor storages, including padding.

    Two views of one storage count once. This accounts for resident tensor
    buffers, not allocator overhead, temporary decoded matrices or files.
    """
    seen: set[tuple[torch.device, int]] = set()
    total = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if not size:
            continue
        key = (tensor.device, storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += size
    return total


def same_weight_alias(left: torch.Tensor, right: torch.Tensor) -> bool:
    """True only for two views addressing the exact same weight elements."""
    return (
        left.device == right.device
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.storage_offset() == right.storage_offset()
        and left.numel() > 0
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    )


class PackedInt4Weight(nn.Module):
    """A two-dimensional shared INT4 table with selected-row reconstruction."""

    def __init__(self, packed: PackedInt4):
        super().__init__()
        if len(packed.shape) != 2:
            raise ValueError("embedding or output weight must be two dimensional")
        self.rows, self.cols = packed.shape
        self.group_size = packed.group_size
        self.groups = math.ceil(self.cols / self.group_size)
        self.row_stride = self.groups * self.group_size
        self.register_buffer("codes", packed.codes.detach().clone())
        # Integer view preserves exact FP16 scales across module dtype casts.
        self.register_buffer("scale_bits", packed.scales.detach().view(torch.int16).clone())

    @classmethod
    def from_weight(cls, weight: torch.Tensor, group_size: int = 64) -> PackedInt4Weight:
        return cls(pack_int4(weight, group_size))

    @property
    def nbytes(self) -> int:
        return unique_storage_nbytes(self.buffers())

    def packed(self) -> PackedInt4:
        return PackedInt4(
            self.codes, self.scale_bits.view(torch.float16), (self.rows, self.cols), self.group_size
        )

    @torch.no_grad()
    def selected_rows(self, indices: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Decode only requested rows, preserving arbitrary index shape."""
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("embedding indices must be int32 or int64")
        if indices.device != self.codes.device:
            raise ValueError("embedding indices must be on the packed weight device")
        if not dtype.is_floating_point:
            raise TypeError("decoded embedding dtype must be floating point")
        if indices.numel() == 0:
            return torch.empty((*indices.shape, self.cols), dtype=dtype, device=indices.device)
        flat = indices.reshape(-1).to(torch.long)
        if flat.min() < 0 or flat.max() >= self.rows:
            raise IndexError("embedding row outside packed table")
        # De-duplicate repeated token IDs to avoid decoding them repeatedly.
        # The offsets count nibbles, not bytes: odd padded row widths may
        # begin in the high nibble of a byte shared with the previous row.
        selected, restore = torch.unique(flat, sorted=True, return_inverse=True)
        offsets = (
            selected[:, None] * self.row_stride
            + torch.arange(self.row_stride, device=flat.device)
        )
        bytes_ = self.codes[offsets // 2]
        shift = ((offsets & 1) * 4).to(torch.uint8)
        nibbles = (bytes_ >> shift) & 0x0F
        signed = nibbles.to(torch.int8).sub_(8).reshape(-1, self.groups, self.group_size)
        scales = self.scale_bits.view(torch.float16).index_select(0, selected)
        values = (signed.float() * scales.float().unsqueeze(-1)).reshape(-1, self.row_stride)
        values = values[:, :self.cols].to(dtype)
        return values.index_select(0, restore).reshape(*indices.shape, self.cols)


class PackedInt4Embedding(nn.Module):
    """Drop-in inference lookup; no dense weight table or training gradients."""

    def __init__(
        self, encoded: PackedInt4Weight, dtype: torch.dtype = torch.float32,
        padding_idx: int | None = None,
    ):
        super().__init__()
        if not dtype.is_floating_point:
            raise TypeError("embedding output dtype must be floating point")
        self.encoded = encoded
        self.num_embeddings = encoded.rows
        self.embedding_dim = encoded.cols
        self.padding_idx = padding_idx
        # Zero-sized floating buffer tracks normal module.to(dtype=...) while
        # the encoded weights stay integer. Padding rows retain their values.
        self.register_buffer("_output_dtype", torch.empty(0, dtype=dtype, device=encoded.codes.device))

    @classmethod
    def from_embedding(cls, source: nn.Embedding, group_size: int = 64) -> PackedInt4Embedding:
        if source.max_norm is not None:
            raise ValueError("max_norm changes the embedding weights and is unsupported")
        return cls(
            PackedInt4Weight.from_weight(source.weight, group_size),
            source.weight.dtype, source.padding_idx,
        )

    @property
    def nbytes(self) -> int:
        return self.encoded.nbytes

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        # torch.nn.Embedding does not zero the padding row during forward:
        # its training gradients are special, but its stored values are read.
        return self.encoded.selected_rows(indices, self._output_dtype.dtype)


class PackedInt4OutputHead(nn.Module):
    """Reference linear over packed rows, decoding bounded row chunks."""

    def __init__(
        self, encoded: PackedInt4Weight, bias: torch.Tensor | None = None,
        chunk_rows: int = 4096,
    ):
        super().__init__()
        if type(chunk_rows) is not int or chunk_rows <= 0:
            raise ValueError("chunk_rows must be a positive integer")
        self.encoded = encoded
        self.in_features, self.out_features = encoded.cols, encoded.rows
        self.chunk_rows = chunk_rows
        if bias is not None and tuple(bias.shape) != (self.out_features,):
            raise ValueError("bias shape must match output weight rows")
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    @property
    def nbytes(self) -> int:
        return unique_storage_nbytes(self.buffers())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError("expected floating inputs with matching final dimension")
        if x.device != self.encoded.codes.device:
            raise ValueError("head inputs must be on the packed weight device")
        # A small projection can use the regular packed INT4 dequantizer
        # directly. This avoids creating row-index tensors for every matmul.
        if self.out_features <= self.chunk_rows:
            bias = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, self.encoded.packed().dequantize(x.dtype), bias)
        chunks = []
        for start in range(0, self.out_features, self.chunk_rows):
            end = min(start + self.chunk_rows, self.out_features)
            index = torch.arange(start, end, device=x.device)
            decoded = self.encoded.selected_rows(index, x.dtype)
            bias = None if self.bias is None else self.bias[start:end].to(x.dtype)
            chunks.append(F.linear(x, decoded, bias))
        return torch.cat(chunks, dim=-1)


def pack_embedding_and_head(
    embedding: nn.Embedding, head: nn.Linear, group_size: int = 64, chunk_rows: int = 4096,
) -> tuple[PackedInt4Embedding, PackedInt4OutputHead, bool]:
    """Share one encoding only if the original weights actually alias."""
    if embedding.max_norm is not None:
        raise ValueError("max_norm changes the embedding weights and is unsupported")
    tied = same_weight_alias(embedding.weight, head.weight)
    encoded = PackedInt4Weight.from_weight(embedding.weight, group_size)
    head_encoded = encoded if tied else PackedInt4Weight.from_weight(head.weight, group_size)
    return (
        PackedInt4Embedding(encoded, embedding.weight.dtype, embedding.padding_idx),
        PackedInt4OutputHead(head_encoded, head.bias, chunk_rows),
        tied,
    )
