"""Deterministic residual vector codebooks with full expert identity.

This reference codec uses one or two shared dictionaries of FP16 vectors.
Each vector block has one uint8 dictionary index per stage. Row-local
max-absolute FP16 scales normalize weights once before residual coding.
Neither expert count nor matrix rank is explicitly reduced.

Fitting uses bounded distance chunks and a deterministic sample of weight
blocks. The selected-expert operator expands only a bounded output-row tile
at a time; it does not allocate the decoded bank.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from os import PathLike

import torch
import torch.nn.functional as F

from .codec import _check_scales, _load_safetensors, _positive_int, _save_safetensors, _shape_tuple


_FORMAT = "tensorforge-vector-codebook-v1"
_SCALE_METHOD = "maxabs_fp16"
_APPLY_TILE_ELEMENTS = 262144


def _ceildiv(value: int, step: int) -> int:
    return (value + step - 1) // step


@dataclass(frozen=True)
class VectorCodebook:
    """Full-rank vector-coded matrix bank with canonical shape (E, out, in).

    The payload consists solely of codebooks, codes and scales. Metadata
    records the row-block and scale-group widths, which need not divide each
    other. The final partial vector block still contributes an index per
    stage, and the final partial scale group contributes one scale; both
    are counted in nbytes. Codeword zero is reserved
    for an exact zero vector in every stage.
    """

    shape: tuple[int, int, int]
    block_size: int
    scale_group_size: int
    codebooks: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor

    def __post_init__(self) -> None:
        experts, out, inp = _shape_tuple(self.shape, ndim=3)
        object.__setattr__(self, "shape", (experts, out, inp))
        _positive_int(self.block_size, "block_size")
        _positive_int(self.scale_group_size, "scale_group_size")
        if not all(isinstance(t, torch.Tensor) for t in (self.codebooks, self.codes, self.scales)):
            raise ValueError("payload members must be tensors")
        if self.codebooks.dtype != torch.float16 or self.codebooks.ndim != 3:
            raise ValueError("codebooks must be FP16 [stages,K,block_size]")
        stages, size, width = self.codebooks.shape
        if stages not in (1, 2) or not 1 <= size <= 256 or width != self.block_size:
            raise ValueError("invalid codebook geometry")
        expected_codes = (stages, experts, out, _ceildiv(inp, self.block_size))
        expected_scales = (experts, out, _ceildiv(inp, self.scale_group_size))
        if self.codes.dtype != torch.uint8 or tuple(self.codes.shape) != expected_codes:
            raise ValueError("code indices must be uint8 with matching block dimensions")
        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != expected_scales:
            raise ValueError("scale shape or dtype does not match metadata")
        if self.codes.device != self.codebooks.device or self.scales.device != self.codes.device:
            raise ValueError("all codebook payload tensors must be on the same device")
        if not torch.isfinite(self.codebooks).all().item():
            raise ValueError("codebook values must be finite")
        if torch.count_nonzero(self.codebooks[:, 0]).item():
            raise ValueError("codeword zero must be an exact zero vector")
        _check_scales(self.scales)
        if size < 256 and self.codes.max().item() >= size:
            raise ValueError("code index outside the dictionary")

    @property
    def stages(self) -> int:
        return self.codebooks.shape[0]

    @property
    def codebook_size(self) -> int:
        return self.codebooks.shape[1]

    @property
    def nbytes(self) -> int:
        """Resident tensor payload bytes, including scales, indices and codebooks."""
        return sum(t.numel() * t.element_size() for t in (self.codebooks, self.codes, self.scales))

    def to(self, device: torch.device | str) -> VectorCodebook:
        return VectorCodebook(
            self.shape, self.block_size, self.scale_group_size,
            self.codebooks.to(device), self.codes.to(device), self.scales.to(device),
        )

    def _check_index(self, idx: int) -> None:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the encoded bank")

    def _decode_rows(self, idx: int, start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
        inp = self.shape[-1]
        rows = stop - start
        blocks = _ceildiv(inp, self.block_size)
        decoded = torch.zeros(
            (rows, blocks, self.block_size), dtype=torch.float32, device=self.codes.device
        )
        for stage in range(self.stages):
            labels = self.codes[stage, idx, start:stop].long()
            decoded.add_(self.codebooks[stage][labels].float())
        values = decoded.reshape(rows, -1)[:, :inp]
        column_groups = torch.arange(inp, device=self.scales.device) // self.scale_group_size
        scales = self.scales[idx, start:stop].index_select(-1, column_groups).float()
        return (values * scales).to(dtype)

    def _tile_rows(self) -> int:
        padded_in = _ceildiv(self.shape[-1], self.block_size) * self.block_size
        return max(1, min(self.shape[1], _APPLY_TILE_ELEMENTS // padded_in))

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize one decoded matrix for inspection or quality evaluation."""
        self._check_index(idx)
        if not dtype.is_floating_point:
            raise TypeError("expert_weight requires a floating-point dtype")
        tile = self._tile_rows()
        return torch.cat([
            self._decode_rows(idx, start, min(self.shape[1], start + tile), dtype)
            for start in range(0, self.shape[1], tile)
        ], dim=0)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply one expert, decoding only selected output-row tiles."""
        self._check_index(idx)
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != self.shape[-1]:
            raise ValueError("input must be floating point with the encoded input dimension")
        if x.device != self.codes.device:
            raise ValueError("input and codebook must be on the same device")
        tile = self._tile_rows()
        return torch.cat([
            F.linear(x, self._decode_rows(idx, start, min(self.shape[1], start + tile), x.dtype))
            for start in range(0, self.shape[1], tile)
        ], dim=-1)

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        """Composable tensor state and versioned, JSON-compatible metadata."""
        return (
            {"codebooks": self.codebooks, "codes": self.codes, "scales": self.scales},
            {
                "format": _FORMAT, "scale_method": _SCALE_METHOD, "shape": self.shape,
                "block_size": self.block_size, "scale_group_size": self.scale_group_size,
            },
        )

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], metadata: dict) -> VectorCodebook:
        """Validate a tensor payload and all required geometry before using it."""
        if not isinstance(tensors, dict) or set(tensors) != {"codebooks", "codes", "scales"}:
            raise ValueError("invalid vector codebook tensor state")
        required = {"format", "scale_method", "shape", "block_size", "scale_group_size"}
        if (
            not isinstance(metadata, dict) or set(metadata) != required
            or metadata["format"] != _FORMAT or metadata["scale_method"] != _SCALE_METHOD
        ):
            raise ValueError("invalid vector codebook metadata")
        return cls(
            _shape_tuple(metadata["shape"], ndim=3), metadata["block_size"],
            metadata["scale_group_size"], tensors["codebooks"], tensors["codes"],
            tensors["scales"],
        )

    def save(self, path: str | PathLike[str]) -> None:
        tensors, metadata = self.tensor_state()
        _save_safetensors(path, tensors, metadata)

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> VectorCodebook:
        tensors, metadata = _load_safetensors(path)
        return cls.from_tensor_state(tensors, metadata).to(device)


def _group_scales(weights: torch.Tensor, scale_group_size: int, block_size: int,
                  chunk_size: int) -> torch.Tensor:
    """Max absolute weight per row group, rounded before normalization."""
    rows, inp = weights.shape
    groups = _ceildiv(inp, scale_group_size)
    # A group wider than a row need not physically pad to that group width.
    group_width = min(inp, scale_group_size)
    padded = groups * group_width
    row_chunk = max(1, chunk_size * block_size // padded)
    scales = torch.empty((rows, groups), dtype=torch.float16, device=weights.device)
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        values = weights[start:stop].float()
        if not torch.isfinite(values).all().item():
            raise ValueError("cannot quantize nonfinite weights in FP32")
        if padded != inp:
            values = F.pad(values, (0, padded - inp))
        maxima = values.reshape(stop - start, groups, group_width).abs().amax(dim=-1)
        # Zeros use unit scale; tiny nonzero groups use the smallest positive
        # FP16 subnormal if needed. Reject overflow instead of silent saturation.
        scales[start:stop] = torch.where(
            maxima == 0, torch.ones_like(maxima), maxima.clamp_min(2**-24),
        ).half()
    _check_scales(scales)
    return scales


def _read_blocks(
    weights: torch.Tensor, scales: torch.Tensor, indices: torch.Tensor,
    block_size: int, scale_group_size: int,
) -> torch.Tensor:
    """Read only the indexed normalized vector blocks, with zero row padding."""
    inp = weights.shape[-1]
    blocks_per_row = _ceildiv(inp, block_size)
    rows = indices // blocks_per_row
    cols = (indices % blocks_per_row)[:, None] * block_size + torch.arange(
        block_size, device=weights.device
    )[None, :]
    valid = cols < inp
    safe_cols = cols.clamp_max(inp - 1)
    values = weights[rows[:, None], safe_cols].float()
    divisors = scales[rows[:, None], safe_cols // scale_group_size].float()
    return torch.where(valid, values / divisors, 0)


def _nearest(vectors: torch.Tensor, centers: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Nearest code by normalized squared Euclidean distance, bounded in rows."""
    center_norm = centers.square().sum(dim=-1)
    labels = []
    for chunk in vectors.split(chunk_size):
        distances = chunk.square().sum(dim=-1, keepdim=True) + center_norm
        distances.addmm_(chunk, centers.T, alpha=-2)
        labels.append(distances.argmin(dim=-1))
    return torch.cat(labels)


def _encode_stage(vectors: torch.Tensor, stored: torch.Tensor, chunk_size: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign using stored FP16 codewords, with zero as a nonregressing fallback."""
    centers = stored.float()
    labels = _nearest(vectors, centers, chunk_size)
    residual = vectors - centers[labels]
    # Explicitly compare against the zero vector, protecting against roundoff
    # in the distance formula. This guarantees normalized per-vector error
    # does not rise when adding a stage.
    worse = residual.square().sum(dim=-1) > vectors.square().sum(dim=-1)
    labels = labels.masked_fill(worse, 0)
    residual = torch.where(worse[:, None], vectors, residual)
    return labels.to(torch.uint8), residual


def _fit_codebook(sample: torch.Tensor, size: int, iterations: int,
                  chunk_size: int, rng: random.Random) -> torch.Tensor:
    """Deterministic sampled Lloyd optimization with a fixed zero center."""
    count, width = sample.shape
    if size == 1:
        return torch.zeros((1, width), dtype=torch.float16)
    initial = rng.sample(range(count), min(count, size - 1))
    # Tiny weight tensors and all-zero data need not supply size unique blocks.
    initial = (initial * _ceildiv(size - 1, len(initial)))[:size - 1]
    centers = torch.cat((sample.new_zeros((1, width)), sample[initial]), dim=0)
    for _ in range(iterations):
        labels = _nearest(sample, centers, chunk_size)
        total = torch.zeros_like(centers)
        total.index_add_(0, labels, sample)
        counts = torch.bincount(labels, minlength=size)
        centers = torch.where(
            counts[:, None] > 0, total / counts.clamp_min(1)[:, None], centers
        )
        centers[0].zero_()
    stored = centers.half().contiguous()
    if not torch.isfinite(stored).all().item():
        raise ValueError("codebook exceeds finite FP16 range")
    return stored


@torch.no_grad()
def pack_vector_codebook(
    weights: torch.Tensor, block_size: int = 8, scale_group_size: int = 64,
    codebook_size: int = 256, stages: int = 1, *, seed: int = 0,
    sample_size: int = 4096, iterations: int = 6, chunk_size: int = 4096,
) -> VectorCodebook:
    """Encode a dense matrix or MoE bank using residual shared vector dictionaries.

    Lloyd fitting runs on a bounded deterministic CPU sample; assignment and
    storage follow the input device. Same-seed CPU runs are reproducible.
    Error is minimized in normalized vector space, which can differ from
    original weight-space error when blocks cross scale groups.
    """
    for value, name in (
        (block_size, "block_size"), (scale_group_size, "scale_group_size"),
        (codebook_size, "codebook_size"), (stages, "stages"), (sample_size, "sample_size"),
        (iterations, "iterations"), (chunk_size, "chunk_size"),
    ):
        _positive_int(value, name)
    if codebook_size > 256 or stages not in (1, 2):
        raise ValueError("uint8 codebooks support K <= 256 and one or two stages")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    shape = _shape_tuple(tuple(weights.shape), ndim=3)
    experts, out, inp = shape
    weights = weights.detach().reshape(-1, inp)
    scales = _group_scales(weights, scale_group_size, block_size, chunk_size)
    blocks_per_row = _ceildiv(inp, block_size)
    count = weights.shape[0] * blocks_per_row
    rng = random.Random(seed)
    sample_indices = rng.sample(range(count), min(count, sample_size))
    sample_parts = []
    for start in range(0, len(sample_indices), chunk_size):
        idx = torch.tensor(sample_indices[start:start + chunk_size], device=weights.device)
        sample_parts.append(_read_blocks(weights, scales, idx, block_size, scale_group_size).cpu())
    sample = torch.cat(sample_parts, dim=0)

    dictionaries = []
    residual_sample = sample
    for _ in range(stages):
        stored = _fit_codebook(residual_sample, codebook_size, iterations, chunk_size, rng)
        _, residual_sample = _encode_stage(residual_sample, stored, chunk_size)
        dictionaries.append(stored.to(weights.device))
    codebooks = torch.stack(dictionaries, dim=0)

    codes = torch.empty((stages, count), dtype=torch.uint8, device=weights.device)
    for start in range(0, count, chunk_size):
        stop = min(count, start + chunk_size)
        indices = torch.arange(start, stop, device=weights.device)
        residual = _read_blocks(weights, scales, indices, block_size, scale_group_size)
        for stage in range(stages):
            labels, residual = _encode_stage(residual, codebooks[stage], chunk_size)
            codes[stage, start:stop] = labels

    return VectorCodebook(
        shape, block_size, scale_group_size, codebooks,
        codes.reshape(stages, experts, out, blocks_per_row),
        scales.reshape(experts, out, _ceildiv(inp, scale_group_size)),
    )
