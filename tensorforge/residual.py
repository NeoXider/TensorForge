"""Low-bit private corrections on top of grouped expert factorizations.

The shared projection is executed directly. Only the selected expert's
private ternary residual is temporarily decoded. The byte budget counts
resident payload, including packed codes, FP16 scales and padding.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from os import PathLike

import torch
import torch.nn.functional as F

from .activation import ActivationSamples, _samples_for, activation_factorize_group
from .codec import (
    BasisGroup,
    Matrix,
    PackedInt4,
    SharedBasis,
    _check_scales,
    _load_safetensors,
    _positive_int,
    _save_safetensors,
    _shape_tuple,
    factorize_group,
)


def _layout(shape: tuple[int, ...], group_size: int) -> tuple[int, int, int]:
    rows = math.prod(shape[:-1])
    groups = math.ceil(shape[-1] / group_size)
    return rows, groups, rows * groups * group_size


@dataclass(frozen=True)
class PackedTernary:
    """Signed ternary weights in two-bit symbols, scale per row group.

    The symbols 0, 1, 2 represent -1, 0, +1 respectively. Symbol 3 is
    invalid. Four symbols occupy one byte, least-significant bits first.
    Padding uses the zero symbol and counts toward resident payload bytes.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, ...]
    group_size: int

    def __post_init__(self) -> None:
        _positive_int(self.group_size, "group_size")
        _shape_tuple(self.shape)
        rows, groups, count = _layout(self.shape, self.group_size)
        if self.codes.dtype != torch.uint8 or self.codes.ndim != 1:
            raise ValueError("ternary codes must be a flat uint8 tensor")
        if self.codes.numel() != (count + 3) // 4:
            raise ValueError("ternary code length does not match shape")
        if self.scales.shape != (rows, groups) or self.scales.dtype != torch.float16:
            raise ValueError("ternary scale shape or dtype does not match metadata")
        if self.codes.device != self.scales.device:
            raise ValueError("codes and scales must be on the same device")
        _check_scales(self.scales)
        # A pair of adjacent set bits at any of the four symbol offsets
        # indicates the reserved code 3.
        if ((self.codes & (self.codes >> 1) & 0x55) != 0).any().item():
            raise ValueError("reserved ternary code 3")

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.scales.numel() * self.scales.element_size()

    def to(self, device: torch.device | str) -> PackedTernary:
        return PackedTernary(self.codes.to(device), self.scales.to(device),
                             self.shape, self.group_size)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Expand one encoded matrix to its original shape."""
        if not dtype.is_floating_point:
            raise TypeError("dequantize requires a floating-point dtype")
        rows, groups, count = _layout(self.shape, self.group_size)
        symbols = torch.stack(
            (self.codes & 3, (self.codes >> 2) & 3,
             (self.codes >> 4) & 3, self.codes >> 6), dim=-1,
        ).flatten()[:count]
        q = symbols.to(torch.int8).sub_(1).reshape(rows, groups, self.group_size)
        result = q.float() * self.scales.float().unsqueeze(-1)
        return result.reshape(rows, -1)[:, : self.shape[-1]].reshape(self.shape).to(dtype)

    def save(self, path: str | PathLike[str]) -> None:
        _save_safetensors(
            path, {"codes": self.codes, "scales": self.scales},
            {"format": "tensorforge-ternary-v1", "shape": self.shape,
             "group_size": self.group_size},
        )

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> PackedTernary:
        tensors, info = _load_safetensors(path)
        if info.get("format") != "tensorforge-ternary-v1" or set(tensors) != {"codes", "scales"}:
            raise ValueError("not a TensorForge ternary payload")
        return cls(tensors["codes"], tensors["scales"],
                   _shape_tuple(info.get("shape")), info["group_size"]).to(device)


def _min_error_group_values(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose stored group scales by scanning all possible nonzero counts."""
    absolute = values.abs()
    maximum = absolute.amax(dim=-1, keepdim=True)
    normalizer = torch.where(maximum > 0, maximum, 1)
    scaled = absolute / normalizer
    sums = scaled.sort(dim=-1, descending=True).values.cumsum(dim=-1)
    counts = torch.arange(1, values.shape[-1] + 1, device=values.device, dtype=torch.float32)
    # For a fixed number of nonzero entries k, the optimum nonzero set
    # is the k largest magnitudes, with a scale equal to their mean.
    # Evaluate that candidate after rounding to the actual storage dtype.
    candidates = ((sums / counts) * normalizer).clamp(max=65504).half()
    normalized_candidates = candidates.float() / normalizer
    gains = 2 * normalized_candidates * sums - counts * normalized_candidates.square()
    best_gain, best = gains.max(dim=-1, keepdim=True)
    selected = candidates.gather(-1, best)
    use_scale = (best_gain > 0) & (selected > 0)
    selected = torch.where(use_scale, selected, 1)
    q = torch.where(use_scale & (absolute >= selected.float() * 0.5), values.sign(), 0)
    return q.to(torch.int8).add_(1).to(torch.uint8), selected.squeeze(-1)


@torch.no_grad()
def pack_ternary(tensor: torch.Tensor, group_size: int = 64) -> PackedTernary:
    """Pack a floating tensor with per-group minimum squared-error scales."""
    _positive_int(group_size, "group_size")
    if not tensor.is_floating_point():
        raise TypeError("pack_ternary requires a floating-point tensor")
    shape = _shape_tuple(tuple(tensor.shape))
    rows, groups, count = _layout(shape, group_size)
    values = tensor.detach().reshape(rows, shape[-1]).float()
    if not torch.isfinite(values).all().item():
        raise ValueError("cannot quantize nonfinite weights")
    pad = groups * group_size - shape[-1]
    if pad:
        values = F.pad(values, (0, pad))
    flattened = values.reshape(-1, group_size)
    symbols = torch.empty((count,), device=tensor.device, dtype=torch.uint8)
    scales = torch.empty((rows * groups,), device=tensor.device, dtype=torch.float16)
    # Sorting and scanning temporary candidates is bounded per group batch.
    for start in range(0, flattened.shape[0], 4096):
        end = min(start + 4096, flattened.shape[0])
        chunk_symbols, chunk_scales = _min_error_group_values(flattened[start:end])
        symbols[start * group_size:end * group_size] = chunk_symbols.reshape(-1)
        scales[start:end] = chunk_scales
    if count % 4:
        symbols = F.pad(symbols, (0, 4 - count % 4), value=1)
    codes = symbols[0::4] | (symbols[1::4] << 2) | (symbols[2::4] << 4) | (symbols[3::4] << 6)
    return PackedTernary(codes.contiguous(), scales.reshape(rows, groups), shape, group_size)


@dataclass(frozen=True)
class ResidualBasis:
    """Shared factors with at most one optional private correction per expert."""

    base: SharedBasis
    residuals: tuple[PackedTernary | None, ...]
    base_errors: tuple[float, ...]
    errors: tuple[float, ...]
    byte_budget: int | None = None

    def __post_init__(self) -> None:
        experts, out, inp = self.base.shape
        if len(self.residuals) != experts or len(self.base_errors) != experts or len(self.errors) != experts:
            raise ValueError("residual count or error metadata must match expert count")
        if self.byte_budget is not None:
            _positive_int(self.byte_budget, "byte_budget")
        for idx, residual in enumerate(self.residuals):
            before, after = self.base_errors[idx], self.errors[idx]
            if not (math.isfinite(before) and math.isfinite(after) and 0 <= after <= before):
                raise ValueError("invalid residual error metadata")
            if residual is None:
                if after != before:
                    raise ValueError("missing residual cannot change error")
                continue
            if residual.shape != (out, inp):
                raise ValueError("residual shape must match expert projection")
            basis = self.base.groups[idx // self.base.group_size].basis
            device = basis.codes.device if isinstance(basis, PackedInt4) else basis.device
            if residual.codes.device != device:
                raise ValueError("residual and group basis must be on the same device")
            if after >= before:
                raise ValueError("private residual must improve measured error")
        if self.byte_budget is not None and self.nbytes > self.byte_budget:
            raise ValueError("residual payload exceeds byte budget")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.base.shape

    @property
    def rank(self) -> int:
        return self.base.rank

    @property
    def ranks(self) -> tuple[int, ...]:
        return self.base.ranks

    @property
    def group_size(self) -> int:
        return self.base.group_size

    @property
    def residual_bytes(self) -> int:
        return sum(residual.nbytes for residual in self.residuals if residual is not None)

    @property
    def base_error(self) -> float:
        return sum(self.base_errors)

    @property
    def error(self) -> float:
        return sum(self.errors)

    @property
    def nbytes(self) -> int:
        return self.base.nbytes + self.residual_bytes

    def to(self, device: torch.device | str) -> ResidualBasis:
        return ResidualBasis(
            self.base.to(device),
            tuple(None if residual is None else residual.to(device) for residual in self.residuals),
            self.base_errors, self.errors, self.byte_budget,
        )

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        weight = self.base.expert_weight(idx, dtype)
        residual = self.residuals[idx]
        return weight if residual is None else weight + residual.dequantize(dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Execute the shared factors and only the selected correction."""
        result = self.base.apply(idx, x)
        residual = self.residuals[idx]
        return result if residual is None else result + F.linear(x, residual.dequantize(x.dtype))

    def save(self, path: str | PathLike[str]) -> None:
        """Store the base and optional residuals in one safetensors container."""
        tensors: dict[str, torch.Tensor] = {}

        def add(name: str, matrix: Matrix | PackedTernary) -> None:
            if isinstance(matrix, torch.Tensor):
                tensors[name] = matrix
            else:
                tensors[name + ".codes"] = matrix.codes
                tensors[name + ".scales"] = matrix.scales

        for group_idx, group in enumerate(self.base.groups):
            add(f"g{group_idx}.basis", group.basis)
            for member, coeff in enumerate(group.coefficients):
                add(f"g{group_idx}.e{member}", coeff)
        for idx, residual in enumerate(self.residuals):
            if residual is not None:
                add(f"r{idx}", residual)
        _save_safetensors(path, tensors, {
            "format": "tensorforge-residual-basis-v1",
            "shape": self.shape,
            "rank": self.rank,
            "group_size": self.group_size,
            "quantize": self.base.quantize,
            "quant_group_size": self.base.quant_group_size,
            "residual_groups": [
                None if residual is None else residual.group_size for residual in self.residuals
            ],
            "base_errors": self.base_errors,
            "errors": self.errors,
            "byte_budget": self.byte_budget,
        })

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> ResidualBasis:
        tensors, info = _load_safetensors(path)
        if info.get("format") != "tensorforge-residual-basis-v1":
            raise ValueError("not a TensorForge residual-basis payload")
        experts, out, inp = shape = _shape_tuple(info.get("shape"), ndim=3)
        rank, group_size = info["rank"], info["group_size"]
        quantize, qgs = info["quantize"], info["quant_group_size"]
        for value, name in ((rank, "rank"), (group_size, "group_size"), (qgs, "quant_group_size")):
            _positive_int(value, name)
        if type(quantize) is not bool:
            raise ValueError("quantize must be boolean")
        encoded_residuals = info["residual_groups"]
        if not isinstance(encoded_residuals, list) or len(encoded_residuals) != experts:
            raise ValueError("residual metadata must match expert count")

        def read(name: str, dims: tuple[int, int]) -> Matrix:
            if not quantize:
                return tensors.pop(name)
            packed = PackedInt4(tensors.pop(name + ".codes"), tensors.pop(name + ".scales"), dims, qgs)
            _check_scales(packed.scales)
            return packed

        groups = []
        residuals: list[PackedTernary | None] = []
        for group_idx, start in enumerate(range(0, experts, group_size)):
            count = min(group_size, experts - start)
            actual_rank = min(rank, inp, count * out)
            basis = read(f"g{group_idx}.basis", (actual_rank, inp))
            coefficients = tuple(read(f"g{group_idx}.e{e}", (out, actual_rank)) for e in range(count))
            groups.append(BasisGroup(basis, coefficients))
        for idx, residual_group_size in enumerate(encoded_residuals):
            residuals.append(None if residual_group_size is None else PackedTernary(
                tensors.pop(f"r{idx}.codes"), tensors.pop(f"r{idx}.scales"),
                (out, inp), residual_group_size,
            ))
        if tensors:
            raise ValueError("unexpected tensors in residual-basis payload")
        base = SharedBasis(shape, rank, group_size, quantize, qgs, tuple(groups))
        return cls(base, tuple(residuals), tuple(info["base_errors"]), tuple(info["errors"]),
                   info["byte_budget"]).to(device)


def _projection_error(delta: torch.Tensor, sample: torch.Tensor | None) -> float:
    """Mean squared output norm per sampled token, or squared weight error."""
    if sample is None or not sample.abs().amax().item():
        return float(delta.double().square().sum().item())
    total = 0.0
    for chunk in sample.split(256):
        total += float((chunk @ delta.T).double().square().sum().item())
    return total / sample.shape[0]


@torch.no_grad()
def residual_factorize_group(
    weights: torch.Tensor,
    rank: int = 128,
    group_size: int = 4,
    quantize: bool = True,
    calibration: ActivationSamples = None,
    residual_bits: int = 2,
    byte_budget: int | None = None,
    quant_group_size: int = 64,
    *,
    prefit: SharedBasis | None = None,
) -> ResidualBasis:
    """Fit shared factors and select improving private ternary corrections.

    Passing prefit reuses its rank, grouping and precision. Budget is in
    resident payload bytes, and must cover the base before any corrections.
    Residual scales minimize groupwise weight reconstruction error. When
    calibration is supplied, acceptance uses sampled output error. Experts
    with no observed nonzero input fall back to weight error. All expert
    identities remain present, whether corrected or not.
    """
    for value, name in ((rank, "rank"), (group_size, "group_size"),
                        (quant_group_size, "quant_group_size")):
        _positive_int(value, name)
    if type(residual_bits) is not int or residual_bits != 2:
        raise ValueError("only two-bit ternary residuals are implemented")
    if byte_budget is not None:
        _positive_int(byte_budget, "byte_budget")
    if type(quantize) is not bool:
        raise ValueError("quantize must be boolean")
    if not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    shape = _shape_tuple(tuple(weights.shape), ndim=3)
    samples = _samples_for(weights, calibration)
    if prefit is not None:
        if not isinstance(prefit, SharedBasis) or prefit.shape != shape:
            raise ValueError("prefit basis must match the expert bank")
        base = prefit.to(weights.device)
    elif calibration is None:
        base = factorize_group(weights, rank, group_size, quantize, quant_group_size=quant_group_size)
    else:
        base = activation_factorize_group(weights, calibration, rank, group_size, quantize,
                                          quant_group_size=quant_group_size)
    if byte_budget is not None and base.nbytes > byte_budget:
        raise ValueError(f"byte budget too small: base costs {base.nbytes} bytes")
    remaining = None if byte_budget is None else byte_budget - base.nbytes

    # Every private residual has the same encoded dimensions and layout.
    # Its cost can be computed without packing a rejected candidate.
    _, out, inp = shape
    rows, groups, count = _layout((out, inp), quant_group_size)
    cost = (count + 3) // 4 + 2 * rows * groups
    slots = shape[0] if remaining is None else min(shape[0], remaining // cost)
    base_errors: list[float] = []
    errors: list[float] = []
    residuals: list[PackedTernary | None] = [None] * shape[0]
    candidates: list[tuple[float, int, float, PackedTernary]] = []
    for idx, expert in enumerate(weights):
        delta = expert.float() - base.expert_weight(idx)
        if not torch.isfinite(delta).all().item():
            raise ValueError("nonfinite reconstruction residual")
        before = _projection_error(delta, samples[idx])
        if not math.isfinite(before):
            raise ValueError("nonfinite reconstruction error")
        base_errors.append(before)
        errors.append(before)
        if before == 0 or slots == 0:
            continue
        encoded = pack_ternary(delta, quant_group_size)
        if encoded.nbytes != cost:
            raise RuntimeError("ternary payload accounting mismatch")
        after = _projection_error(delta - encoded.dequantize(), samples[idx])
        if math.isfinite(after) and after < before:
            if remaining is None:
                residuals[idx], errors[idx] = encoded, after
                continue
            # All corrections cost the same. Keep a bounded heap of
            # the best gains so rejected expert payloads can be released.
            candidate = ((before - after) / encoded.nbytes, -idx, after, encoded)
            if len(candidates) < slots:
                heapq.heappush(candidates, candidate)
            elif candidate[:2] > candidates[0][:2]:
                heapq.heapreplace(candidates, candidate)

    # Buy the most measured reconstruction improvement per actual byte.
    # Stable expert order breaks ties.
    for _, neg_idx, after, encoded in candidates:
        residuals[-neg_idx], errors[-neg_idx] = encoded, after
    return ResidualBasis(base, tuple(residuals), tuple(base_errors), tuple(errors), byte_budget)
