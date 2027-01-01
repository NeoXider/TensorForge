"""Fixed-byte-budget adaptive rank research codec.

This reference allocator evaluates candidate ranks on each group using actual
encoded factors and then greedily buys the best measured reduction in squared
error per extra payload byte. Every original expert stays addressable. This is
a budgeted greedy search, not a proof of globally optimal allocation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .codec import SharedBasis, factorize_group


@dataclass(frozen=True)
class RankCandidate:
    rank: int
    nbytes: int
    error: float


@dataclass(frozen=True)
class SparseResidual:
    """Selected corrective entries stored as flat integer indices and FP16 values."""

    indices: torch.Tensor
    values: torch.Tensor
    shape: tuple[int, int]

    @property
    def nbytes(self) -> int:
        return self.indices.numel() * self.indices.element_size() + self.values.numel() * 2

    def to(self, device: torch.device | str) -> SparseResidual:
        return SparseResidual(self.indices.to(device), self.values.to(device), self.shape)

    def apply(self, result: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        indices = self.indices.long()
        rows = indices // self.shape[1]
        cols = indices % self.shape[1]
        delta = x.index_select(-1, cols) * self.values.to(x.dtype)
        return result.index_add(-1, rows, delta)

    def weight(self, reconstructed: torch.Tensor) -> torch.Tensor:
        return reconstructed.flatten().index_add(
            0, self.indices.long(), self.values.to(reconstructed.dtype)
        ).reshape(self.shape)


@dataclass(frozen=True)
class AdaptiveBasis:
    """Independent rank choices per group, with optional sparse corrections."""

    shape: tuple[int, int, int]
    group_size: int
    groups: tuple[SharedBasis, ...]
    choices: tuple[RankCandidate, ...]
    byte_budget: int | None
    residuals: tuple[SparseResidual | None, ...]
    base_error: float
    error: float

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(group.ranks[0] for group in self.groups)

    @property
    def nbytes(self) -> int:
        return sum(group.nbytes for group in self.groups) + sum(
            residual.nbytes for residual in self.residuals if residual is not None
        )

    def _select(self, idx: int) -> tuple[SharedBasis, int, SparseResidual | None]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside encoded bank")
        group, member = divmod(idx, self.group_size)
        return self.groups[group], member, self.residuals[idx]

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        group, member, residual = self._select(idx)
        result = group.expert_weight(member, dtype)
        return result if residual is None else residual.weight(result)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        group, member, residual = self._select(idx)
        result = group.apply(member, x)
        return result if residual is None else residual.apply(result, x)

    def to(self, device: torch.device | str) -> AdaptiveBasis:
        return AdaptiveBasis(
            self.shape, self.group_size, tuple(g.to(device) for g in self.groups),
            self.choices, self.byte_budget,
            tuple(None if r is None else r.to(device) for r in self.residuals),
            self.base_error, self.error,
        )


Calibration = torch.Tensor | Sequence[torch.Tensor] | None


def _validate_calibration(weights: torch.Tensor, calibration: Calibration) -> tuple:
    if calibration is None:
        return (None,) * weights.shape[0]
    if isinstance(calibration, torch.Tensor) and calibration.ndim == 2:
        calibration = (calibration,) * weights.shape[0]
    if len(calibration) != weights.shape[0]:
        raise ValueError("calibration must contain one sample matrix per expert")
    samples = []
    for sample in calibration:
        if (
            not isinstance(sample, torch.Tensor)
            or not sample.is_floating_point()
            or sample.ndim != 2
            or sample.shape[1] != weights.shape[-1]
            or sample.shape[0] == 0
            or not torch.isfinite(sample).all().item()
        ):
            raise ValueError("calibration samples must be finite nonempty [tokens,in] matrices")
        samples.append(sample.detach().to(device=weights.device, dtype=torch.float32))
    return tuple(samples)


def _error_vector(delta: torch.Tensor, calibration: torch.Tensor | None) -> torch.Tensor:
    """Loss per output dimension; with samples this is exact squared output error."""
    if calibration is None:
        return delta.square().sum(dim=-1)
    result = torch.zeros(delta.shape[0], dtype=torch.float32, device=delta.device)
    for chunk in calibration.split(256):
        result += (chunk @ delta.T).square().sum(dim=0)
    return result


def _group_error(weights: torch.Tensor, codec: SharedBasis, samples: tuple) -> float:
    return sum(
        float(_error_vector(w.float() - codec.expert_weight(e), samples[e]).sum().item())
        for e, w in enumerate(weights)
    )


def _pareto(candidates: list[RankCandidate]) -> tuple[RankCandidate, ...]:
    """Discard duplicated sizes and candidates dominated by a cheaper fit."""
    frontier: list[RankCandidate] = []
    for item in sorted(candidates, key=lambda x: (x.nbytes, x.error, x.rank)):
        if not frontier or (item.nbytes > frontier[-1].nbytes and item.error < frontier[-1].error):
            frontier.append(item)
    return tuple(frontier)


def _allocate(
    candidates: list[tuple[RankCandidate, ...]], byte_budget: int
) -> tuple[RankCandidate, ...]:
    chosen = [group[0] for group in candidates]
    used = sum(c.nbytes for c in chosen)
    if used > byte_budget:
        raise ValueError(f"byte budget too small: minimum candidate payload is {used} bytes")
    while used < byte_budget:
        best = None
        for g, group in enumerate(candidates):
            current = chosen[g]
            for other in group:
                cost = other.nbytes - current.nbytes
                gain = current.error - other.error
                if cost <= 0 or cost > byte_budget - used or gain <= 0:
                    continue
                priority = (gain / cost, gain, -cost, -g, -other.rank)
                if best is None or priority > best[0]:
                    best = priority, g, other, cost
        if best is None:
            break
        _, g, other, cost = best
        chosen[g] = other
        used += cost
    return tuple(chosen)


def _residual_scores(
    delta: torch.Tensor, sample: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    # Using the actually storable correction makes this score the exact
    # one-entry change in SSE, including FP16 rounding. Multiple entries in
    # one output row can interact; a separate row-level check below validates
    # the selected correction batch before it is retained.
    values = delta.half()
    correction = values.float()
    if sample is None:
        scores = 2 * correction * delta - correction.square()
    else:
        inner = torch.zeros_like(delta)
        energy = torch.zeros(delta.shape[1], dtype=torch.float32, device=delta.device)
        for chunk in sample.split(256):
            inner.addmm_(delta @ chunk.T, chunk)
            energy += chunk.square().sum(dim=0)
        scores = 2 * correction * inner - correction.square() * energy
    valid = torch.isfinite(scores) & (scores > 0) & torch.isfinite(correction)
    return torch.where(valid, scores, -torch.inf).flatten(), values.flatten()


def _add_residuals(
    weights: torch.Tensor, groups: tuple[SharedBasis, ...], group_size: int,
    samples: tuple, budget: int,
) -> tuple[tuple[SparseResidual | None, ...], float]:
    count, out, inp = weights.shape
    index_dtype = torch.int32 if out * inp <= torch.iinfo(torch.int32).max else torch.int64
    cost = torch.iinfo(index_dtype).bits // 8 + 2
    take = min(out * inp * count, budget // cost)
    retained: list[SparseResidual | None] = [None] * count
    if not take:
        return tuple(retained), 0.0

    # Streaming top-k over experts keeps the complete E*out*in score array out
    # of memory. It still stores a number of tentative entries proportional
    # to the residual budget and is intended as a reference implementation.
    device = weights.device
    cur_scores = torch.empty(0, dtype=torch.float32, device=device)
    cur_indices = torch.empty(0, dtype=torch.long, device=device)
    cur_experts = torch.empty(0, dtype=torch.long, device=device)
    cur_values = torch.empty(0, dtype=torch.float16, device=device)
    for idx, weight in enumerate(weights):
        group, member = divmod(idx, group_size)
        delta = weight.float() - groups[group].expert_weight(member)
        scores, values = _residual_scores(delta, samples[idx])
        s, pos = scores.topk(min(take, scores.numel()))
        valid = torch.isfinite(s)
        s, pos = s[valid], pos[valid]
        cur_scores = torch.cat((cur_scores, s))
        cur_indices = torch.cat((cur_indices, pos))
        cur_experts = torch.cat((cur_experts, torch.full_like(pos, idx)))
        cur_values = torch.cat((cur_values, values[pos]))
        if cur_scores.numel() > take:
            cur_scores, selected = cur_scores.topk(take)
            cur_indices, cur_experts, cur_values = (
                cur_indices[selected], cur_experts[selected], cur_values[selected]
            )

    improvement = 0.0
    for idx, weight in enumerate(weights):
        mask = cur_experts == idx
        if not mask.any().item():
            continue
        group, member = divmod(idx, group_size)
        delta = weight.float() - groups[group].expert_weight(member)
        indices, values = cur_indices[mask], cur_values[mask]
        rows = indices // inp
        before = _error_vector(delta, samples[idx])
        after_delta = delta.flatten().index_add(0, indices, -values.float()).reshape(out, inp)
        after = _error_vector(after_delta, samples[idx])
        gain = before - after
        valid = gain[rows] > 0
        if valid.any().item():
            retained[idx] = SparseResidual(indices[valid].to(index_dtype), values[valid], (out, inp))
            improvement += gain[gain > 0].sum().item()
    return tuple(retained), improvement


@torch.no_grad()
def adaptive_factorize_group(
    weights: torch.Tensor,
    byte_budget: int | None = None,
    candidate_ranks: Sequence[int] = (32, 64, 96, 128, 192),
    group_size: int = 4,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    calibration: Calibration = None,
    fallback_rank: int = 128,
    residual: bool = False,
) -> AdaptiveBasis:
    """Fit contiguous groups and adapt their ranks within an actual byte budget.

    Sweeps candidate ranks, measuring encoded storage (including quantization
    scales and padding) and output SSE on the supplied per-expert calibration
    samples. With no samples, the objective is weight-space Frobenius SSE.
    Each sample counts equally, so supplying more samples for an expert
    gives that expert proportionally more importance in the allocation.

    The default byte_budget=None gives a uniform fallback rank of 128, with
    no sweep or residual. A fixed impossible budget raises rather than
    silently removing experts. Optional sparse residuals use spare bytes and
    are retained only when they improve the measured error of their row.
    """
    if not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    if not all(weights.shape):
        raise ValueError("dimensions must be positive")
    if not torch.isfinite(weights).all().item():
        raise ValueError("weights must be finite")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size must be positive")
    if byte_budget is not None and (type(byte_budget) is not int or byte_budget <= 0):
        raise ValueError("byte_budget must be a positive integer or None")
    if type(residual) is not bool:
        raise ValueError("residual must be boolean")
    if type(fallback_rank) is not int or fallback_rank <= 0:
        raise ValueError("fallback_rank must be positive")
    if not candidate_ranks or any(type(r) is not int or r <= 0 for r in candidate_ranks):
        raise ValueError("candidate ranks must be positive integers")
    count, out, inp = weights.shape
    samples = _validate_calibration(weights, calibration)
    ranges = [(start, min(count, start + group_size)) for start in range(0, count, group_size)]

    def fitted(start: int, end: int, rank: int) -> SharedBasis:
        return factorize_group(
            weights[start:end], rank=rank, group_size=group_size,
            quantize=quantize, quant_group_size=quant_group_size,
        )

    if byte_budget is None:
        groups = tuple(fitted(start, end, fallback_rank) for start, end in ranges)
        chosen = tuple(
            RankCandidate(group.ranks[0], group.nbytes,
                          _group_error(weights[start:end], group, samples[start:end]))
            for (start, end), group in zip(ranges, groups)
        )
    else:
        all_candidates = []
        for start, end in ranges:
            ranks = sorted(set(min(r, inp, (end - start) * out) for r in candidate_ranks))
            candidates = []
            for rank in ranks:
                group = fitted(start, end, rank)
                error = _group_error(weights[start:end], group, samples[start:end])
                if not math.isfinite(error):
                    raise ValueError("nonfinite candidate error")
                candidates.append(RankCandidate(rank, group.nbytes, error))
                # Do not keep all candidate payloads alive across the sweep.
                del group
            all_candidates.append(_pareto(candidates))
        chosen = _allocate(all_candidates, byte_budget)
        groups = tuple(
            fitted(start, end, choice.rank) for (start, end), choice in zip(ranges, chosen)
        )

    # Re-evaluate the selected factors after fitting. This records errors
    # of the actual returned payload, even if a backend's decomposition was
    # nondeterministic between the candidate scan and the final fit.
    chosen = tuple(
        RankCandidate(group.ranks[0], group.nbytes,
                      _group_error(weights[start:end], group, samples[start:end]))
        for (start, end), group in zip(ranges, groups)
    )
    base_error = sum(choice.error for choice in chosen)
    used = sum(group.nbytes for group in groups)
    if byte_budget is not None and used > byte_budget:
        raise RuntimeError("final factorization exceeded measured candidate byte budget")
    residuals, improvement = (None,) * count, 0.0
    if residual and byte_budget is not None:
        residuals, improvement = _add_residuals(
            weights, groups, group_size, samples, byte_budget - used
        )
    encoded = AdaptiveBasis(
        (count, out, inp), group_size, groups, chosen, byte_budget,
        residuals, base_error, max(base_error - improvement, 0.0),
    )
    if byte_budget is not None and encoded.nbytes > byte_budget:
        raise RuntimeError("encoded payload exceeded byte budget")
    return encoded
