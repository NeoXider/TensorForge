"""Randomized grouped shared-basis fitting from bounded row sources."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from .codec import (
    BasisGroup,
    SharedBasis,
    _positive_int,
    _shape_tuple,
    _store_basis_and_inverse,
    _store_matrix,
)
from .randomized_basis import _normalize
from .row_source import RowSource


def _rows(source: RowSource, start: int, stop: int, row_chunk: int) -> Iterator[torch.Tensor]:
    """Preserve dense randomized fitter's expert-major, row-major iteration."""
    out = source.shape[1]
    for expert in range(start, stop):
        for first in range(0, out, row_chunk):
            yield source.read_rows(expert, first, min(out, first + row_chunk))


def _group_scale(source: RowSource, start: int, stop: int, row_chunk: int) -> float:
    scale = 0.0
    for chunk in _rows(source, start, stop, row_chunk):
        low, high = torch.aminmax(chunk)
        minimum, maximum = float(low), float(high)
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError("cannot factorize nonfinite weights in FP32")
        scale = max(scale, abs(minimum), abs(maximum))
    return scale


def _covariance_apply(source: RowSource, start: int, stop: int, vectors: torch.Tensor,
                      scale: float, row_chunk: int) -> torch.Tensor:
    result = torch.zeros_like(vectors)
    for chunk in _rows(source, start, stop, row_chunk):
        normalized = _normalize(chunk, scale)
        projected = normalized @ vectors
        result.addmm_(normalized.T, projected)
    return result


def _projected_gram(source: RowSource, start: int, stop: int, vectors: torch.Tensor,
                    scale: float, row_chunk: int) -> torch.Tensor:
    width = vectors.shape[1]
    gram = torch.zeros((width, width), device=source.device, dtype=torch.float32)
    for chunk in _rows(source, start, stop, row_chunk):
        projected = _normalize(chunk, scale) @ vectors
        gram.addmm_(projected.T, projected)
    return (gram + gram.T) * 0.5


def _basis_for_group(source: RowSource, start: int, stop: int, rank: int, oversample: int,
                     power_iterations: int, rng: torch.Generator, row_chunk: int) -> torch.Tensor:
    _, out, inp = source.shape
    width = min(inp, (stop - start) * out, rank + oversample)
    scale = _group_scale(source, start, stop, row_chunk)
    if scale == 0 or rank == inp:
        return torch.eye(rank, inp, dtype=torch.float32, device=source.device)
    if width == inp:
        # The full-width range finder has no covariance savings. Its exact
        # covariance can be formed from row tiles, never a dense expert bank.
        covariance = torch.zeros((inp, inp), dtype=torch.float32, device=source.device)
        for chunk in _rows(source, start, stop, row_chunk):
            normalized = _normalize(chunk, scale)
            covariance.addmm_(normalized.T, normalized)
        _, vectors = torch.linalg.eigh(covariance)
        return vectors[:, -rank:].flip(-1).T.contiguous()
    omega = torch.randn((inp, width), generator=rng, dtype=torch.float32, device="cpu").to(source.device)
    vectors = torch.linalg.qr(_covariance_apply(source, start, stop, omega, scale, row_chunk), mode="reduced").Q
    for _ in range(power_iterations):
        vectors = torch.linalg.qr(_covariance_apply(source, start, stop, vectors, scale, row_chunk), mode="reduced").Q
    gram = _projected_gram(source, start, stop, vectors, scale, row_chunk)
    _, eigenvectors = torch.linalg.eigh(gram)
    return (vectors @ eigenvectors[:, -rank:].flip(-1)).T.contiguous()


def _encode_group(source: RowSource, start: int, stop: int, basis: torch.Tensor,
                  quantize: bool, quant_group_size: int, row_chunk: int) -> BasisGroup:
    stored_basis, inverse = _store_basis_and_inverse(basis, quantize, quant_group_size)
    out = source.shape[1]
    rank = basis.shape[0]
    coefficients = []
    for expert in range(start, stop):
        coefficient = torch.empty((out, rank), dtype=torch.float32, device=source.device)
        for first in range(0, out, row_chunk):
            end = min(out, first + row_chunk)
            coefficient[first:end].copy_(source.read_rows(expert, first, end) @ inverse)
        coefficients.append(_store_matrix(coefficient, quantize, quant_group_size))
        del coefficient
    return BasisGroup(stored_basis, tuple(coefficients))


@torch.no_grad()
def factorize_group_randomized_streamed(
    source: RowSource,
    rank: int = 128,
    group_size: int = 16,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    oversample: int = 32,
    power_iterations: int = 1,
    seed: int = 0,
    row_chunk: int = 128,
) -> SharedBasis:
    """Fit ordinary SharedBasis from stable finite FP32 row tiles.

    For sampled width k < in_features, computational scratch comprises row
    tiles, input-by-k vectors, a k-by-k projected Gram, and one private
    output-by-rank coefficient at a time. Full-width groups use streamed
    exact covariance, or identity at full rank. The source must return the
    same rows on each read and is never materialized as a complete bank.
    Compressed output retains every original expert index.
    """
    for value, name in ((rank, "rank"), (group_size, "group_size"),
                        (quant_group_size, "quant_group_size"), (row_chunk, "row_chunk")):
        _positive_int(value, name)
    if type(quantize) is not bool:
        raise ValueError("quantize must be boolean")
    if type(oversample) is not int or oversample < 0:
        raise ValueError("oversample must be a nonnegative integer")
    if type(power_iterations) is not int or power_iterations < 0:
        raise ValueError("power_iterations must be a nonnegative integer")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch Generator seed range")
    if not isinstance(source, RowSource):
        raise TypeError("expected a RowSource")
    shape = _shape_tuple(source.shape, ndim=3)
    experts, out, inp = shape
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups = []
    for start in range(0, experts, group_size):
        stop = min(experts, start + group_size)
        actual_rank = min(rank, inp, (stop - start) * out)
        basis = _basis_for_group(source, start, stop, actual_rank, oversample, power_iterations, rng, row_chunk)
        groups.append(_encode_group(source, start, stop, basis, quantize, quant_group_size, row_chunk))
    return SharedBasis(shape, rank, group_size, quantize, quant_group_size, tuple(groups))
