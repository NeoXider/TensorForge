"""Streamed randomized grouped right subspaces for existing SharedBasis.

For a group of matrices A, the range finder applies C Q = Σ A.T (A Q)
without constructing the input-width covariance C. QR iterations retain a
narrow sampled subspace; the final eigendecomposition is on a projected small
Gram matrix. The resulting basis is encoded and refit by the ordinary codec.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from .codec import SharedBasis, _encode_group_basis, _group_basis, _positive_int, _shape_tuple


def _rows(members: torch.Tensor, row_chunk: int) -> Iterator[torch.Tensor]:
    for member in members:
        for chunk in member.split(row_chunk):
            yield chunk.float()


def _group_scale(members: torch.Tensor, row_chunk: int) -> float:
    scale = 0.0
    for chunk in _rows(members, row_chunk):
        low, high = torch.aminmax(chunk)
        minimum, maximum = float(low), float(high)
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError("cannot factorize nonfinite weights in FP32")
        scale = max(scale, abs(minimum), abs(maximum))
    return scale


def _normalize(chunk: torch.Tensor, scale: float) -> torch.Tensor:
    # Scalar division can use a reciprocal, which overflows for the smallest
    # FP32 subnormals. Rare tiny groups normalize in FP64 before returning to
    # the ordinary FP32 range-finder arithmetic.
    if scale < torch.finfo(torch.float32).tiny:
        return (chunk.double() / scale).float()
    return chunk / scale


def _covariance_apply(members: torch.Tensor, vectors: torch.Tensor,
                      scale: float, row_chunk: int) -> torch.Tensor:
    """Multiply by the implicit rescaled covariance in bounded row chunks."""
    result = torch.zeros_like(vectors)
    for chunk in _rows(members, row_chunk):
        normalized = _normalize(chunk, scale)
        projected = normalized @ vectors
        result.addmm_(normalized.T, projected)
    return result


def _projected_gram(members: torch.Tensor, vectors: torch.Tensor,
                    scale: float, row_chunk: int) -> torch.Tensor:
    width = vectors.shape[1]
    gram = torch.zeros((width, width), device=members.device, dtype=torch.float32)
    for chunk in _rows(members, row_chunk):
        projected = _normalize(chunk, scale) @ vectors
        gram.addmm_(projected.T, projected)
    return (gram + gram.T) * 0.5


def _randomized_basis(members: torch.Tensor, rank: int, oversample: int, power_iterations: int,
                      rng: torch.Generator, row_chunk: int) -> torch.Tensor:
    experts, out, inp = members.shape
    width = min(inp, experts * out, rank + oversample)
    if width == inp:
        # A full-width range finder has no covariance savings. Preserve the
        # exact existing full-width algorithm for this geometry.
        return _group_basis(members, rank)
    scale = _group_scale(members, row_chunk)
    if scale == 0:
        return torch.eye(rank, inp, dtype=torch.float32, device=members.device)
    omega = torch.randn((inp, width), generator=rng, dtype=torch.float32, device="cpu").to(members.device)
    vectors = torch.linalg.qr(_covariance_apply(members, omega, scale, row_chunk), mode="reduced").Q
    for _ in range(power_iterations):
        vectors = torch.linalg.qr(_covariance_apply(members, vectors, scale, row_chunk), mode="reduced").Q
    gram = _projected_gram(members, vectors, scale, row_chunk)
    _, eigenvectors = torch.linalg.eigh(gram)
    return (vectors @ eigenvectors[:, -rank:].flip(-1)).T.contiguous()


@torch.no_grad()
def factorize_group_randomized(
    weights: torch.Tensor,
    rank: int = 128,
    group_size: int = 16,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    oversample: int = 32,
    power_iterations: int = 1,
    seed: int = 0,
    row_chunk: int = 512,
) -> SharedBasis:
    """Fit rank-clamped grouped bases without a large input covariance.

    Sampling uses a private seeded CPU generator (moved to the weight device).
    For k < in_features, computational scratch comprises input×k vectors,
    k×k Gram data, and bounded row chunks; no input×input covariance is built.
    The method is approximate for general weights. Full-width groups use the
    exact existing method. The stored basis and coefficient schema are the
    ordinary SharedBasis, including exact actual post-encoding refits.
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
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    source = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    shape = _shape_tuple(tuple(source.shape), ndim=3)
    experts, out, inp = shape
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups = []
    for start in range(0, experts, group_size):
        members = source[start:start + group_size]
        actual_rank = min(rank, inp, members.shape[0] * out)
        basis = _randomized_basis(members, actual_rank, oversample, power_iterations, rng, row_chunk)
        groups.append(_encode_group_basis(members, basis, quantize, quant_group_size))
    return SharedBasis(shape, rank, group_size, quantize, quant_group_size, tuple(groups))
