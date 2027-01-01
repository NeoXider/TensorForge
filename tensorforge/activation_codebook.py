"""Activation-sensitive learning for the existing vector-codebook format.

A diagonal covariance proxy weights each input coordinate by the train
activation's normalized mean square plus a positive ridge. In normalized
weight block coordinates the fitting loss also includes the square of the
actual stored FP16 row-group scale. Calibration and importance are discarded
after fitting; the resulting VectorCodebook has the same payload and decoder.
"""
from __future__ import annotations

import math
import random

import torch

from .activation import ActivationSamples, _samples_for, activation_factorize_group
from .codec import SharedBasis, _positive_int, _shape_tuple
from .quantized_correction import QuantizedCorrection, _decoded_residual, fit_quantized_correction
from .vector_codebook import VectorCodebook, _ceildiv, _group_scales, _read_blocks, pack_vector_codebook


def _check_ridge(ridge: float) -> None:
    if (type(ridge) not in (int, float) or ridge <= 0 or ridge > torch.finfo(torch.float32).max
            or ridge < 2**-149 or not math.isfinite(ridge)):
        raise ValueError("ridge must be finite, positive and representable in FP32")


def _activation_diagonals(weights: torch.Tensor, calibration: ActivationSamples,
                          ridge: float) -> tuple[torch.Tensor, bool]:
    """One positive input-coordinate importance row per expert.

    Dividing each sample by its own max magnitude before forming mean squares
    avoids overflow; the common scale cancels in the normalized diagonal.
    Missing, empty or all-zero activation matrices receive unit importance.
    The flag records whether any expert has an informative activation matrix.
    """
    _check_ridge(ridge)
    diagonals = torch.ones((weights.shape[0], weights.shape[-1]), dtype=torch.float32, device=weights.device)
    informative = False
    for expert, sample in enumerate(_samples_for(weights, calibration)):
        if sample is None:
            continue
        maximum = sample.abs().amax()
        if maximum.item() == 0:
            continue
        sums = torch.zeros(weights.shape[-1], dtype=torch.float64, device=weights.device)
        for chunk in sample.split(256):
            sums += (chunk.double() / maximum.double()).square().sum(dim=0)
        mean = sums.mean()
        normalized = (sums / mean + ridge).float()
        if not (torch.isfinite(normalized).all() and (normalized > 0).all()).item():
            raise ValueError("activation importance must be finite and positive")
        diagonals[expert] = normalized
        informative = True
    return diagonals, informative


def _read_importance(scales: torch.Tensor, diagonals: torch.Tensor, indices: torch.Tensor,
                     out: int, block_size: int, scale_group_size: int) -> torch.Tensor:
    """Read s²d for exactly the requested normalized blocks, zeroing padding."""
    inp = diagonals.shape[-1]
    blocks_per_row = _ceildiv(inp, block_size)
    rows = indices // blocks_per_row
    experts = rows // out
    columns = ((indices % blocks_per_row)[:, None] * block_size
               + torch.arange(block_size, device=indices.device)[None, :])
    valid = columns < inp
    safe = columns.clamp_max(inp - 1)
    actual_scales = scales[rows[:, None], safe // scale_group_size].double()
    importance = actual_scales.square() * diagonals[experts[:, None], safe].double()
    importance = torch.where(valid, importance, 0)
    if not torch.isfinite(importance).all().item():
        raise ValueError("block importance must be finite")
    return importance


def _normalize_importance(importance: torch.Tensor) -> torch.Tensor:
    # A positive scalar per sample leaves that sample's nearest-center
    # decision unchanged. All-zero importance has deterministic codeword zero.
    maximum = importance.amax(dim=-1, keepdim=True)
    return importance / torch.where(maximum > 0, maximum, 1)


def _nearest_weighted(vectors: torch.Tensor, importance: torch.Tensor,
                      centers: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Argmin weighted squared distance with a bounded [chunk,K] work array.

    The vector-only norm is independent of the centroid, so it cancels in
    the argmin. Rowwise normalization avoids large scale products in the GEMMs.
    """
    center_sq = centers.square().T.contiguous()
    center_transpose = centers.T.contiguous()
    labels = []
    for vector_chunk, importance_chunk in zip(vectors.split(chunk_size), importance.split(chunk_size), strict=True):
        scaled = _normalize_importance(importance_chunk).to(vector_chunk.dtype)
        distances = scaled @ center_sq
        distances.addmm_(vector_chunk * scaled, center_transpose, alpha=-2)
        labels.append(distances.argmin(dim=-1))
    return torch.cat(labels)


def _encode_weighted_stage(vectors: torch.Tensor, importance: torch.Tensor,
                           stored: torch.Tensor, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select against actual FP16 centroids and enforce the zero-code fallback."""
    centers = stored.float()
    labels = _nearest_weighted(vectors, importance, centers, chunk_size)
    residual = vectors - centers[labels]
    scaled = _normalize_importance(importance)
    # The direct loss comparison guards roundoff in the two-GEMM argmin.
    worse = (residual.double().square() * scaled).sum(dim=-1) > (vectors.double().square() * scaled).sum(dim=-1)
    labels = labels.masked_fill(worse, 0)
    residual = torch.where(worse[:, None], vectors, residual)
    return labels.to(torch.uint8), residual


def _fit_weighted_codebook(sample: torch.Tensor, importance: torch.Tensor, size: int,
                           iterations: int, chunk_size: int, rng: random.Random) -> torch.Tensor:
    """Sampled weighted Lloyd updates with per-centroid, per-coordinate means."""
    count, width = sample.shape
    if size == 1:
        return torch.zeros((1, width), dtype=torch.float16)
    initial = rng.sample(range(count), min(count, size - 1))
    initial = (initial * _ceildiv(size - 1, len(initial)))[:size - 1]
    centers = torch.cat((sample.new_zeros((1, width)), sample[initial]), dim=0)
    # Unlike nearest-center assignment, updates must retain relative sample
    # weights. FP64 accumulation avoids loss of tiny but positive denominators.
    weighted = importance.double()
    weighted_values = weighted * sample.double()
    for _ in range(iterations):
        labels = _nearest_weighted(sample, importance, centers, chunk_size)
        numerator = torch.zeros((size, width), dtype=torch.float64, device=sample.device)
        denominator = torch.zeros_like(numerator)
        numerator.index_add_(0, labels, weighted_values)
        denominator.index_add_(0, labels, weighted)
        valid = denominator > 0
        means = numerator / torch.where(valid, denominator, 1)
        centers = torch.where(valid, means, centers).float()
        centers[0].zero_()
    stored = centers.half().contiguous()
    if not torch.isfinite(stored).all().item():
        raise ValueError("weighted codebook exceeds finite FP16 range")
    return stored


@torch.no_grad()
def pack_activation_codebook(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    block_size: int = 8,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    *,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
    ridge: float = 0.01,
) -> VectorCodebook:
    """Learn activation-weighted shared codebooks at the unchanged stored rate.

    Diagonal importance is normalized separately per expert; the method is a
    proxy for the full input covariance objective. If every calibration matrix
    is absent, empty, or zero, use the existing deterministic weight-space
    codec exactly. Mixed-coverage banks use unit importance for missing experts.
    """
    _check_ridge(ridge)
    for value, name in ((block_size, "block_size"), (scale_group_size, "scale_group_size"),
                        (codebook_size, "codebook_size"), (stages, "stages"), (sample_size, "sample_size"),
                        (iterations, "iterations"), (chunk_size, "chunk_size")):
        _positive_int(value, name)
    if codebook_size > 256 or stages not in (1, 2):
        raise ValueError("uint8 codebooks support K <= 256 and one or two stages")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    weights = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    shape = _shape_tuple(tuple(weights.shape), ndim=3)
    experts, out, inp = shape
    diagonals, informative = _activation_diagonals(weights, calibration, ridge)
    if not informative:
        return pack_vector_codebook(weights, block_size, scale_group_size, codebook_size, stages,
                                    seed=seed, sample_size=sample_size, iterations=iterations, chunk_size=chunk_size)
    rows = weights.reshape(-1, inp)
    scales = _group_scales(rows, scale_group_size, block_size, chunk_size)
    blocks_per_row = _ceildiv(inp, block_size)
    count = rows.shape[0] * blocks_per_row
    rng = random.Random(seed)
    sample_indices = rng.sample(range(count), min(count, sample_size))
    samples, importance_parts = [], []

    def read(indices):
        vectors = _read_blocks(rows, scales, indices, block_size, scale_group_size)
        importance = _read_importance(scales, diagonals, indices, out, block_size, scale_group_size)
        return vectors, importance

    for start in range(0, len(sample_indices), chunk_size):
        indices = torch.tensor(sample_indices[start:start + chunk_size], device=weights.device)
        vectors, importance = read(indices)
        samples.append(vectors.cpu())
        importance_parts.append(importance.cpu())
    residual_sample = torch.cat(samples)
    sample_importance = torch.cat(importance_parts)
    del samples, importance_parts
    dictionaries = []
    for _ in range(stages):
        stored = _fit_weighted_codebook(residual_sample, sample_importance, codebook_size,
                                        iterations, chunk_size, rng)
        _, residual_sample = _encode_weighted_stage(residual_sample, sample_importance, stored, chunk_size)
        dictionaries.append(stored.to(weights.device))
    codebooks = torch.stack(dictionaries)

    codes = torch.empty((stages, count), dtype=torch.uint8, device=weights.device)
    for start in range(0, count, chunk_size):
        stop = min(count, start + chunk_size)
        indices = torch.arange(start, stop, device=weights.device)
        residual, importance = read(indices)
        for stage in range(stages):
            labels, residual = _encode_weighted_stage(residual, importance, codebooks[stage], chunk_size)
            codes[stage, start:stop] = labels
    return VectorCodebook(shape, block_size, scale_group_size, codebooks,
                          codes.reshape(stages, experts, out, blocks_per_row),
                          scales.reshape(experts, out, _ceildiv(inp, scale_group_size)))


@torch.no_grad()
def fit_activation_quantized_correction(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    rank: int = 128,
    group_size: int = 4,
    *,
    order: str = "base-first",
    block_size: int = 8,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    quant_group_size: int = 64,
    ridge: float = 0.01,
    orthonormalize: bool = True,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
) -> QuantizedCorrection:
    """Fit activation-sensitive VQ and shared factors in either fixed order.

    The second codec targets the actual decoded residual of the first codec,
    including its quantization rounding. Both components use the same supplied
    train activation domain. No calibration data is retained for inference.
    """
    _check_ridge(ridge)
    for value, name in ((rank, "rank"), (group_size, "group_size"), (quant_group_size, "quant_group_size")):
        _positive_int(value, name)
    if order not in ("base-first", "factor-first") or type(orthonormalize) is not bool:
        raise ValueError("invalid fitting order or orthonormalize flag")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    weights = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    _shape_tuple(tuple(weights.shape), ndim=3)
    if not torch.isfinite(weights).all().item():
        raise ValueError("weights must be finite")
    vector_kwargs = dict(block_size=block_size, scale_group_size=scale_group_size, codebook_size=codebook_size,
                         stages=stages, seed=seed, sample_size=sample_size, iterations=iterations,
                         chunk_size=chunk_size)
    # Exact compatibility for callers who request no calibration at all.
    if calibration is None:
        return fit_quantized_correction(weights, rank=rank, group_size=group_size, order=order,
                                        quant_group_size=quant_group_size, ridge=ridge,
                                        orthonormalize=orthonormalize, **vector_kwargs)

    def vector(source: torch.Tensor) -> VectorCodebook:
        return pack_activation_codebook(source, calibration, ridge=ridge, **vector_kwargs)

    def factor(source: torch.Tensor) -> SharedBasis:
        return activation_factorize_group(source, calibration, rank, group_size, True,
                                          quant_group_size=quant_group_size, ridge=ridge,
                                          orthonormalize=orthonormalize)

    if order == "base-first":
        base = vector(weights)
        correction = factor(_decoded_residual(weights, base))
    else:
        correction = factor(weights)
        base = vector(_decoded_residual(weights, correction))
    return QuantizedCorrection(base, correction, order)
