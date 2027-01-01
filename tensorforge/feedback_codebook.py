"""Calibration Hessian block feedback for the existing FP16 vector codebook.

Fit the ordinary shared dictionary and scales once, then change only stored
expert indices. A right-triangular block solve accounts for the Hessian of
observed train activations; the resulting error updates subsequent unencoded
columns. Per-expert acceptance uses the actual decoded weights in the same
regularized objective. Calibration and scratch factors are discarded.
"""

from __future__ import annotations

import math

import torch

from .activation import ActivationSamples, _samples_for
from .activation_codebook import _check_ridge
from .vector_codebook import VectorCodebook, pack_vector_codebook


def _normalized_cholesky(sample: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return L=chol(H) and upper U=chol(H^-1), or None if unusable.

    H = X.T X / mean(diag(X.T X)) + ridge I. Rescaling X by its
    maximum absolute value cancels in this normalization and limits the
    dynamic range. Accumulate and factorize in FP64 for low-rank samples.
    """
    maximum = sample.abs().amax()
    if maximum.item() == 0:
        return None
    inp = sample.shape[-1]
    covariance = torch.zeros((inp, inp), dtype=torch.float64, device=sample.device)
    for chunk in sample.split(256):
        values = chunk.double() / maximum.double()
        covariance.addmm_(values.T, values)
    diagonal_mean = covariance.diagonal().mean()
    if not torch.isfinite(diagonal_mean).item() or diagonal_mean.item() <= 0:
        return None
    covariance.div_(diagonal_mean)
    covariance.diagonal().add_(ridge)
    lower, status = torch.linalg.cholesky_ex(covariance)
    if status.item() != 0:
        return None
    inverse = torch.cholesky_inverse(lower)
    inverse = (inverse + inverse.T) * 0.5
    upper, status = torch.linalg.cholesky_ex(inverse, upper=True)
    if status.item() != 0 or not torch.isfinite(upper).all().item():
        return None
    return lower, upper


def _right_solve(upper: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Solve error @ upper = rows, keeping row-vector ordering explicit."""
    return torch.linalg.solve_triangular(upper, rows, upper=True, left=False)


def _nearest_transformed(target: torch.Tensor, centers: torch.Tensor, chunk_size: int) -> torch.Tensor:
    # The target-only squared norm cancels in argmin; omit it for better
    # discrimination when feedback makes target magnitudes large.
    center_norm = centers.square().sum(dim=-1)
    labels = []
    for rows in target.split(chunk_size):
        distances = center_norm.expand(rows.shape[0], -1).clone()
        distances.addmm_(rows, centers.T, alpha=-2)
        chosen = distances.argmin(dim=-1)
        # Zero is an exact codeword. Compare its actual transformed squared
        # error to the selected codeword so roundoff cannot worsen the stage.
        residual = rows - centers[chosen]
        worse = residual.square().sum(-1) > rows.square().sum(-1)
        labels.append(chosen.masked_fill(worse, 0))
    return torch.cat(labels)


def _compensate_expert(
    weight: torch.Tensor, codec: VectorCodebook, idx: int, upper: torch.Tensor, chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Create one candidate code index matrix and its actual FP32 decoding.

    For a block b:end, use Ubb = U[b:end,b:end]. Since aligned blocks
    have constant scale within each row, the nearest-codeword metric is
    Euclidean after applying Ubb^-1 to normalized rows and codewords.
    Encode one or two stages greedily, then update the remaining columns by
    subtracting ((current - actual_Q) Ubb^-1) U[b:end,end:].
    """
    _, out, inp = codec.shape
    block_size = codec.block_size
    working = weight.double().clone()
    decoded = torch.empty((out, inp), dtype=torch.float32, device=weight.device)
    candidate = torch.empty_like(codec.codes[:, idx], memory_format=torch.contiguous_format)
    dictionaries = codec.codebooks.float()
    for block, begin in enumerate(range(0, inp, block_size)):
        end = min(begin + block_size, inp)
        width = end - begin
        pivot = upper[begin:end, begin:end]
        scale = codec.scales[idx, :, begin // codec.scale_group_size].float().unsqueeze(-1)
        current = working[:, begin:end]
        transformed = _right_solve(pivot, current / scale.double())
        reconstruction = torch.zeros((out, width), dtype=torch.float32, device=weight.device)
        for stage in range(codec.stages):
            centers = dictionaries[stage, :, :width]
            transformed_centers = _right_solve(pivot, centers.double())
            labels = _nearest_transformed(transformed, transformed_centers, chunk_size)
            candidate[stage, :, block] = labels.to(torch.uint8)
            reconstruction.add_(centers[labels])
            # Recompute transformed residual from the accumulated actual FP32
            # codewords (rather than summing transformed approximations).
            if stage + 1 < codec.stages:
                transformed = _right_solve(pivot, current / scale.double() - reconstruction.double())
        quantized = reconstruction * scale
        decoded[:, begin:end] = quantized
        if end < inp:
            error = _right_solve(pivot, current - quantized.double())
            working[:, end:].addmm_(error, upper[begin:end, end:], alpha=-1)
    if not torch.isfinite(decoded).all().item() or not torch.isfinite(working).all().item():
        return None
    return candidate, decoded


def _regularized_loss(weight: torch.Tensor, decoded: torch.Tensor, lower: torch.Tensor, chunk_size: int) -> float:
    """Actual decoded squared Hessian error: ||(W-Q) L||_F²."""
    # Bound the row-space scratch even when the output width is very large.
    row_chunk = max(1, min(chunk_size, 256))
    loss = torch.zeros((), dtype=torch.float64, device=weight.device)
    for original, approximation in zip(weight.split(row_chunk), decoded.split(row_chunk), strict=True):
        delta = original.double() - approximation.double()
        loss += (delta @ lower).square().sum()
    return float(loss.item())


@torch.no_grad()
def fit_feedback_codebook(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    block_size: int = 16,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    *,
    ridge: float = 0.01,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
) -> tuple[VectorCodebook, dict]:
    """Fit feedback indices at the unchanged ordinary VQ payload size.

    Missing/empty/zero calibration, unusable numerical factorizations, and
    cross-scale-group blocks use the ordinary deterministic codec. The
    diagnostics are returned separately, and no calibration is retained in
    the packed object or its serialization. Loss values are per expert and
    use normalized regularized train covariance only.
    """
    _check_ridge(ridge)
    baseline = pack_vector_codebook(
        weights, block_size, scale_group_size, codebook_size, stages,
        seed=seed, sample_size=sample_size, iterations=iterations, chunk_size=chunk_size,
    )
    source = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    samples = _samples_for(source, calibration)
    aligned = scale_group_size % block_size == 0
    codes = None
    records = []
    informative = accepted = 0
    for idx, sample in enumerate(samples):
        rows = 0 if sample is None else sample.shape[0]
        record = {"expert_id": idx, "sample_rows": rows, "baseline_loss": None, "candidate_loss": None,
                  "selected_loss": None, "accepted": False, "reason": "missing_or_empty_calibration"}
        records.append(record)
        if sample is None:
            continue
        if sample.count_nonzero().item() == 0:
            record["reason"] = "zero_calibration"
            continue
        informative += 1
        if not aligned:
            record["reason"] = "cross_scale_group_geometry"
            continue
        factored = _normalized_cholesky(sample, ridge)
        if factored is None:
            record["reason"] = "unusable_hessian"
            continue
        lower, upper = factored
        # The reference codec's fitting and actual decoded weights use FP32.
        weight = source[idx].float()
        original_decoded = baseline.expert_weight(idx)
        baseline_loss = _regularized_loss(weight, original_decoded, lower, chunk_size)
        del original_decoded
        if not math.isfinite(baseline_loss):
            record["reason"] = "nonfinite_baseline_loss"
            continue
        record["baseline_loss"] = record["selected_loss"] = baseline_loss
        candidate = _compensate_expert(weight, baseline, idx, upper, chunk_size)
        if candidate is None:
            record["reason"] = "nonfinite_feedback"
            continue
        indices, decoded = candidate
        candidate_loss = _regularized_loss(weight, decoded, lower, chunk_size)
        del candidate, decoded
        if not math.isfinite(candidate_loss):
            record["reason"] = "nonfinite_candidate_loss"
            continue
        record["candidate_loss"] = candidate_loss
        if candidate_loss <= baseline_loss:
            if codes is None:
                codes = baseline.codes.clone()
            codes[:, idx].copy_(indices)
            record.update(selected_loss=candidate_loss, accepted=True, reason="nonregressing_feedback")
            accepted += 1
        else:
            record["reason"] = "candidate_regressed"
    packed = baseline if codes is None else VectorCodebook(
        baseline.shape, baseline.block_size, baseline.scale_group_size, baseline.codebooks, codes, baseline.scales,
    )
    return packed, {
        "objective": "squared decoded error under normalized train covariance plus ridge I",
        "ridge": ridge, "informative_experts": informative, "accepted_experts": accepted, "experts": records,
    }


@torch.no_grad()
def pack_feedback_codebook(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    block_size: int = 16,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    *,
    ridge: float = 0.01,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
) -> VectorCodebook:
    """Return the ordinary codebook format with accepted feedback indices."""
    packed, _ = fit_feedback_codebook(
        weights, calibration, block_size, scale_group_size, codebook_size, stages,
        ridge=ridge, seed=seed, sample_size=sample_size, iterations=iterations, chunk_size=chunk_size,
    )
    return packed
