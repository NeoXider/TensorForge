"""Calibration-fitted scales for the existing packed ternary residual format.

The MSE-optimal per-group ternary symbols supply a compact weight-space prior.
For each output row, fit its group scales jointly against routed activations.
A negative fitted scale is represented by reversing the group's ternary signs;
scales remain positive FP16 and the wire format and payload size are unchanged.
"""

from __future__ import annotations

import heapq
import math

import torch
import torch.nn.functional as F

from .activation import ActivationSamples, _samples_for, activation_factorize_group
from .codec import SharedBasis, _positive_int, _shape_tuple, factorize_group
from .residual import PackedTernary, ResidualBasis, _layout, _projection_error, pack_ternary


def _validate_options(ridge: float, min_calibration_tokens: int, row_chunk: int) -> None:
    if type(ridge) not in (int, float) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("residual ridge must be finite and positive")
    _positive_int(min_calibration_tokens, "min_calibration_tokens")
    _positive_int(row_chunk, "row_chunk")


def _usable_sample(sample: torch.Tensor | None, min_calibration_tokens: int) -> torch.Tensor | None:
    if sample is None or sample.shape[0] < min_calibration_tokens:
        return None
    if not sample.abs().amax().item():
        return None
    return sample


def _signed_symbols(packed: PackedTernary) -> torch.Tensor:
    rows, groups, count = _layout(packed.shape, packed.group_size)
    codes = packed.codes
    symbols = torch.stack(
        (codes & 3, (codes >> 2) & 3, (codes >> 4) & 3, codes >> 6), dim=-1,
    ).flatten()[:count]
    return symbols.to(torch.int8).sub_(1).reshape(rows, groups, packed.group_size)


def _pack_signed(symbols: torch.Tensor, scales: torch.Tensor, template: PackedTernary) -> PackedTernary:
    packed_symbols = symbols.add(1).to(torch.uint8).flatten()
    if packed_symbols.numel() % 4:
        packed_symbols = F.pad(packed_symbols, (0, 4 - packed_symbols.numel() % 4), value=1)
    codes = packed_symbols[0::4] | (packed_symbols[1::4] << 2) | (packed_symbols[2::4] << 4) | (packed_symbols[3::4] << 6)
    return PackedTernary(codes.contiguous(), scales.contiguous(), template.shape, template.group_size)


def _zero_payload(template: PackedTernary) -> PackedTernary:
    return PackedTernary(
        torch.full_like(template.codes, 0x55), torch.ones_like(template.scales),
        template.shape, template.group_size,
    )


def _projected_batch(
    sample: torch.Tensor, rows: torch.Tensor, q: torch.Tensor, groups: int, group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Z[r,n,g] and target[r,n] using one calibration chunk."""
    inputs = sample.reshape(sample.shape[0], -1)
    pad = groups * group_size - inputs.shape[1]
    grouped = F.pad(inputs, (0, pad)).reshape(inputs.shape[0], groups, group_size)
    features = torch.einsum("ngk,rgk->rng", grouped, q)
    target = (inputs @ rows.T).T.contiguous()
    return features, target


def _fit_rows(
    sample: torch.Tensor, delta: torch.Tensor,
    symbols: torch.Tensor, prior_scales: torch.Tensor,
    ridge: float, ridge_scale: float,
) -> torch.Tensor:
    """Return signed, storage-rounded scales selected against actual sampled SSE.

    For each row r and group g, Z[r,n,g] = sum_k X[n,g,k] q[r,g,k]
    and Y[r,n] = X[n,:] Delta[r,:]. The solved objective is

      (1/N)||Z_r s_r - Y_r||^2 + lambda ||q_r * (s_r - s_prior_r)||^2.

    Ridge uses normalized activation energy and greater shrinkage when the
    sample count falls below the number of groups. Evaluate the original,
    storage-rounded fitted and zero corrections on the same samples.
    """
    rows, groups, group_size = symbols.shape
    q = symbols.float()
    gram = torch.zeros((rows, groups, groups), dtype=torch.float32, device=delta.device)
    rhs = torch.zeros((rows, groups), dtype=torch.float32, device=delta.device)
    token_count = sample.shape[0]
    for chunk in sample.split(256):
        features, target = _projected_batch(chunk, delta, q, groups, group_size)
        gram.add_(features.transpose(1, 2) @ features, alpha=1 / token_count)
        rhs.add_((features.transpose(1, 2) @ target.unsqueeze(-1)).squeeze(-1),
                 alpha=1 / token_count)

    # The number of active signs scales a group's weight-space penalty;
    # empty groups also receive a positive diagonal for stable solves.
    regularizer = ridge * ridge_scale * max(1.0, groups / token_count)
    diagonal = q.square().sum(dim=-1).clamp_min(1) * regularizer
    prior = prior_scales.float()
    gram.diagonal(dim1=-2, dim2=-1).add_(diagonal)
    rhs += diagonal * prior
    if not torch.isfinite(gram).all().item() or not torch.isfinite(rhs).all().item():
        raise ValueError("nonfinite calibrated residual regression")
    chol, status = torch.linalg.cholesky_ex(gram)
    accepted = status == 0
    solution = prior.clone()
    if accepted.any().item():
        solution[accepted] = torch.cholesky_solve(
            rhs[accepted].unsqueeze(-1), chol[accepted]
        ).squeeze(-1)
    # Singular or nonfinite rows fall back to their weight-space priors.
    solution = torch.where(torch.isfinite(solution), solution, prior)
    rounded = solution.clamp(-65504, 65504).half().float()

    prior_loss = torch.zeros(rows, dtype=torch.float64, device=delta.device)
    fitted_loss = torch.zeros_like(prior_loss)
    zero_loss = torch.zeros_like(prior_loss)
    for chunk in sample.split(256):
        features, target = _projected_batch(chunk, delta, q, groups, group_size)
        prior_prediction = (features @ prior.unsqueeze(-1)).squeeze(-1)
        fitted_prediction = (features @ rounded.unsqueeze(-1)).squeeze(-1)
        # Double-precision sums avoid overflow/cancellation in large finite
        # FP32 residual projections when comparing marginal improvements.
        prior_loss += (target.double() - prior_prediction.double()).square().sum(dim=-1)
        fitted_loss += (target.double() - fitted_prediction.double()).square().sum(dim=-1)
        zero_loss += target.double().square().sum(dim=-1)
    if not torch.isfinite(zero_loss).all().item():
        raise ValueError("nonfinite calibrated residual target error")

    take_fitted = (fitted_loss < prior_loss) & (fitted_loss < zero_loss)
    take_prior = (prior_loss < zero_loss) & ~take_fitted
    return torch.where(take_fitted[:, None], rounded,
                       torch.where(take_prior[:, None], prior, 0))


@torch.no_grad()
def calibrate_ternary(
    delta: torch.Tensor,
    calibration: torch.Tensor | None = None,
    group_size: int = 64,
    *,
    ridge: float = 1e-2,
    min_calibration_tokens: int = 2,
    row_chunk: int = 64,
) -> PackedTernary:
    """Fit the existing 2-bit ternary format to actual projection error.

    Missing, empty, zero-activation and rare (<min_calibration_tokens)
    samples keep the weight-space quantization unchanged. With usable inputs
    the selected row correction must beat zero or the unweighted prior on
    calibration, after rounding scales to the storage dtype.
    """
    _validate_options(ridge, min_calibration_tokens, row_chunk)
    if not delta.is_floating_point() or delta.ndim != 2:
        raise ValueError("delta must be a floating [out,in] projection matrix")
    if calibration is not None and (
        not isinstance(calibration, torch.Tensor) or calibration.ndim != 2
    ):
        raise ValueError("calibration must be a [tokens,in] matrix or None")
    if calibration is not None and (
        not calibration.is_floating_point() or calibration.shape[1] != delta.shape[1]
    ):
        raise ValueError("calibration must be a floating [tokens,in] matrix matching input width")
    # Check shape, dtype and nonfinite values before any rare-input fallback.
    samples = _samples_for(delta.unsqueeze(0), calibration)
    sample = _usable_sample(samples[0], min_calibration_tokens)
    prior = pack_ternary(delta, group_size)
    if sample is None:
        return prior

    # A common normalization cancels out of the least-squares objective but
    # helps keep activation Gram matrices in a stable FP32 dynamic range.
    normalized = sample / sample.abs().amax()
    ridge_scale = max(float(normalized.square().mean().item()), torch.finfo(torch.float32).tiny)
    symbols = _signed_symbols(prior)
    encoded_scales = prior.scales.clone()
    encoded_symbols = symbols.clone()
    for start in range(0, delta.shape[0], row_chunk):
        stop = min(start + row_chunk, delta.shape[0])
        signed_scales = _fit_rows(
            normalized, delta[start:stop].float(), symbols[start:stop],
            prior.scales[start:stop], ridge, ridge_scale,
        )
        # Negative scale is exactly represented as positive scale and negated
        # signs. A zero scale is represented as zero symbols with scale one.
        signed = symbols[start:stop]
        signed = torch.where(signed_scales[..., None] < 0, -signed, signed)
        encoded_symbols[start:stop] = torch.where(signed_scales[..., None] == 0, 0, signed)
        encoded_scales[start:stop] = torch.where(
            signed_scales == 0, 1, signed_scales.abs()
        ).half()
    candidate = _pack_signed(encoded_symbols, encoded_scales, prior)

    # Recheck the actual decoded matrices with the established residual
    # objective, rather than relying on feature-expanded least squares.
    original = delta.float()
    before = _projection_error(original, sample)
    prior_error = _projection_error(original - prior.dequantize(), sample)
    fitted_error = _projection_error(original - candidate.dequantize(), sample)
    if not math.isfinite(before):
        raise ValueError("nonfinite calibrated residual projection error")
    if math.isfinite(fitted_error) and fitted_error < min(before, prior_error):
        return candidate
    if math.isfinite(prior_error) and prior_error < before:
        return prior
    return _zero_payload(prior)


@torch.no_grad()
def calibrated_residual_factorize_group(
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
    residual_ridge: float = 1e-2,
    min_calibration_tokens: int = 2,
    row_chunk: int = 64,
) -> ResidualBasis:
    """Fit calibrated private ternary corrections within a strict byte ceiling.

    The resident base and accepted residuals use the existing ResidualBasis
    type, including its apply(), expert_weight(), save()/load(), and nbytes
    semantics. The original residual_factorize_group method is unchanged.

    Correction selection compares the actual encoded reconstruction error
    on each expert's calibrations (mean over sampled tokens), or weight-space
    squared error on missing or rare samples. Equal-size corrections are
    selected by gain per byte; all original expert identities remain.
    """
    _validate_options(residual_ridge, min_calibration_tokens, row_chunk)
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
    effective = tuple(_usable_sample(sample, min_calibration_tokens) for sample in samples)

    if prefit is not None:
        if not isinstance(prefit, SharedBasis) or prefit.shape != shape:
            raise ValueError("prefit basis must match the expert bank")
        base = prefit.to(weights.device)
    elif calibration is None:
        base = factorize_group(weights, rank, group_size, quantize,
                               quant_group_size=quant_group_size)
    else:
        base = activation_factorize_group(weights, calibration, rank, group_size, quantize,
                                          quant_group_size=quant_group_size)

    if byte_budget is not None and base.nbytes > byte_budget:
        raise ValueError(f"byte budget too small: base costs {base.nbytes} bytes")
    experts, out, inp = shape
    rows, groups, count = _layout((out, inp), quant_group_size)
    cost = (count + 3) // 4 + 2 * rows * groups
    remaining = None if byte_budget is None else byte_budget - base.nbytes
    slots = experts if remaining is None else min(experts, remaining // cost)

    corrected: list[PackedTernary | None] = [None] * experts
    original_errors = []
    errors = []
    candidates: list[tuple[float, int, float, PackedTernary]] = []
    for idx, expert in enumerate(weights):
        delta = expert.float() - base.expert_weight(idx)
        if not torch.isfinite(delta).all().item():
            raise ValueError("nonfinite reconstruction residual")
        before = _projection_error(delta, effective[idx])
        if not math.isfinite(before):
            raise ValueError("nonfinite reconstruction error")
        original_errors.append(before)
        errors.append(before)
        if before == 0 or slots == 0:
            continue
        encoded = calibrate_ternary(
            delta, effective[idx], quant_group_size, ridge=residual_ridge,
            min_calibration_tokens=min_calibration_tokens, row_chunk=row_chunk,
        )
        if encoded.nbytes != cost:
            raise RuntimeError("calibrated residual changed packed payload size")
        after = _projection_error(delta - encoded.dequantize(), effective[idx])
        if not math.isfinite(after) or after >= before:
            continue
        if remaining is None:
            corrected[idx], errors[idx] = encoded, after
            continue
        candidate = ((before - after) / encoded.nbytes, -idx, after, encoded)
        if len(candidates) < slots:
            heapq.heappush(candidates, candidate)
        elif candidate[:2] > candidates[0][:2]:
            heapq.heapreplace(candidates, candidate)

    for _, neg_idx, after, encoded in candidates:
        corrected[-neg_idx], errors[-neg_idx] = encoded, after
    return ResidualBasis(base, tuple(corrected), tuple(original_errors), tuple(errors), byte_budget)
