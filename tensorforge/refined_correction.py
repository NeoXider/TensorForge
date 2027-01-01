"""Monotone calibration-aware alternating refinement of compact VQ hybrids."""

from __future__ import annotations

import math

import torch

from .activation import ActivationSamples, _samples_for, activation_factorize_group
from .codec import SharedBasis, _positive_int, _shape_tuple, factorize_group
from .feedback_codebook import pack_feedback_codebook
from .quantized_correction import QuantizedCorrection, _decoded_residual
from .vector_codebook import VectorCodebook


def _weights_bank(weights: torch.Tensor) -> torch.Tensor:
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    bank = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    _shape_tuple(tuple(bank.shape), ndim=3)
    if any(not torch.isfinite(matrix.float()).all().item() for matrix in bank):
        raise ValueError("weights must be finite in FP32")
    return bank


def _validate_ridge(ridge: float) -> None:
    if type(ridge) not in (int, float) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")


class _CalibrationObjective:
    """Stream the aggregate covariance-weighted objective by expert and token tile.

    Informative expert inputs define C = X.T X / (n * mean(X**2)), so the
    mean covariance diagonal is one. For each expert evaluate
    tr(E C E.T) + ridge * ||E||_F**2; missing or all-zero samples use ||E||_F**2.
    Normalize the sum by the corresponding teacher energy (one if zero).
    This avoids favoring experts solely for having more captured tokens or
    larger input magnitudes. No stored covariance bank is required.
    """

    def __init__(self, weights: torch.Tensor, samples: tuple, ridge: float, chunk_size: int):
        self.weights = weights
        self.samples = samples
        self.ridge = ridge
        self.chunk_size = min(chunk_size, 256)
        self._normalizers = tuple(self._normalizer(sample) for sample in samples)
        reference = math.fsum(self._term(weights[idx].double(), idx) for idx in range(weights.shape[0]))
        if not math.isfinite(reference):
            raise ValueError("nonfinite calibration reference energy")
        self.normalizer = reference if reference > 0 else 1.0

    def _normalizer(self, sample: torch.Tensor | None) -> tuple[float, float] | None:
        if sample is None:
            return None
        scale = float(sample.abs().amax())
        if scale == 0.0:
            return None
        # Normalize before forming products to avoid underflow/overflow from
        # unusually small/large activation magnitudes. FP64 sums retain scale.
        energy = math.fsum(float((tile.double() / scale).square().sum()) for tile in sample.split(self.chunk_size))
        return scale, energy / sample.shape[1]

    def _term(self, matrix: torch.Tensor, idx: int) -> float:
        weight_error = float(matrix.square().sum())
        normalization = self._normalizers[idx]
        if normalization is None:
            return weight_error
        sample = self.samples[idx]
        scale, denominator = normalization
        output_error = math.fsum(
            float((matrix @ (tile.double() / scale).T).square().sum())
            for tile in sample.split(self.chunk_size)
        )
        return output_error / denominator + self.ridge * weight_error

    def evaluate(self, codec: QuantizedCorrection) -> float:
        if not isinstance(codec, QuantizedCorrection) or codec.shape != tuple(self.weights.shape):
            raise ValueError("codec shape must match the original expert bank")
        if codec.base.codes.device != self.weights.device:
            raise ValueError("codec and original weights must share a device")

        def expert_error(idx: int) -> float:
            error = codec.expert_weight(idx, torch.float32).double()
            error.sub_(self.weights[idx])
            return self._term(error, idx)

        result = math.fsum(expert_error(idx) for idx in range(self.weights.shape[0])) / self.normalizer
        if not math.isfinite(result):
            raise ValueError("nonfinite decoded calibration objective")
        return result


@torch.no_grad()
def calibration_objective(
    weights: torch.Tensor,
    codec: QuantizedCorrection,
    calibration: ActivationSamples = None,
    *,
    ridge: float = 0.01,
    chunk_size: int = 256,
) -> float:
    """Normalized error of the actual decoded hybrid on train-only inputs."""
    _validate_ridge(ridge)
    _positive_int(chunk_size, "chunk_size")
    bank = _weights_bank(weights)
    samples = _samples_for(bank, calibration)
    return _CalibrationObjective(bank, samples, ridge, chunk_size).evaluate(codec)


@torch.no_grad()
def fit_refined_correction(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    rank: int = 128,
    group_size: int = 4,
    *,
    block_size: int = 16,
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
    rounds: int = 1,
    order: str = "base-first",
    return_diagnostics: bool = False,
) -> QuantizedCorrection | tuple[QuantizedCorrection, dict]:
    """Initialize a feedback-codebook hybrid, then alternate same-size fits.

    Each round refits the base to the residual of the *accepted* actual
    quantized factors, then refits the factors to the residual of the
    accepted decoded base. Each complete candidate replaces its component
    only if total stored bytes are identical and the decoded objective
    strictly improves. The result is the existing hybrid payload format.
    Optional diagnostics are returned separately and are never stored in it.
    """
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if order not in ("base-first", "factor-first"):
        raise ValueError("order must be base-first or factor-first")
    if type(orthonormalize) is not bool or type(return_diagnostics) is not bool:
        raise ValueError("orthonormalize and return_diagnostics must be boolean")
    _validate_ridge(ridge)
    for value, name in ((rank, "rank"), (group_size, "group_size"),
                        (quant_group_size, "quant_group_size"), (chunk_size, "chunk_size")):
        _positive_int(value, name)
    bank = _weights_bank(weights)
    samples = _samples_for(bank, calibration)
    objective = _CalibrationObjective(bank, samples, ridge, chunk_size)
    has_samples = any(sample is not None for sample in samples)

    def vector(source: torch.Tensor) -> VectorCodebook:
        return pack_feedback_codebook(
            source, calibration=samples if has_samples else None,
            block_size=block_size, scale_group_size=scale_group_size,
            codebook_size=codebook_size, stages=stages, ridge=ridge, seed=seed,
            sample_size=sample_size, iterations=iterations, chunk_size=chunk_size,
        )

    def factor(source: torch.Tensor) -> SharedBasis:
        if not has_samples:
            return factorize_group(source, rank, group_size, True, quant_group_size=quant_group_size)
        return activation_factorize_group(
            source, samples, rank, group_size, True,
            quant_group_size=quant_group_size, ridge=ridge, orthonormalize=orthonormalize,
        )

    if order == "base-first":
        base = vector(bank)
        correction = factor(_decoded_residual(bank, base))
    else:
        correction = factor(bank)
        base = vector(_decoded_residual(bank, correction))
    current = QuantizedCorrection(base, correction, order)
    initial_bytes = current.nbytes
    current_score = initial_score = objective.evaluate(current)
    steps = []

    def consider(candidate: QuantizedCorrection, round_index: int, component: str) -> None:
        nonlocal current, current_score
        score = objective.evaluate(candidate)
        before_score = current_score
        candidate_bytes = candidate.nbytes
        if candidate_bytes != initial_bytes:
            accepted, reason = False, "payload_changed"
        elif score >= before_score:
            accepted, reason = False, "objective_not_improved"
        else:
            accepted, reason = True, "improved"
            current, current_score = candidate, score
        steps.append({
            "round": round_index, "component": component,
            "before_objective": before_score, "candidate_objective": score, "after_objective": current_score,
            "candidate_payload_bytes": candidate_bytes, "payload_bytes": current.nbytes,
            "accepted": accepted, "reason": reason, "ranks": list(current.correction.ranks),
            "candidate_ranks": list(candidate.correction.ranks),
        })

    for index in range(1, rounds + 1):
        base = vector(_decoded_residual(bank, current.correction))
        consider(QuantizedCorrection(base, current.correction, order), index, "base")
        correction = factor(_decoded_residual(bank, current.base))
        consider(QuantizedCorrection(current.base, correction, order), index, "correction")

    if return_diagnostics:
        return current, {
            "initial_objective": initial_score, "final_objective": current_score,
            "objective_normalizer": objective.normalizer, "initial_payload_bytes": initial_bytes,
            "payload_bytes": current.nbytes, "order": order, "rounds": rounds,
            "ranks": list(current.correction.ranks), "attempted_updates": len(steps),
            "accepted_updates": sum(step["accepted"] for step in steps), "steps": steps,
        }
    return current
