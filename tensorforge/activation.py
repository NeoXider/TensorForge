"""Calibration-aware shared basis factorization.

A pooled input covariance defines a whitened weight space for selecting the
common basis. After encoding that basis, each expert's coefficients are fit
against its own observed inputs by regularized least squares. The original
router and all expert IDs are preserved.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from .codec import (
    BasisGroup,
    Matrix,
    SharedBasis,
    _matrix_dtype,
    _store_matrix,
    factorize_group,
)


ActivationSamples = torch.Tensor | Sequence[torch.Tensor | None] | None


def _samples_for(weights: torch.Tensor, calibration: ActivationSamples) -> tuple:
    if calibration is None:
        return (None,) * weights.shape[0]
    if isinstance(calibration, torch.Tensor):
        if calibration.ndim == 2:
            calibration = (calibration,) * weights.shape[0]
        elif calibration.ndim != 3:
            raise ValueError("calibration must be [tokens,in] or [experts,tokens,in]")
    if len(calibration) != weights.shape[0]:
        raise ValueError("supply one calibration matrix or None per expert")
    samples = []
    for sample in calibration:
        if sample is None:
            samples.append(None)
            continue
        if (
            not isinstance(sample, torch.Tensor)
            or not sample.is_floating_point()
            or sample.ndim != 2
            or sample.shape[1] != weights.shape[-1]
        ):
            raise ValueError("calibration samples must be floating [tokens,in] matrices")
        if not sample.shape[0]:
            samples.append(None)
            continue
        converted = sample.detach().to(device=weights.device, dtype=torch.float32)
        if not torch.isfinite(converted).all().item():
            raise ValueError("calibration samples must be finite in FP32")
        samples.append(converted)
    return tuple(samples)


def _pooled_cholesky(
    samples: tuple[torch.Tensor | None, ...], inp: int, device: torch.device, ridge: float
) -> torch.Tensor | None:
    """Return L with LL.T = regularized normalized pooled covariance."""
    if not any(sample is not None for sample in samples):
        return None
    covariance = torch.zeros((inp, inp), dtype=torch.float32, device=device)
    count = 0
    for sample in samples:
        if sample is None:
            continue
        for chunk in sample.split(256):
            covariance.addmm_(chunk.T, chunk)
            count += chunk.shape[0]
    covariance /= count
    scale = covariance.diagonal().mean()
    if not torch.isfinite(scale).item():
        raise ValueError("calibration covariance overflows FP32")
    if scale <= 0:
        return None
    # A common scalar rescaling leaves the weighted subspace unchanged.
    covariance /= scale
    covariance.diagonal().add_(ridge)
    chol, info = torch.linalg.cholesky_ex(covariance)
    if info.item() != 0:
        # Gram matrices of samples are positive semidefinite mathematically.
        # Roundoff may create a small negative eigenvalue when highly singular.
        # Stabilize it while retaining the same whitening convention.
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        stable = (vectors * eigenvalues.clamp_min(ridge)) @ vectors.T
        stable = (stable + stable.T) * 0.5
        stable.diagonal().add_(ridge)
        chol = torch.linalg.cholesky(stable)
    return chol


def _weighted_basis(
    weights: torch.Tensor, chol: torch.Tensor, rank: int, orthonormalize: bool = False
) -> torch.Tensor:
    """Select B so that A_i B approximates W_i in the pooled covariance norm.

    If C = LL.T, ||(W - AB)L||_F^2 is the pooled weighted error. We find
    the leading right singular subspace of the row-stacked W_i L matrices,
    using their summed Gram matrix. B = V.T L^-1 maps it back to input space.
    Its row normalization is absorbed by the subsequently fitted coefficients.
    """
    inp = weights.shape[-1]
    if rank == inp:
        return torch.eye(inp, dtype=torch.float32, device=weights.device)
    scale = weights.abs().amax().float()
    if not torch.isfinite(scale).item():
        raise ValueError("weights must be finite in FP32")
    if scale == 0:
        return torch.eye(rank, inp, dtype=torch.float32, device=weights.device)
    gram = torch.zeros((inp, inp), dtype=torch.float32, device=weights.device)
    for expert in weights:
        rows = (expert.float() / scale) @ chol
        gram.addmm_(rows.T, rows)
    _, vectors = torch.linalg.eigh(gram)
    whitened = vectors[:, -rank:].flip(-1)
    basis = torch.linalg.solve_triangular(chol.T, whitened, upper=True).T
    if orthonormalize:
        # The unwhitened rows can be almost parallel even though the
        # whitened vectors were orthonormal. QR changes their coordinates
        # within the same span before encoding, limiting coefficient
        # amplification without changing the ideal representable subspace.
        q, _ = torch.linalg.qr(basis.T, mode="reduced")
        return q.T.contiguous()
    return torch.nn.functional.normalize(basis, dim=-1).contiguous()


def _solve(gram: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    chol, info = torch.linalg.cholesky_ex(gram)
    if info.item() == 0:
        return torch.cholesky_solve(target, chol)
    return torch.linalg.pinv(gram, hermitian=True) @ target


def _regularized_loss(
    sample: torch.Tensor, weight: torch.Tensor, basis: torch.Tensor,
    coefficient: Matrix, penalty: float,
) -> float:
    encoded = _matrix_dtype(coefficient, torch.float32) @ basis
    delta = weight - encoded
    err = penalty * delta.square().sum()
    for chunk in sample.split(256):
        err += (chunk @ delta.T).square().sum() / sample.shape[0]
    return float(err.item())


def _fit_coefficients(
    weights: torch.Tensor,
    basis: torch.Tensor,
    samples: tuple[torch.Tensor | None, ...],
    quantize: bool,
    quant_group_size: int,
    ridge: float,
) -> tuple[Matrix, ...]:
    rank = basis.shape[0]
    basis_gram = basis @ basis.T
    # Weight-space least squares is the safe reference for rare experts.
    weight_inverse = torch.linalg.pinv(basis)
    coefficients = []

    for expert, sample in zip(weights, samples):
        weight = expert.float()
        prior = _store_matrix(weight @ weight_inverse, quantize, quant_group_size)
        if sample is None:
            coefficients.append(prior)
            continue
        scale = sample.square().mean()
        if not torch.isfinite(scale).item():
            raise ValueError("calibration scale overflows FP32")
        if scale <= 0:
            coefficients.append(prior)
            continue

        # Solve min_A E_x ||(W - AB)x||^2 + lambda ||W - AB||_F^2.
        # The second term anchors corrections to the original expert and
        # its measured coefficient increases when N is smaller than rank.
        penalty = ridge * scale.item() * max(1.0, rank / sample.shape[0])
        gram = penalty * basis_gram
        target = penalty * (basis @ weight.T)
        for chunk in sample.split(256):
            latent = chunk @ basis.T
            response = chunk @ weight.T
            gram.addmm_(latent.T, latent, alpha=1.0 / sample.shape[0])
            target.addmm_(latent.T, response, alpha=1.0 / sample.shape[0])
        refined = _store_matrix(_solve(gram, target).T, quantize, quant_group_size)
        # Quantization of the solution can increase its objective. Under the
        # same byte budget retain the better of the two encoded candidates.
        if _regularized_loss(sample, weight, basis, refined, penalty) < _regularized_loss(
            sample, weight, basis, prior, penalty
        ):
            coefficients.append(refined)
        else:
            coefficients.append(prior)

    return tuple(coefficients)


@torch.no_grad()
def activation_factorize_group(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    rank: int = 128,
    group_size: int = 4,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    ridge: float = 1e-4,
    orthonormalize: bool = False,
) -> SharedBasis:
    """Fit contiguous expert groups with activation-weighted shared subspaces.

    Accepts [out,in] or [experts,out,in]. A common 2D calibration sample
    matrix can be reused for all experts, or supply a sequence of different
    sample matrices. Missing/empty per-expert samples use regular weight-space
    fitting; wholly missing groups fall back to the original factorization.

    Set orthonormalize=True to encode orthonormal coordinates in the learned
    unwhitened subspace instead of normalizing rows independently. This is
    an opt-in conditioning experiment; False reproduces the initial method.

    Uses the same payload format, direct apply() operator, and safetensors
    serialization as factorize_group. With finite calibration and a nonzero
    ridge, rare/singular samples are stabilized by weight-space regularization.
    """
    for value, name in ((rank, "rank"), (group_size, "group_size"),
                        (quant_group_size, "quant_group_size")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(orthonormalize) is not bool:
        raise ValueError("orthonormalize must be boolean")
    if type(quantize) is not bool:
        raise ValueError("quantize must be boolean")
    if not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    if not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    if not all(weights.shape):
        raise ValueError("dimensions must be positive")
    count, out, inp = weights.shape
    samples = _samples_for(weights, calibration)
    groups = []
    for start in range(0, count, group_size):
        members = weights[start : start + group_size].detach()
        group_samples = samples[start : start + len(members)]
        actual_rank = min(rank, inp, len(members) * out)
        chol = _pooled_cholesky(group_samples, inp, weights.device, ridge)
        if chol is None:
            codec = factorize_group(
                members, rank, group_size, quantize,
                quant_group_size=quant_group_size,
            )
            groups.append(codec.groups[0])
            continue

        if not torch.isfinite(members).all().item():
            raise ValueError("weights must be finite")
        basis = _weighted_basis(members, chol, actual_rank, orthonormalize)
        stored_basis = _store_matrix(basis, quantize, quant_group_size)
        encoded_basis = _matrix_dtype(stored_basis, torch.float32)
        coefficients = _fit_coefficients(
            members, encoded_basis, group_samples, quantize, quant_group_size, ridge
        )
        groups.append(BasisGroup(stored_basis, coefficients))
    return SharedBasis((count, out, inp), rank, group_size, quantize, quant_group_size, tuple(groups))
