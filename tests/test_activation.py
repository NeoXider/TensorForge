"""Calibration-aware shared basis tests including missing expert observations."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import SharedBasis, factorize_group
from tensorforge.activation import activation_factorize_group


@pytest.mark.parametrize("quantize", [False, True])
def test_weighted_subspace_captures_frequently_observed_input_direction(quantize):
    weights = torch.stack([torch.diag(torch.tensor([10.0, 1.0, 0.5]))] * 2)
    # The second axis holds only a little weight energy but all observed activation energy.
    samples = torch.tensor([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0]] * 4)
    baseline = factorize_group(weights, 1, 2, quantize, quant_group_size=3)
    calibrated = activation_factorize_group(
        weights, samples, rank=1, group_size=2, quantize=quantize, quant_group_size=3,
    )
    original = F.linear(samples, weights[0])
    before = (baseline.apply(0, samples) - original).square().sum().item()
    after = (calibrated.apply(0, samples) - original).square().sum().item()
    assert calibrated.nbytes == baseline.nbytes
    assert before > 0
    assert after < before * 1e-3


def test_each_expert_gets_its_own_regression_coefficients_after_shared_basis():
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(2, 8, 6, generator=generator)
    sample1 = torch.randn(15, 6, generator=generator) * torch.tensor([20, 1, 1, 1, 1, 1])
    sample2 = torch.randn(15, 6, generator=generator) * torch.tensor([1, 20, 1, 1, 1, 1])
    encoded = activation_factorize_group(
        weights, [sample1, sample2], rank=2, group_size=2, quantize=False,
    )
    basis = encoded.groups[0].basis.float()
    for idx, sample in enumerate([sample1, sample2]):
        # Against exactly the same encoded shared basis, compare weight-space
        # least squares with input-conditioned expert coefficient fitting.
        weight_coeff = (weights[idx] @ torch.linalg.pinv(basis)).half().float()
        baseline = F.linear(F.linear(sample, basis), weight_coeff)
        original = F.linear(sample, weights[idx])
        before = (baseline - original).square().sum().item()
        after = (encoded.apply(idx, sample) - original).square().sum().item()
        assert after < before


def test_no_calibration_identical_to_original_factorization():
    weights = torch.randn(3, 5, 6, generator=torch.Generator().manual_seed(17))
    baseline = factorize_group(weights, rank=3, group_size=2)
    encoded = activation_factorize_group(weights, rank=3, group_size=2)
    assert baseline.nbytes == encoded.nbytes
    for idx in range(3):
        torch.testing.assert_close(encoded.expert_weight(idx), baseline.expert_weight(idx))


def test_rare_and_missing_experts_keep_ids_and_finite_factors():
    generator = torch.Generator().manual_seed(21)
    weights = torch.randn(5, 8, 6, generator=generator)
    samples = [torch.randn(7, 6), torch.randn(1, 6), None, torch.empty(0, 6), None]
    encoded = activation_factorize_group(weights, samples, rank=4, group_size=2)
    assert encoded.shape == tuple(weights.shape)
    assert encoded.ranks == (4, 4, 4)
    for idx in range(5):
        original = encoded.expert_weight(idx)
        assert torch.isfinite(original).all()
        inputs = torch.randn(3, 6)
        torch.testing.assert_close(encoded.apply(idx, inputs), F.linear(inputs, original))
        if samples[idx] is None or samples[idx].shape[0] == 0:
            assert original.square().sum().item() > 0


def test_activation_fit_serialization_uses_standard_codec(tmp_path):
    weights = torch.randn(3, 9, 6, generator=torch.Generator().manual_seed(34))
    calibration = torch.randn(3, 5, 6)
    encoded = activation_factorize_group(weights, calibration, rank=3)
    path = tmp_path / "activation.safetensors"
    encoded.save(path)
    restored = SharedBasis.load(path)
    assert encoded.nbytes == restored.nbytes
    torch.testing.assert_close(encoded.expert_weight(1), restored.expert_weight(1), rtol=0, atol=0)


def test_validate_bad_calibration_and_ridge():
    weights = torch.randn(2, 4, 3)
    with pytest.raises(ValueError, match="calibration"):
        activation_factorize_group(weights, torch.ones(3, 4))
    with pytest.raises(ValueError, match="calibration"):
        activation_factorize_group(weights, [None])
    with pytest.raises(ValueError, match="finite"):
        activation_factorize_group(weights, torch.tensor([[float("nan"), 1.0, 0.0]]))
    with pytest.raises(ValueError, match="ridge"):
        activation_factorize_group(weights, torch.ones(1, 3), ridge=0.0)

def test_qr_coordinates_preserve_the_learned_subspace_before_quantization():
    from tensorforge.activation import _weighted_basis

    generator = torch.Generator().manual_seed(941)
    weights = torch.randn(3, 10, 8, generator=generator)
    chol = torch.diag(torch.tensor([0.001, 0.02, 0.2, 0.7, 1.0, 1.0, 1.5, 2.0]))
    default = _weighted_basis(weights, chol, 4)
    conditioned = _weighted_basis(weights, chol, 4, orthonormalize=True)
    torch.testing.assert_close(conditioned @ conditioned.T, torch.eye(4), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(default @ (conditioned.T @ conditioned), default,
                               atol=2e-6, rtol=2e-6)


def test_qr_activation_variant_preserves_storage_and_applies_directly():
    weights = torch.randn(3, 8, 6, generator=torch.Generator().manual_seed(12))
    samples = torch.randn(3, 24, 6, generator=torch.Generator().manual_seed(19))
    first = activation_factorize_group(weights, samples, rank=3, group_size=2)
    conditioned = activation_factorize_group(
        weights, samples, rank=3, group_size=2, orthonormalize=True, ridge=1e-2,
    )
    assert conditioned.nbytes == first.nbytes
    assert conditioned.ranks == first.ranks
    for idx in range(3):
        torch.testing.assert_close(conditioned.apply(idx, samples[idx]),
                                   F.linear(samples[idx], conditioned.expert_weight(idx)))
    with pytest.raises(ValueError, match="orthonormalize"):
        activation_factorize_group(weights, samples, orthonormalize=1)
