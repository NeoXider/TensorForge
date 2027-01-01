"""Opt-in calibrated ternary correction tests using only synthetic CPU data."""

import pytest
import torch
from torch.nn import functional as F

from tensorforge import factorize_group
from tensorforge.calibrated_residual import calibrate_ternary, calibrated_residual_factorize_group
from tensorforge.residual import ResidualBasis, pack_ternary, residual_factorize_group


def test_rejected_unweighted_residual_becomes_useful_with_calibration():
    # Weight-space quantization chooses [3,0]. On the observed inputs this
    # contributes +0.3 to a target of -0.7, increasing prediction error.
    # Joint activation fitting reverses the lone ternary sign and increases
    # its scale, producing a correction aligned with the actual outputs.
    weight = torch.tensor([[[3.0, -1.0]]])
    sample = torch.tensor([[0.1, 1.0], [0.2, 2.0], [0.3, 3.0], [0.4, 4.0]])
    prefit = factorize_group(torch.zeros_like(weight), rank=1, quantize=False)
    prior = pack_ternary(weight[0], group_size=2)
    assert (F.linear(sample, weight[0] - prior.dequantize()).square().sum()
            > F.linear(sample, weight[0]).square().sum())
    budget = prefit.nbytes + prior.nbytes
    original = residual_factorize_group(
        weight, calibration=sample, prefit=prefit, byte_budget=budget, quant_group_size=2,
    )
    calibrated = calibrated_residual_factorize_group(
        weight, calibration=sample, prefit=prefit, byte_budget=budget,
        quant_group_size=2, residual_ridge=1e-4,
    )
    assert original.residuals == (None,)
    assert calibrated.residuals[0] is not None
    assert calibrated.nbytes == budget
    assert calibrated.residuals[0].nbytes == prior.nbytes
    assert calibrated.residuals[0].dequantize()[0, 0] < 0
    assert calibrated.error < calibrated.base_error * 1e-3
    torch.testing.assert_close(calibrated.apply(0, sample),
                               F.linear(sample, calibrated.expert_weight(0)))


def test_joint_group_scale_fit_improves_calibrated_outputs_and_keeps_layout():
    # The two ternary groups induce distinct features with correlation.
    delta = torch.tensor([[3., -1., 2., -0.5], [1., -0.3, -4., 1.]])
    sample = torch.tensor([
        [0.1, 1., 0., 0.],
        [0., 0., 2., 1.],
        [0.2, 2., 2., 1.],
        [0.1, 1., -1., -0.5],
        [-0.3, -3., 1.5, 0.75],
    ])
    baseline = pack_ternary(delta, 2)
    calibrated = calibrate_ternary(delta, sample, 2, ridge=1e-4, row_chunk=1)
    assert calibrated.nbytes == baseline.nbytes
    assert calibrated.shape == baseline.shape
    assert calibrated.group_size == baseline.group_size
    assert calibrated.codes.shape == baseline.codes.shape
    assert calibrated.scales.shape == baseline.scales.shape
    assert calibrated.scales.dtype == torch.float16
    assert calibrated.scales.min() > 0
    old_error = F.linear(sample, delta - baseline.dequantize()).square().sum()
    new_error = F.linear(sample, delta - calibrated.dequantize()).square().sum()
    assert new_error < old_error * 0.05


@pytest.mark.parametrize("sample", [
    None, torch.empty(0, 5), torch.zeros(3, 5), torch.ones(1, 5),
])
def test_zero_empty_and_rare_inputs_fall_back_exactly(sample):
    delta = torch.tensor([[3., -2., 0., 1., -0.5]])
    original = pack_ternary(delta, group_size=3)
    calibrated = calibrate_ternary(delta, sample, group_size=3)
    assert calibrated.nbytes == original.nbytes
    torch.testing.assert_close(calibrated.codes, original.codes, rtol=0, atol=0)
    torch.testing.assert_close(calibrated.scales, original.scales, rtol=0, atol=0)


def test_odd_padding_and_zero_delta_keep_valid_positive_scales():
    delta = torch.zeros(1, 5)
    calibrated = calibrate_ternary(delta, torch.randn(4, 5), group_size=3)
    reference = pack_ternary(delta, group_size=3)
    assert calibrated.shape == (1, 5)
    assert calibrated.nbytes == reference.nbytes == 6
    assert calibrated.scales.min() > 0
    assert not calibrated.dequantize().count_nonzero().item()


def test_calibrated_residual_standard_safetensors_roundtrip(tmp_path):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(3, 8, 5, generator=generator)
    prefit = factorize_group(weights, rank=2, group_size=2, quantize=False)
    inputs = torch.randn(3, 9, 5, generator=generator)
    result = calibrated_residual_factorize_group(
        weights, prefit=prefit, calibration=inputs, quant_group_size=3,
        byte_budget=prefit.nbytes + pack_ternary(weights[0], 3).nbytes,
    )
    assert result.nbytes <= result.byte_budget
    assert result.errors != ()
    assert all(after <= before for before, after in zip(result.base_errors, result.errors))
    for idx in range(3):
        torch.testing.assert_close(result.apply(idx, inputs[idx]),
                                   F.linear(inputs[idx], result.expert_weight(idx)))
    path = tmp_path / "calibrated.safetensors"
    result.save(path)
    restored = ResidualBasis.load(path)
    assert restored.nbytes == result.nbytes
    for idx in range(3):
        torch.testing.assert_close(restored.apply(idx, inputs[idx]), result.apply(idx, inputs[idx]),
                                   rtol=0, atol=0)


def test_zero_budget_for_correction_preserves_base():
    w = torch.randn(2, 3, 5)
    base = factorize_group(w, rank=1, group_size=2, quantize=False)
    result = calibrated_residual_factorize_group(
        w, prefit=base, calibration=torch.randn(4, 5), byte_budget=base.nbytes,
    )
    assert result.residuals == (None, None)
    assert result.nbytes == base.nbytes
    with pytest.raises(ValueError, match="too small"):
        calibrated_residual_factorize_group(w, prefit=base, byte_budget=base.nbytes - 1)


def test_nonfinite_and_malformed_inputs_are_rejected_before_fallback():
    delta = torch.ones(3, 4)
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="nonfinite|finite"):
            calibrate_ternary(delta * value)
        with pytest.raises(ValueError, match="finite"):
            # Rare samples still must be checked, even if not used for fitting.
            calibrate_ternary(delta, torch.tensor([[value, 1., 1., 1.]]))
    for ridge in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ridge"):
            calibrate_ternary(delta, ridge=ridge)
    with pytest.raises(ValueError, match="calibration"):
        calibrate_ternary(delta, torch.ones(3, 5))
    with pytest.raises(ValueError, match="calibration"):
        calibrate_ternary(delta, torch.ones(0, 5))
    with pytest.raises(ValueError, match="row_chunk"):
        calibrate_ternary(delta, row_chunk=0)
