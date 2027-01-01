"""Tests for packed ternary private expert corrections."""

import math

import pytest
import torch
import torch.nn.functional as F

from tensorforge import SharedBasis, factorize_group
from tensorforge.residual import PackedTernary, ResidualBasis, pack_ternary, residual_factorize_group


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


def test_pack_exact_ternary_odd_shape_and_padding(tmp_path):
    weight = torch.tensor([[2.0, -2.0, 0.0, 3.0, -3.0],
                           [0.0, 1.0, -1.0, 0.0, 0.0]])
    packed = pack_ternary(weight, group_size=3)
    assert packed.shape == (2, 5)
    # 2 rows * 2 groups * 3 padded values = 12 symbols, 3 bytes
    # plus four FP16 scales at two bytes each.
    assert packed.codes.numel() == 3
    assert packed.scales.numel() == 4
    assert packed.nbytes == 11
    # Codes: [2,0,1,2], [0,1,1,2], [0,1,1,1].
    assert packed.codes.tolist() == [146, 148, 84]
    torch.testing.assert_close(packed.dequantize(), weight, atol=0, rtol=0)
    assert packed.dequantize(torch.float16).dtype == torch.float16
    path = tmp_path / "ternary.safetensors"
    packed.save(path)
    loaded = PackedTernary.load(path)
    assert loaded.nbytes == packed.nbytes
    torch.testing.assert_close(loaded.codes, packed.codes, atol=0, rtol=0)
    torch.testing.assert_close(loaded.scales, packed.scales, atol=0, rtol=0)


def test_partial_byte_uses_zero_symbols_and_zero_groups_are_finite():
    packed = pack_ternary(torch.zeros(5), group_size=5)
    # Five logical zero symbols followed by three padding zero symbols.
    assert packed.codes.tolist() == [0x55, 0x55]
    assert packed.nbytes == 2 + 2
    assert torch.isfinite(packed.scales).all()
    torch.testing.assert_close(packed.dequantize(), torch.zeros(5))


def test_scale_search_matches_brute_force_nonzero_counts():
    weights = torch.randn(4, 17, generator=torch.Generator().manual_seed(7))
    encoded = pack_ternary(weights, group_size=5)
    reconstructed = encoded.dequantize()
    for row, output in zip(weights, reconstructed):
        for original, actual in zip(row.split(5), output.split(5)):
            # Enumerate candidate scales with the same FP16 storage precision.
            magnitudes = original.abs().sort(descending=True).values
            errors = [float(original.square().sum())]  # zero representation
            for k in range(1, len(original) + 1):
                scale = magnitudes[:k].mean().half().float()
                predicted = torch.where(original.abs() >= scale / 2, original.sign() * scale, 0)
                errors.append(float((original - predicted).square().sum()))
            assert float((original - actual).square().sum()) == pytest.approx(min(errors), abs=1e-5)
    expected_groups = math.ceil(weights.shape[-1] / 5)
    assert encoded.nbytes == math.ceil(4 * expected_groups * 5 / 4) + 4 * expected_groups * 2


def test_pack_rejects_reserved_codes_nonfinite_and_bad_shapes(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        PackedTernary(torch.tensor([3], dtype=torch.uint8), torch.ones(1, 1, dtype=torch.float16), (4,), 4)
    with pytest.raises(ValueError, match="nonfinite"):
        pack_ternary(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        pack_ternary(torch.ones(0))
    with pytest.raises(ValueError):
        pack_ternary(torch.ones(2), group_size=0)
    with pytest.raises(TypeError):
        pack_ternary(torch.ones(2, dtype=torch.int64))


def _prefit_fixture(quantize=True):
    base_weights = torch.zeros(4, 2, 5)
    base_weights[:, :, 0] = 2
    prefit = factorize_group(base_weights, rank=1, group_size=2, quantize=quantize, quant_group_size=3)
    weights = torch.stack([prefit.expert_weight(idx) for idx in range(4)])
    pattern = torch.tensor([[1.0, -1.0, 1.0, 0.0, -1.0],
                            [0.0, 1.0, -1.0, 0.0, 1.0]])
    weights[1] += 9 * pattern
    weights[2] += pattern
    weights[3] += 4 * pattern
    return prefit, weights


def test_budget_uses_exact_bytes_and_selects_highest_improvement():
    prefit, weights = _prefit_fixture()
    single_residual_bytes = pack_ternary(weights[1] - prefit.expert_weight(1), 3).nbytes
    budget = prefit.nbytes + single_residual_bytes
    encoded = residual_factorize_group(weights, prefit=prefit, byte_budget=budget, quant_group_size=3)
    assert isinstance(encoded, ResidualBasis)
    assert encoded.rank == prefit.rank
    assert encoded.shape == tuple(weights.shape)
    assert encoded.byte_budget == budget
    assert encoded.nbytes == budget
    assert encoded.residual_bytes == single_residual_bytes
    assert [i for i, residual in enumerate(encoded.residuals) if residual is not None] == [1]
    assert encoded.errors[1] < encoded.base_errors[1]
    assert encoded.error < encoded.base_error
    for i in [0, 2, 3]:
        torch.testing.assert_close(encoded.expert_weight(i), prefit.expert_weight(i))
        assert encoded.errors[i] == encoded.base_errors[i]
    # One byte short leaves no correction, but all expert IDs still work.
    clipped = residual_factorize_group(weights, prefit=prefit, byte_budget=budget - 1, quant_group_size=3)
    assert clipped.nbytes == prefit.nbytes
    assert all(r is None for r in clipped.residuals)
    with pytest.raises(ValueError, match="budget too small"):
        residual_factorize_group(weights, prefit=prefit, byte_budget=prefit.nbytes - 1)


@pytest.mark.parametrize("quantize", [False, True])
def test_nonuniform_residuals_and_roundtrip(quantize, tmp_path):
    prefit, weights = _prefit_fixture(quantize)
    encoded = residual_factorize_group(weights, prefit=prefit, quant_group_size=3)
    assert encoded.residuals[0] is None
    assert all(encoded.residuals[i] is not None for i in [1, 2, 3])
    assert all(encoded.errors[i] < encoded.base_errors[i] for i in [1, 2, 3])
    assert encoded.nbytes == prefit.nbytes + sum(
        r.nbytes for r in encoded.residuals if r is not None)
    path = tmp_path / "residual.safetensors"
    encoded.save(path)
    loaded = ResidualBasis.load(path)
    assert loaded.nbytes == encoded.nbytes
    assert loaded.shape == encoded.shape
    assert loaded.base.quantize is quantize
    assert loaded.errors == encoded.errors
    x = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(11))
    for idx in range(4):
        expected = F.linear(x, encoded.expert_weight(idx))
        torch.testing.assert_close(encoded.apply(idx, x), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(loaded.apply(idx, x), encoded.apply(idx, x), atol=0, rtol=0)
        torch.testing.assert_close(loaded.to("cpu").expert_weight(idx), encoded.expert_weight(idx), atol=0, rtol=0)
    with pytest.raises(IndexError):
        encoded.apply(4, x)


def test_calibrated_rejection_prevents_worsening_observed_output():
    base = factorize_group(torch.zeros(1, 1, 2), 1, quantize=False)
    weights = torch.tensor([[[1.0, 0.51]]])
    sample = torch.tensor([[0.51, -1.0]])
    weight_only = residual_factorize_group(weights, prefit=base, quant_group_size=2)
    calibrated = residual_factorize_group(weights, prefit=base, calibration=sample, quant_group_size=2)
    assert weight_only.residuals[0] is not None
    assert calibrated.residuals[0] is None
    assert calibrated.errors[0] == calibrated.base_errors[0]
    assert calibrated.nbytes == base.nbytes


def test_calibration_prefit_is_optional_and_accepts_missing_experts():
    weights = torch.randn(3, 7, 5, generator=torch.Generator().manual_seed(13))
    calibration = [torch.randn(7, 5), None, torch.empty(0, 5)]
    encoded = residual_factorize_group(weights, rank=2, calibration=calibration, quant_group_size=3)
    assert encoded.shape == tuple(weights.shape)
    assert encoded.error <= encoded.base_error
    for idx in range(3):
        assert torch.isfinite(encoded.expert_weight(idx)).all()
    with pytest.raises(ValueError, match="calibration"):
        residual_factorize_group(weights, rank=2, calibration=[None])


def test_direct_apply_does_not_materialize_original_weight(monkeypatch):
    prefit, weights = _prefit_fixture()
    encoded = residual_factorize_group(weights, prefit=prefit, quant_group_size=3)
    x = torch.ones(5)
    expected = F.linear(x, encoded.expert_weight(1))

    def reject_materialization(*args):
        pytest.fail("shared expert weight materialized in direct apply")

    monkeypatch.setattr(SharedBasis, "expert_weight", reject_materialization)
    torch.testing.assert_close(encoded.apply(1, x), expected)


def test_dense_matrix_and_invalid_parameters():
    weights = torch.randn(5, 3)
    encoded = residual_factorize_group(weights, rank=1, quant_group_size=3)
    assert encoded.shape == (1, 5, 3)
    assert encoded.error <= encoded.base_error
    with pytest.raises(ValueError, match="two-bit"):
        residual_factorize_group(weights, residual_bits=3)
    with pytest.raises(ValueError, match="positive"):
        residual_factorize_group(weights, byte_budget=-1)
    with pytest.raises(ValueError, match="prefit"):
        residual_factorize_group(weights, prefit=factorize_group(torch.zeros(2, 2)))
    with pytest.raises(ValueError, match="nonfinite"):
        residual_factorize_group(torch.tensor([[float("nan")]]))
