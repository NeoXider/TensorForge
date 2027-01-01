import pytest
import torch
from torch.nn import functional as F

from tensorforge.codec import PackedInt4, _load_safetensors, _save_safetensors
from tensorforge.quantized_correction import QuantizedCorrection, fit_quantized_correction


FIXTURE_OPTIONS = {
    "rank": 2, "group_size": 2, "block_size": 3, "scale_group_size": 5,
    "codebook_size": 8, "stages": 1, "quant_group_size": 3,
    "seed": 13, "sample_size": 64, "iterations": 2, "chunk_size": 16,
}


def _all_weights(codec):
    return torch.stack([codec.expert_weight(idx) for idx in range(codec.shape[0])])


def _payload_bytes(codec):
    tensors, _ = codec.base.tensor_state()
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    for group in codec.correction.groups:
        for matrix in (group.basis, *group.coefficients):
            if isinstance(matrix, PackedInt4):
                size += matrix.codes.numel() * matrix.codes.element_size()
                size += matrix.scales.numel() * matrix.scales.element_size()
            else:
                size += matrix.numel() * matrix.element_size()
    return size


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
@pytest.mark.parametrize("dense", [False, True])
def test_geometry_direct_apply_bytes_and_determinism(order, dense):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn((4, 7) if dense else (5, 4, 7), generator=generator)
    codec = fit_quantized_correction(weights, order=order, **FIXTURE_OPTIONS)
    second = fit_quantized_correction(weights, order=order, **FIXTURE_OPTIONS)
    assert codec.shape == ((1, 4, 7) if dense else (5, 4, 7))
    assert codec.order == order
    assert codec.nbytes == codec.base.nbytes + codec.correction.nbytes == _payload_bytes(codec)
    torch.testing.assert_close(_all_weights(codec), _all_weights(second), rtol=0, atol=0)
    x = torch.randn(2, 3, 7, generator=generator)
    for idx in range(codec.shape[0]):
        torch.testing.assert_close(codec.apply(idx, x), F.linear(x, codec.expert_weight(idx)), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(codec.apply(idx, x), codec.base.apply(idx, x) + codec.correction.apply(idx, x),
                                   rtol=0, atol=0)
    if not dense:
        assert not torch.equal(codec.expert_weight(0), codec.expert_weight(1))
    moved = codec.to("cpu")
    assert moved.nbytes == codec.nbytes
    torch.testing.assert_close(_all_weights(moved), _all_weights(codec), rtol=0, atol=0)


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_activation_calibration_and_empty_sample_fallback(order):
    generator = torch.Generator().manual_seed(24)
    weights = torch.randn(3, 4, 7, generator=generator)
    calibration = [torch.randn(24, 7, generator=generator) * torch.tensor([3., 1., .3, 1., .2, 1., .4]),
                   None, torch.empty(0, 7)]
    activated = fit_quantized_correction(weights, calibration, order=order, **FIXTURE_OPTIONS)
    regular = fit_quantized_correction(weights, order=order, **FIXTURE_OPTIONS)
    fallback = fit_quantized_correction(weights, [None, None, torch.empty(0, 7)], order=order, **FIXTURE_OPTIONS)
    assert activated.shape == regular.shape == fallback.shape and activated.nbytes == regular.nbytes
    torch.testing.assert_close(_all_weights(regular), _all_weights(fallback), rtol=0, atol=0)
    assert not torch.equal(_all_weights(regular), _all_weights(activated))
    assert torch.isfinite(activated.apply(0, calibration[0])).all()


def test_base_first_low_rank_correction_reduces_structured_weight_error():
    generator = torch.Generator().manual_seed(21)
    coefficients = torch.randn(4, 6, 2, generator=generator)
    basis = torch.randn(2, 16, generator=generator)
    weights = coefficients @ basis
    options = dict(FIXTURE_OPTIONS, rank=4, group_size=4, block_size=4, scale_group_size=8, codebook_size=2)
    hybrid = fit_quantized_correction(weights, order="base-first", **options)
    base_error = (_all_weights(hybrid.base) - weights).square().sum()
    corrected_error = (_all_weights(hybrid) - weights).square().sum()
    assert base_error > 0
    assert corrected_error < base_error


def test_factor_first_vq_residual_reduces_structured_weight_error():
    generator = torch.Generator().manual_seed(17)
    weights = torch.randn(4, 8, 12, generator=generator)
    options = dict(FIXTURE_OPTIONS, rank=1, group_size=4, block_size=3, scale_group_size=6, codebook_size=16)
    hybrid = fit_quantized_correction(weights, order="factor-first", **options)
    factor_error = (_all_weights(hybrid.correction) - weights).square().sum()
    corrected_error = (_all_weights(hybrid) - weights).square().sum()
    assert factor_error > 0
    assert corrected_error < factor_error


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_single_file_roundtrip(tmp_path, order):
    weights = torch.randn(3, 4, 7, generator=torch.Generator().manual_seed(6))
    codec = fit_quantized_correction(weights, order=order, **FIXTURE_OPTIONS)
    path = tmp_path / "hybrid.safetensors"
    codec.save(path)
    tensors, info = _load_safetensors(path)
    assert set(info) == {"format", "order", "vq", "correction"}
    assert all(name.startswith(("vq.", "correction.")) for name in tensors)
    assert sum(t.numel() * t.element_size() for t in tensors.values()) == codec.nbytes
    assert path.stat().st_size >= codec.nbytes
    recovered = QuantizedCorrection.load(path)
    assert recovered.shape == codec.shape and recovered.order == order and recovered.nbytes == codec.nbytes
    torch.testing.assert_close(_all_weights(codec), _all_weights(recovered), rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["order", "namespace", "missing_tensor", "shape", "invalid_scale"])
def test_rejects_malformed_file(tmp_path, mutation):
    codec = fit_quantized_correction(torch.randn(3, 4, 7, generator=torch.Generator().manual_seed(5)), **FIXTURE_OPTIONS)
    path = tmp_path / "good.safetensors"
    codec.save(path)
    tensors, info = _load_safetensors(path)
    if mutation == "order":
        info["order"] = "other"
    elif mutation == "namespace":
        tensors["foreign"] = torch.zeros(1)
    elif mutation == "missing_tensor":
        tensors.pop("correction.g0.basis.codes")
    elif mutation == "shape":
        info["correction"]["shape"] = [3, 4, 8]
    else:
        tensors["correction.g0.basis.scales"] = torch.zeros_like(tensors["correction.g0.basis.scales"])
    invalid = tmp_path / "invalid.safetensors"
    _save_safetensors(invalid, tensors, info)
    with pytest.raises(ValueError):
        QuantizedCorrection.load(invalid)


def test_input_and_metadata_guards():
    weights = torch.randn(2, 3, 7, generator=torch.Generator().manual_seed(2))
    for invalid in (torch.empty(0, 3, 7), torch.ones(3, dtype=torch.int64), torch.full((3, 7), float("nan"))):
        with pytest.raises(ValueError):
            fit_quantized_correction(invalid, **FIXTURE_OPTIONS)
    for option in ({"order": "other"}, {"rank": 0}, {"group_size": -1}, {"ridge": float("inf")}):
        with pytest.raises(ValueError):
            fit_quantized_correction(weights, **dict(FIXTURE_OPTIONS, **option))
    with pytest.raises(ValueError, match="calibration"):
        fit_quantized_correction(weights, torch.ones(3, 8), **FIXTURE_OPTIONS)
    codec = fit_quantized_correction(weights, **FIXTURE_OPTIONS)
    other = fit_quantized_correction(weights[:1], **FIXTURE_OPTIONS)
    with pytest.raises(ValueError, match="shapes"):
        QuantizedCorrection(codec.base, other.correction)
    with pytest.raises(IndexError):
        codec.expert_weight(-1)
    with pytest.raises(ValueError):
        codec.apply(0, torch.ones(4, 5))
