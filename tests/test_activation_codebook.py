"""Deterministic CPU fixtures for diagonal importance and weighted VQ."""
from __future__ import annotations

from itertools import product
import random

import pytest
import torch
from torch.nn import functional as F

from tensorforge import activation_codebook as weighted
from tensorforge.activation import activation_factorize_group
from tensorforge.embedding import unique_storage_nbytes
from tensorforge.quantized_correction import QuantizedCorrection, _decoded_residual, fit_quantized_correction
from tensorforge.vector_codebook import VectorCodebook, _read_blocks, pack_vector_codebook


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def test_diagonal_proxy_matches_manual_and_fallback_per_expert():
    weights = torch.zeros(4, 2, 3)
    observed = torch.tensor([[1., 2., 0.], [3., 4., 0.]])
    diagonals, informative = weighted._activation_diagonals(
        weights, [observed, None, torch.empty(0, 3), torch.zeros(2, 3)], 0.01,
    )
    assert informative
    torch.testing.assert_close(diagonals[0], torch.tensor([1.01, 2.01, 0.01]))
    assert torch.equal(diagonals[1:], torch.ones(3, 3))
    # Normalization cancels a common activation magnitude even near FP32 limits.
    large = observed / 4 * torch.finfo(torch.float32).max
    scaled, _ = weighted._activation_diagonals(weights[:1], large, 0.01)
    torch.testing.assert_close(scaled[0], diagonals[0])


def test_importance_includes_actual_fp16_group_scales_and_padding():
    scales = torch.tensor([[1.1, 2.2, 3.3], [4.1, 5.2, 6.3], [7.1, 8.2, 9.3], [1., 2., 3.]], dtype=torch.float16)
    diagonals = torch.tensor([[1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]])
    indices = torch.tensor([0, 1, 4, 7])
    importance = weighted._read_importance(scales, diagonals, indices, 2, 3, 2)
    manual = []
    for index in indices.tolist():
        row, block = divmod(index, 2)
        manual.append([
            float(scales[row, col // 2])**2 * float(diagonals[row // 2, col]) if col < 5 else 0.
            for col in range(block * 3, block * 3 + 3)
        ])
    torch.testing.assert_close(importance, torch.tensor(manual, dtype=torch.float64), rtol=0, atol=0)
    assert importance[1, -1].item() == importance[-1, -1].item() == 0


def test_nearest_with_anisotropic_importance_matches_manual_objective():
    vectors = torch.tensor([[1., 1.], [1., 1.], [1., 1.], [1., 1.]])
    centers = torch.tensor([[0., 0.], [1., 0.1], [0.6, 1.]], dtype=torch.float16)
    importance = torch.tensor([[100., 1.], [1., 100.], [0., 0.], [1e-14, 1e-16]], dtype=torch.float64)
    manual = ((vectors.double()[:, None] - centers.double()[None]).square() * importance[:, None]).sum(dim=-1)
    labels, residual = weighted._encode_weighted_stage(vectors, importance, centers, chunk_size=2)
    assert labels.tolist() == [1, 2, 0, 1]
    assert torch.equal(labels.long(), manual.argmin(dim=-1))
    chosen_error = (residual.double().square() * importance).sum(dim=-1)
    torch.testing.assert_close(chosen_error, manual.gather(1, labels.long()[:, None]).flatten(), rtol=1e-6, atol=1e-12)
    assert (chosen_error <= manual[:, 0]).all()


def test_weighted_lloyd_mean_preserves_relative_scale_between_vectors():
    # Every vector is nearer to the one nonzero center than to zero, regardless
    # of initialization. The large second coordinate importance on the third
    # sample must affect the joint centroid; row-normalized updates would fail.
    sample = torch.tensor([[1., 1.0], [1.2, 1.2], [1.4, 1.4]])
    importance = torch.tensor([[1., 1.], [2., 4.], [20., 100.]], dtype=torch.float64)
    got = weighted._fit_weighted_codebook(sample, importance, 2, 1, 2, random.Random(5))
    manual = ((sample.double() * importance).sum(dim=0) / importance.sum(dim=0)).half()
    row_normalized = importance / importance.amax(dim=-1, keepdim=True)
    incorrect = ((sample.double() * row_normalized).sum(dim=0) / row_normalized.sum(dim=0)).half()
    assert torch.equal(got[0], torch.zeros(2, dtype=torch.float16))
    assert torch.equal(got[1], manual)
    assert not torch.equal(got[1], incorrect)


def test_anisotropic_training_improves_diagonal_loss_on_constructed_bank():
    weight = torch.tensor([[1., *signs] for signs in product((-1., 1.), repeat=3)])[None]
    activation = torch.tensor([[2., 0., 0., 0.], [-2., 0., 0., 0.]])
    kwargs = dict(block_size=4, scale_group_size=4, codebook_size=2, seed=3,
                  sample_size=8, iterations=4, chunk_size=3)
    ordinary = pack_vector_codebook(weight, **kwargs)
    aware = weighted.pack_activation_codebook(weight, activation, **kwargs)
    diagonal = torch.tensor([4.01, 0.01, 0.01, 0.01], dtype=torch.float64)
    def loss(codec):
        return ((codec.expert_weight(0).double() - weight[0].double()).square() * diagonal).sum()
    assert loss(aware) < loss(ordinary)
    assert aware.nbytes == ordinary.nbytes


@pytest.mark.parametrize("stages", [1, 2])
def test_stage_geometry_exact_payload_and_selection(stages, tmp_path):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(2, 5, 7, generator=generator) * 0.3
    calibration = [torch.randn(6, 7, generator=generator) * torch.arange(1, 8), None]
    kwargs = dict(block_size=3, scale_group_size=4, codebook_size=8, stages=stages,
                  sample_size=25, iterations=3, chunk_size=5, seed=9)
    codec = weighted.pack_activation_codebook(weights, calibration, **kwargs)
    result_again = weighted.pack_activation_codebook(weights, calibration, **kwargs)
    for tensor_name in ("codes", "codebooks", "scales"):
        assert torch.equal(getattr(codec, tensor_name), getattr(result_again, tensor_name))
    assert codec.shape == tuple(weights.shape)
    assert codec.codes.shape == (stages, 2, 5, 3)
    assert codec.scales.shape == (2, 5, 2)
    assert codec.codebooks.shape == (stages, 8, 3)
    assert codec.nbytes == stages * 2 * 5 * 3 + stages * 8 * 3 * 2 + 2 * 5 * 2 * 2
    assert codec.nbytes == unique_storage_nbytes([codec.codebooks, codec.codes, codec.scales])
    assert codec.nbytes == pack_vector_codebook(weights, **kwargs).nbytes
    assert not torch.count_nonzero(codec.codebooks[:, 0])
    flattened = weights.reshape(-1, 7)
    scales = codec.scales.reshape(-1, 2)
    indices = torch.arange(2 * 5 * 3)
    residual = _read_blocks(flattened, scales, indices, 3, 4)
    diagonals, _ = weighted._activation_diagonals(weights, calibration, 0.01)
    importance = weighted._read_importance(scales, diagonals, indices, 5, 3, 4)
    for stage in range(stages):
        centers = codec.codebooks[stage].double()
        manual = ((residual.double()[:, None] - centers[None]).square() * importance[:, None]).sum(dim=-1)
        actual_labels = codec.codes[stage].flatten().long()
        selected = manual.gather(1, actual_labels[:, None]).flatten()
        torch.testing.assert_close(selected, manual.min(dim=-1).values, rtol=3e-6, atol=1e-12)
        assert (selected <= manual[:, 0] + 1e-12).all()
        residual = residual - codec.codebooks[stage].float()[actual_labels]
    payload, info = codec.tensor_state()
    assert set(payload) == {"codebooks", "codes", "scales"}
    assert set(info) == {"format", "scale_method", "shape", "block_size", "scale_group_size"}
    path = tmp_path / "activation-codebook.safetensors"
    codec.save(path)
    recovered = VectorCodebook.load(path)
    x = torch.randn(5, 7, generator=generator)
    for expert in range(2):
        expected = F.linear(x, codec.expert_weight(expert))
        torch.testing.assert_close(codec.apply(expert, x), expected)
        torch.testing.assert_close(recovered.apply(expert, x), expected)
    if stages == 2:
        first = weighted.pack_activation_codebook(weights, calibration, **dict(kwargs, stages=1))
        assert torch.equal(codec.codes[0], first.codes[0])
        assert torch.equal(codec.codebooks[0], first.codebooks[0])
        source = weights.double()
        for expert in range(2):
            error1 = ((source[expert] - first.expert_weight(expert).double()).square() * diagonals[expert]).sum()
            error2 = ((source[expert] - codec.expert_weight(expert).double()).square() * diagonals[expert]).sum()
            assert error2 <= error1 + 1e-10


def test_absent_or_zero_calibration_is_exact_existing_codec():
    torch.manual_seed(31)
    weights = torch.randn(2, 3, 5)
    kwargs = dict(block_size=3, scale_group_size=4, codebook_size=4, sample_size=12,
                  iterations=2, chunk_size=3, stages=2, seed=2)
    reference = pack_vector_codebook(weights, **kwargs)
    for samples in (None, [None, None], [torch.empty(0, 5), torch.zeros(3, 5)]):
        fallback = weighted.pack_activation_codebook(weights, samples, **kwargs)
        assert fallback.nbytes == reference.nbytes
        for name in ("codes", "codebooks", "scales"):
            assert torch.equal(getattr(fallback, name), getattr(reference, name))


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_hybrid_orders_fit_actual_decoded_residual_and_keep_storage(order, tmp_path):
    generator = torch.Generator().manual_seed(77)
    weights = torch.randn(3, 5, 7, generator=generator) * 0.2
    calibration = [torch.randn(10, 7, generator=generator) * torch.arange(1, 8), None,
                   torch.randn(9, 7, generator=generator)]
    kwargs = dict(block_size=3, scale_group_size=4, codebook_size=8, sample_size=30,
                  iterations=3, seed=13, chunk_size=7, stages=2)
    factor_kwargs = dict(rank=2, group_size=2, quant_group_size=4, ridge=0.01, orthonormalize=True)
    hybrid = weighted.fit_activation_quantized_correction(weights, calibration, order=order, **kwargs, **factor_kwargs)
    ordinary = fit_quantized_correction(weights, calibration, order=order, **kwargs, **factor_kwargs)
    assert hybrid.order == order and hybrid.shape == tuple(weights.shape)
    assert hybrid.nbytes == hybrid.base.nbytes + hybrid.correction.nbytes == ordinary.nbytes
    if order == "base-first":
        expected_base = weighted.pack_activation_codebook(weights, calibration, **kwargs)
        expected_factor = activation_factorize_group(_decoded_residual(weights, expected_base), calibration, **factor_kwargs)
    else:
        expected_factor = activation_factorize_group(weights, calibration, **factor_kwargs)
        expected_base = weighted.pack_activation_codebook(_decoded_residual(weights, expected_factor), calibration, **kwargs)
    assert torch.equal(hybrid.base.codes, expected_base.codes)
    assert torch.equal(hybrid.base.codebooks, expected_base.codebooks)
    assert torch.equal(hybrid.base.scales, expected_base.scales)
    x = torch.randn(5, 7, generator=generator)
    path = tmp_path / f"hybrid-{order}.safetensors"
    hybrid.save(path)
    recovered = QuantizedCorrection.load(path)
    for expert in range(3):
        torch.testing.assert_close(hybrid.correction.expert_weight(expert), expected_factor.expert_weight(expert))
        expected = F.linear(x, hybrid.expert_weight(expert))
        torch.testing.assert_close(hybrid.apply(expert, x), expected, rtol=3e-4, atol=3e-5)
        torch.testing.assert_close(recovered.apply(expert, x), expected, rtol=3e-4, atol=3e-5)
    # Only ordinary codec namespaces exist on disk, never activation metadata.
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as store:
        assert all(key.startswith(("vq.", "correction.")) for key in store.keys())


def test_invalid_ridge_weights_and_calibration_fail_closed():
    weights = torch.ones(2, 3, 5)
    for ridge in (0, -0.5, float("nan"), float("inf"), True, 2**300, 1e-100):
        with pytest.raises(ValueError, match="ridge"):
            weighted.pack_activation_codebook(weights, ridge=ridge)
        with pytest.raises(ValueError, match="ridge"):
            weighted.fit_activation_quantized_correction(weights, ridge=ridge)
    with pytest.raises(ValueError, match="calibration"):
        weighted.pack_activation_codebook(weights, torch.ones(3, 4))
    with pytest.raises(ValueError, match="finite"):
        weighted.pack_activation_codebook(weights, torch.full((3, 5), float("nan")))
    with pytest.raises(ValueError, match="weights"):
        weighted.pack_activation_codebook([[2, 3]])
    with pytest.raises(ValueError, match="order"):
        weighted.fit_activation_quantized_correction(weights, order="unknown")
    with pytest.raises(ValueError, match="finite"):
        weighted.pack_activation_codebook(weights * float("inf"), torch.ones(3, 5))
