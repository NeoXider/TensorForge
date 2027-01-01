import math

import pytest
import torch
from torch.nn import functional as F

from tensorforge import refined_correction as refined
from tensorforge.codec import _load_safetensors, factorize_group
from tensorforge.quantized_correction import QuantizedCorrection, fit_quantized_correction
from tensorforge.vector_codebook import VectorCodebook


OPTIONS = dict(rank=2, group_size=2, block_size=3, scale_group_size=6,
               codebook_size=8, stages=1, quant_group_size=3, ridge=.01,
               seed=17, sample_size=64, iterations=2, chunk_size=8)


def all_weights(codec):
    return torch.stack([codec.expert_weight(i) for i in range(codec.shape[0])])


def direct_oracle(weights, codec, samples, ridge):
    reference_terms = []
    error_terms = []
    for idx, weight in enumerate(weights.double()):
        error = codec.expert_weight(idx).double() - weight
        x = samples[idx]
        if x is None or not x.numel() or not x.count_nonzero():
            reference_terms.append(float(weight.square().sum()))
            error_terms.append(float(error.square().sum()))
            continue
        x = x.double()
        cov = (x.T @ x) / (x.shape[0] * x.square().mean())
        reference_terms.append(float((weight @ cov * weight).sum() + ridge * weight.square().sum()))
        error_terms.append(float((error @ cov * error).sum() + ridge * error.square().sum()))
    denominator = math.fsum(reference_terms) or 1.0
    return math.fsum(error_terms) / denominator, denominator


def test_objective_matches_explicit_normalized_covariance_oracle():
    generator = torch.Generator().manual_seed(6)
    weights = torch.randn(3, 4, 7, generator=generator)
    samples = [torch.randn(41, 7, generator=generator), None, torch.zeros(5, 7)]
    codec, diagnostics = refined.fit_refined_correction(weights, samples, rounds=0, return_diagnostics=True, **OPTIONS)
    expected, normalizer = direct_oracle(weights, codec, samples, OPTIONS["ridge"])
    actual = refined.calibration_objective(weights, codec, samples, ridge=OPTIONS["ridge"], chunk_size=4)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert diagnostics["objective_normalizer"] == pytest.approx(normalizer, rel=1e-12)
    assert diagnostics["initial_objective"] == pytest.approx(actual, rel=1e-12)
    assert diagnostics["final_objective"] == diagnostics["initial_objective"]
    # A per-expert covariance normalization should be invariant to activation
    # magnitude apart from FP32 representation error, including huge inputs.
    scaled = [samples[0] * 1e20, None, samples[2]]
    assert refined.calibration_objective(weights, codec, scaled, ridge=OPTIONS["ridge"]) == pytest.approx(actual, rel=1e-7)


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_actual_rounds_deterministic_monotone_exact_bytes_and_roundtrip(tmp_path, order):
    generator = torch.Generator().manual_seed(8)
    weights = torch.randn(3, 4, 7, generator=generator)
    original = weights.clone()
    samples = [torch.randn(25, 7, generator=generator), None, torch.zeros(4, 7)]
    initial = refined.fit_refined_correction(weights, samples, rounds=0, order=order, **OPTIONS)
    codec, diag = refined.fit_refined_correction(weights, samples, rounds=2, order=order,
                                                 return_diagnostics=True, **OPTIONS)
    again, other_diag = refined.fit_refined_correction(weights, samples, rounds=2, order=order,
                                                      return_diagnostics=True, **OPTIONS)
    assert codec.shape == (3, 4, 7) and codec.correction.ranks == (2, 2)
    assert codec.order == order and codec.nbytes == initial.nbytes == diag["payload_bytes"]
    assert diag["initial_payload_bytes"] == diag["payload_bytes"]
    assert diag["attempted_updates"] == 4 and len(diag["steps"]) == 4
    assert diag["accepted_updates"] == sum(step["accepted"] for step in diag["steps"])
    assert diag["initial_objective"] == pytest.approx(refined.calibration_objective(weights, initial, samples), rel=1e-12)
    current = diag["initial_objective"]
    for step in diag["steps"]:
        assert step["before_objective"] == current
        assert step["after_objective"] <= current
        assert step["payload_bytes"] == initial.nbytes
        if step["accepted"]:
            assert step["after_objective"] == step["candidate_objective"] < current
        else:
            assert step["after_objective"] == current
        current = step["after_objective"]
    assert current == diag["final_objective"]
    assert diag == other_diag
    assert refined.calibration_objective(weights, codec, samples) == pytest.approx(current, rel=1e-12)
    torch.testing.assert_close(all_weights(codec), all_weights(again), rtol=0, atol=0)
    torch.testing.assert_close(weights, original, rtol=0, atol=0)
    path = tmp_path / "refined.safetensors"
    codec.save(path)
    tensors, metadata = _load_safetensors(path)
    assert sum(t.numel() * t.element_size() for t in tensors.values()) == codec.nbytes
    assert set(metadata) == {"format", "order", "vq", "correction"}
    loaded = QuantizedCorrection.load(path)
    assert loaded.nbytes == codec.nbytes and loaded.order == order
    x = torch.randn(2, 3, 7, generator=generator)
    for idx in range(3):
        torch.testing.assert_close(codec.apply(idx, x), loaded.apply(idx, x), rtol=0, atol=0)
        torch.testing.assert_close(codec.apply(idx, x), F.linear(x, codec.expert_weight(idx)), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_missing_and_zero_samples_round0_match_ordinary_dense_baseline(order):
    weights = torch.randn(4, 7, generator=torch.Generator().manual_seed(1))
    ordinary = fit_quantized_correction(weights, order=order, **OPTIONS)
    for samples in (None, [None], torch.zeros(3, 7), torch.empty(0, 7)):
        result = refined.fit_refined_correction(weights, samples, order=order, rounds=0, **OPTIONS)
        assert result.shape == (1, 4, 7) and result.nbytes == ordinary.nbytes
        torch.testing.assert_close(all_weights(result), all_weights(ordinary), rtol=0, atol=0)


def constant_base(value, size=2):
    dictionaries = torch.zeros(1, size, 2, dtype=torch.float16)
    dictionaries[0, 1] = value
    return VectorCodebook((1, 2, 2), 2, 2, dictionaries,
                          torch.ones(1, 1, 2, 1, dtype=torch.uint8), torch.ones(1, 2, 1, dtype=torch.float16))


def constant_factor(value):
    return factorize_group(torch.full((1, 2, 2), float(value)), rank=1, group_size=1, quant_group_size=2)


@pytest.mark.parametrize("wrong_bytes", [False, True])
def test_accept_gate_uses_actual_selected_residual_and_identical_bytes(monkeypatch, wrong_bytes):
    weights = torch.ones(1, 2, 2)
    initial_base = constant_base(0.0)
    initial_factor = constant_factor(0.0)
    candidate_base = constant_base(1.0, size=3 if wrong_bytes else 2)
    candidate_factor = constant_factor(1.0)
    bases, factors = iter([initial_base, candidate_base]), iter([initial_factor, candidate_factor])
    vector_inputs, factor_inputs = [], []

    def fake_vector(source, **_kwargs):
        vector_inputs.append(source.clone())
        return next(bases)

    def fake_factor(source, *_args, **_kwargs):
        factor_inputs.append(source.clone())
        return next(factors)

    monkeypatch.setattr(refined, "pack_feedback_codebook", fake_vector)
    monkeypatch.setattr(refined, "factorize_group", fake_factor)
    result, diagnostics = refined.fit_refined_correction(weights, rank=1, group_size=1, block_size=2,
                                                          scale_group_size=2, codebook_size=2, quant_group_size=2,
                                                          rounds=1, return_diagnostics=True)
    first, second = diagnostics["steps"]
    assert diagnostics["initial_objective"] == pytest.approx(1.0)
    assert first["candidate_objective"] == pytest.approx(0.0)
    assert first["accepted"] is not wrong_bytes
    assert first["reason"] == ("payload_changed" if wrong_bytes else "improved")
    assert second["accepted"] is wrong_bytes
    assert second["reason"] == ("improved" if wrong_bytes else "objective_not_improved")
    assert result.base is (initial_base if wrong_bytes else candidate_base)
    assert result.correction is (candidate_factor if wrong_bytes else initial_factor)
    assert result.nbytes == initial_base.nbytes + initial_factor.nbytes
    torch.testing.assert_close(vector_inputs[0], weights, rtol=0, atol=0)
    torch.testing.assert_close(vector_inputs[1], weights, rtol=0, atol=0)
    torch.testing.assert_close(factor_inputs[0], weights, rtol=0, atol=0)
    torch.testing.assert_close(factor_inputs[1], weights if wrong_bytes else torch.zeros_like(weights), rtol=0, atol=0)


def test_refined_validation_and_zero_teacher():
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError, match="rounds"):
            refined.fit_refined_correction(torch.ones(4, 7), rounds=invalid, **OPTIONS)
    for invalid in (0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ridge"):
            refined.fit_refined_correction(torch.ones(4, 7), **dict(OPTIONS, ridge=invalid))
    with pytest.raises(ValueError, match="finite"):
        refined.fit_refined_correction(torch.full((2, 3), float("inf")), **OPTIONS)
    with pytest.raises(ValueError, match="order"):
        refined.fit_refined_correction(torch.ones(4, 7), order="other", **OPTIONS)
    zero = torch.zeros(4, 7)
    codec, diagnostics = refined.fit_refined_correction(zero, torch.zeros(4, 7), rounds=1,
                                                       return_diagnostics=True, **OPTIONS)
    assert diagnostics["objective_normalizer"] == 1.0 and diagnostics["final_objective"] == 0.0
    assert diagnostics["accepted_updates"] == 0
    assert torch.count_nonzero(codec.expert_weight(0)) == 0
