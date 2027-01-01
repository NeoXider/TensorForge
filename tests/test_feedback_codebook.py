"""Block-compensated VQ correctness and calibration-only acceptance."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import feedback_codebook as feedback
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


SETTINGS = dict(block_size=4, scale_group_size=8, codebook_size=8, seed=3,
                sample_size=96, iterations=3, chunk_size=17)


def _synthetic():
    rng = torch.Generator().manual_seed(12)
    weights = torch.randn(3, 31, 19, generator=rng)
    # Strong temporal correlation, anisotropy and a nearly low-rank input
    # covariance. This favors compensation across earlier/later blocks.
    latent = torch.randn(128, 3, generator=rng)
    mixing = torch.randn(3, 19, generator=rng) * torch.linspace(0.2, 2.0, 19)
    sample = latent @ mixing + 0.025 * torch.randn(128, 19, generator=rng)
    return weights, sample


def _loss(weight, decoded, sample, ridge=0.01):
    sample = sample.double()
    covariance = sample.T @ sample
    covariance /= covariance.diagonal().mean()
    covariance.diagonal().add_(ridge)
    delta = weight.double() - decoded.double()
    return float(((delta @ covariance) * delta).sum())


@pytest.mark.parametrize("stages", [1, 2])
def test_correlated_calibration_nonregressing_actual_decoded_loss(stages):
    weights, sample = _synthetic()
    original = weights.clone()
    samples = [sample, sample * torch.linspace(1, 0.3, 19), None]
    baseline = pack_vector_codebook(weights, stages=stages, **SETTINGS)
    packed, report = feedback.fit_feedback_codebook(weights, samples, stages=stages, **SETTINGS)
    assert packed.shape == baseline.shape and packed.nbytes == baseline.nbytes
    torch.testing.assert_close(packed.codebooks, baseline.codebooks, rtol=0, atol=0)
    torch.testing.assert_close(packed.scales, baseline.scales, rtol=0, atol=0)
    assert torch.equal(packed.codes[:, 2], baseline.codes[:, 2])
    assert report["informative_experts"] == 2
    assert report["accepted_experts"] >= 1
    improvements = []
    for idx in range(2):
        prior = _loss(weights[idx], baseline.expert_weight(idx), samples[idx])
        actual = _loss(weights[idx], packed.expert_weight(idx), samples[idx])
        record = report["experts"][idx]
        assert record["baseline_loss"] == pytest.approx(prior, rel=1e-9)
        assert record["selected_loss"] == pytest.approx(actual, rel=1e-9)
        assert actual <= prior * (1 + 1e-10)
        improvements.append(actual < prior * 0.98)
    assert any(improvements), report
    assert report["experts"][2]["reason"] == "missing_or_empty_calibration"
    assert report["experts"][2]["selected_loss"] is None
    assert torch.equal(weights, original)


@pytest.mark.parametrize("stages", [1, 2])
def test_block_feedback_matches_explicit_triangular_inverse_oracle(stages):
    # Two scale groups, plus a one-column tail within the second group.
    weights = torch.tensor([[0.35, 0.8, -0.7, 0.27, 0.14], [-0.5, -0.1, 0.59, 0.2, -0.21]])
    dictionaries = torch.tensor([
        [[0., 0.], [0.5, 0.25], [-0.4, 0.8], [0.2, -0.6]],
        [[0., 0.], [0.1, 0.1], [-0.25, 0.2], [0.2, -0.15]],
    ], dtype=torch.float16)[:stages]
    codec = VectorCodebook((1, 2, 5), 2, 4, dictionaries,
                           torch.zeros((stages, 1, 2, 3), dtype=torch.uint8),
                           torch.tensor([[[1., .5], [.75, .25]]], dtype=torch.float16))
    cov_chol = torch.tensor([
        [1., 0., 0., 0., 0.], [.7, 1., 0., 0., 0.], [-.2, .8, .5, 0., 0.],
        [.45, -.2, .1, .8, 0.], [-.6, .7, .2, -.3, .3],
    ], dtype=torch.float64)
    sample = cov_chol.T
    lower, upper = feedback._normalized_cholesky(sample, .01)
    actual_h = sample.T @ sample
    actual_h /= actual_h.diagonal().mean()
    actual_h.diagonal().add_(.01)
    torch.testing.assert_close(lower @ lower.T, actual_h)
    torch.testing.assert_close(upper.T @ upper, torch.linalg.inv(actual_h))
    candidate = feedback._compensate_expert(weights, codec, 0, upper, 1)
    assert candidate is not None
    indices, decoded = candidate
    expected_codes = torch.zeros_like(indices)
    expected_decoded = torch.zeros_like(decoded)
    working = weights.double().clone()
    block_error_energy = 0.0
    for block, begin in enumerate(range(0, 5, 2)):
        end = min(5, begin + 2)
        width = end - begin
        pivot_inv = torch.linalg.inv(upper[begin:end, begin:end])
        for row in range(2):
            scale = codec.scales[0, row, begin // 4].float()
            normalized = working[row, begin:end] / scale.double()
            accum = torch.zeros(width)
            for stage in range(stages):
                centers = dictionaries[stage, :, :width].float()
                costs = ((normalized - accum.double() - centers.double()) @ pivot_inv).square().sum(-1)
                label = int(costs.argmin())
                expected_codes[stage, row, block] = label
                accum += centers[label]
            actual = accum * scale
            expected_decoded[row, begin:end] = actual
            error = (working[row, begin:end] - actual.double()) @ pivot_inv
            block_error_energy += float(error.square().sum())
            working[row, end:] -= error @ upper[begin:end, end:]
    # Sum of sequential triangular residual energies equals the full Hessian
    # objective on the final committed quantization, independent of pivots.
    assert block_error_energy == pytest.approx(_loss(weights, expected_decoded, sample), rel=1e-12)
    assert torch.equal(indices, expected_codes)
    torch.testing.assert_close(decoded, expected_decoded, rtol=0, atol=0)
    restored = VectorCodebook(codec.shape, codec.block_size, codec.scale_group_size, codec.codebooks,
                              indices.unsqueeze(1), codec.scales)
    torch.testing.assert_close(decoded, restored.expert_weight(0), rtol=0, atol=0)


@pytest.mark.parametrize("calibration", [None, torch.empty(0, 19), torch.zeros(10, 19)])
def test_no_informative_samples_exact_ordinary_fallback(calibration):
    weights, _ = _synthetic()
    baseline = pack_vector_codebook(weights, **SETTINGS)
    packed, report = feedback.fit_feedback_codebook(weights, calibration, **SETTINGS)
    assert packed.nbytes == baseline.nbytes
    assert torch.equal(packed.codes, baseline.codes)
    assert torch.equal(packed.scales, baseline.scales)
    assert torch.equal(packed.codebooks, baseline.codebooks)
    assert report["informative_experts"] == report["accepted_experts"] == 0
    assert all(record["selected_loss"] is None for record in report["experts"])


def test_cross_group_fallback_and_deterministic_save_apply(tmp_path):
    weights, sample = _synthetic()
    cross = dict(SETTINGS, scale_group_size=5)
    ordinary = pack_vector_codebook(weights, **cross)
    fallback, diagnostics = feedback.fit_feedback_codebook(weights, sample, **cross)
    assert torch.equal(fallback.codes, ordinary.codes)
    assert diagnostics["accepted_experts"] == 0
    assert all(record["reason"] == "cross_scale_group_geometry" for record in diagnostics["experts"])
    dense = weights[0]
    first = feedback.pack_feedback_codebook(dense, sample, stages=2, **SETTINGS)
    second = feedback.pack_feedback_codebook(dense, sample, stages=2, **SETTINGS)
    assert first.shape == (1, 31, 19)
    for key in ("codes", "scales", "codebooks"):
        assert torch.equal(getattr(first, key), getattr(second, key))
    path = tmp_path / "feedback.safetensors"
    first.save(path)
    loaded = VectorCodebook.load(path)
    assert first.nbytes == loaded.nbytes
    x = torch.randn(2, 3, 19)
    torch.testing.assert_close(loaded.apply(0, x), F.linear(x, first.expert_weight(0)))


def test_feedback_rejected_candidate_retains_original_codes(monkeypatch):
    weights, sample = _synthetic()
    baseline = pack_vector_codebook(weights, **SETTINGS)

    def regressing(weight, codec, idx, upper, chunk_size):
        # Actual zero-codeword decoding with nonzero random source weights.
        return torch.zeros_like(codec.codes[:, idx]), torch.zeros_like(weight)

    monkeypatch.setattr(feedback, "_compensate_expert", regressing)
    packed, report = feedback.fit_feedback_codebook(weights, sample, **SETTINGS)
    assert report["accepted_experts"] == 0
    assert all(record["reason"] == "candidate_regressed" for record in report["experts"])
    assert torch.equal(packed.codes, baseline.codes)


def test_invalid_samples_ridge_and_block_arguments():
    weights, sample = _synthetic()
    for ridge in (0, -1., float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ridge"):
            feedback.pack_feedback_codebook(weights, sample, ridge=ridge, **SETTINGS)
    for bad in (torch.ones(5, 18), [sample], sample.clone().fill_(float("nan"))):
        with pytest.raises(ValueError, match="calibration"):
            feedback.pack_feedback_codebook(weights, bad, **SETTINGS)
    with pytest.raises(ValueError, match="scale_group_size"):
        feedback.pack_feedback_codebook(weights, sample, **dict(SETTINGS, scale_group_size=0))
