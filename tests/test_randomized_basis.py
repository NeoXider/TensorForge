"""Streamed randomized factorization checks against exact SharedBasis."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import factorize_group, randomized_basis
from tensorforge.codec import SharedBasis
from tensorforge.randomized_basis import factorize_group_randomized


def _relative_sse(weights, codec):
    actual = torch.stack([codec.expert_weight(i) for i in range(len(weights))])
    return float((actual - weights).double().square().sum() / weights.double().square().sum())


@pytest.mark.parametrize("quantize", [True, False])
def test_exact_payload_deterministic_save_and_selected_projection(tmp_path, quantize):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(5, 7, 37, generator=generator)
    copy = weights.clone()
    settings = dict(rank=9, group_size=2, quantize=quantize, quant_group_size=5,
                    oversample=4, power_iterations=1, seed=13, row_chunk=3)
    compressed = factorize_group_randomized(weights, **settings)
    repeated = factorize_group_randomized(weights, **settings)
    assert compressed.shape == tuple(weights.shape)
    assert compressed.ranks == (9, 9, 7)
    assert [len(group.coefficients) for group in compressed.groups] == [2, 2, 1]
    exact = factorize_group(weights, rank=9, group_size=2, quantize=quantize, quant_group_size=5)
    assert compressed.nbytes == exact.nbytes
    assert compressed.nbytes == sum(group.nbytes for group in compressed.groups)
    states, meta = compressed.tensor_state()
    again, again_meta = repeated.tensor_state()
    assert meta == again_meta
    assert set(states) == set(again) and all(torch.equal(value, again[key]) for key, value in states.items())
    path = tmp_path / "randomized.safetensors"
    compressed.save(path)
    loaded = SharedBasis.load(path)
    assert loaded.nbytes == compressed.nbytes and loaded.ranks == compressed.ranks
    x = torch.randn(2, 3, 37, generator=generator)
    for idx in range(len(weights)):
        torch.testing.assert_close(loaded.apply(idx, x), compressed.apply(idx, x), rtol=0, atol=0)
        torch.testing.assert_close(compressed.apply(idx, x), F.linear(x, compressed.expert_weight(idx)))
    assert torch.equal(weights, copy)


def test_low_rank_recovery_and_seed_does_not_change_global_rng():
    rng = torch.Generator().manual_seed(11)
    basis = torch.randn(5, 61, generator=rng)
    weights = torch.randn(4, 22, 5, generator=rng) @ basis
    state = torch.random.get_rng_state().clone()
    codec = factorize_group_randomized(weights, rank=5, group_size=4, quantize=False,
                                        oversample=3, power_iterations=1, row_chunk=7, seed=42)
    assert _relative_sse(weights, codec) < 1e-6
    assert torch.equal(torch.random.get_rng_state(), state)
    assert codec.nbytes == (5 * 61 + 4 * 22 * 5) * 2


def test_approximation_comparison_and_no_full_covariance(monkeypatch):
    weights = torch.randn(3, 20, 53, generator=torch.Generator().manual_seed(79))
    exact = factorize_group(weights, rank=6, group_size=3, quantize=False)
    original_eigh = torch.linalg.eigh
    original_qr = torch.linalg.qr
    shapes = []

    def no_exact(*args, **kwargs):
        pytest.fail("narrow range finder must not call full input covariance/SVD helper")

    def eigh_spy(value, *args, **kwargs):
        shapes.append(tuple(value.shape))
        assert value.shape == (10, 10)
        return original_eigh(value, *args, **kwargs)

    def qr_spy(value, *args, **kwargs):
        assert value.shape == (53, 10)
        return original_qr(value, *args, **kwargs)

    original_cov_apply = randomized_basis._covariance_apply
    applications = []

    def covariance_spy(members, vectors, scale, row_chunk):
        assert vectors.shape == (53, 10)
        result = original_cov_apply(members, vectors, scale, row_chunk)
        assert result.shape == vectors.shape
        applications.append(tuple(result.shape))
        return result

    monkeypatch.setattr(randomized_basis, "_group_basis", no_exact)
    monkeypatch.setattr(randomized_basis, "_covariance_apply", covariance_spy)
    monkeypatch.setattr(torch.linalg, "eigh", eigh_spy)
    monkeypatch.setattr(torch.linalg, "qr", qr_spy)
    approx = factorize_group_randomized(weights, rank=6, group_size=3, quantize=False,
                                        oversample=4, power_iterations=2, row_chunk=4, seed=4)
    assert shapes == [(10, 10)] and applications == [(53, 10)] * 3
    error_exact = _relative_sse(weights, exact)
    error_approx = _relative_sse(weights, approx)
    assert 0 < error_exact <= error_approx < 1
    assert error_approx < error_exact * 1.15


def test_full_width_fallback_dense_partial_and_tiny_zero():
    weights = torch.randn(2, 9, 7, generator=torch.Generator().manual_seed(8))
    exact = factorize_group(weights, rank=128, group_size=2, quantize=False)
    approx = factorize_group_randomized(weights, rank=128, group_size=2, quantize=False)
    assert exact.ranks == approx.ranks == (7,)
    for idx in range(2):
        torch.testing.assert_close(exact.expert_weight(idx), approx.expert_weight(idx), rtol=0, atol=0)
    dense = factorize_group_randomized(weights[0], rank=4, oversample=0, power_iterations=0,
                                       quantize=False, row_chunk=2)
    assert dense.shape == (1, 9, 7) and dense.ranks == (4,)
    zeros = factorize_group_randomized(torch.zeros(3, 5, 19), rank=2, group_size=2,
                                       oversample=1, row_chunk=3)
    assert not zeros.expert_weight(2).any()
    small = factorize_group_randomized(torch.full((2, 6, 19), 2**-145), rank=2,
                                       oversample=1, quantize=False, row_chunk=2)
    assert torch.isfinite(small.expert_weight(0)).all()


def test_invalid_parameters_and_nonfinite_group():
    weights = torch.ones(3, 5, 19)
    for kwargs in ({"rank": 0}, {"group_size": True}, {"row_chunk": 0}, {"quant_group_size": 0},
                   {"oversample": -1}, {"power_iterations": True}, {"seed": 2**64}, {"quantize": 1}):
        with pytest.raises(ValueError):
            factorize_group_randomized(weights, **kwargs)
    with pytest.raises(ValueError, match="floating"):
        factorize_group_randomized(torch.ones(2, 3, dtype=torch.int32))
    bad = weights.clone()
    bad[1, 3, 4] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        factorize_group_randomized(bad, rank=2, oversample=1)
