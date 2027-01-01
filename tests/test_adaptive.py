"""Adaptive rank budget and residual quality regression tests."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import factorize_group
from tensorforge.adaptive import RankCandidate, _allocate, adaptive_factorize_group


def _weights() -> torch.Tensor:
    # First group needs rank 3; second group contains rank-one matrices.
    first = torch.diag(torch.tensor([8.0, 6.0, 4.0, 0.0, 0.0, 0.0]))
    second = torch.diag(torch.tensor([7.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    return torch.stack((first, first * 2, second, second * 3))


def test_adaptive_at_equal_bytes_beats_uniform_rank_on_heterogeneous_bank():
    weights = _weights()
    baseline = factorize_group(weights, rank=2, group_size=2, quantize=False)
    encoded = adaptive_factorize_group(
        weights, baseline.nbytes, (1, 2, 3),
        group_size=2, quantize=False,
    )
    baseline_error = sum(
        (baseline.expert_weight(i) - weights[i]).square().sum().item()
        for i in range(len(weights))
    )
    assert encoded.ranks == (3, 1)
    assert encoded.nbytes == baseline.nbytes
    assert encoded.error < baseline_error * 0.001
    x = torch.randn(4, 6)
    for expert in range(4):
        torch.testing.assert_close(encoded.apply(expert, x), F.linear(x, weights[expert]))


def test_calibration_changes_where_capacity_is_spent():
    weights = torch.stack(
        [torch.diag(torch.tensor([8.0, 4.0, 0, 0, 0, 0]))] * 4
    )
    baseline = factorize_group(weights, rank=1, group_size=2, quantize=False)
    larger = factorize_group(weights, rank=2, group_size=2, quantize=False)
    budget = (baseline.nbytes + larger.nbytes) // 2
    relevant = torch.eye(6)
    only_first = relevant[:1]
    codec = adaptive_factorize_group(
        weights, budget, (1, 2), group_size=2, quantize=False,
        calibration=[only_first, only_first, relevant, relevant],
    )
    assert codec.ranks == (1, 2)
    assert codec.nbytes == budget
    assert codec.error < 1e-5


def test_greedy_can_skip_a_non_improving_intermediate_rank():
    groups = [
        (RankCandidate(1, 10, 10.0), RankCandidate(2, 20, 10.0), RankCandidate(3, 30, 0.0)),
        (RankCandidate(1, 10, 5.0), RankCandidate(2, 30, 1.0)),
    ]
    chosen = _allocate(groups, 40)
    assert [c.rank for c in chosen] == [3, 1]


def test_quantized_payload_never_exceeds_budget_with_nondivisible_groups():
    weights = torch.randn(5, 9, 7, generator=torch.Generator().manual_seed(7))
    baseline = factorize_group(weights, rank=3, group_size=2, quantize=True, quant_group_size=3)
    codec = adaptive_factorize_group(
        weights, baseline.nbytes, (1, 3, 5), group_size=2, quant_group_size=3,
    )
    assert codec.nbytes <= baseline.nbytes
    assert codec.shape == tuple(weights.shape)
    assert len(codec.ranks) == 3
    for idx in range(5):
        x = torch.randn(3, 7)
        torch.testing.assert_close(codec.apply(idx, x), F.linear(x, codec.expert_weight(idx)))
    with pytest.raises(IndexError):
        codec.apply(5, torch.randn(7))


def test_residual_uses_remaining_budget_and_improves_weight_error():
    weights = torch.stack([torch.diag(torch.tensor([8.0, 4.0, 2.0]))] * 2)
    baseline = factorize_group(weights, rank=1, group_size=2, quantize=False)
    budget = baseline.nbytes + 12  # two flat int32 indices + two FP16 values.
    encoded = adaptive_factorize_group(
        weights, budget, (1,), group_size=2, quantize=False, residual=True,
    )
    assert encoded.nbytes == budget
    assert encoded.error == pytest.approx(8.0)
    assert encoded.base_error == pytest.approx(40.0)
    actual_error = sum(
        (encoded.expert_weight(i) - weights[i]).square().sum().item()
        for i in range(2)
    )
    assert actual_error == pytest.approx(encoded.error)
    x = torch.randn(3, 3)
    for idx in range(2):
        torch.testing.assert_close(encoded.apply(idx, x), F.linear(x, encoded.expert_weight(idx)))
    assert encoded.to("cpu").nbytes == encoded.nbytes


def test_residual_does_not_increase_calibrated_error():
    generator = torch.Generator().manual_seed(42)
    weights = torch.randn(2, 5, 4, generator=generator)
    samples = torch.randn(9, 4, generator=generator)
    baseline = factorize_group(weights, rank=1, group_size=2, quantize=False)
    encoded = adaptive_factorize_group(
        weights, baseline.nbytes + 48, (1,), group_size=2, quantize=False,
        calibration=samples, residual=True,
    )
    actual_error = sum(
        F.linear(samples, weights[i] - encoded.expert_weight(i)).square().sum().item()
        for i in range(2)
    )
    assert encoded.error == pytest.approx(actual_error, rel=1e-5, abs=1e-6)
    assert encoded.error < encoded.base_error
    assert encoded.nbytes <= baseline.nbytes + 48


def test_impossible_budget_and_default_rank_fallback():
    weights = _weights()
    with pytest.raises(ValueError, match="minimum candidate"):
        adaptive_factorize_group(weights, 2, (1, 2))
    dense = adaptive_factorize_group(weights[0], fallback_rank=128, quantize=False)
    assert dense.shape == (1, 6, 6)
    assert dense.ranks == (6,)
    assert dense.byte_budget is None
    assert dense.error < 1e-6
    with pytest.raises(ValueError, match="calibration"):
        adaptive_factorize_group(weights, calibration=[torch.ones(2, 6)])
    with pytest.raises(ValueError, match="positive"):
        adaptive_factorize_group(weights, candidate_ranks=(0, 1))
