"""CPU checks for bounded, teacher-routed up/down calibration capture."""

import pytest
import torch
import torch.nn.functional as F

from benchmarks import benchmark_activation as bench
from benchmarks import benchmark_real as base


def test_reservoir_is_deterministic_bounded_and_pairs_inputs():
    a, b = bench.ExpertReservoir(cap=4, seed=3), bench.ExpertReservoir(cap=4, seed=3)
    source = torch.arange(20).float().reshape(10, 2)
    for begin in (0, 3, 6, 9):
        x = source[begin : begin + 3]
        a.add(x, x * 2)
        b.add(x, x * 2)
    assert a.seen == 10 and a.kept == 4
    torch.testing.assert_close(a.up, b.up)
    torch.testing.assert_close(a.down, a.up * 2)


class FakeExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.arange(12.0).reshape(2, 2, 3))
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states


def test_capture_matches_teacher_dispatch_and_actual_down_inputs():
    experts = FakeExperts()
    capture = bench.LayerCapture(experts=2, cap=8, seed=17)
    hidden = torch.tensor([[1., 2., 3.], [2., 0., 1.], [4., 1., 0.]])
    indices = torch.tensor([[0], [1], [0]])
    weights = torch.ones(3, 1)
    with experts.register_forward_pre_hook(capture.hook):
        experts(hidden, indices, weights)
    assert [r.seen for r in capture.reservoirs] == [2, 1]
    for e, reservoir in enumerate(capture.reservoirs):
        expected_gate, expected_up = F.linear(reservoir.up, experts.gate_up_proj[e]).chunk(2, -1)
        torch.testing.assert_close(reservoir.down, experts.act_fn(expected_gate) * expected_up)
        assert sorted(reservoir.up[:, 0].tolist()) == sorted(hidden[indices[:, 0] == e, 0].tolist())
    summary = bench.coverage_summary([capture], cap=8)
    assert summary["covered_experts"] == 2
    assert summary["routed_total"] == summary["retained_total"] == 3
    assert summary["samples_per_expert"] == {"min": 1, "median": 1.5, "max": 2}


def test_calibration_and_evaluation_are_disjoint():
    calibration = {text for _, text in bench.CALIBRATION_SENTENCES}
    holdout = {text for _, text in base.SENTENCES}
    assert len(calibration) == 32
    assert len(holdout) == 12
    assert calibration.isdisjoint(holdout)


def test_packed_payload_arithmetic_matches_actual_codec():
    from tensorforge import factorize_group

    w = torch.randn(5, 6, 7)
    for group_size in (1, 2, 4):
        for rank in (1, 3, 7):
            codec = factorize_group(w, rank=rank, group_size=group_size, quant_group_size=3)
            assert bench.projected_factor_bytes([tuple(w.shape)], rank, group_size, 3) == codec.nbytes
    budget = bench.projected_factor_bytes([tuple(w.shape)], 3, 2, 3)
    matched, cost = bench.matched_independent_rank([tuple(w.shape)], budget, 3)
    assert cost <= budget
    if matched < 6:
        assert bench.projected_factor_bytes([tuple(w.shape)], matched + 1, 1, 3) > budget


def test_missing_snapshot_refuses_without_network(tmp_path):
    with pytest.raises(FileNotFoundError):
        bench._snapshot_path(tmp_path)

def test_exploratory_validation_disjoint_from_both_original_sets():
    validation = {text for _, text in bench.VALIDATION_SENTENCES}
    assert len(validation) == 12
    assert validation.isdisjoint(text for _, text in bench.CALIBRATION_SENTENCES)
    assert validation.isdisjoint(text for _, text in base.SENTENCES)


def test_conditioning_sweep_cannot_overwrite_original_report():
    with pytest.raises(SystemExit) as exc:
        bench.main(["--approve-load", "--conditioning-sweep", "--out",
                    "results/benchmark_activation_cpu.json"])
    assert exc.value.code == 2
