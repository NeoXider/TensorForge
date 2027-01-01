"""Tests for disjoint exploratory corpus and identical measured byte ceilings."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import benchmark_activation as activation_bench
from benchmarks import benchmark_calibrated_residual as bench
from benchmarks import benchmark_final_holdout as final
from tensorforge import factorize_group, pack_int4


def test_new_validation_is_disjoint_from_even_prior_final_holdout():
    bench.validate_disjoint()
    current = {text for _, text in bench.EXPLORATORY_SENTENCES}
    assert len(current) == 20
    assert current.isdisjoint(text for _, text in final.FINAL_SENTENCES)
    assert bench.PREFIT_RIDGE == bench.RESIDUAL_RIDGE == 1e-2


def test_refuse_overwrite_exploratory_report(tmp_path):
    out = tmp_path / "report.json"
    out.write_text('{"existing":true}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        bench.main(["--approve-load", "--out", str(out)])
    assert exc.value.code == 2
    assert out.read_text(encoding="utf-8") == '{"existing":true}'


def test_both_residual_methods_reuse_same_prefit_and_ceiling():
    generator = torch.Generator().manual_seed(7)
    gate = torch.randn(4, 17, 7, generator=generator)
    down = torch.randn(4, 8, 11, generator=generator)
    original = SimpleNamespace(gate_up_proj=gate, down_proj=down, act_fn=torch.nn.functional.silu)
    capture = activation_bench.LayerCapture(4, cap=8, seed=23)
    for reservoir in capture.reservoirs:
        reservoir.add(torch.randn(6, 7, generator=generator), torch.randn(6, 11, generator=generator))
    prefit = final._make_compact(
        factorize_group(gate, rank=2, group_size=4, quantize=False),
        factorize_group(down, rank=2, group_size=4, quantize=False), original,
    )
    int4 = final._make_compact(prefit.basis_gate, prefit.basis_down, original)
    int4.packed_gate = [pack_int4(w) for w in gate]
    int4.packed_down = [pack_int4(w) for w in down]
    budgets = bench._int4_limits([int4])[0]
    ordinary = bench._residual_pair(original, capture, prefit, budgets, calibrated=False)
    calibrated = bench._residual_pair(original, capture, prefit, budgets, calibrated=True)
    prefit_limits = bench._basis_limits([prefit])[0]
    for result in (ordinary, calibrated):
        codecs = (result.basis_gate, result.basis_down)
        for codec, target, correct_base in zip(codecs, budgets, prefit_limits):
            assert codec.nbytes <= target
            assert codec.base.nbytes == correct_base
        summary = bench._correction_summary([result], [budgets])
        assert summary["actual_bytes"] <= sum(budgets)
        assert summary["gate_up_calibration"]["expert_count"] == 4
        assert summary["down_calibration"]["expert_count"] == 4
