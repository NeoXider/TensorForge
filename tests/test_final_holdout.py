"""Structural checks for the fixed-choice independent benchmark."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_activation as activation_bench
from tensorforge import factorize_group


def test_final_corpus_disjoint_and_choices_fixed():
    final.validate_disjoint()
    assert len(final.FINAL_SENTENCES) == 24
    assert final.SELECTED_QR == ((128, 0.01), (192, 0.1))
    assert final.RANK_CANDIDATES == (64, 96, 128, 192, 256)


def test_refuse_to_overwrite_an_observed_final_report(tmp_path):
    out = tmp_path / "existing.json"
    out.write_text('{"existing":true}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        final.main(["--approve-load", "--out", str(out)])
    assert exc.value.code == 2
    assert out.read_text(encoding="utf-8") == '{"existing":true}'


def test_per_projection_budgets_use_actual_payload():
    gate = torch.randn(4, 96, 80, generator=torch.Generator().manual_seed(7))
    down = torch.randn(4, 80, 96, generator=torch.Generator().manual_seed(9))
    original = SimpleNamespace(gate_up_proj=gate, down_proj=down, act_fn=torch.nn.functional.silu)
    capture = activation_bench.LayerCapture(4, cap=8, seed=23)
    for expert, reservoir in enumerate(capture.reservoirs):
        reservoir.add(torch.randn(6, 80), torch.randn(6, 96))
    budgets = tuple(factorize_group(w, 128, group_size=4).nbytes for w in (gate, down))
    encoded = final.adaptive_pair(original, capture, budgets, residual=True)
    compact = final._make_compact(*encoded, original)
    report = final._budget_summary([compact], [budgets])
    assert report["actual_bytes"] == sum(codec.nbytes for codec in encoded)
    assert report["budget_bytes"] == sum(budgets)
    assert report["actual_bytes"] <= report["budget_bytes"]
    assert report["actual_bytes"] + report["unused_bytes"] == report["budget_bytes"]


def test_incomplete_capture_does_not_silently_change_adaptive_objective():
    gate = torch.ones(4, 7, 3)
    original = SimpleNamespace(gate_up_proj=gate, down_proj=gate)
    capture = activation_bench.LayerCapture(4, cap=2, seed=5)
    with pytest.raises(ValueError, match="requires samples for every expert"):
        final.adaptive_pair(original, capture, (100, 100), residual=False)



def test_ternary_pair_keeps_exact_int4_ceiling():
    from tensorforge import pack_int4
    gen = torch.Generator().manual_seed(51)
    gate = torch.randn(2, 192, 192, generator=gen)
    down = torch.randn(2, 96, 192, generator=gen)
    original = SimpleNamespace(gate_up_proj=gate, down_proj=down)
    capture = activation_bench.LayerCapture(2, cap=8, seed=25)
    for reservoir in capture.reservoirs:
        reservoir.add(torch.randn(8, 192, generator=gen), torch.randn(8, 192, generator=gen))
    budgets = tuple(sum(pack_int4(w).nbytes for w in projection) for projection in (gate, down))
    encoded = final.ternary_pair(original, capture, budgets, 64)
    assert all(codec.nbytes <= budget for codec, budget in zip(encoded, budgets))
    assert [codec.rank for codec in encoded] == [64, 64]
