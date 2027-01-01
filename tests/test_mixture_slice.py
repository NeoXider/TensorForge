"""Small synthetic CPU tests for the real-weight mixture slice harness."""

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from benchmarks import benchmark_mixture_slice as bench


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


def _weights(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(7))


def test_read_checkpoint_bank_preserves_expert_ids(tmp_path):
    weights = _weights(2, 3, 5)
    path = tmp_path / "weights.safetensors"
    save_file({f"model.layers.0.block_sparse_moe.experts.{idx}.w2.weight": weight
               for idx, weight in enumerate(weights)}, str(path))
    decoded = bench._read_w2_bank(path, shape=(2, 3, 5))
    torch.testing.assert_close(decoded, weights, rtol=0, atol=0)
    with pytest.raises(ValueError, match="not found"):
        bench._read_w2_bank(path, shape=(3, 3, 5))
    with pytest.raises(ValueError, match="dtype or shape"):
        bench._read_w2_bank(path, shape=(2, 4, 5))


def test_projection_metrics_normalize_against_teacher_energy():
    weights = _weights(2, 3, 4)
    probes = _weights(5, 4)
    same = bench.projection_metrics(weights, probes, lambda idx: weights[idx],
                                    lambda idx, x: F.linear(x, weights[idx]))
    assert same["weight_sse"] == same["projection_output_sse"] == 0
    assert same["normalized_weight_sse"] == same["normalized_projection_output_sse"] == 0
    zeros = bench.projection_metrics(weights, probes, lambda idx: torch.zeros_like(weights[idx]),
                                     lambda idx, x: x.new_zeros((x.shape[0], weights.shape[1])))
    assert zeros["normalized_weight_sse"] == pytest.approx(1.0)
    assert zeros["normalized_projection_output_sse"] == pytest.approx(1.0)
    assert [entry["expert_id"] for entry in zeros["experts"]] == [0, 1]


def test_small_end_to_end_slice_all_variants():
    weights = _weights(3, 4, 7)
    report = bench.run_slice(
        weights, rank=2, group_size=2, quant_group_size=3, basis_counts=(1, 2),
        steps=1, probe_rows=3, warmup=0, repeats=1,
    )
    variants = report["variants"]
    assert set(variants) == {"fp32", "int4", "shared_rank2",
                             "mixture_rank2_bases1", "mixture_rank2_bases2"}
    assert variants["fp32"]["stored_payload_bytes"] == weights.numel() * weights.element_size()
    for label, variant in variants.items():
        assert "error" not in variant, (label, variant)
        assert variant["stored_payload_bytes"] > 0
        assert variant["serialized_bytes"] > variant["stored_payload_bytes"]
        metrics = variant["projection_metrics"]
        assert metrics["normalized_weight_sse"] >= 0
        assert metrics["normalized_projection_output_sse"] >= 0
        assert len(metrics["experts"]) == len(weights)
        assert variant["reference_execution_timing"]["projection_rows"] == 9
        assert len(variant["reference_execution_timing"]["samples_seconds"]) == 1
    assert variants["mixture_rank2_bases2"]["metadata"]["actual_basis_counts"] == [2, 1]


def test_failed_fit_reported_without_discarding_other_variants(monkeypatch):
    original = bench._mixture_variant

    def fail_second(weights, rank, gs, qgs, bases, steps):
        if bases == 2:
            raise RuntimeError("controlled failure")
        return original(weights, rank, gs, qgs, bases, steps)

    monkeypatch.setattr(bench, "_mixture_variant", fail_second)
    report = bench.run_slice(_weights(2, 3, 5), rank=1, group_size=2,
                             quant_group_size=3, steps=0, probe_rows=2, warmup=0, repeats=1)
    assert "projection_metrics" in report["variants"]["mixture_rank1_bases1"]
    assert report["variants"]["mixture_rank1_bases2"]["error"] == "RuntimeError: controlled failure"
