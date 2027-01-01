"""Synthetic slice fixture and invariants; no model downloads or GPU."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_archive_slice as slice_bench

torch.set_num_threads(min(2, torch.get_num_threads()))


def test_read_slice_selects_expert_order_and_preserves_router(tmp_path):
    source = tmp_path / "weights.safetensors"
    router = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)
    weights = {
        f"{slice_bench.SOURCE_PREFIX}.experts.{idx}.w2.weight": torch.full((4, 6), float(idx))
        for idx in (2, 0, 1)
    }
    weights[slice_bench.ROUTER_NAME] = router
    weights["unrelated.tensor"] = torch.ones(3, 3)
    save_file(weights, str(source))
    result = slice_bench.read_slice(source, experts=3, hidden_size=4, intermediate_size=6)
    name = slice_bench.stack_name("w2")
    assert set(result) == {name, slice_bench.ROUTER_NAME}
    assert torch.equal(result[slice_bench.ROUTER_NAME], router)
    assert torch.equal(result[name][:, 0, 0], torch.tensor([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="shape or dtype"):
        slice_bench.read_slice(source, experts=3, hidden_size=4, intermediate_size=5)
    with pytest.raises(ValueError, match="unknown"):
        slice_bench.read_slice(source, "bad")


def test_slice_variants_report_actual_bytes_exact_router_and_lazy_equivalence(tmp_path):
    generator = torch.Generator(device="cpu").manual_seed(7)
    name = slice_bench.stack_name("w2")
    tensors = {
        name: torch.randn(4, 16, 24, generator=generator),
        slice_bench.ROUTER_NAME: torch.randn(4, 16, generator=generator),
    }
    report = slice_bench.benchmark_slice(
        tensors, name, tmp_path, rank=4, group_size=2, quant_group_size=4,
        warmup=0, repeats=1,
    )
    assert set(report["configs"]) == {"raw", "int4", "shared_rank4"}
    assert report["source_expert_payload_bytes"] == 4 * 16 * 24 * 4
    assert report["source_router_payload_bytes"] == 4 * 16 * 4
    assert report["configs"]["raw"]["weight_relative_sse"] == 0
    assert report["configs"]["raw"]["output_relative_sse_vs_original"] == 0
    for mode, entry in report["configs"].items():
        manifest_path = tmp_path / mode / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual = sum(p.stat().st_size for p in (tmp_path / mode).rglob("*.safetensors"))
        assert actual == entry["payload_bytes"] == manifest["payload_bytes"]
        assert entry["manifest_bytes"] == manifest_path.stat().st_size
        assert entry["serialized_bytes"] == actual + manifest_path.stat().st_size
        assert entry["router_exact"] is True
        assert entry["lazy_vs_reconstructed_max_abs_error"] < 1e-4
        assert entry["weight_relative_sse"] >= 0
        assert entry["lazy_projection_seconds"]["median"] >= 0
    assert report["configs"]["shared_rank4"]["actual_ranks"] == [4, 4]
    assert report["configs"]["int4"]["serialized_bytes"] < report["configs"]["raw"]["serialized_bytes"]
    assert report["configs"]["shared_rank4"]["serialized_bytes"] < report["configs"]["raw"]["serialized_bytes"]


def test_cli_refuses_unapproved_slice():
    with pytest.raises(SystemExit) as exc:
        slice_bench.main([])
    assert exc.value.code == 2
