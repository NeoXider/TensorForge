"""Synthetic Granite slice benchmark regressions, without model access."""
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_granite_slice as bench


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def fixture_bank():
    rng = torch.Generator(device="cpu").manual_seed(7)
    return torch.randn(4, 8, 12, generator=rng).bfloat16(), torch.randn(4, 8, generator=rng).bfloat16()


def test_read_only_slice_preserves_keys_bf16_and_exact_hash(tmp_path):
    weights, router = fixture_bank()
    path = tmp_path / "model.safetensors"
    save_file({bench.BANK_KEY: weights, bench.ROUTER_KEY: router,
               bench.PREFIX + "input_linear.weight": torch.ones(3)}, str(path))
    got_weights, got_router = bench.read_slice(path, weights.shape, router.shape)
    assert torch.equal(got_weights, weights) and torch.equal(got_router, router)
    assert got_weights.dtype == got_router.dtype == torch.bfloat16
    assert bench.tensor_digest(got_weights) == bench.tensor_digest(weights)
    assert len(bench.tensor_digest(router)) == 64
    with pytest.raises(ValueError, match="layout"):
        bench.read_slice(path, (4, 8, 13), router.shape)


def test_slice_actual_bf16_size_exact_router_and_direct_application(tmp_path):
    weights, router = fixture_bank()
    report = bench.benchmark_granite_slice(weights, router, tmp_path, rank=2,
                                          group_size=2, quant_group_size=4, warmup=0, repeats=1)
    assert report["bank_shape"] == [4, 8, 12]
    assert report["source_dtype"] == "bfloat16" and report["compute_dtype"] == "float32"
    assert report["router_sha256"] == bench.tensor_digest(router)
    assert set(report["configs"]) == {"raw_bf16", "int4", "shared_rank2"}
    raw = report["configs"]["raw_bf16"]
    assert raw["weight_relative_sse"] == raw["projection_relative_sse"] == 0
    assert raw["total_payload_bytes"] == (weights.numel() + router.numel()) * 2
    for label, record in report["configs"].items():
        files = {path.name: path.stat().st_size for path in (tmp_path / label).iterdir()}
        assert files == record["serialized_file_bytes"]
        assert sum(files.values()) == record["total_serialized_bytes"]
        assert record["router_exact"] and record["router_sha256"] == report["router_sha256"]
        restored = load_file(str(tmp_path / label / "router.safetensors"))["router"]
        assert restored.dtype == torch.bfloat16 and torch.equal(restored, router)
        assert record["router_payload_bytes"] == router.numel() * 2
        assert record["expert_payload_bytes_independent"] == record["expert_payload_bytes_codec"]
        assert record["direct_vs_reconstructed_max_abs_error"] < 1e-4
        assert record["weight_relative_sse"] >= 0
    assert report["configs"]["shared_rank2"]["actual_ranks"] == [2, 2]


def test_invalid_slice_and_unapproved_cli(tmp_path):
    weights, router = fixture_bank()
    with pytest.raises(ValueError, match="BF16"):
        bench.benchmark_granite_slice(weights.float(), router, tmp_path)
    with pytest.raises(ValueError, match="settings"):
        bench.benchmark_granite_slice(weights, router, tmp_path, rank=0)
    with pytest.raises(SystemExit) as exc:
        bench.main([])
    assert exc.value.code == 2
