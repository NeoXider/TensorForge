"""Synthetic reference checks for the TT slice harness, no model access."""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_tt_slice as bench
from tensorforge.tensor_train import tensor_train_factorize


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def fixture_bank():
    rng = torch.Generator(device="cpu").manual_seed(7)
    return torch.randn(2, 6, 12, generator=rng), torch.randn(2, 6, generator=rng)


def test_common_fp32_fit_can_be_converted_without_refitting():
    weight = fixture_bank()[0][0]
    fitted = tensor_train_factorize(weight, (2, 3), (3, 4), 2, storage_dtype=torch.float32)
    fp16 = bench.convert_tt_storage(fitted, quantize=False)
    int4 = bench.convert_tt_storage(fitted, quantize=True, quant_group_size=5)
    assert fp16.ranks == int4.ranks == fitted.ranks
    assert int4.rank_caps == fp16.rank_caps == fitted.rank_caps
    assert fp16.storage_dtype == torch.float16 and int4.storage_dtype is None
    assert int4.quantize and not fp16.quantize
    core_elements = sum(core.numel() for core in fitted.cores)
    assert fp16.nbytes == core_elements * 2
    assert int4.nbytes == sum(
        math.ceil(math.ceil(core.numel() / 5) * 5 / 2) + 2 * math.ceil(core.numel() / 5)
        for core in fitted.cores
    )
    x = torch.randn(3, 12)
    for variant in (fp16, int4):
        torch.testing.assert_close(variant.apply(x), F.linear(x, variant.reconstruct()),
                                   rtol=3e-4, atol=3e-5)
    with pytest.raises(ValueError, match="FP32"):
        bench.convert_tt_storage(fp16, quantize=True)


def test_slice_variants_report_actual_bytes_and_router(tmp_path):
    weights, router = fixture_bank()
    result = bench.benchmark_tt_slice(
        weights, router, tmp_path, out_dims=(2, 3), in_dims=(3, 4),
        tt_ranks=(1, 2), shared_rank=2, group_size=2, quant_group_size=4,
        warmup=0, repeats=1, input_tokens=2,
    )
    assert result["bank_shape"] == [2, 6, 12]
    assert set(result["configs"]) == {
        "raw", "int4", "shared_rank2", "tt_rank1_fp16", "tt_rank1_int4",
        "tt_rank2_fp16", "tt_rank2_int4",
    }
    assert len(result["bank_sha256"]) == len(result["router_sha256"]) == 64
    raw = result["configs"]["raw"]
    assert raw["weight_relative_sse"] == raw["projection_relative_sse"] == 0
    assert raw["total_payload_bytes"] == (weights.numel() + router.numel()) * 4
    for mode, record in result["configs"].items():
        actual = {
            path.name: path.stat().st_size
            for path in (tmp_path / mode).iterdir() if path.is_file()
        }
        assert actual == record["serialized_file_bytes"]
        assert sum(actual.values()) == record["total_serialized_bytes"]
        assert record["router_exact"] is True
        assert record["expert_payload_bytes_independent"] == record["expert_payload_bytes_codec"]
        assert record["router_payload_bytes"] == router.numel() * router.element_size()
        assert record["direct_vs_reconstructed_max_abs_error"] < 1e-4
        assert record["weight_relative_sse"] >= 0
        assert record["selected_expert_cpu_seconds"]["median"] >= 0
    assert result["configs"]["tt_rank1_fp16"]["actual_ranks"] == [[1, 1, 1], [1, 1, 1]]
    assert result["configs"]["tt_rank2_int4"]["actual_ranks"] == [[1, 2, 1], [1, 2, 1]]


def test_invalid_slice_and_unapproved_cli(tmp_path):
    weights, router = fixture_bank()
    with pytest.raises(ValueError, match="expert bank"):
        bench.benchmark_tt_slice(weights, router, tmp_path, out_dims=(2, 2), in_dims=(3, 4))
    with pytest.raises(ValueError, match="distinct"):
        bench.benchmark_tt_slice(weights, router, tmp_path, out_dims=(2, 3), in_dims=(3, 4),
                                 tt_ranks=(2, 2))
    with pytest.raises(SystemExit) as exc:
        bench.main([])
    assert exc.value.code == 2
