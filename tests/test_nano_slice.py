from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from benchmarks import benchmark_nano_slice as bench
from tensorforge.mxfp4 import MXFP4Bank
from tensorforge.quantized_correction import QuantizedCorrection


def tiny_bank():
    generator = torch.Generator().manual_seed(7)
    packed = torch.randint(0, 256, (3, 5, 16), generator=generator, dtype=torch.uint8)
    scales = torch.randint(123, 128, (3, 5, 1), generator=generator, dtype=torch.uint8)
    return MXFP4Bank(packed, scales)


def test_source_decode_and_exact_serialized_payload(tmp_path):
    bank = tiny_bank()
    weights = bench.decode_bank(bank)
    assert weights.shape == (3, 5, 32) and weights.dtype == torch.float32
    for idx in range(3):
        torch.testing.assert_close(weights[idx], bank.expert_weight(idx), rtol=0, atol=0)
    restored, files = bench.serialize_roundtrip(bank, tmp_path / "source")
    assert bench.payload_bytes(bank) == bench.payload_bytes(restored) == bank.packed.numel() + bank.scales.numel()
    assert len(files) == 1 and sum(files.values()) >= bank.nbytes
    torch.testing.assert_close(restored.packed, bank.packed, rtol=0, atol=0)
    torch.testing.assert_close(restored.scales, bank.scales, rtol=0, atol=0)


@pytest.mark.parametrize("mode", [*bench.MODES, bench.OPTIONAL_MODE])
def test_actual_codec_payload_quality_and_timing(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(bench, "check_resources", lambda **_: 6 * 2**30)
    reports = []
    bank = tiny_bank()
    result = bench.benchmark_projection(bank, tmp_path / "slice", modes=(mode,), batches=(1, 8),
                                        warmup=1, repeats=2, rank=3, group_size=2,
                                        checkpoint=lambda report: reports.append(report))
    assert not result["failures"] and len(reports) == 1
    assert result["shape"] == [3, 5, 32] and result["source_payload_bytes"] == bank.nbytes
    entry = result["configs"][mode]
    assert entry["roundtrip_exact"] and entry["serialized_bytes"] == sum(entry["serialized_files_bytes"].values())
    assert entry["serialized_bytes"] >= entry["payload_bytes"] > 0
    assert entry["direct_vs_reconstructed_relative_sse"] <= 1e-8
    assert [row["expert_id"] for row in entry["per_expert"]] == [0, 1, 2]
    assert set(entry["reference_timing"]) == {"1", "8"}
    for batch, timing in entry["reference_timing"].items():
        assert timing["batch_per_expert"] == int(batch) and timing["expert_count"] == 3
        assert len(timing["sweep_seconds"]) == 2 and timing["expert_rows_per_second"] > 0
    weights = bench.decode_bank(bank)
    codec = bench.fit_variant(mode, bank, weights, rank=3, group_size=2)
    assert bench.payload_bytes(codec) == entry["payload_bytes"]
    probes = torch.randn(bench.PROBE_ROWS, weights.shape[-1], generator=torch.Generator().manual_seed(bench.PROBE_SEED))
    decoded = torch.stack([bench.expert_weight(codec, i) for i in range(3)])
    weight_sse = float((decoded.double() - weights.double()).square().sum() / weights.double().square().sum())
    target_outputs = torch.stack([F.linear(probes, w) for w in weights])
    actual_outputs = torch.stack([bench.apply(codec, idx, probes) for idx in range(3)])
    projection_sse = float((actual_outputs.double() - target_outputs.double()).square().sum()
                           / target_outputs.double().square().sum())
    assert entry["weight_relative_sse"] == pytest.approx(weight_sse, rel=1e-12, abs=1e-12)
    assert entry["projection_relative_sse"] == pytest.approx(projection_sse, rel=1e-12, abs=1e-12)
    if mode == "source_mxfp4":
        assert entry["weight_relative_sse"] == entry["projection_relative_sse"] == 0
    if isinstance(codec, QuantizedCorrection):
        assert codec.base.block_size == (8 if mode == bench.OPTIONAL_MODE else 16)
        assert entry["base_payload_bytes"] + entry["correction_payload_bytes"] == entry["payload_bytes"]


def test_native_dispatch_uses_lookup_and_both_int4_factors_without_fallback():
    calls = []

    class Int4:
        def apply(self, codec, inputs, *, fallback):
            assert fallback is False
            calls.append(("int4", codec.shape))
            return F.linear(inputs, codec.dequantize(inputs.dtype))

    class Lookup:
        def apply(self, codec, idx, inputs, *, fallback):
            assert fallback is False
            calls.append(("lookup", idx))
            return codec.apply(idx, inputs)

    bank = tiny_bank()
    weights = bench.decode_bank(bank)
    hybrid = bench.fit_variant("hybrid_vq16_random_rank128_g16", bank, weights, rank=3, group_size=2)
    x = torch.randn(8, 32, generator=torch.Generator().manual_seed(2))
    actual = bench.native_apply(hybrid, 2, x, (Int4(), Lookup()))
    torch.testing.assert_close(actual, hybrid.apply(2, x), rtol=0, atol=0)
    assert calls == [("lookup", 2), ("int4", (3, 32)), ("int4", (5, 3))]
    stats = bench.native_workspace(hybrid, 2, x)
    assert stats["max_explicit_kernel_scratch_bytes"] > 0
    assert stats["factor_intermediate_bytes"] == 8 * 3 * 4
    assert stats["base_projection_output_bytes"] == 8 * 5 * 4
    assert stats["returned_output_bytes"] == 8 * 5 * 4


def test_source_selection_extrapolation_resource_and_offline_cli_guards(monkeypatch, tmp_path):
    bank = tiny_bank()
    manifest = {"model_id": bench.source.MODEL_ID, "revision": bench.source.REVISION,
                "layer": 6, "expert_ids": list(range(16)), "packed_payload_bytes": bench.SOURCE_BYTES}
    with pytest.raises(ValueError, match="layer5"):
        bench.validate_source(bank, bank, manifest)
    with pytest.raises(ValueError, match="geometry"):
        bench.validate_source(bank, bank, {**manifest, "layer": 5})
    projections = {name: {"configs": {"int4_group64": {"payload_bytes": count}}}
                   for name, count in (("w1", 33), ("w2", 45))}
    estimate = bench.extrapolate(projections)["estimates"]["int4_group64"]
    assert estimate["paired_group_payload_bytes"] == 78
    assert estimate["estimated_text_weight_bytes"] == 78 * 28 * 32 + bench.FIXED_TEXT_REMAINDER_BYTES
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 4 * 2**30)
    with pytest.raises(RuntimeError, match="5 GiB"):
        bench.check_resources(starting=True)
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 * 2**30))
    with pytest.raises(RuntimeError, match="2 GiB"):
        bench.check_resources()
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda *_: pytest.fail("invalid CLI must not load a source"))
    existing = tmp_path / "results" / "existing.json"
    existing.parent.mkdir()
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(existing)])
    with pytest.raises(SystemExit):
        bench.main(["--fetch"])
    with pytest.raises(SystemExit):
        bench.main(["--out", str(tmp_path / "outside.json")])
