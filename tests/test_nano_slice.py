from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from benchmarks import benchmark_nano_slice as bench
from tensorforge.mxfp4 import MXFP4Bank
from tensorforge.output_basis import OutputQuantizedCorrection
from tensorforge.quantized_correction import QuantizedCorrection


def test_validate_source_explicit_later_layer():
    w1 = SimpleNamespace(shape=bench.EXPECTED_SHAPES["w1"], nbytes=bench.SOURCE_BYTES // 2)
    w2 = SimpleNamespace(shape=bench.EXPECTED_SHAPES["w2"], nbytes=bench.SOURCE_BYTES // 2)
    manifest = {"model_id": bench.source.MODEL_ID, "revision": bench.source.REVISION,
                "layer": 66, "expert_ids": list(range(16)), "packed_payload_bytes": bench.SOURCE_BYTES}
    bench.validate_source(w1, w2, manifest, layer=66)
    with pytest.raises(ValueError, match="layer5"):
        bench.validate_source(w1, w2, manifest)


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


@pytest.mark.parametrize("inp,out", [(32, 5), (64, 3)])
def test_streamed_matches_dense_payload_and_metrics_without_full_bank(tmp_path, monkeypatch, inp, out):
    from tensorforge import row_source

    monkeypatch.setattr(bench, "check_resources", lambda **_: 6 * 2**30)
    generator = torch.Generator().manual_seed(7)
    bank = MXFP4Bank(torch.randint(0, 256, (3, out, inp // 2), generator=generator, dtype=torch.uint8),
                     torch.randint(123, 128, (3, out, inp // 32), generator=generator, dtype=torch.uint8))
    modes = (*bench.MODES, bench.OPTIONAL_MODE)
    dense = bench.benchmark_projection(bank, tmp_path / "dense", modes=modes, batches=(1, 8),
                                       warmup=0, repeats=2, rank=3, group_size=2)
    assert not dense["failures"]
    monkeypatch.setattr(bench, "decode_bank", lambda *_: pytest.fail("streamed path must never decode a full bank"))
    reads = []
    original_factory = row_source.mxfp4_row_source

    def spy_factory(value):
        rows = original_factory(value)

        def read(expert, start, stop):
            assert 0 < stop - start <= 2
            reads.append((expert, start, stop))
            return rows.read_rows(expert, start, stop)

        return row_source.RowSource(rows.shape, rows.device, read)

    monkeypatch.setattr(row_source, "mxfp4_row_source", spy_factory)
    reports = []
    streamed = bench.benchmark_projection_streamed(bank, tmp_path / "streamed", modes=modes, batches=(1, 8),
                                                   warmup=0, repeats=2, rank=3, group_size=2, row_chunk=2,
                                                   checkpoint=lambda report: reports.append(len(report["configs"])))
    assert not streamed["failures"] and reads and reports[-1] == len(modes)
    assert streamed["probe_sha256"] == dense["probe_sha256"]
    assert streamed["logical_weight_count"] == dense["logical_weight_count"]
    estimates = streamed["explicit_memory_components_bytes"]
    assert estimates["dense_decoded_bank_bytes_avoided"] == 3 * out * inp * 4
    assert estimates["max_single_decoded_expert_bytes"] == out * inp * 4
    assert estimates["source_fp32_row_tile_bytes"] == min(2, out) * inp * 4
    assert streamed["resource_samples"]["min_sampled_free_ram_bytes"] == 6 * 2**30
    for mode in modes:
        measured, old = streamed["configs"][mode], dense["configs"][mode]
        assert measured["payload_bytes"] == old["payload_bytes"]
        assert measured["serialized_bytes"] == old["serialized_bytes"]
        assert measured["roundtrip_exact"] and measured["resource_samples"]["samples"] > 0
        assert measured["weight_relative_sse"] == pytest.approx(old["weight_relative_sse"], rel=2e-3, abs=1e-6)
        assert measured["projection_relative_sse"] == pytest.approx(old["projection_relative_sse"], rel=5e-3, abs=1e-6)
        assert measured["direct_vs_reconstructed_relative_sse"] <= 1e-8
        assert set(measured["reference_timing"]) == {"1", "8"}
        assert all(len(entry["sweep_seconds"]) == 2 for entry in measured["reference_timing"].values())


def test_streamed_resource_guards_are_independent_and_abort_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 2**30))
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: int(2.1 * 2**30))
    assert bench.check_resources(starting=True, streamed=True) >= 2 * 2**30
    with pytest.raises(RuntimeError, match="5 GiB"):
        bench.check_resources(starting=True)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: int(1.6 * 2**30))
    assert bench.check_resources(streamed=True) >= 1.5 * 2**30
    with pytest.raises(RuntimeError, match="2 GiB"):
        bench.check_resources(starting=True, streamed=True)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: int(1.4 * 2**30))
    with pytest.raises(RuntimeError, match="1.5 GiB"):
        bench.check_resources(streamed=True)
    # Fail during the very first mode after reference generation. Stop instead
    # of attempting any remaining modes, and preserve the resource observation.
    observations = []

    def resource(**kwargs):
        observations.append(kwargs)
        if len(observations) > 7:
            raise RuntimeError("at least 1.5 GiB free host RAM required")
        return 2 * 2**30

    monkeypatch.setattr(bench, "check_resources", resource)
    monkeypatch.setattr(bench.time, "monotonic", lambda: 0.0)
    reports = []
    with pytest.raises(bench.StreamedResourceError, match="1.5 GiB"):
        bench.benchmark_projection_streamed(tiny_bank(), tmp_path / "pressure", modes=bench.MODES,
                                            warmup=0, repeats=1, rank=3, group_size=2, row_chunk=2,
                                            checkpoint=lambda report: reports.append(report))
    assert reports and reports[-1]["failures"]
    assert reports[-1]["resource_samples"]["min_sampled_free_ram_bytes"] == int(1.4 * 2**30)
    assert len(observations) == 8
    assert all(call["streamed"] for call in observations)


def test_streamed_native_quality_guard_outside_timing_sweeps(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "check_resources", lambda **_: 6 * 2**30)
    original_guard = bench.StreamedResourceMonitor.sample
    timed = False

    def guard(self, **kwargs):
        assert not timed, "resource query inside measured sweep"
        return original_guard(self, **kwargs)

    monkeypatch.setattr(bench.StreamedResourceMonitor, "sample", guard)
    original_time = bench._time_sweep

    def time_sweep(*args, **kwargs):
        nonlocal timed
        timed = True
        try:
            return original_time(*args, **kwargs)
        finally:
            timed = False

    monkeypatch.setattr(bench, "_time_sweep", time_sweep)

    class Int4:
        def apply(self, codec, inputs, *, fallback):
            assert fallback is False
            return F.linear(inputs, codec.dequantize(inputs.dtype))

    class Lookup:
        def apply(self, codec, idx, inputs, *, fallback):
            assert fallback is False
            return codec.apply(idx, inputs)

    report = bench.benchmark_projection_streamed(tiny_bank(), tmp_path / "native", modes=("hybrid_vq16_random_rank128_g16",),
                                                 batches=(1, 8), warmup=0, repeats=1, rank=3, group_size=2,
                                                 row_chunk=2, native=(Int4(), Lookup()))
    entry = report["configs"]["hybrid_vq16_random_rank128_g16"]["native"]
    assert not report["failures"] and entry["threads"] == 1 and not entry["native_fallback"]
    assert entry["native_vs_reference_relative_sse"] == 0
    assert set(entry["timing"]) == {"1", "8"}


def test_streamed_cli_default_path_and_receipt_allowlist(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    assert bench.main([]) == 0 and not calls[-1].streamed
    assert calls[-1].out.name == "benchmark_nano_slice_cpu.json"
    assert bench.main(["--streamed", "--include-vq8"]) == 0 and calls[-1].streamed and calls[-1].include_vq8
    assert calls[-1].out.name == "benchmark_nano_slice_streamed_cpu.json"
    item = {key: 1 for key in ("schema", "model_id", "revision", "layer", "expert_ids", "packed_payload_bytes")}
    item["index"] = item["archive"] = {"file": "public", "bytes": 1, "sha256": "hash", "local_path": "private"}
    item["shards"] = {"public.safetensors": {"file_bytes": 1, "header_bytes_including_prefix": 1,
                                               "header_sha256_including_prefix": "hash", "signed_url": "private"}}
    fields = ("key", "expert_id", "matrix", "kind", "shape", "shard", "range_start", "range_end_exclusive", "bytes", "sha256")
    item["tensors"] = [{**{key: 1 for key in fields}, "credential": "private"}]
    receipt = bench.public_streamed_receipt(item)
    assert "private" not in str(receipt)
    assert set(receipt["tensors"][0]) == set(fields)


def tall_bank():
    generator = torch.Generator().manual_seed(19)
    return MXFP4Bank(torch.randint(0, 256, (3, 48, 16), generator=generator, dtype=torch.uint8),
                     torch.randint(123, 128, (3, 48, 1), generator=generator, dtype=torch.uint8))


def test_streamed_tall_orientation_pairs_share_dictionary_and_save_bytes(tmp_path, monkeypatch):
    from tensorforge import row_source

    monkeypatch.setattr(bench, "check_resources", lambda **_: 6 * 2**30)
    monkeypatch.setattr(bench, "decode_bank", lambda *_: pytest.fail("orientation study must not decode a bank"))
    original_factory = row_source.mxfp4_row_source
    reads = []

    def spy_factory(bank):
        rows = original_factory(bank)

        def reader(expert, start, stop):
            assert 0 < stop - start <= 5
            reads.append((expert, start, stop))
            return rows.read_rows(expert, start, stop)

        return row_source.RowSource(rows.shape, rows.device, reader)

    monkeypatch.setattr(row_source, "mxfp4_row_source", spy_factory)
    report = bench.benchmark_projection_streamed(tall_bank(), tmp_path / "orientation", modes=bench.ORIENTATION_MODES["w1"],
                                                 batches=(1, 8), warmup=0, repeats=1, rank=3, group_size=2,
                                                 row_chunk=5)
    assert not report["failures"] and reads and report["shape"] == [3, 48, 32]
    assert set(report["configs"]) == set(bench.ORIENTATION_MODES["w1"])
    for output, input_mode in ((bench.OUTPUT_D16, bench.ORIENTATION_INPUT_MODES[2]), (bench.OUTPUT_D8, bench.OPTIONAL_MODE)):
        measured, old = report["configs"][output], report["configs"][input_mode]
        assert measured["factor_orientation"] == "output" and old["factor_orientation"] == "input"
        assert measured["base_payload_bytes"] == old["base_payload_bytes"]
        assert measured["base_payload_sha256"] == old["base_payload_sha256"]
        assert report["matched_vector_bases"][output]["identical_vector_payload"]
        assert measured["correction_payload_bytes"] < old["correction_payload_bytes"]
        assert measured["payload_bytes"] < old["payload_bytes"]
        assert measured["serialized_bytes"] == sum(measured["serialized_files_bytes"].values())
        assert measured["roundtrip_exact"] and measured["actual_ranks"] == [3, 3]
        assert measured["direct_vs_reconstructed_relative_sse"] <= 1e-8
        assert [row["expert_id"] for row in measured["per_expert"]] == [0, 1, 2]
    memory = report["explicit_memory_components_bytes"]
    assert memory["output_one_expert_coefficient_fp32_bytes"] == 3 * 32 * 4
    assert memory["output_shared_basis_fp32_bytes"] == 48 * 3 * 4


def test_native_output_hybrid_executes_private_coefficient_before_shared_basis():
    from tensorforge.row_source import mxfp4_row_source

    bank = tall_bank()
    codec = bench.fit_streamed_variant(bench.OUTPUT_D16, bank, mxfp4_row_source(bank), rank=3, group_size=2, row_chunk=5)
    assert isinstance(codec, OutputQuantizedCorrection)
    calls = []

    class Int4:
        def apply(self, factor, inputs, *, fallback):
            assert fallback is False
            calls.append(("int4", factor.shape))
            return F.linear(inputs, factor.dequantize(inputs.dtype))

    class Lookup:
        def apply(self, base, idx, inputs, *, fallback):
            assert fallback is False
            calls.append(("lookup", idx))
            return base.apply(idx, inputs)

    inputs = torch.randn(8, 32, generator=torch.Generator().manual_seed(29))
    actual = bench.native_apply(codec, 2, inputs, (Int4(), Lookup()))
    torch.testing.assert_close(actual, codec.apply(2, inputs), rtol=0, atol=0)
    assert calls == [("lookup", 2), ("int4", (3, 32)), ("int4", (48, 3))]
    workspace = bench.native_workspace(codec, 2, inputs)
    assert workspace["factor_intermediate_bytes"] == 8 * 3 * 4
    assert workspace["base_projection_output_bytes"] == workspace["returned_output_bytes"] == 8 * 48 * 4


def test_mixed_orientation_extrapolation_and_dictionary_mismatch_guard():
    w1 = {bench.OUTPUT_D16: {"payload_bytes": 21}, bench.OUTPUT_D8: {"payload_bytes": 34}}
    w2 = {bench.ORIENTATION_INPUT_MODES[2]: {"payload_bytes": 65}, bench.OPTIONAL_MODE: {"payload_bytes": 73}}
    projections = {"w1": {"configs": w1}, "w2": {"configs": w2}}
    estimates = bench.extrapolate_orientations(projections)["estimates"]
    assert len(estimates) == 4
    for name, pair in (("w1_output_d16_w2_input_d16", (21, 65)), ("w1_output_d16_w2_input_d8", (21, 73)),
                       ("w1_output_d8_w2_input_d16", (34, 65)), ("w1_output_d8_w2_input_d8", (34, 73))):
        entry = estimates[name]
        assert (entry["w1_payload_bytes"], entry["w2_payload_bytes"]) == pair
        assert entry["estimated_text_weight_bytes"] == sum(pair) * bench.MAIN_ROUTED_GROUPS + bench.FIXED_TEXT_REMAINDER_BYTES
    assert set(bench.extrapolate(projections)) == {"scope", "groups", "fixed_text_remainder_bytes", "estimates"}
    report = {"configs": {bench.ORIENTATION_INPUT_MODES[2]: {"base_payload_bytes": 50, "base_payload_sha256": "a"},
                          bench.OUTPUT_D16: {"base_payload_bytes": 50, "base_payload_sha256": "b"}}, "failures": []}
    bench._record_orientation_pairs(report)
    bench._record_orientation_pairs(report)
    assert not report["matched_vector_bases"][bench.OUTPUT_D16]["identical_vector_payload"]
    assert len(report["failures"]) == 1


def test_orientation_cli_requires_streamed_and_uses_per_projection_modes(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    with pytest.raises(SystemExit):
        bench.main(["--orientation-study"])
    assert not calls
    assert bench.main(["--streamed", "--orientation-study"]) == 0
    assert calls[-1].out.name == "benchmark_nano_slice_orientation_cpu.json"
    assert calls[-1].orientation_study and calls[-1].streamed
    assert set(bench.ORIENTATION_MODES["w1"]) - set(bench.ORIENTATION_MODES["w2"]) == set(bench.OUTPUT_MODES)
    assert tuple(bench.ORIENTATION_MODES["w2"]) == bench.ORIENTATION_INPUT_MODES
    assert bench.main(["--streamed", "--include-vq8"]) == 0
    assert calls[-1].include_vq8 and not calls[-1].orientation_study
    assert calls[-1].out.name == "benchmark_nano_slice_streamed_cpu.json"
