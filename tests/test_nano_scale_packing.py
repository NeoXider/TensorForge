"""Synthetic-only lossless Nano scale-packing harness regressions."""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from benchmarks import benchmark_nano_scale_packing as bench
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.mxfp4 import MXFP4Bank


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def monitor(monkeypatch):
    monkeypatch.setattr(bench.bench, "check_resources", lambda **_: 6 * 2**30)
    return bench.bench.StreamedResourceMonitor()


def repeated_scale_bank(experts=3, out=5):
    generator = torch.Generator().manual_seed(7)
    packed = torch.randint(0, 256, (experts, out, 16), generator=generator, dtype=torch.uint8)
    packed[..., 0] = 0x77  # Same maximum E2M1 magnitude in every row.
    scales = torch.full((experts, out, 1), 127, dtype=torch.uint8)
    return MXFP4Bank(packed, scales)


@pytest.mark.parametrize("mode", list(bench.MODES.values()))
def test_actual_tiny_both_orientations_lossless_payload_and_source_sse(tmp_path, monitor, mode):
    bank = repeated_scale_bank()
    result = bench.benchmark_bank(bank, mode, tmp_path / "fit", monitor, rank=3, group_size=2, row_chunk=2,
                                  batches=(1, 3), warmup=0, repeats=1)
    proof, quality = result["scale_encoding_proof"], result["quality_equivalence"]
    assert proof["indexed_packing_applied"] and proof["actual_unique_scales"] == 1 and proof["indexed_scale_bits"] == 0
    assert proof["same_codebook_bits"] and proof["same_code_index_bits"] and proof["same_selected_fp16_scale_bits"]
    assert proof["original_correction_object_preserved"] and proof["same_correction_bits_and_metadata"]
    assert proof["both_serialization_roundtrips_exact"]
    assert proof["original_selected_scale_sha256"] == proof["packed_selected_scale_sha256"]
    assert proof["saved_payload_bytes"] == proof["original_scale_payload_bytes"] - proof["encoded_scale_payload_bytes"] > 0
    assert proof["packed_payload_bytes"] < proof["original_payload_bytes"]
    assert result["serialized"]["original_bytes"] == sum(result["serialized"]["original_files_bytes"].values())
    assert result["serialized"]["packed_bytes"] == sum(result["serialized"]["packed_files_bytes"].values())
    assert quality["same_reconstructed_fp32_weight_bits"]
    assert quality["original_reconstructed_weights_sha256"] == quality["packed_reconstructed_weights_sha256"]
    assert quality["reference_projection_bits_equal"]
    assert quality["reference_packed_vs_original_relative_sse"] == 0.0
    oracle = quality["mx_fp4_oracle"]
    assert oracle["original_weight_relative_sse"] == oracle["packed_weight_relative_sse"]
    assert oracle["original_projection_relative_sse"] == oracle["packed_projection_relative_sse"]
    assert result["reference_timing"]["1"]["packed_over_original_median_ratio"] > 0
    assert result["resource_samples"]["min_sampled_free_ram_bytes"] == 6 * 2**30


def test_single_scale_non_saving_fallback_unchanged_roundtrip(tmp_path, monitor):
    bank = repeated_scale_bank(1, 1)
    result = bench.benchmark_bank(bank, bench.MODES["w2"], tmp_path / "fallback", monitor,
                                  rank=1, group_size=1, row_chunk=1, batches=(1,), warmup=0, repeats=1)
    proof = result["scale_encoding_proof"]
    assert not proof["indexed_packing_applied"] and proof["actual_unique_scales"] == 1
    assert proof["indexed_scale_bits"] is None and proof["saved_payload_bytes"] == 0
    assert proof["original_correction_object_preserved"] and result["serialized"]["saved_bytes"] == 0
    assert result["quality_equivalence"]["reference_projection_bits_equal"]


@pytest.mark.parametrize("name", ["w1", "w2"])
def test_native_mock_executes_selected_view_and_correct_factor_order(name, monitor):
    bank = repeated_scale_bank()
    rows = bench.bench.guarded_row_source(bank, monitor)
    original = bench.bench.fit_streamed_variant(bench.MODES[name], bank, rows, rank=3, group_size=2, row_chunk=2)
    packed = pack_hybrid_scales(original)
    assert isinstance(packed, IndexedScaleCorrection)
    calls = []

    class Int4:
        def apply(self, codec, inputs, *, fallback):
            assert fallback is False
            calls.append(("int4", id(codec)))
            return F.linear(inputs, codec.dequantize(inputs.dtype))

    class Lookup:
        def apply(self, view, idx, inputs, *, fallback):
            assert fallback is False and idx == 0 and view.shape[0] == 1
            assert torch.equal(view.scales[0], original.base.scales[1])
            calls.append(("lookup", idx))
            return view.apply(idx, inputs)

    x = torch.randn(4, 32)
    actual = bench.packed_native_apply(packed, 1, x, (Int4(), Lookup()))
    torch.testing.assert_close(actual, packed.apply(1, x), rtol=0, atol=0)
    group = packed.correction.groups[0]
    factors = (group.coefficients[1], group.basis) if name == "w1" else (group.basis, group.coefficients[1])
    assert calls == [("lookup", 0), ("int4", id(factors[0])), ("int4", id(factors[1]))]
    stats = bench.packed_native_workspace(packed, 1, x)
    assert stats["additional_selected_fp16_scale_view_bytes"] == original.base.scales[1].numel() * 2
    assert stats["max_explicit_kernel_scratch_bytes"] > 0


def test_native_timing_structure_strict_fallback_and_guard_outside_sweeps(tmp_path, monitor, monkeypatch):
    timed = False
    original_time = bench.bench._time_sweep
    original_guard = monitor.sample

    def guard(**kwargs):
        assert not timed, "resource query inside measured sweep"
        return original_guard(**kwargs)

    def timing(*args):
        nonlocal timed
        timed = True
        try:
            return original_time(*args)
        finally:
            timed = False

    monkeypatch.setattr(monitor, "sample", guard)
    monkeypatch.setattr(bench.bench, "_time_sweep", timing)

    class Int4:
        def apply(self, codec, x, *, fallback):
            assert fallback is False
            return F.linear(x, codec.dequantize(x.dtype))

    class Lookup:
        def apply(self, codec, idx, x, *, fallback):
            assert fallback is False
            return codec.apply(idx, x)

    result = bench.benchmark_bank(repeated_scale_bank(), bench.MODES["w1"], tmp_path / "native", monitor,
                                  rank=3, group_size=2, row_chunk=2, native=(Int4(), Lookup()),
                                  batches=(1, 8), warmup=0, repeats=2)
    assert not result.get("native_error") and not result.get("timing_error")
    native = result["native"]
    assert native["threads"] == 1 and native["fallback"] is False and native["packed_vs_original_bits_equal"]
    for batch in ("1", "8"):
        assert len(native["timing"][batch]["packed"]["sweep_seconds"]) == 2
        assert native["timing"][batch]["packed_over_original_median_ratio"] > 0
        assert native["timing"][batch]["packed_workspace"]["additional_selected_fp16_scale_view_bytes"] > 0


def test_actual_layer_extrapolation_and_audit_comparison():
    projections = {
        "w1": {"scale_encoding_proof": {"original_payload_bytes": 8_982_528, "packed_payload_bytes": 7_982_528,
                                         "actual_unique_scales": 43, "indexed_scale_bits": 6}},
        "w2": {"scale_encoding_proof": {"original_payload_bytes": 8_982_528, "packed_payload_bytes": 7_721_636,
                                         "actual_unique_scales": 7, "indexed_scale_bits": 3}},
    }
    result = bench.extrapolate_layer(5, projections)
    assert result["saved_paired_group_payload_bytes"] == 2_260_892
    assert result["matches_prior_audit_savings"]
    assert result["estimated_packed_text_weight_bytes"] == (17_965_056 - 2_260_892) * 896 + 5_466_821_280
    assert bench.compare_audit(5, "w1", projections["w1"])["matches_prior_scale_audit"]
    assert not bench.compare_audit(66, "w1", projections["w1"])["matches_prior_scale_audit"]
    with pytest.raises(ValueError, match="both fixed"):
        bench.extrapolate_layer(5, {"w1": projections["w1"]})


def test_hash_only_source_receipt_excludes_nested_private_fields(tmp_path):
    manifest_path = tmp_path / bench.source.MANIFEST_FILE
    manifest_path.write_text("{}")
    manifest = {"model_id": "public", "revision": "pinned", "layer": 5, "expert_ids": list(range(16)),
                "packed_payload_bytes": 1234, "archive": {"sha256": "a", "private_path": "secret"},
                "index": {"sha256": "b", "signed_url": "secret"},
                "shards": {"public.safetensors": {"header_sha256_including_prefix": "c", "private": "secret"}},
                "tensors": [{"key": "public_tensor", "sha256": "d", "credential": "secret"}]}
    receipt = bench.hash_only_receipt(manifest, tmp_path)
    assert "secret" not in str(receipt) and str(tmp_path) not in str(receipt)
    assert receipt["tensor_sha256"] == {"public_tensor": "d"}
    assert len(receipt["source_manifest_sha256"]) == 64


def test_resource_gate_before_source_and_cli_no_network_or_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(bench.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(bench.torch, "set_num_interop_threads", lambda *_: None)
    monkeypatch.setattr(bench.bench.base, "free_ram_bytes", lambda: int(1.9 * 2**30))
    monkeypatch.setattr(bench.source, "load_nano_slice", lambda *_: pytest.fail("must check resources before opening cache"))
    with pytest.raises(bench.bench.StreamedResourceError, match="2 GiB"):
        bench.run(SimpleNamespace())
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--out", str(output)]) == 0
    assert calls[-1].early_cache == bench.DEFAULT_EARLY_CACHE and calls[-1].late_cache == bench.DEFAULT_LATE_CACHE
    for args in (["--fetch"], ["--download"], ["--out", str(tmp_path / "outside.json")]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(output)])
    assert len(calls) == 1


@pytest.mark.parametrize("name", ["w1", "w2"])
def test_direct_indexed_native_no_selected_view_and_correct_factor_order(name, monitor, monkeypatch):
    from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook

    bank = repeated_scale_bank()
    rows = bench.bench.guarded_row_source(bank, monitor)
    original = bench.bench.fit_streamed_variant(bench.MODES[name], bank, rows, rank=3, group_size=2, row_chunk=2)
    packed = pack_hybrid_scales(original)
    assert isinstance(packed, IndexedScaleCorrection)
    calls = []

    class Int4:
        def apply(self, codec, inputs, *, fallback):
            assert fallback is False
            calls.append(("int4", id(codec)))
            return F.linear(inputs, codec.dequantize(inputs.dtype))

    class Lookup:
        supports_indexed_scales = True

        def apply_indexed(self, codec, idx, inputs, *, fallback):
            assert fallback is False and isinstance(codec, IndexedScaleVectorCodebook) and idx == 1
            calls.append(("indexed", idx))
            return codec.apply(idx, inputs)

        def apply(self, *args, **kwargs):
            pytest.fail("direct indexed path must not call ordinary native lookup")

    monkeypatch.setattr(IndexedScaleVectorCodebook, "selected_vector_view", lambda *_: pytest.fail("direct path materialized a selected view"))
    x = torch.randn(4, 32)
    actual = bench.indexed_native_apply(packed, 1, x, (Int4(), Lookup()))
    torch.testing.assert_close(actual, packed.apply(1, x), rtol=0, atol=0)
    group = packed.correction.groups[0]
    factors = (group.coefficients[1], group.basis) if name == "w1" else (group.basis, group.coefficients[1])
    assert calls == [("indexed", 1), ("int4", id(factors[0])), ("int4", id(factors[1]))]
    with pytest.raises(ValueError, match="actually indexed"):
        bench.indexed_native_apply(original, 1, x, (Int4(), Lookup()))
    with pytest.raises(RuntimeError, match="indexed-scale native export"):
        bench.indexed_native_apply(packed, 1, x, (Int4(), SimpleNamespace(supports_indexed_scales=False)))


def test_direct_indexed_timing_three_paths_and_workspace_fields(tmp_path, monitor, monkeypatch):
    from tensorforge import native_lookup

    timed = False
    original_time = bench.bench._time_sweep
    original_guard = monitor.sample

    def guard(**kwargs):
        assert not timed, "resource query inside measured sweep"
        return original_guard(**kwargs)

    def timing(*args):
        nonlocal timed
        timed = True
        try:
            return original_time(*args)
        finally:
            timed = False

    def workspace(codec, idx, inputs):
        assert codec.shape[0] == 3 and inputs.shape[-1] == codec.shape[-1]
        return {"transposed_fp32_dictionary_bytes": codec.codebooks.numel() * 4,
                "fp32_selected_scale_bytes": codec.scale_shape[1] * codec.scale_shape[2] * 4,
                "reused_single_token_lut_bytes": 1024, "indexed_scale_table_validation_bytes": 4096,
                "selected_code_copy_bytes": 0, "scale_table_copy_bytes": 0,
                "packed_scale_codes_copy_bytes": 0, "dictionary_copy_bytes": 0, "input_copy_bytes": 0,
                "total_explicit_workspace_bytes": 8192, "returned_output_bytes": inputs.shape[0] * codec.shape[1] * 4}

    monkeypatch.setattr(monitor, "sample", guard)
    monkeypatch.setattr(bench.bench, "_time_sweep", timing)
    monkeypatch.setattr(native_lookup, "native_indexed_workspace_bytes", workspace, raising=False)

    class Int4:
        def apply(self, codec, x, *, fallback):
            assert fallback is False
            return F.linear(x, codec.dequantize(x.dtype))

    class Lookup:
        supports_indexed_scales = True

        def apply(self, codec, idx, x, *, fallback):
            assert fallback is False
            return codec.apply(idx, x)

        def apply_indexed(self, codec, idx, x, *, fallback):
            assert fallback is False
            return codec.apply(idx, x)

    result = bench.benchmark_bank(repeated_scale_bank(), bench.MODES["w1"], tmp_path / "direct", monitor,
                                  rank=3, group_size=2, row_chunk=2, native=(Int4(), Lookup()), native_indexed=True,
                                  batches=(1, 8), warmup=0, repeats=2)
    assert not result.get("native_error") and not result.get("timing_error")
    native = result["native"]
    assert native["indexed_direct_parity"]["vs_original_bits_equal"]
    assert native["indexed_direct_parity"]["vs_selected_view_bits_equal"]
    assert native["packed_vs_original_bits_equal"] and native["threads"] == 1
    for batch in ("1", "8"):
        entry = native["timing"][batch]
        for method in ("original", "packed", "indexed_direct"):
            assert entry[method]["expert_count"] == 3 and len(entry[method]["sweep_seconds"]) == 2
        assert entry["indexed_direct_over_original_median_ratio"] == pytest.approx(
            entry["indexed_direct"]["median_sweep_seconds"] / entry["original"]["median_sweep_seconds"])
        assert entry["indexed_direct_speedup_vs_selected_view"] == pytest.approx(
            entry["packed"]["median_sweep_seconds"] / entry["indexed_direct"]["median_sweep_seconds"])
        assert entry["indexed_direct_workspace"]["additional_selected_fp16_scale_view_bytes"] == 0
        assert entry["indexed_direct_workspace"]["indexed_base_fp32_selected_scale_bytes"] > 0
        assert entry["indexed_direct_workspace"]["indexed_base_packed_scale_codes_copy_bytes"] == 0
        assert entry["packed_workspace"]["additional_selected_fp16_scale_view_bytes"] > 0


def test_cli_native_indexed_needs_explicit_library_and_symbol(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    calls = []
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--native-indexed", "--out", str(output)])
    assert exc.value.code == 2 and not calls
    assert bench.main(["--native-library", str(tmp_path / "library.dll"), "--native-indexed", "--out", str(output)]) == 0
    assert calls[-1].native_indexed
    assert bench.main(["--native-library", str(tmp_path / "library.dll"), "--out", str(output)]) == 0
    assert not calls[-1].native_indexed
    for native in (None, (None, SimpleNamespace()), (None, SimpleNamespace(supports_indexed_scales=False))):
        with pytest.raises(RuntimeError, match="indexed-scale native export"):
            bench.require_indexed_native(native)


@pytest.mark.parametrize("name", ["w1", "w2"])
def test_direct_indexed_actual_dll_tiny_three_path_slice(name, tmp_path, monitor):
    library = os.environ.get("TENSORFORGE_NATIVE_INDEXED_LOOKUP")
    if not library:
        pytest.skip("TENSORFORGE_NATIVE_INDEXED_LOOKUP must point to the explicitly trusted indexed-capable DLL")
    native = (bench.NativeInt4(library), bench.NativeLookup(library))
    assert native[1].supports_indexed_scales
    source = repeated_scale_bank()
    # Exercise nonzero packed-index width in the direct ABI, not only the
    # single-value zero-bit scale dictionary covered in mock comparisons.
    scale_values = torch.tensor([[127 + (expert + row) % 3 for row in range(source.shape[1])]
                                 for expert in range(source.shape[0])], dtype=torch.uint8).unsqueeze(-1)
    bank = MXFP4Bank(source.packed, scale_values)
    result = bench.benchmark_bank(bank, bench.MODES[name], tmp_path / f"direct-{name}", monitor,
                                  rank=3, group_size=2, row_chunk=2, native=native, native_indexed=True,
                                  batches=(1, 8), warmup=0, repeats=2)
    assert not result.get("native_error") and not result.get("timing_error")
    assert result["scale_encoding_proof"]["indexed_scale_bits"] == 2
    timing = result["native"]
    assert timing["indexed_direct_parity"]["vs_original_bits_equal"]
    assert timing["indexed_direct_parity"]["vs_selected_view_bits_equal"]
    for batch in ("1", "8"):
        entry = timing["timing"][batch]
        work = entry["indexed_direct_workspace"]
        assert work["additional_selected_fp16_scale_view_bytes"] == 0
        assert work["indexed_base_fp32_selected_scale_bytes"] > 0
        assert work["indexed_base_indexed_scale_table_validation_bytes"] > 0
        assert work["indexed_base_scale_table_copy_bytes"] == work["indexed_base_packed_scale_codes_copy_bytes"] == 0
        assert entry["indexed_direct_speedup_vs_selected_view"] > 0
