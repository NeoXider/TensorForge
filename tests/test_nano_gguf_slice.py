"""Synthetic GGUF bounded-slice tests; no real Nano checkpoint access."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
from benchmarks import benchmark_nano_gguf_slice as bench  # noqa: E402
from tensorforge.gguf_source import GGUFSource  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def monitor(monkeypatch):
    monkeypatch.setattr(bench.nano, "check_resources", lambda **_: 6 * 2**30)
    return bench.nano.StreamedResourceMonitor()


def raw_fixture(qtype, experts=3, out=4, inp=256):
    block, width = gguf.GGML_QUANT_SIZES[qtype]
    raw = np.zeros((experts, out, inp // block * width), dtype=np.uint8)
    blocks = raw.reshape(-1, width)
    blocks[:, :2] = np.array([0.125], dtype=np.float16).view(np.uint8)
    # Identical rows yield repeated exact group64 VQ scales, exercising the
    # lossless indexed packing path at even this small synthetic shape.
    return raw


@pytest.fixture
def tiny_gguf(tmp_path):
    path = tmp_path / "tiny.gguf"
    names = {"blk.3.ffn_up_exps.weight": (raw_fixture(gguf.GGMLQuantizationType.IQ3_S), gguf.GGMLQuantizationType.IQ3_S),
             "blk.37.ffn_down_exps.weight": (raw_fixture(gguf.GGMLQuantizationType.IQ3_XXS), gguf.GGMLQuantizationType.IQ3_XXS)}
    writer = gguf.GGUFWriter(path, "nemochonk")
    try:
        for name, (raw, qtype) in names.items():
            writer.add_tensor(name, raw, raw_dtype=qtype)
        writer.add_tensor("fixed_nonexpert", np.ones((2, 4), dtype=np.float32))
        writer.add_tensor("one_group", np.ones((1, 1, 16), dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return path, names


def test_header_inventory_metadata_and_arithmetic_scope(tiny_gguf):
    path, names = tiny_gguf
    with GGUFSource(path) as source:
        inventory = bench.source_inventory(source)
        assert inventory["architecture"] == "nemochonk" and inventory["routed_bank_count"] == 2
        assert inventory["routed_layers"] == [3, 37] and inventory["named_tensor_count"] == 4
        assert inventory["actual_routed_payload_bytes"] == sum(raw.nbytes for raw, _ in names.values())
        assert inventory["actual_nonrouted_tensor_payload_bytes"] == (2 * 4 + 1 * 1 * 16) * 4
        assert inventory["actual_gguf_file_bytes"] == path.stat().st_size
        assert inventory["header_alignment_padding_bytes"] == path.stat().st_size - inventory["actual_tensor_payload_bytes"]
        assert inventory["file_remainder_including_header_padding_bytes"] != inventory["actual_nonrouted_tensor_payload_bytes"]
        with pytest.raises(ValueError, match="NemoChonk"):
            bench.validate_nano_source(source, inventory)
    projection = {"source_decoded": {"payload_bytes": 100}, "int4_group64": {"payload_bytes": 80},
                  "hybrid": {"ordinary_payload_bytes": 50, "payload_bytes": 40}}
    arithmetic = bench.extrapolate_layer({"up": projection, "down": projection}, inventory)
    assert arithmetic["fixed_nonrouted_tensor_payload_bytes"] == 96
    assert arithmetic["estimates"]["selected_scale_packed_hybrid"]["observed_pair_payload_bytes"] == 80
    assert arithmetic["estimates"]["selected_scale_packed_hybrid"]["estimated_text_weight_payload_bytes"] == 80 * 896 + 96
    assert arithmetic["original_header_alignment_padding_bytes_separate"] == inventory["header_alignment_padding_bytes"]


@pytest.mark.parametrize("name,projection", [("blk.3.ffn_up_exps.weight", "up"), ("blk.37.ffn_down_exps.weight", "down")])
def test_actual_tiny_gguf_streamed_int4_oriented_and_indexed_proof(name, projection, tiny_gguf, monitor, tmp_path, monkeypatch):
    path, names = tiny_gguf
    monkeypatch.setattr(bench.nano, "decode_bank", lambda *_: pytest.fail("GGUF benchmark must not decode a full bank"))
    with GGUFSource(path) as source:
        original_raw = source._raw_rows
        read_intervals = []

        def spy(info, expert, start, stop):
            assert stop - start <= 2
            read_intervals.append((expert, start, stop))
            return original_raw(info, expert, start, stop)

        monkeypatch.setattr(source, "_raw_rows", spy)
        result = bench.benchmark_projection(source, name, [2, 0], bench.PROJECTIONS[projection][1], tmp_path / "projection",
                                             monitor, rank=2, group_size=2, row_chunk=2, batches=(1, 3), warmup=0, repeats=1)
    raw, qtype = names[name]
    selected = raw[[2, 0]]
    assert result["source_tensor"]["quant_type"] == qtype.name
    assert result["source_tensor"]["selected_bank_shape"] == [2, 4, 256]
    assert result["source_tensor"]["expert_ids"] == [2, 0] and read_intervals
    assert set(idx for idx, _, _ in read_intervals) == {2, 0}
    assert result["source_tensor"]["selected_raw_bytes"] == selected.nbytes
    assert result["source_tensor"]["selected_raw_sha256"] == hashlib.sha256(selected.tobytes()).hexdigest()
    assert result["source_decoded"]["weight_relative_sse"] == result["source_decoded"]["projection_relative_sse"] == 0
    int4, hybrid = result["int4_group64"], result["hybrid"]
    assert int4["roundtrip_exact"] and int4["payload_bytes"] > 0 and int4["weight_relative_sse"] >= 0
    assert int4["serialized_bytes"] == sum(int4["serialized_files_bytes"].values())
    assert hybrid["roundtrip_exact"] and hybrid["payload_bytes"] == hybrid["scale_encoding_proof"]["packed_payload_bytes"]
    assert hybrid["quality_equivalence"]["same_reconstructed_fp32_weight_bits"]
    assert hybrid["quality_equivalence"]["reference_projection_bits_equal"]
    oracle = hybrid["quality_equivalence"]["decoded_gguf_oracle"]
    assert oracle["original_weight_relative_sse"] == oracle["packed_weight_relative_sse"]
    assert oracle["original_projection_relative_sse"] == oracle["packed_projection_relative_sse"]
    assert result["speed_comparisons"]["reference"]["1"]["int4_over_hybrid_speedup"] > 0
    assert result["explicit_memory_components"]["dense_decoded_bank_bytes_avoided"] == 2 * 4 * 256 * 4


def test_strict_native_matched_paths_and_no_gain_fallback(tiny_gguf, monitor, tmp_path):
    path, _ = tiny_gguf
    calls = []

    class Int4:
        def apply(self, codec, x, *, fallback):
            assert fallback is False
            calls.append("int4")
            return F.linear(x, codec.dequantize(x.dtype))

    class Lookup:
        supports_indexed_scales = True

        def apply(self, codec, idx, x, *, fallback):
            assert fallback is False
            calls.append("ordinary")
            return codec.apply(idx, x)

        def apply_indexed(self, codec, idx, x, *, fallback):
            assert fallback is False
            calls.append("indexed")
            return codec.apply(idx, x)

    native = (Int4(), Lookup())
    with GGUFSource(path) as source:
        result = bench.benchmark_projection(source, "blk.3.ffn_up_exps.weight", [0, 1], bench.PROJECTIONS["up"][1],
                                             tmp_path / "native", monitor, rank=2, group_size=2, row_chunk=2,
                                             native=native, batches=(1, 3), warmup=0, repeats=1)
        fallback = bench.benchmark_projection(source, "one_group", [0], bench.PROJECTIONS["down"][1],
                                               tmp_path / "fallback", monitor, rank=1, group_size=1, row_chunk=1,
                                               native=native, batches=(1,), warmup=0, repeats=1)
    hybrid = result["hybrid"]
    assert hybrid["representation"] == "indexed_scale" and hybrid["native_selected_path"] == "direct_indexed"
    assert "indexed" in calls and "ordinary" in calls and "int4" in calls
    assert result["int4_group64"]["native"]["threads"] == 1 and hybrid["native"]["threads"] == 1
    assert hybrid["native"]["indexed_direct_parity"]["vs_original_bits_equal"]
    assert result["speed_comparisons"]["native"]["1"]["selected_hybrid_path"] == "direct_indexed"
    assert result["speed_comparisons"]["native"]["1"]["int4_over_hybrid_speedup"] > 0
    assert fallback["hybrid"]["representation"] == "ordinary_no_index_saving"
    assert fallback["hybrid"]["payload_bytes"] == fallback["hybrid"]["ordinary_payload_bytes"]
    assert fallback["hybrid"]["native_selected_path"] == "ordinary_no_index_saving"
    assert fallback["speed_comparisons"]["native"]["1"]["selected_hybrid_path"] == "ordinary_no_index_saving"


def test_cli_explicit_complete_path_no_network_and_resource_preflight(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "test.json"
    model = tmp_path / "complete.gguf"
    assert bench.main(["--gguf", str(model), "--out", str(output)]) == 0
    assert calls[-1].gguf == model
    for args in ([], ["--gguf", str(model) + ".part"], ["--gguf", str(model), "--download"],
                 ["--gguf", str(model), "--out", str(tmp_path / "outside.json")]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--gguf", str(model), "--out", str(output)])
    assert len(calls) == 1


def test_start_resource_gate_before_any_gguf_open(monkeypatch):
    monkeypatch.setattr(bench.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(bench.torch, "set_num_interop_threads", lambda *_: None)
    monkeypatch.setattr(bench.nano.base, "free_ram_bytes", lambda: int(1.9 * 2**30))
    monkeypatch.setattr(bench, "GGUFSource", lambda *_: pytest.fail("insufficient memory must reject before source open"))
    with pytest.raises(bench.nano.StreamedResourceError, match="2 GiB"):
        bench.run(SimpleNamespace())


def test_noncanonical_routed_layer_name_rejected_in_inventory():
    info = SimpleNamespace(name="blk.03.ffn_up_exps.weight", gguf_shape=(768, 4096, 512),
                           bank_shape=bench.EXPECTED_FULL_SHAPES["up"], quant_type="IQ3_S",
                           payload_bytes=1, row_bytes=1, row_supported=True)
    source = SimpleNamespace(tensor_infos=lambda: (info,))
    with pytest.raises(ValueError, match="noncanonical NemoChonk routed layer name"):
        bench.source_inventory(source)


def test_global_routed_pair_validation_includes_unselected_layers():
    layers = [*range(27), 37]
    rows = [{"tensor_name": bench.tensor_name(layer, projection), "layer": layer, "projection": projection,
             "bank_shape": list(bench.EXPECTED_FULL_SHAPES[projection]), "row_supported": True}
            for layer in layers for projection in bench.PROJECTIONS]
    infos = {item["tensor_name"]: SimpleNamespace(bank_shape=tuple(item["bank_shape"]), row_supported=True)
             for item in rows}
    source = SimpleNamespace(architecture="nemochonk", tensor_info=infos.__getitem__)
    inventory = {"routed_bank_count": 56, "routed_layers": layers, "routed_banks": rows}
    bench.validate_nano_source(source, inventory)
    # Keep the old 56-total/28-layer summary and selected layers intact, but
    # duplicate an unselected layer's down projection in place of its up bank.
    bad = [dict(item) for item in rows]
    index = next(i for i, item in enumerate(bad) if item["layer"] == 0 and item["projection"] == "up")
    bad[index].update(tensor_name=bench.tensor_name(0, "down"), projection="down",
                      bank_shape=list(bench.EXPECTED_FULL_SHAPES["down"]))
    with pytest.raises(ValueError, match="duplicate NemoChonk routed layer projection"):
        bench.validate_nano_source(source, {**inventory, "routed_banks": bad})
    missing = [item for i, item in enumerate(rows) if i != index]
    with pytest.raises(ValueError, match="one up/down projection pair"):
        bench.validate_nano_source(source, {**inventory, "routed_banks": missing})
