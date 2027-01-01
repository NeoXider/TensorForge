"""Synthetic-only full-weight mixed-orientation benchmark contracts."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_hybrid_healing as prior_qat
from benchmarks import benchmark_oriented_full_weight as bench
from tensorforge import output_basis, quantized_correction


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [int(word) for word in text.split()]


def rows(parts, width, offset=0):
    return [" ".join(str(offset + part * 10000 + index) for index in range(width))
            for part in range(parts)]


def test_fresh_orientation_validation_positions_hash_and_train_only_access(monkeypatch, tmp_path):
    train, validation = rows(8, 1600), rows(4, 2400, 100000)
    calls = []

    def read(split, cache):
        assert cache == tmp_path
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    calibration, windows, metadata = bench.load_corpus(Tokenizer(), tmp_path)
    prior = prior_qat.select_corpus(train, validation, Tokenizer())
    assert calls == ["train", "validation"]
    assert calibration.token_sha256 == prior[0].token_sha256 and calibration.input_tokens == 8192
    assert metadata["prediction_targets"] == 1024 and len(windows) == 8
    assert metadata["window_indices"] == [(part, at) for part in range(4) for at in (2055, 2183)]
    assert metadata["window_ids_sha256"] != prior[4]["window_ids_sha256"]
    for part in range(4):
        assert windows[part * 2][0, 0].item() == 100000 + 10000 * part + 2055
        assert prior[4]["window_indices"][part * 2 + 1][1] + 128 == 2054
        assert windows[part * 2][0, -1].item() == windows[part * 2 + 1][0, 0].item()
    assert bench.select_corpus(train, validation, Tokenizer())[2]["window_ids_sha256"] == metadata["window_ids_sha256"]


def test_cli_modes_fixed_controls_and_output_paths(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--out", str(output)]) == 0
    assert calls[-1].modes == list(bench.MODES)
    assert bench.select_modes("oriented_vq8_vq16") == [*bench.REQUIRED_MODES, "oriented_vq8_vq16"]
    assert bench.select_modes("oriented_vq8_vq8,oriented_vq16_vq16") == [
        *bench.REQUIRED_MODES, "oriented_vq16_vq16", "oriented_vq8_vq8"]
    assert not set(bench.EXTREME_ORIENTED_MODES).intersection(bench.MODES)
    assert not set(bench.EXTREME_ORIENTED_MODES).intersection(bench.nano_arithmetic()["estimates"])
    assert bench.select_modes("oriented_vq64x2_sg256,oriented_vq32_sg256") == [
        *bench.REQUIRED_MODES, "oriented_vq32_sg256", "oriented_vq64x2_sg256"]
    for args in (["--modes", "oriented_vq8_vq16,oriented_vq8_vq16"], ["--modes", "invalid"],
                 ["--rank", "7"], ["--out", str(tmp_path / "outside.json")], ["--download"]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(output)])
    assert len(calls) == 1
    settings = bench.mode_settings("oriented_vq8_vq16")
    assert settings["gate_up_block_size"] == 8 and settings["down_block_size"] == 16
    assert settings["gate_up_correction_orientation"] == "output" and settings["down_correction_orientation"] == "input"
    assert settings["rank"] == 128 and settings["group_size"] == 4 and settings["ridge"] == 0.01


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(2, 12, 4, generator=rng) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(2, 4, 6, generator=rng) * 0.1)
        self.act_fn = F.silu


def capture():
    rng = torch.Generator().manual_seed(13)
    gate = [torch.randn(12, 4, generator=rng) for _ in range(2)]
    down = [torch.randn(12, 6, generator=rng) for _ in range(2)]
    return SimpleNamespace(inputs=lambda: (gate, down))


@pytest.mark.parametrize("name", bench.ALL_ORIENTED_MODES)
def test_actual_mixed_codec_roundtrip_routes_and_byte_accounting(name, tmp_path):
    original = Experts()
    compact, records = bench.build_variant(name, original, capture())
    gate, down = compact.basis_gate, compact.basis_down
    assert isinstance(gate, output_basis.OutputQuantizedCorrection)
    assert isinstance(down, quantized_correction.QuantizedCorrection)
    rate = bench.resolve_oriented_rate(name)
    assert gate.base.block_size == rate.gate_block
    assert down.base.block_size == rate.down_block
    for codec, record in zip((gate, down), records, strict=True):
        assert codec.base.scale_group_size == rate.scale_group_size and codec.base.stages == rate.stages
        if name in bench.EXTREME_ORIENTED_MODES:
            assert record["scale_group_size"] == 256 and record["stages"] == rate.stages
            assert record["ideal_index_bits_per_weight"] == 8 * rate.stages / codec.base.block_size
            with pytest.raises(RuntimeError, match="fixed fitting settings"):
                bench.projection_record(codec, torch.empty(codec.shape), orientation=record["orientation"],
                                        block_size=codec.base.block_size, projection=record["projection"])
        else:
            assert "scale_group_size" not in record and "stages" not in record
    assert records[0]["groups"][0]["basis_shape"] == [12, 8]
    assert records[0]["groups"][0]["coefficient_shape"] == [8, 4]
    assert records[1]["groups"][0]["basis_shape"] == [6, 6]
    assert records[1]["groups"][0]["coefficient_shape"] == [4, 6]
    assert records[0]["expert_ids"] == records[1]["expert_ids"] == [0, 1]
    assert gate.correction.rank == down.correction.rank == 128
    gate_path, down_path = tmp_path / "gate.safetensors", tmp_path / "down.safetensors"
    gate.save(gate_path)
    down.save(down_path)
    restored_gate = output_basis.OutputQuantizedCorrection.load(gate_path)
    restored_down = quantized_correction.QuantizedCorrection.load(down_path)
    restored = bench.final._make_compact(restored_gate, restored_down, original)
    dense = bench.base.CompactExperts(original.act_fn, "identity",
                                      gate_up=torch.stack([gate.expert_weight(i) for i in range(2)]),
                                      down=torch.stack([down.expert_weight(i) for i in range(2)]))
    x = torch.randn(4, 4)
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]])
    weights = torch.softmax(torch.randn(4, 2), dim=-1)
    torch.testing.assert_close(restored(x, routes, weights), compact(x, routes, weights), rtol=0, atol=0)
    torch.testing.assert_close(restored(x, routes, weights), dense(x, routes, weights), rtol=3e-4, atol=3e-5)
    elements = sum(parameter.numel() for parameter in original.parameters())
    byte_account = bench.vector.encoded_accounting([compact], elements)
    assert byte_account["expert_payload_bytes_independent"] == sum(record["expert_payload_bytes"] for record in records)
    assert byte_account["expert_serialized_bytes"] == gate_path.stat().st_size + down_path.stat().st_size
    summaries = bench.summarize_layouts([{"layer": 0, **record} for record in records], 2)
    assert summaries["complete"] and summaries["by_projection"]["gate_up"]["banks"] == 1
    assert summaries["by_projection"]["gate_up"]["expert_payload_bytes"] == gate.nbytes
    with pytest.raises(ValueError, match="train-only"):
        bench.build_variant(name, original)
    with pytest.raises(RuntimeError, match="orientation"):
        bench.projection_record(gate, original.gate_up_proj, orientation="input", block_size=gate.base.block_size, projection="gate_up")


@pytest.mark.parametrize("name,block,stages", [("oriented_vq32_sg256", 32, 1),
                                              ("oriented_vq64x2_sg256", 64, 2),
                                              ("oriented_vq64_sg256", 64, 1)])
def test_explicit_extreme_rate_settings(name, block, stages):
    settings = bench.mode_settings(name)
    assert settings["experimental_low_rate"] and settings["scale_group_size"] == 256
    assert settings["stages"] == stages
    for projection in ("gate_up", "down"):
        assert settings[f"{projection}_block_size"] == block
        assert settings[f"{projection}_index_bits_per_weight"] == 8 * stages / block
    assert settings["rank"] == 128 and settings["group_size"] == 4


def test_activation_domains_and_exact_fixed_fitting_arguments(monkeypatch):
    original = Experts()
    specimen = capture()
    gate_samples, down_samples = specimen.inputs()
    real_output = output_basis.fit_output_correction_streamed
    real_input = quantized_correction.fit_quantized_correction
    calls = []

    def output_fit(source, **kwargs):
        calls.append(("output", source.shape, kwargs))
        return real_output(source, **kwargs)

    def input_fit(matrix, **kwargs):
        calls.append(("input", tuple(matrix.shape), kwargs))
        return real_input(matrix, **kwargs)

    monkeypatch.setattr(output_basis, "fit_output_correction_streamed", output_fit)
    monkeypatch.setattr(quantized_correction, "fit_quantized_correction", input_fit)
    bench.build_variant("oriented_vq8_vq16", original, specimen)
    assert calls[0][0:2] == ("output", (2, 12, 4)) and calls[1][0:2] == ("input", (2, 4, 6))
    output_args, input_args = calls[0][2], calls[1][2]
    assert output_args["calibration"] is gate_samples and input_args["calibration"] is down_samples
    assert output_args["block_size"] == 8 and input_args["block_size"] == 16
    for kwargs in (output_args, input_args):
        assert kwargs["rank"] == 128 and kwargs["group_size"] == 4 and kwargs["quant_group_size"] == 64
        assert kwargs["codebook_size"] == 256 and kwargs["ridge"] == 0.01 and kwargs["seed"] == 0
    assert output_args["row_chunk"] == 128 and input_args["orthonormalize"]


def test_actual_comparisons_allow_unequal_bytes_and_check_nonexpert_identity():
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=True)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(11, 4)
            self.lm_head = nn.Linear(4, 11)
            self.lm_head.weight = self.model.embed_tokens.weight
            layer = nn.Module()
            layer.attention = nn.Linear(4, 4)
            layer.norm = nn.LayerNorm(4)
            layer.block_sparse_moe = nn.Module()
            layer.block_sparse_moe.gate = nn.Linear(4, 2)
            layer.block_sparse_moe.experts = Experts()
            self.model.layers = nn.ModuleList([layer])

    model = Fixture()
    slot = model.model.layers[0].block_sparse_moe
    original = slot.experts
    originals = [original]
    bench.full.pack_nonexperts(model, min_elements=1, group_size=4, head_chunk_rows=2)
    fixed = bench.full.nonexpert_accounting(model, originals)
    snapshot = bench.previous.nonexpert_snapshot(model, originals)
    configs = {}
    specimen = capture()
    for name in (bench.D16_MODE, "oriented_vq16_vq16", "oriented_vq8_vq16"):
        compact, records = bench.build_variant(name, original, specimen)
        assert len(records) == 2
        slot.experts = compact
        bench.previous.verify_nonexperts(model, originals, fixed, snapshot)
        expert = bench.vector.encoded_accounting([compact], sum(parameter.numel() for parameter in original.parameters()))
        payload = bench.previous.complete_payload(model, originals, [compact], fixed["weight_storage_bytes"],
                                                   expert["expert_payload_bytes_independent"])
        configs[name] = {**expert, "full_model_payload_bytes": payload,
                         "full_model_weight_files_bytes": 100 + expert["expert_serialized_bytes"],
                         "nonexpert_content_sha256": snapshot[1], "quality_vs_fp32_teacher":
                             {"nll": 2.0, "perplexity": 7.4, "kl_teacher_mean": 0.1, "top1_teacher_agreement": .8}}
    report = {"configs": configs, "size_comparisons_vs_input_vq16": {}, "failures": []}
    bench.record_size_comparisons(report)
    assert report["failures"] == []
    for name, pair in report["size_comparisons_vs_input_vq16"].items():
        expected = configs[name]["full_model_payload_bytes"] - configs[bench.D16_MODE]["full_model_payload_bytes"]
        assert pair["oriented_minus_baseline_bytes"]["full_model_payload_bytes"] == expected
        assert pair["same_or_smaller_full_payload"] == (expected <= 0)
    configs["oriented_vq16_vq16"]["nonexpert_content_sha256"] = "different"
    bad = {"configs": configs, "size_comparisons_vs_input_vq16": {}, "failures": []}
    bench.record_size_comparisons(bad)
    assert len(bad["failures"]) == 1


def test_nano_arithmetic_separate_fixed_geometry_estimate():
    result = bench.nano_arithmetic()
    assert "arithmetic" in result["scope"] and result["main_routed_groups"] == 896
    assert result["estimates"][bench.D16_MODE]["estimated_text_weight_bytes"] == 18_975_232_672
    assert result["estimates"]["oriented_vq16_vq16"]["estimated_text_weight_bytes"] == 15_933_706_912
    assert result["estimates"]["oriented_vq8_vq16"]["estimated_text_weight_bytes"] == 18_748_609_184
    assert result["estimates"]["oriented_vq16_vq8"]["estimated_text_weight_bytes"] == 18_748_609_184
    assert result["estimates"]["oriented_vq8_vq8"]["estimated_text_weight_bytes"] == 21_563_511_456
