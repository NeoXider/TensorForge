"""Synthetic-only full-weight feedback benchmark contract and codec integration."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_feedback_full_weight as bench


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


def test_fresh_feedback_offsets_train_hash_and_no_test_artifact(monkeypatch, tmp_path):
    train, validation = rows(8, 1024), rows(4, 1800, 100000)
    calls = []

    def read(split, cache):
        assert cache == tmp_path
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    calibration, windows, metadata = bench.load_corpus(Tokenizer(), tmp_path)
    prior = bench.previous.select_corpus(train, validation, Tokenizer())
    assert calls == ["train", "validation"]
    assert calibration.token_sha256 == prior[0].token_sha256 and calibration.input_tokens == 8192
    assert metadata["prediction_targets"] == 1024 and len(windows) == 8
    assert metadata["window_indices"] == [(part, at) for part in range(4) for at in (1541, 1669)]
    assert metadata["window_ids_sha256"] != prior[2]["window_ids_sha256"]
    for part in range(4):
        assert windows[part * 2][0, 0].item() == 100000 + 10000 * part + 1541
        assert prior[2]["window_indices"][part * 2 + 1][1] + 128 == 1540
        assert windows[part * 2][0, -1].item() == windows[part * 2 + 1][0, 0].item()
    assert bench.select_corpus(train, validation, Tokenizer())[2]["window_ids_sha256"] == metadata["window_ids_sha256"]


def test_cli_modes_fixed_controls_optional_matched_baseline_and_no_overwrite(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--out", str(output)]) == 0
    assert calls[-1].modes == list(bench.CORE_MODES)
    assert bench.select_modes("feedback_vq16_r1") == [*bench.REQUIRED_MODES, "feedback_vq16_r1"]
    assert bench.select_modes("feedback_vq8_r0") == [*bench.REQUIRED_MODES, bench.D8_MODE, "feedback_vq8_r0"]
    for args in (["--modes", "feedback_vq16_r1,feedback_vq16_r1"], ["--modes", "invalid"],
                 ["--rounds", "9"], ["--out", str(tmp_path / "outside.json")], ["--download"]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(output)])
    assert len(calls) == 1
    assert bench.mode_settings("feedback_vq16_r0")["alternating_rounds"] == 0
    assert bench.mode_settings("feedback_vq16_r1")["alternating_rounds"] == 1
    assert bench.mode_settings("feedback_vq16_r1")["block_size"] == 16
    assert bench.mode_settings("feedback_vq16_r1")["ideal_index_bits_per_weight"] == 0.5


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(2, 12, 8, generator=rng) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(2, 8, 6, generator=rng) * 0.1)
        self.act_fn = F.silu


def fixture_capture():
    rng = torch.Generator().manual_seed(13)
    gate = [torch.randn(12, 8, generator=rng) for _ in range(2)]
    down = [torch.randn(12, 6, generator=rng) for _ in range(2)]
    return SimpleNamespace(inputs=lambda: (gate, down))


def test_real_refined_dispatch_same_rate_actual_bytes_and_aggregate():
    original, capture = Experts(), fixture_capture()
    ordinary, none = bench.build_variant(bench.D16_MODE, original, capture)
    assert not none
    checkpointed = []
    feedback, initial = bench.build_variant("feedback_vq16_r0", original, capture, on_bank=checkpointed.append)
    refined, updated = bench.build_variant("feedback_vq16_r1", original, capture)
    assert checkpointed == initial
    assert [record["projection"] for record in updated] == ["gate_up", "down"]
    for a, b in zip(initial, updated, strict=True):
        assert a["attempted_updates"] == 0 and b["attempted_updates"] == 2
        assert b["accepted_updates"] <= 2 and b["final_objective"] <= b["initial_objective"]
        assert a["initial_objective"] == pytest.approx(b["initial_objective"], rel=1e-8, abs=1e-12)
    elements = sum(parameter.numel() for parameter in original.parameters())
    accounts = [bench.vector.encoded_accounting([item], elements) for item in (ordinary, feedback, refined)]
    assert len({account["expert_payload_bytes_independent"] for account in accounts}) == 1
    assert len({account["expert_serialized_bytes"] for account in accounts}) == 1
    records = {name: bench.summarize_banks([{"layer": 0, **record} for record in current], 2)
               for name, current in (("feedback_vq16_r0", initial), ("feedback_vq16_r1", updated))}
    assert records["feedback_vq16_r1"]["aggregate"]["attempted_updates"] == 4
    assert all(len(entry["by_projection"]) == 2 and entry["complete"] for entry in records.values())
    assert len(records["feedback_vq16_r1"]["by_round"]) == 4
    report = {"fit_diagnostics": records, "failures": []}
    bench.verify_initialization_parity(report)
    assert report["feedback_initialization_parity"]["matched_initial_objectives_bytes_and_ranks"]
    assert report["failures"] == []
    with pytest.raises(ValueError, match="train-only calibration"):
        bench.build_variant("feedback_vq16_r1", original)


def test_diagnostic_rejection_malformed_payload_or_objective():
    original, capture = Experts(), fixture_capture()
    compact, records = bench.build_variant("feedback_vq16_r1", original, capture)
    record = records[0]
    codec = compact.basis_gate
    benchmark_mode = bench.FEEDBACK_MODES["feedback_vq16_r1"]
    assert bench.validate_diagnostics(record, benchmark_mode, codec)["payload_bytes"] == codec.nbytes
    for mutation in (lambda r: r.update(payload_bytes=r["payload_bytes"] + 1),
                     lambda r: r.update(final_objective=r["initial_objective"] + 1),
                     lambda r: r.update(accepted_updates=99),
                     lambda r: r.update(objective_normalizer=float("nan")),
                     lambda r: r["steps"][0].update(before_objective=-1),
                     lambda r: r["steps"][0].update(round=0)):
        bad = deepcopy(record)
        mutation(bad)
        with pytest.raises(ValueError):
            bench.validate_diagnostics(bad, benchmark_mode, codec)


def test_fixed_nonexpert_accounting_and_matched_byte_failure():
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=True)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(11, 8)
            self.lm_head = nn.Linear(8, 11)
            self.lm_head.weight = self.model.embed_tokens.weight
            layer = nn.Module()
            layer.attention = nn.Linear(8, 8)
            layer.norm = nn.LayerNorm(8)
            layer.block_sparse_moe = nn.Module()
            layer.block_sparse_moe.gate = nn.Linear(8, 2)
            layer.block_sparse_moe.experts = Experts()
            self.model.layers = nn.ModuleList([layer])

    model = Fixture()
    original = model.model.layers[0].block_sparse_moe.experts
    originals = [original]
    bench.full.pack_nonexperts(model, min_elements=1, group_size=4, head_chunk_rows=2)
    fixed = bench.full.nonexpert_accounting(model, originals)
    snapshot = bench.previous.nonexpert_snapshot(model, originals)
    capture = fixture_capture()
    configs = {}
    for name in (bench.D16_MODE, "feedback_vq16_r0", "feedback_vq16_r1"):
        compact, _ = bench.build_variant(name, original, capture)
        slot = model.model.layers[0].block_sparse_moe
        slot.experts = compact
        bench.previous.verify_nonexperts(model, originals, fixed, snapshot)
        expert = bench.vector.encoded_accounting([compact], sum(parameter.numel() for parameter in original.parameters()))
        total = bench.previous.complete_payload(model, originals, [compact], fixed["weight_storage_bytes"],
                                               expert["expert_payload_bytes_independent"])
        configs[name] = {**expert, "nonexpert_payload_bytes": fixed["weight_storage_bytes"],
                         "nonexpert_serialized_weight_files_bytes": 100, "full_model_payload_bytes": total,
                         "full_model_weight_files_bytes": 100 + expert["expert_serialized_bytes"],
                         "nonexpert_content_sha256": snapshot[1], "quality_vs_fp32_teacher":
                             {"nll": 2.0, "perplexity": 7.4, "kl_teacher_mean": 0.1, "top1_teacher_agreement": .8}}
    report = {"configs": configs, "matched_feedback_pairs": {}, "failures": []}
    bench.record_matched_pairs(report)
    assert all(pair["passed"] for pair in report["matched_feedback_pairs"].values())
    assert report["failures"] == []
    configs["feedback_vq16_r1"]["expert_serialized_bytes"] += 1
    bad = {"configs": configs, "matched_feedback_pairs": {}, "failures": []}
    bench.record_matched_pairs(bad)
    assert not bad["matched_feedback_pairs"]["feedback_vq16_r1"]["passed"]
    assert len(bad["failures"]) == 1
    with torch.no_grad():
        model.model.layers[0].block_sparse_moe.gate.weight.add_(1)
    with pytest.raises(RuntimeError, match="objects or content"):
        bench.previous.verify_nonexperts(model, originals, fixed, snapshot)
