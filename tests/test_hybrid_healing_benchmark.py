"""Synthetic-only fixed-byte hybrid QAT benchmark tests."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_hybrid_healing as bench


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


def test_disjoint_corpus_fixed_train_order_and_fresh_validation(monkeypatch, tmp_path):
    train, validation = rows(8, 1600), rows(4, 2100, 100000)
    calls = []

    def read(split, cache):
        assert cache == tmp_path
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    calibration, updates, windows, train_meta, validation_meta = bench.load_corpus(Tokenizer(), tmp_path)
    assert calls == ["train", "validation"]
    assert calibration.input_tokens == 8192 and len(updates) == 128
    assert train_meta["input_tokens"] == 4096 and train_meta["prediction_targets"] == 128 * 31
    assert train_meta["window_indices"] == [(part, at) for at in range(1024, 1536, 32) for part in range(8)]
    assert [window[0, 0].item() for window in updates[:8]] == [10000 * part + 1024 for part in range(8)]
    assert set(int(token) for window in calibration.windows for token in window.flatten()).isdisjoint(
        int(token) for window in updates for token in window.flatten())
    assert validation_meta["prediction_targets"] == 1024 and len(windows) == 8
    assert validation_meta["window_indices"] == [(part, at) for part in range(4) for at in (1798, 1926)]
    previous = bench.feedback.select_corpus(train, validation, Tokenizer())
    assert previous[2]["window_indices"][-1][1] + 128 == 1797
    assert previous[2]["window_ids_sha256"] != validation_meta["window_ids_sha256"]
    assert calibration.token_sha256 == previous[0].token_sha256
    repeated = bench.select_corpus(train, validation, Tokenizer())
    assert repeated[3]["window_ids_sha256"] == train_meta["window_ids_sha256"]
    assert repeated[4]["window_ids_sha256"] == validation_meta["window_ids_sha256"]


def test_oriented_corpus_disjoint_256_schedule_and_exact_128_prefix():
    train, validation = rows(8, 2100), rows(4, 2600, 100000)
    legacy = bench.select_corpus(train, validation, Tokenizer())
    short = bench.select_corpus(train, validation, Tokenizer(), orientation_study=True)
    long = bench.select_corpus(train, validation, Tokenizer(), train_steps=256, orientation_study=True)
    calibration, updates, windows, train_meta, validation_meta = long
    assert calibration.token_sha256 == legacy[0].token_sha256 == short[0].token_sha256
    assert len(updates) == 256 and train_meta["input_tokens"] == 8192
    assert train_meta["prediction_targets"] == 256 * 31
    assert train_meta["window_indices"] == [(part, at) for at in range(1024, 2048, 32) for part in range(8)]
    assert train_meta["prefix_128_window_ids_sha256"] == legacy[3]["window_ids_sha256"] == short[3]["window_ids_sha256"]
    assert all(torch.equal(x, y) for x, y in zip(updates[:128], legacy[1], strict=True))
    assert all(torch.equal(x, y) for x, y in zip(updates[:128], short[1], strict=True))
    assert train_meta["window_ids_sha256"] != legacy[3]["window_ids_sha256"]
    assert validation_meta["window_indices"] == [(part, at) for part in range(4) for at in (2312, 2440)]
    assert validation_meta["prediction_targets"] == 1024 and len(windows) == 8
    prior = bench.oriented.select_corpus(train, validation, Tokenizer())
    assert prior[2]["window_indices"][-1][1] + 128 == 2311
    assert {int(t) for window in prior[1] for t in window.flatten()}.isdisjoint(int(t) for window in windows for t in window.flatten())
    assert {int(t) for window in calibration.windows for t in window.flatten()}.isdisjoint(int(t) for window in updates for t in window.flatten())
    with pytest.raises(ValueError, match="orientation"):
        bench.select_corpus(train, validation, Tokenizer(), train_steps=256)


def test_pinned_oriented_hash_verification():
    calibration = SimpleNamespace(token_sha256=bench.extended.CALIBRATION_SHA256)
    updates = {"window_ids_sha256": bench.EXTENDED_UPDATE_SHA256, "prefix_128_window_ids_sha256": bench.extended.UPDATE_SHA256}
    validation = {"window_ids_sha256": bench.ORIENTED_VALIDATION_SHA256}
    bench.verify_corpus_hashes(calibration, updates, validation, train_steps=256, orientation_study=True)
    with pytest.raises(ValueError, match="prefix"):
        bench.verify_corpus_hashes(calibration, {**updates, "prefix_128_window_ids_sha256": "wrong"}, validation,
                                   train_steps=256, orientation_study=True)
    with pytest.raises(ValueError, match="token hashes"):
        bench.verify_corpus_hashes(calibration, {**updates, "window_ids_sha256": "wrong"}, validation,
                                   train_steps=256, orientation_study=True)
    with pytest.raises(ValueError, match="validation"):
        bench.verify_corpus_hashes(calibration, updates, {"window_ids_sha256": "wrong"},
                                   train_steps=256, orientation_study=True)


class SourceExperts(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(2, 12, 8, generator=rng) * 0.3)
        self.down_proj = nn.Parameter(torch.randn(2, 8, 6, generator=rng) * 0.3)
        self.act_fn = F.silu

    def forward(self, hidden, routes, weights):
        return bench.base.CompactExperts(self.act_fn, "identity", gate_up=self.gate_up_proj,
                                         down=self.down_proj)(hidden, routes, weights)


class FixtureModel(nn.Module):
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
        layer.block_sparse_moe.experts = SourceExperts()
        self.model.layers = nn.ModuleList([layer])

    def forward(self, input_ids, use_cache=False):
        layer = self.model.layers[0]
        hidden = self.model.embed_tokens(input_ids).reshape(-1, 8)
        hidden = layer.norm(hidden + layer.attention(hidden))
        router = layer.block_sparse_moe.gate(hidden)
        values, routes = router.topk(2, dim=-1)
        weights = values.softmax(dim=-1)
        hidden = hidden + layer.block_sparse_moe.experts(hidden, routes, weights)
        logits = self.lm_head(hidden).reshape(*input_ids.shape, -1)
        return SimpleNamespace(logits=logits)


def capture():
    rng = torch.Generator().manual_seed(12)
    data = ([torch.randn(12, 8, generator=rng) for _ in range(2)],
            [torch.randn(12, 6, generator=rng) for _ in range(2)])
    return SimpleNamespace(inputs=lambda: data)


@pytest.mark.parametrize("initial_mode", ["ordinary", "oriented", "extreme-twostage"])
def test_actual_tiny_qat_frozen_nonexpert_identity_and_export_parity(monkeypatch, initial_mode):
    # The model is entirely synthetic. It still exercises the actual packed
    # nonexpert/FP16 dictionary/factor STE path and shifted teacher KL.
    torch.manual_seed(8)
    model = FixtureModel().eval().requires_grad_(False)
    slot = model.model.layers[0].block_sparse_moe
    originals = [slot.experts]
    updates = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 5, 6, 1]])]
    teacher = bench.healing.teacher_logits(model, updates)
    bench.full.pack_nonexperts(model, min_elements=1, group_size=4, head_chunk_rows=2)
    nonexperts = bench.full.nonexpert_accounting(model, originals)
    nonexpert_serialized = bench.full.serialize_nonexperts(model, originals)
    snapshot = bench.previous.nonexpert_snapshot(model, originals)
    raw_elements = sum(p.numel() for p in originals[0].parameters())
    if initial_mode == "ordinary":
        compact, _ = bench.feedback.build_variant(bench.feedback.D16_MODE, originals[0], capture())
    else:
        mode = "oriented_vq8_vq16" if initial_mode == "oriented" else "oriented_vq64x2_sg256"
        compact, records = bench.oriented.build_variant(mode, originals[0], capture())
        assert [record["orientation"] for record in records] == ["output", "input"]
        assert bench._geometry(compact.basis_gate)[0] == "output" and bench._geometry(compact.basis_down)[0] == "input"
        if initial_mode == "extreme-twostage":
            for codec, record in zip((compact.basis_gate, compact.basis_down), records, strict=True):
                assert codec.base.block_size == 64 and codec.base.scale_group_size == 256 and codec.base.stages == 2
                assert record["ideal_index_bits_per_weight"] == 0.25
    initial = [compact]

    def account(compact):
        expert = bench.vector.encoded_accounting(compact, raw_elements)
        whole = bench.previous.complete_payload(model, originals, compact, nonexperts["weight_storage_bytes"],
                                               expert["expert_payload_bytes_independent"])
        return {**expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
                "nonexpert_serialized_weight_files_bytes": nonexpert_serialized,
                "nonexpert_content_sha256": snapshot[1], "full_model_payload_bytes": whole,
                "full_model_weight_files_bytes": nonexpert_serialized + expert["expert_serialized_bytes"]}

    slot.experts = compact
    initial_account = account(initial)
    if initial_mode == "oriented":
        receipt = {"selected_expert_payload_bytes": initial_account["expert_payload_bytes_independent"],
                   "full_model_payload_bytes": initial_account["full_model_payload_bytes"],
                   "code_indices_sha256": bench.code_index_sha256(initial), "nonexpert_content_sha256": snapshot[1],
                   "expert_serialized_bytes": initial_account["expert_serialized_bytes"],
                   "nonexpert_serialized_weight_files_bytes": initial_account["nonexpert_serialized_weight_files_bytes"],
                   "full_model_weight_files_bytes": initial_account["full_model_weight_files_bytes"]}
        assert bench.verify_allocation_refit(receipt, model, originals, initial, nonexperts, snapshot)["matched_receipt"]
        assert bench.verify_allocation_serialization(receipt, initial_account, nonexpert_serialized)["matched_serialized_bytes"]
        with pytest.raises(RuntimeError, match="differs from allocation receipt"):
            bench.verify_allocation_refit({**receipt, "code_indices_sha256": "0" * 64}, model, originals, initial, nonexperts, snapshot)
        with pytest.raises(RuntimeError, match="serialized bytes differ"):
            bench.verify_allocation_serialization({**receipt, "full_model_weight_files_bytes": 1}, initial_account, nonexpert_serialized)
    initial_logits = bench.healing.teacher_logits(model, updates[:1])[0]
    trainables = bench.build_trainable(initial)
    slot.experts = trainables[0]
    assert bench.previous.nonexpert_snapshot(model, trainables) == snapshot
    groups, frozen = bench.optimizer_groups(model, trainables)
    assert {group["name"]: group["lr"] for group in groups} == bench.LEARNING_RATES
    masters = [parameter for group in groups for parameter in group["params"]]
    original_masters = [parameter.detach().clone() for parameter in masters]
    assert frozen and all(not parameter.requires_grad for parameter in frozen)
    fake = bench.healing.teacher_logits(model, updates[:1])[0]
    assert bench.verify_logits(initial_logits, fake, "tiny initial")["passed"]
    exported = bench.export_trainable(trainables)
    slot.experts = exported[0]
    assert bench.verify_fixed_format(initial, exported)["same_code_indices"]
    assert bench.verify_logits(initial_logits, bench.healing.teacher_logits(model, updates[:1])[0], "tiny initial export")["passed"]
    slot.experts = trainables[0]
    monkeypatch.setattr(bench, "_resource_sample", lambda: (2**30, 2**30))
    progress = []
    training = bench.train_fixed(model, trainables, updates, teacher, expected_steps=2, probe_count=2, progress=progress.append)
    assert training["steps_completed"] == 2 and len(training["step_trace"]) == 2
    assert training["frozen_parameters_received_no_gradient"]
    assert all(group["tensors_receiving_gradients"] > 0 for group in training["optimizer_groups"].values())
    assert any(not torch.equal(p, before) for p, before in zip(masters, original_masters, strict=True))
    assert progress[-1]["steps_completed"] == 2
    assert bench.previous.nonexpert_snapshot(model, trainables) == snapshot
    fake = bench.healing.teacher_logits(model, updates[:1])[0]
    exported = bench.export_trainable(trainables)
    slot.experts = exported[0]
    assert bench.verify_fixed_format(initial, exported)["same_code_indices"]
    assert bench.verify_logits(fake, bench.healing.teacher_logits(model, updates[:1])[0], "tiny final export")["passed"]
    bench.previous.verify_nonexperts(model, originals, nonexperts, snapshot)
    assert bench.verify_size_parity(initial_account, account(exported))["matched_payload_and_serialized_bytes"]
    assert all(parameter.grad is None for parameter in frozen)


def test_optimizer_rejects_unexpected_master_and_geometry_mutation():
    original = SourceExperts()
    compact, _ = bench.feedback.build_variant(bench.feedback.D16_MODE, original, capture())
    trainables = bench.build_trainable([compact])
    wrapper = nn.ModuleList(trainables)
    bench.optimizer_groups(wrapper, trainables)
    wrapper.extra = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="only distinct"):
        bench.optimizer_groups(wrapper, trainables)
    exported = bench.export_trainable(trainables)
    exported[0].basis_gate.base.codes.view(-1)[0] ^= 1
    with pytest.raises(RuntimeError, match="code indices"):
        bench.verify_fixed_format([compact], exported)
    with pytest.raises(RuntimeError, match="beyond"):
        bench.verify_logits(torch.zeros(1, 1, 2), torch.ones(1, 1, 2), "mismatch")


def test_cli_initial_modes_resource_guards_and_no_overwrite(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--initial", "ordinary", "--out", str(output)]) == 0
    assert calls[-1].initial == "ordinary" and calls[-1].train_device == "cpu" and calls[-1].train_steps == 128
    assert bench.main(["--out", str(output)]) == 0 and calls[-1].initial == "feedback-r0"
    assert bench.main(["--train-device", "cuda", "--out", str(output)]) == 0 and calls[-1].train_device == "cuda"
    assert bench.main(["--initial", "oriented-vq8-vq16", "--train-steps", "256", "--out", str(output)]) == 0
    assert calls[-1].initial == "oriented-vq8-vq16" and calls[-1].train_steps == 256
    for initial, mode in bench.EXTREME_INITIAL_MODES.items():
        assert bench.main(["--initial", initial, "--train-steps", "256", "--stream-teacher", "--out", str(output)]) == 0
        assert calls[-1].initial == initial and calls[-1].train_steps == 256 and calls[-1].stream_teacher
        assert bench.initial_mode_settings(initial) == bench.oriented.mode_settings(mode)
    allocation = tmp_path / "allocation.json"
    allocation.write_text("{}", encoding="utf-8")
    assert bench.main(["--initial", "adaptive", "--allocation-report", str(allocation),
                       "--train-steps", "256", "--out", str(output)]) == 0
    assert calls[-1].allocation_report == allocation
    with pytest.raises(SystemExit):
        bench.main(["--train-device", "other", "--out", str(output)])
    for args in (["--initial", "other"], ["--steps", "1"], ["--download"], ["--out", str(tmp_path / "outside.json")],
                 ["--train-steps", "256"], ["--initial", "adaptive"], ["--allocation-report", str(allocation)],
                 ["--initial", "adaptive", "--allocation-report", str(tmp_path / "missing.json")]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(output)])
    monkeypatch.setattr(bench.base, "rss_bytes", lambda: bench.TRAINING_RSS_LIMIT + 1)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 2**30)
    with pytest.raises(RuntimeError, match="RSS safety cap"):
        bench._resource_sample()
    monkeypatch.setattr(bench.base, "rss_bytes", lambda: 2**30)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: bench.TRAINING_FREE_MIN - 1)
    with pytest.raises(RuntimeError, match="below 1 GiB"):
        bench._resource_sample()
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        bench._resource_sample()


def allocation_fixture():
    modes = list(bench.oriented.ORIENTED_MODES)
    layers = [modes[i % len(modes)] for i in range(10)]
    estimate = bench.allocation_nano_estimate(layers)
    nonexpert = "b" * 64
    return {"schema": 1, "model": {"id": bench.base.MODEL_ID, "revision": bench.base.PINNED_REVISION},
            "completed": True, "failures": [],
            "configs": {
                "uniform_oriented_vq8_vq16": {"expert_payload_bytes_independent": 1000, "full_model_payload_bytes": 2000,
                                               "nonexpert_payload_bytes": 1000, "nonexpert_serialized_weight_files_bytes": 1050,
                                               "expert_serialized_bytes": 1100, "full_model_weight_files_bytes": 2150,
                                               "selected_d8_units": 10, "nonexpert_content_sha256": nonexpert},
                "adaptive_oriented": {"expert_payload_bytes_independent": 900, "full_model_payload_bytes": 1900,
                                      "nonexpert_payload_bytes": 1000, "nonexpert_serialized_weight_files_bytes": 1050,
                                      "expert_serialized_bytes": 980, "full_model_weight_files_bytes": 2030,
                                      "selected_d8_units": estimate["d8_projection_units"], "code_indices_sha256": "a" * 64,
                                      "nonexpert_content_sha256": nonexpert},
            },
            "selected_allocation": {"layer_modes": layers,
                                    "expert_budget_bytes": 1000, "selected_expert_payload_bytes": 900,
                                    "d8_unit_budget": 10, "selected_d8_units": estimate["d8_projection_units"],
                                    "nano_arithmetic_estimate": estimate,
                                    "full_model_payload_bytes": 1900, "code_indices_sha256": "a" * 64,
                                    "nonexpert_content_sha256": nonexpert, "selected_score": 0.3,
                                    "selection_method": "fixed train local KL", "local_path": "private"}}


def test_allocation_receipt_pinned_layers_measured_bytes_and_hashes(tmp_path):
    report = allocation_fixture()
    raw = json.dumps(report).encode()
    path = tmp_path / "selection.json"
    path.write_bytes(raw)
    loaded = bench.load_allocation_report(path)
    assert loaded["report_sha256"] == hashlib.sha256(raw).hexdigest()
    assert loaded["layer_modes"] == report["selected_allocation"]["layer_modes"]
    assert loaded["selected_expert_payload_bytes"] == 900 and loaded["full_model_payload_bytes"] == 1900
    assert loaded["expert_serialized_bytes"] == 980 and loaded["nonexpert_serialized_weight_files_bytes"] == 1050
    assert loaded["full_model_weight_files_bytes"] == 2030
    assert loaded["d8_unit_budget"] == 10 and loaded["selected_d8_units"] == report["selected_allocation"]["selected_d8_units"]
    assert loaded["nano_arithmetic_estimate"] == report["selected_allocation"]["nano_arithmetic_estimate"]
    assert loaded["code_indices_sha256"] == "a" * 64 and loaded["nonexpert_content_sha256"] == "b" * 64
    assert "private" not in str(loaded) and str(path) not in str(loaded)
    settings = bench.initial_mode_settings("adaptive", loaded)
    assert settings["layer_modes"] == loaded["layer_modes"]
    assert set(settings["mode_settings"]) <= set(bench.oriented.ORIENTED_MODES)


@pytest.mark.parametrize("mutation", [
    lambda r: r["model"].update(revision="wrong"),
    lambda r: r.update(completed=False),
    lambda r: r.update(failures=["error"]),
    lambda r: r["selected_allocation"].update(layer_modes=["oriented_vq8_vq16"]),
    lambda r: r["selected_allocation"]["layer_modes"].__setitem__(0, "unknown"),
    lambda r: r["selected_allocation"].update(expert_budget_bytes=850),
    lambda r: r["configs"]["adaptive_oriented"].update(full_model_payload_bytes=5),
    lambda r: r["selected_allocation"].update(code_indices_sha256="bad"),
    lambda r: r["selected_allocation"].update(nonexpert_content_sha256="c" * 64),
    lambda r: r["configs"]["adaptive_oriented"].update(code_indices_sha256="c" * 64),
    lambda r: r["selected_allocation"].update(d8_unit_budget=11),
    lambda r: r["selected_allocation"].update(selected_d8_units=0),
    lambda r: r["configs"]["uniform_oriented_vq8_vq16"].update(selected_d8_units=9),
    lambda r: r["configs"]["adaptive_oriented"].update(selected_d8_units=0),
    lambda r: r["selected_allocation"]["nano_arithmetic_estimate"].update(within_uniform_nano_size_estimate=False),
    lambda r: r["selected_allocation"]["nano_arithmetic_estimate"].update(exact_text_byte_numerator=1),
    lambda r: r["configs"]["adaptive_oriented"].update(expert_serialized_bytes=5),
    lambda r: r["configs"]["adaptive_oriented"].update(full_model_weight_files_bytes=1),
    lambda r: r["configs"]["uniform_oriented_vq8_vq16"].update(nonexpert_serialized_weight_files_bytes=1060,
                                                               full_model_weight_files_bytes=2160),
])
def test_rejects_malformed_adaptive_receipts(tmp_path, mutation):
    report = allocation_fixture()
    mutation(report)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        bench.load_allocation_report(path)


def test_rejects_recomputed_over_budget_d8_plan(tmp_path):
    report = allocation_fixture()
    selected = report["selected_allocation"]
    selected["layer_modes"] = ["oriented_vq8_vq8"] * 10
    selected["selected_d8_units"] = 20
    selected["nano_arithmetic_estimate"] = bench.allocation_nano_estimate(selected["layer_modes"])
    report["configs"]["adaptive_oriented"]["selected_d8_units"] = 20
    path = tmp_path / "over-budget.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="D8 projection units"):
        bench.load_allocation_report(path)


def test_cuda_preflight_guards_without_gpu_allocation(monkeypatch):
    device, info = bench.preflight_train_device("cpu")
    assert device == torch.device("cpu") and info == {"device": "cpu"}
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA-enabled"):
        bench.preflight_train_device("cuda")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(bench.torch.cuda, "mem_get_info", lambda _: (5 * 2**30, 24 * 2**30))
    with pytest.raises(RuntimeError, match="6 GiB"):
        bench.preflight_train_device("cuda")
    monkeypatch.setattr(bench.torch.cuda, "mem_get_info", lambda _: (8 * 2**30, 24 * 2**30))
    monkeypatch.setattr(bench.torch.cuda, "get_device_name", lambda _: "Synthetic CUDA device")
    device, info = bench.preflight_train_device("cuda")
    assert device == torch.device("cuda:0") and info["free_cuda_bytes"] == 8 * 2**30


def test_device_migration_helper_copies_digest_not_old_object_ids():
    model = FixtureModel().eval().requires_grad_(False)
    slot = model.model.layers[0].block_sparse_moe
    original = slot.experts
    bench.full.pack_nonexperts(model, min_elements=1, group_size=4, head_chunk_rows=2)
    source = bench.previous.nonexpert_snapshot(model, [original])
    compact, _ = bench.feedback.build_variant(bench.feedback.D16_MODE, original, capture())
    trainables = bench.build_trainable([compact])
    slot.experts = trainables[0]
    result = bench.migrate_training_model(model, trainables, torch.device("cpu"), source[1])
    assert result[1] == source[1]
    assert all(tensor.device.type == "cpu" for tensor in (*model.parameters(), *model.buffers()))
    with torch.no_grad():
        slot.gate.weight.add_(1)
    with pytest.raises(RuntimeError, match="content changed"):
        bench.migrate_training_model(model, trainables, torch.device("cpu"), source[1])


def test_streamed_teacher_exact_fp32_order_bytes_metadata_and_cleanup(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "_resource_sample", lambda: (2**30, 2**30))
    model = FixtureModel().eval().requires_grad_(False)
    updates = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 5, 6, 1]])]
    resident = bench.healing.teacher_logits(model, updates)
    expected = bench.resident_teacher_metadata(resident)
    with bench.stream_teacher_updates(model, updates, parent_directory=tmp_path) as cached:
        assert len(cached) == 2
        for index in (1, 0, -1, 0):
            target = cached[index]
            assert target.dtype == torch.float32 and torch.equal(target, resident[index])
        with pytest.raises(IndexError):
            cached[2]
        with pytest.raises(TypeError):
            cached[:1]
        actual = cached.metadata()
        assert actual["logical_target_bytes"] == expected["logical_target_bytes"]
        assert actual["ordered_target_content_sha256"] == expected["ordered_target_content_sha256"]
        assert actual["cached_file_bytes"] == sum(path.stat().st_size for path in cached._directory.iterdir())
        assert actual["cached_file_bytes"] > actual["logical_target_bytes"]
        assert actual["training_target_file_io_included_in_timing"] and actual["target_count"] == 2
        assert str(cached._directory) not in str(actual)
    assert not list(tmp_path.iterdir())


def test_streamed_teacher_hash_tamper_and_capture_failure_clean_owned_temp(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "_resource_sample", lambda: (2**30, 2**30))
    model = FixtureModel().eval().requires_grad_(False)
    updates = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 5, 6, 1]])]
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        with bench.stream_teacher_updates(model, updates, parent_directory=tmp_path) as cached:
            path = cached._path(1)
            with path.open("r+b") as handle:
                handle.seek(-1, 2)
                original = handle.read(1)
                handle.seek(-1, 2)
                handle.write(bytes([original[0] ^ 1]))
            cached[1]
    assert not list(tmp_path.iterdir())
    original_teacher = bench.healing.teacher_logits
    calls = []

    def malformed(model, windows):
        calls.append(1)
        targets = original_teacher(model, windows)
        if len(calls) == 2:
            targets[0] = targets[0].bfloat16()
        return targets

    monkeypatch.setattr(bench.healing, "teacher_logits", malformed)
    with pytest.raises(ValueError, match="finite FP32"):
        with bench.stream_teacher_updates(model, updates, parent_directory=tmp_path):
            pytest.fail("must reject malformed teacher before yielding cache")
    assert len(calls) == 2 and not list(tmp_path.iterdir())


def test_lazy_teacher_training_uses_one_index_at_a_time_and_matches_resident(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "_resource_sample", lambda: (2**30, 2**30))
    torch.manual_seed(17)
    model = FixtureModel().eval().requires_grad_(False)
    slot = model.model.layers[0].block_sparse_moe
    original = slot.experts
    updates = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 5, 6, 1]])]
    resident = bench.healing.teacher_logits(model, updates)
    with bench.stream_teacher_updates(model, updates, parent_directory=tmp_path) as cached:
        bench.full.pack_nonexperts(model, min_elements=1, group_size=4, head_chunk_rows=2)
        compact, _ = bench.feedback.build_variant(bench.feedback.D16_MODE, original, capture())
        initial = [compact]

        def train(teacher):
            trainables = bench.build_trainable(initial)
            slot.experts = trainables[0]
            training = bench.train_fixed(model, trainables, updates, teacher, expected_steps=2, probe_count=2)
            return training, bench.export_trainable(trainables)

        baseline, baseline_export = train(resident)
        requested = []

        class IndexedOnly:
            def __len__(self):
                return len(cached)

            def __getitem__(self, index):
                requested.append(index)
                return cached[index]

            def __iter__(self):
                pytest.fail("lazy teacher must not be iterated or eagerly materialized")

        streamed, streamed_export = train(IndexedOnly())
        assert requested == [0, 1, 0, 1, 0, 1]  # before probe, updates, after probe
        assert streamed["step_trace"] == baseline["step_trace"]
        assert streamed["initial_train_probe_kl"] == baseline["initial_train_probe_kl"]
        assert streamed["final_train_probe_kl"] == baseline["final_train_probe_kl"]
        for left, right in zip(bench.hybrid_banks(baseline_export), bench.hybrid_banks(streamed_export), strict=True):
            tensors_a = list(bench.vector._codec_tensors(left))
            tensors_b = list(bench.vector._codec_tensors(right))
            assert len(tensors_a) == len(tensors_b)
            assert all(torch.equal(a, b) for a, b in zip(tensors_a, tensors_b, strict=True))
    assert not list(tmp_path.iterdir())


def test_stream_teacher_cli_opt_in_and_overwrite_guard(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    target = tmp_path / "results" / "test.json"
    assert bench.main(["--initial", "ordinary", "--stream-teacher", "--out", str(target)]) == 0
    assert calls[-1].stream_teacher and calls[-1].train_device == "cpu"
    assert bench.main(["--stream-teacher", "--train-device", "cuda", "--out", str(target)]) == 0
    assert calls[-1].stream_teacher and calls[-1].train_device == "cuda"
    assert bench.main(["--out", str(target)]) == 0 and not calls[-1].stream_teacher
    target.parent.mkdir()
    target.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--stream-teacher", "--out", str(target)])
    assert len(calls) == 3
