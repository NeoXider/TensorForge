"""Synthetic-only fixed-byte hybrid QAT benchmark tests."""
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


def test_actual_tiny_qat_frozen_nonexpert_identity_and_export_parity(monkeypatch):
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
    ordinary, _ = bench.feedback.build_variant(bench.feedback.D16_MODE, originals[0], capture())
    initial = [ordinary]

    def account(compact):
        expert = bench.vector.encoded_accounting(compact, raw_elements)
        whole = bench.previous.complete_payload(model, originals, compact, nonexperts["weight_storage_bytes"],
                                               expert["expert_payload_bytes_independent"])
        return {**expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
                "nonexpert_serialized_weight_files_bytes": nonexpert_serialized,
                "nonexpert_content_sha256": snapshot[1], "full_model_payload_bytes": whole,
                "full_model_weight_files_bytes": nonexpert_serialized + expert["expert_serialized_bytes"]}

    slot.experts = ordinary
    initial_account = account(initial)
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
    assert calls[-1].initial == "ordinary" and calls[-1].train_device == "cpu"
    assert bench.main(["--out", str(output)]) == 0 and calls[-1].initial == "feedback-r0"
    assert bench.main(["--train-device", "cuda", "--out", str(output)]) == 0 and calls[-1].train_device == "cuda"
    with pytest.raises(SystemExit):
        bench.main(["--train-device", "other", "--out", str(output)])
    for args in (["--initial", "other"], ["--steps", "1"], ["--download"], ["--out", str(tmp_path / "outside.json")]):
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
