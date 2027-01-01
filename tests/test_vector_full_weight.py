from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_vector_full_weight as bench
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.vector_codebook import VectorCodebook


class NumberTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [int(v) for v in text.split()]


def rows(parts, width, origin):
    return [" ".join(str(origin + p * 10000 + i) for i in range(width)) for p in range(parts)]


def test_corpus_uses_prior_calibration_and_new_validation_positions(monkeypatch, tmp_path):
    train = rows(8, 1600, 0)
    validation = rows(4, 1700, 100000)
    calls = []

    def read(split, cache):
        assert cache == tmp_path and split in ("train", "validation")
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    tokenizer = NumberTokenizer()
    calibration, windows, metadata = bench.load_corpus(tokenizer, tmp_path)
    assert calls == ["train", "validation"]
    assert calibration.token_sha256 == bench.wiki.windows_from_rows(train, tokenizer, "train").token_sha256
    assert calibration.input_tokens == 8192 and metadata["prediction_targets"] == 1024
    assert metadata["window_indices"] == [(p, offset) for p in range(4) for offset in (1284, 1412)]
    assert windows[0][0, 0] == 101284 and windows[1][0, 0] == 101412
    previous = bench.extended._partition_windows(validation, tokenizer, 4, 1027, 129, 128, 2)
    old = {int(t) for group in previous for window in group for t in window.flatten()}
    new = {int(t) for window in windows for t in window.flatten()}
    assert old.isdisjoint(new)
    assert len(metadata["window_ids_sha256"]) == 64


class FixtureExperts(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(9)
        self.gate_up_proj = nn.Parameter(torch.randn(2, 6, 4, generator=g))
        self.down_proj = nn.Parameter(torch.randn(2, 4, 3, generator=g))
        self.act_fn = F.silu


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=True)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(11, 4)
        self.lm_head = nn.Linear(4, 11, bias=True)
        self.lm_head.weight = self.model.embed_tokens.weight
        layer = nn.Module()
        layer.attention = nn.Linear(4, 4)
        layer.norm = nn.LayerNorm(4)
        layer.block_sparse_moe = nn.Module()
        layer.block_sparse_moe.gate = nn.Linear(4, 2)
        layer.block_sparse_moe.experts = FixtureExperts()
        self.model.layers = nn.ModuleList([layer])


def capture_fixture():
    g = torch.Generator().manual_seed(15)
    return SimpleNamespace(inputs=lambda: ([torch.randn(12, 4, generator=g) for _ in range(2)],
                                           [torch.randn(12, 3, generator=g) for _ in range(2)]))


@pytest.mark.parametrize("name, block_size", [
    ("full_int4", None),
    ("nonexpert_int4_vq1x4", 4),
    ("nonexpert_int4_hybrid_base_first_vq1x8", 8),
    ("nonexpert_int4_hybrid_base_first_vq1x4", 4),
    (bench.D16_MODE, 16),
])
def test_codec_dispatch_and_actual_weight_bytes(name, block_size):
    original = FixtureExperts()
    compact = bench.build_variant(name, original, capture_fixture())
    objects = bench.vector.codec_objects(compact)
    if block_size is None:
        assert compact.mode == "int4" and len(objects) == 4
    elif "hybrid" in name:
        assert all(isinstance(obj, QuantizedCorrection) and obj.base.block_size == block_size for obj in objects)
        assert all(obj.order == "base-first" and obj.correction.rank == 128 for obj in objects)
        assert all(obj.base.codebook_size == 256 and obj.base.stages == 1 for obj in objects)
    else:
        assert all(isinstance(obj, VectorCodebook) and obj.block_size == block_size for obj in objects)
    elements = sum(p.numel() for p in original.parameters())
    accounting = bench.vector.encoded_accounting([compact], elements)
    assert accounting["expert_payload_bytes_independent"] == sum(obj.nbytes for obj in objects)
    assert accounting["expert_serialized_bytes"] >= accounting["expert_payload_bytes_independent"]
    if name == bench.D16_MODE:
        settings = bench.mode_settings(name)
        assert settings["block_size"] == 16 and settings["ideal_index_bits_per_weight"] == 0.5
        assert settings["calibration"] == "official train only, after packing nonexperts"
        with pytest.raises(ValueError, match="calibration"):
            bench.build_variant(name, original)


def test_fixed_nonexpert_objects_and_complete_weight_accounting():
    model = FixtureModel()
    slot = model.model.layers[0].block_sparse_moe
    originals = [slot.experts]
    raw = bench.full.nonexpert_accounting(model, originals)
    experts = bench.vector.raw_expert_accounting(originals)
    original_total = bench.complete_payload(model, originals, None, raw["weight_storage_bytes"],
                                            experts["expert_payload_bytes_independent"])
    assert original_total == raw["weight_storage_bytes"] + experts["expert_payload_bytes_independent"]
    identity = bench.build_variant("identity_custom", slot.experts)
    slot.experts = identity
    assert bench.complete_payload(model, originals, [identity], raw["weight_storage_bytes"],
                                  experts["expert_payload_bytes_independent"]) == original_total
    slot.experts = originals[0]
    policy = bench.full.pack_nonexperts(model, min_elements=1, group_size=3, head_chunk_rows=2)
    assert policy["actual_tied_embedding_and_head"] and slot.experts is originals[0]
    fixed = bench.full.nonexpert_accounting(model, originals)
    serialized = bench.full.serialize_nonexperts(model, originals)
    assert serialized >= fixed["weight_storage_bytes"] and fixed["packed_weight_bytes"] > 0
    state = bench.nonexpert_snapshot(model, originals)
    compact = bench.build_variant("full_int4", originals[0])
    slot.experts = compact
    expert = bench.vector.encoded_accounting([compact], experts["original_elements"])
    assert bench.complete_payload(model, originals, [compact], fixed["weight_storage_bytes"],
                                  expert["expert_payload_bytes_independent"]) == (
        fixed["weight_storage_bytes"] + expert["expert_payload_bytes_independent"])
    bench.verify_nonexperts(model, originals, fixed, state)
    table = model.model.embed_tokens.encoded
    codes = table.codes
    table.codes = codes.clone()
    with pytest.raises(RuntimeError, match="objects or content"):
        bench.verify_nonexperts(model, originals, fixed, state)
    table.codes = codes
    bench.verify_nonexperts(model, originals, fixed, state)
    with torch.no_grad():
        slot.gate.weight.add_(1)
    with pytest.raises(RuntimeError, match="objects or content"):
        bench.verify_nonexperts(model, originals, fixed, state)


def test_quality_identity_and_cli_guards(monkeypatch, tmp_path):
    quality = dict(n_tokens=1024, nll=2.0, perplexity=7.39, top1_teacher_agreement=1.0,
                   kl_teacher_mean=0.0, max_abs_logit_difference=0.0)
    bench.validate_quality("identity_custom", quality)
    with pytest.raises(RuntimeError, match="identity"):
        bench.validate_quality("identity_custom", {**quality, "max_abs_logit_difference": float("nan")})
    with pytest.raises(RuntimeError, match="identity"):
        bench.validate_quality("identity_custom", {**quality, "max_abs_logit_difference": 0.01})
    with pytest.raises(RuntimeError, match="targets"):
        bench.validate_quality("fp32", {**quality, "n_tokens": 512})
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda *_: pytest.fail("invalid CLI must not load model"))
    existing = tmp_path / "results" / "existing.json"
    existing.parent.mkdir()
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(existing)])
    with pytest.raises(SystemExit):
        bench.main(["--out", str(tmp_path / "outside.json")])
    with pytest.raises(SystemExit):
        bench.main(["--download"])


def test_resource_gate_and_outer_failure_leave_no_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 4 * 2**30)
    with pytest.raises(RuntimeError, match="5 GiB"):
        bench.check_resources()
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 6 * 2**30)
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 * 2**30))
    with pytest.raises(RuntimeError, match="2 GiB"):
        bench.check_resources()
    monkeypatch.setattr(bench, "ROOT", tmp_path)

    def refused(_args):
        raise RuntimeError("pinned checkpoint unavailable")

    monkeypatch.setattr(bench, "run", refused)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--out", str(output)]) == 2
    assert "pinned checkpoint unavailable" in capsys.readouterr().err
    assert not output.exists()
