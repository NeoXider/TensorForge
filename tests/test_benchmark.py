"""Lightweight tests: fake codec, no checkpoint download, no GPU."""
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks import benchmark_linear as bl  # noqa: E402
from benchmarks import benchmark_real as br  # noqa: E402


# ------------------------------------------------------------------ fake codec
class FakePacked:
    def __init__(self, w):
        self.w = w.clone()
        self.nbytes = (w.numel() + 1) // 2 + w.shape[-1] * 4

    def dequantize(self, dtype=torch.float32):
        return self.w.to(dtype)

    def to(self, device):
        return self

    def save(self, path):
        Path(path).write_bytes(b"x" * self.nbytes)


class FakeShared:
    def __init__(self, w, rank):
        self.w = w.clone()
        self.rank = rank
        self.nbytes = w.numel() // 4 + 1024

    def expert_weight(self, idx, dtype=torch.float32):
        return self.w[idx].to(dtype)

    def apply(self, idx, x):
        return F.linear(x, self.w[idx])

    def to(self, device):
        return self

    def save(self, path):
        Path(path).write_bytes(b"y" * self.nbytes)


def fake_pack(w, group_size=64):
    return FakePacked(w)


def fake_factorize(w, rank=128, group_size=4, quantize=True, quant_group_size=64):
    if w.dim() == 2:
        w = w[None]
    return FakeShared(w, rank)


class FakeExperts(torch.nn.Module):
    def __init__(self, e=3, inter=8, hidden=6):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.gate_up_proj = torch.nn.Parameter(torch.randn(e, 2 * inter, hidden, generator=g) * 0.2)
        self.down_proj = torch.nn.Parameter(torch.randn(e, hidden, inter, generator=g) * 0.2)
        self.act_fn = F.silu

    def forward(self, hidden, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden)
        mask = F.one_hot(top_k_index, num_classes=self.gate_up_proj.shape[0]).permute(2, 1, 0)
        for e in range(self.gate_up_proj.shape[0]):
            pos, tok = torch.where(mask[e])
            if tok.numel() == 0:
                continue
            gate, up = F.linear(hidden[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(gate) * up, self.down_proj[e]) * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, cur)
        return final


def routed(e=3, n=7, hidden=6):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, hidden, generator=g)
    idx = torch.randint(0, e, (n, 2), generator=g)
    w = torch.softmax(torch.randn(n, 2, generator=g), dim=-1)
    return x, idx, w


# ---------------------------------------------------------------------- texts
def test_sentences_multilingual_unique_short():
    langs = {l for l, _ in br.SENTENCES}
    assert len(langs) >= 6
    texts = [t for _, t in br.SENTENCES]
    assert len(set(texts)) == len(texts)
    assert all(20 < len(t) < 160 for t in texts)


def test_pinned_revision_and_caps():
    assert re.fullmatch(r"[0-9a-f]{40}", br.PINNED_REVISION)
    assert br.MAX_DOWNLOAD_BYTES <= 450 * 1024 * 1024
    src = Path(br.__file__).read_text(encoding="utf-8")
    assert "trust_remote_code=False" in src
    assert "--approve-load" in src


def test_check_repo_rejects_bad_revision_and_oversize():
    with pytest.raises(ValueError):
        br.check_repo(br.MODEL_ID, "main", info_fn=lambda r, rev: (0, {"config.json"}))
    big = lambda r, rev: (br.MAX_DOWNLOAD_BYTES + 1,
                          {"config.json", "tokenizer.json", "model.safetensors"})
    with pytest.raises(ValueError):
        br.check_repo(br.MODEL_ID, br.PINNED_REVISION, info_fn=big)
    ok = lambda r, rev: (1000, {"config.json", "tokenizer.json", "model.safetensors"})
    assert br.check_repo(br.MODEL_ID, br.PINNED_REVISION, info_fn=ok)["total_bytes"] == 1000


def test_validate_config_flags_mismatch():
    class C:
        num_hidden_layers, num_local_experts = 10, 8
        hidden_size, intermediate_size, vocab_size = 384, 768, 32000
    assert br.validate_config(C()) == []
    C.hidden_size = 999
    assert br.validate_config(C())


# ------------------------------------------------------------------- adapters
@pytest.mark.parametrize("mode,kw", [
    ("identity", {}),
    ("int4", {"pack_int4_fn": fake_pack}),
    ("shared", {"factorize_fn": fake_factorize}),
])
def test_compact_experts_equivalence(mode, kw):
    orig = FakeExperts()
    x, idx, w = routed()
    ref = orig(x, idx, w)
    comp = br.build_compact(orig, mode, "cpu", rank=4, **kw)
    got = comp(x, idx, w)
    assert torch.allclose(ref, got, atol=1e-6), (ref - got).abs().max()
    if mode != "identity":
        assert br.compact_bytes(comp) > 0


def test_compact_int4_only_touches_hit_experts():
    orig = FakeExperts()
    comp = br.build_compact(orig, "int4", "cpu", pack_int4_fn=fake_pack)
    seen = []
    orig_deq = comp.packed_gate[1].dequantize

    def spy(dtype=torch.float32):
        seen.append(1)
        return orig_deq(dtype)
    comp.packed_gate[1].dequantize = spy
    x, idx, w = routed()
    idx[:, :] = 0  # only expert 0 routed
    comp(x, idx, w)
    assert seen == []


# --------------------------------------------------------------------- metrics
def test_compute_quality_known_values():
    ids = [torch.tensor([[1, 2, 3]])]
    t = torch.zeros(1, 3, 10)
    t[0, :, 2] = 10.0  # teacher always predicts token 2
    s_same = t.clone()
    q = br.compute_quality([s_same], [t], ids)
    assert q["n_tokens"] == 2
    assert q["top1_teacher_agreement"] == 1.0
    assert q["kl_teacher_mean"] == pytest.approx(0.0, abs=1e-6)
    # uniform student: NLL = ln(10), top1 differs where teacher argmax=2
    s_uni = torch.zeros(1, 3, 10)
    q2 = br.compute_quality([s_uni], [t], ids)
    assert q2["nll"] == pytest.approx(2.302585, abs=1e-5)
    assert q2["perplexity"] == pytest.approx(10.0, rel=1e-4)
    assert q2["top1_teacher_agreement"] == 0.0


def test_median_time_and_serialized_bytes():
    med, times = br.median_time(lambda: None, warmup=1, repeats=3)
    assert med >= 0 and len(times) == 3
    n, m = br.serialized_bytes([FakePacked(torch.ones(2, 2))])
    assert n > 0 and m == "core_save_safetensors"
    n2, m2 = br.serialized_bytes([object()])  # no .save -> unavailable, not estimated
    assert n2 is None and "unavailable" in m2


def test_model_byte_accounting_dedupes_tied():
    shared = torch.nn.Parameter(torch.ones(4, 4))

    class FakeCfg(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = FakeExperts()
            self.a = shared
            self.b = shared  # tied: same Parameter object counted once
    m = FakeCfg()
    acct = br.model_byte_accounting(m, [m.experts])
    assert acct["nonexpert_param_bytes"] == 4 * 4 * 4  # tied counted once
    assert acct["full_param_bytes"] == acct["expert_param_bytes"] + acct["nonexpert_param_bytes"]


def test_ram_guard_under_threshold():
    # free_ram_bytes returns int or None; just ensure sane type (no GPU/model touched)
    v = br.free_ram_bytes()
    assert v is None or v > 0


# ----------------------------------------------------------------------- linear
def test_linear_evaluate_modes_with_fake_codec():
    g = torch.Generator().manual_seed(3)
    gu = torch.randn(3, 16, 6, generator=g) * 0.2
    dn = torch.randn(3, 6, 8, generator=g) * 0.2
    x, idx, w = bl.routed_tokens(16, 6, 3, topk=2, seed=4)
    for kind in ("fp32", "int4", "shared"):
        e = bl.evaluate_mode(kind, gu, dn, F.silu, x, idx, w, rank=4,
                             pack_fn=fake_pack, factorize_fn=fake_factorize,
                             warmup=0, repeats=1)
        assert e["codec_nbytes"] > 0
        assert e["timing_routed_tokens"]["median_s"] >= 0
        if kind == "fp32":
            assert e["routed_mlp_vs_fp32"]["mse"] == pytest.approx(0.0, abs=1e-12)
            assert e["compression_ratio_vs_fp32"] == 1.0
        else:
            assert e["routed_mlp_vs_fp32"]["mse"] < 1e-10  # fake codec is lossless
            # tiny fake tensors: fixed fake overhead can exceed payload; check consistency only
            assert e["compression_ratio_vs_fp32"] == pytest.approx(e["fp32_bytes"] / e["codec_nbytes"])
