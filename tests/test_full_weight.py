"""Synthetic nonexpert replacement and full-weight accounting checks."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from benchmarks import benchmark_full_weight as full
from tensorforge.codec import pack_int4
from tensorforge.embedding import PackedInt4Embedding, PackedInt4OutputHead


class FixtureLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        self.attention.q = nn.Linear(8, 8, bias=True)
        self.attention.k = nn.Linear(8, 8, bias=False)
        self.attention.k.weight = self.attention.q.weight
        self.norm = nn.LayerNorm(8)
        self.small = nn.Linear(1, 1)
        self.block_sparse_moe = nn.Module()
        self.block_sparse_moe.gate = nn.Linear(8, 4)
        self.block_sparse_moe.experts = nn.Module()
        self.block_sparse_moe.experts.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8))
        self.block_sparse_moe.experts.down_proj = nn.Parameter(torch.randn(4, 8, 6))


class FixtureModel(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=tied)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(11, 8)
        self.model.layers = nn.ModuleList([FixtureLayer()])
        self.lm_head = nn.Linear(8, 11, bias=True)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight


@pytest.mark.parametrize("tied", [True, False])
def test_nonexpert_policy_preserves_router_norm_bias_and_actual_aliases(tied):
    torch.manual_seed(7)
    model = FixtureModel(tied)
    layer = model.model.layers[0]
    original_experts = layer.block_sparse_moe.experts
    gate = layer.block_sparse_moe.gate
    raws = (
        gate.weight, gate.bias, layer.norm.weight, layer.norm.bias, layer.small.weight, layer.small.bias,
        layer.attention.q.bias, model.lm_head.bias,
    )
    expected_raw = full.unique_storage_nbytes(raws)
    expected_bias = layer.attention.q.bias.detach().clone()
    expected_head_bias = model.lm_head.bias.detach().clone()
    expect_tables = [model.model.embed_tokens.weight, layer.attention.q.weight]
    if not tied:
        expect_tables.append(model.lm_head.weight)
    expected_packed = sum(pack_int4(w, 3).nbytes for w in expect_tables)
    prior = full.nonexpert_accounting(model, [original_experts])
    policy = full.pack_nonexperts(model, min_elements=4, group_size=3, head_chunk_rows=7)
    assert policy["actual_tied_embedding_and_head"] is tied
    assert policy["encoded_weight_tables"] == 2 + int(not tied)
    assert isinstance(model.model.embed_tokens, PackedInt4Embedding)
    assert isinstance(model.lm_head, PackedInt4OutputHead)
    assert model.model.embed_tokens.encoded is model.lm_head.encoded if tied else model.model.embed_tokens.encoded is not model.lm_head.encoded
    assert layer.attention.q.encoded is layer.attention.k.encoded
    assert layer.block_sparse_moe.experts is original_experts
    assert layer.block_sparse_moe.gate is gate and gate.weight is raws[0]
    assert layer.norm.weight is raws[2] and layer.small.weight is raws[4]
    torch.testing.assert_close(layer.attention.q.bias, expected_bias, rtol=0, atol=0)
    torch.testing.assert_close(model.lm_head.bias, expected_head_bias, rtol=0, atol=0)
    accounting = full.nonexpert_accounting(model, [original_experts])
    assert accounting["weight_storage_bytes"] < prior["weight_storage_bytes"]
    assert accounting["raw_weight_bytes"] == expected_raw
    assert accounting["raw_weight_bytes_by_dtype"] == {"torch.float32": expected_raw}
    assert accounting["packed_weight_bytes"] == expected_packed
    assert accounting["weight_storage_bytes"] == expected_raw + expected_packed
    assert full.serialize_nonexperts(model, [original_experts]) >= accounting["weight_storage_bytes"]
    metrics = full.total_payload(accounting, full.original_expert_bytes([original_experts]))
    assert metrics["full_model_payload_bytes"] == accounting["weight_storage_bytes"] + metrics["expert_payload_bytes"]


def test_inconsistent_config_alias_fails_before_replace():
    model = FixtureModel(tied=True)
    original_embedding = model.model.embed_tokens
    model.config.tie_word_embeddings = False
    with pytest.raises(ValueError, match="actual storage alias"):
        full.pack_nonexperts(model)
    assert model.model.embed_tokens is original_embedding


def test_holdout_is_disjoint_and_budgets_are_hard_ceilings():
    full.validate_disjoint()
    def codec(n, residual):
        return SimpleNamespace(nbytes=n, residual_bytes=residual, residuals=(None, object()))
    compacts = [SimpleNamespace(basis_gate=codec(12, 2), basis_down=codec(16, 3))]
    assert full.budget_summary(compacts, [(12, 17)]) == {
        "actual_expert_bytes": 28, "unused_expert_bytes": 1, "ceiling_expert_bytes": 29,
        "private_residual_bytes": 5, "corrected_experts": 2,
    }
    with pytest.raises(RuntimeError, match="budget"):
        full.budget_summary(compacts, [(11, 17)])


def test_cli_refuses_unapproved_full_weight_load():
    with pytest.raises(SystemExit) as exc:
        full.main([])
    assert exc.value.code == 2


@pytest.mark.parametrize("decode, reason", [
    ({"tokens_per_s": 10.0}, None),
    ({"error": "RuntimeError: cache unavailable"}, "RuntimeError: cache unavailable"),
    ({"tokens_per_s": 0}, "missing or invalid throughput"),
])
def test_timing_records_decode_failure(monkeypatch, decode, reason):
    timing = {"forward_prefill": {"tokens_per_s": 15.0}, "decode_4steps": decode}
    monkeypatch.setattr(full.base, "time_forward_decode", lambda *_: timing)
    report = {"failures": []}
    actual = full._measure_timing(report, "full_int4", None, None, SimpleNamespace(warmup=1, repeats=1))
    assert actual == timing
    assert report["failures"] == ([] if reason is None else [f"full_int4 decode_4steps: {reason}"])
