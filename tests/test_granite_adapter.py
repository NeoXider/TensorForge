"""Granite adapters on tiny deterministic CPU fixtures; never fetch weights."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.granite_adapter import (
    build_granite_compact,
    build_granite_encoded,
    extract_granite_experts,
    granite_expert_slots,
)
from tensorforge.codec import factorize_group
from tensorforge.quantized_correction import fit_quantized_correction
from tensorforge.vector_codebook import pack_vector_codebook


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


class FixtureExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 4
        self.hidden_dim = 8
        self.intermediate_dim = 12
        rng = torch.Generator(device="cpu").manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(4, 24, 8, generator=rng) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(4, 8, 12, generator=rng) * 0.1)
        self.act_fn = F.silu


@pytest.fixture
def routes():
    rng = torch.Generator(device="cpu").manual_seed(11)
    states = torch.randn(5, 8, generator=rng)
    # Include repeated routes, a padding sentinel (4) and expert 3 unused.
    indices = torch.tensor([[2, 0], [1, 2], [4, 1], [0, 0], [2, 1]], dtype=torch.long)
    weights = torch.softmax(torch.randn(5, 2, generator=rng), dim=-1)
    return states, indices, weights


def oracle(states, indices, weights, gate_for, down_for, num_experts):
    rows = []
    for token, state in enumerate(states):
        combined = torch.zeros_like(state)
        for slot, expert in enumerate(indices[token].tolist()):
            if expert == num_experts:
                continue
            gate, up = F.linear(state, gate_for(expert)).chunk(2)
            output = F.linear(F.silu(gate) * up, down_for(expert))
            combined = combined + weights[token, slot] * output
        rows.append(combined)
    return torch.stack(rows)


def fit_fixture_codec(mode, weights):
    if mode == "shared":
        return factorize_group(weights, rank=3, group_size=2, quant_group_size=4)
    options = dict(block_size=3, scale_group_size=5, codebook_size=8, stages=1,
                   seed=11, sample_size=64, iterations=2, chunk_size=32)
    if mode == "vector":
        return pack_vector_codebook(weights, **options)
    return fit_quantized_correction(weights, rank=3, group_size=2, quant_group_size=4,
                                    order=mode, **options)


@pytest.mark.parametrize("mode", ["identity", "int4", "shared"])
def test_routes_against_dense_oracle(mode, routes):
    original = FixtureExperts()
    fixture = extract_granite_experts(original)
    compact = build_granite_compact(original, mode, rank=4, group_size=2, quant_group_size=4)
    x, idx, w = routes
    if mode == "identity":
        gate_for, down_for = fixture.gate_up.__getitem__, fixture.down.__getitem__
        assert compact.nbytes == fixture.nbytes
    elif mode == "int4":
        gate_for = lambda i: compact.gate_up[i].dequantize()
        down_for = lambda i: compact.down[i].dequantize()
        assert 0 < compact.nbytes < fixture.nbytes
    else:
        gate_for, down_for = compact.gate_up.expert_weight, compact.down.expert_weight
        assert 0 < compact.nbytes < fixture.nbytes
    expected = oracle(x, idx, w, gate_for, down_for, 4)
    assert bool(compact.storage_objects) == (mode != "identity")
    assert set(compact.parameters()).isdisjoint(original.parameters())
    assert torch.allclose(compact(x, idx, w), expected, atol=1e-6, rtol=2e-5)
    assert torch.equal(compact(x, torch.full_like(idx, 4), w), torch.zeros_like(x))
    assert compact(x[:0], idx[:0], w[:0]).shape == (0, 8)


@pytest.mark.parametrize("mode", ["shared", "vector", "base-first", "factor-first"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefitted_codecs_route_selected_experts_and_preserve_dtype(mode, dtype, routes, monkeypatch):
    original = FixtureExperts().to(dtype=dtype)
    weights = extract_granite_experts(original)
    gate = fit_fixture_codec(mode, weights.gate_up)
    down = fit_fixture_codec(mode, weights.down)
    compact = build_granite_encoded(original, gate, down)
    assert compact.gate_up is gate and compact.down is down
    assert compact.storage_objects[0] is gate and compact.storage_objects[1] is down
    assert compact.nbytes == gate.nbytes + down.nbytes and compact.original_nbytes == weights.nbytes
    assert set(compact.parameters()).isdisjoint(original.parameters())
    x, idx, w = routes
    x = x.to(dtype=dtype)
    expected = oracle(x, idx, w, lambda i: gate.expert_weight(i, dtype),
                      lambda i: down.expert_weight(i, dtype), 4)
    # The direct adapter must call each codec's selected apply rather than
    # materializing complete expert weights to execute.
    monkeypatch.setattr(type(gate), "expert_weight", lambda *_: pytest.fail("must use selected apply"))
    actual = compact(x, idx, w)
    assert actual.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
    else:
        torch.testing.assert_close(actual, expected, atol=7e-4, rtol=0.06)
    torch.testing.assert_close(compact(x, torch.full_like(idx, 4), w), torch.zeros_like(x), rtol=0, atol=0)
    assert compact(x[:0], idx[:0], w[:0]).shape == (0, 8)


def test_prefitted_banks_validate_shape_device_and_type():
    original = FixtureExperts()
    weights = extract_granite_experts(original)
    gate = fit_fixture_codec("shared", weights.gate_up)
    down = fit_fixture_codec("vector", weights.down)
    compact = build_granite_encoded(original, gate, down)
    assert compact.gate_up is gate and compact.down is down
    with pytest.raises(ValueError, match="shape"):
        build_granite_encoded(original, down, gate)
    with pytest.raises(TypeError, match="SharedBasis"):
        build_granite_encoded(original, object(), down)
    with pytest.raises(ValueError, match="device"):
        build_granite_encoded(original, gate, down, device="meta")
    # The constructed SharedBasis itself historically permits mixed group
    # devices. Reject this before attaching, without touching a real GPU.
    mixed_group = replace(gate.groups[0], basis=gate.groups[0].basis.to("meta"))
    mixed = replace(gate, groups=(mixed_group, *gate.groups[1:]))
    with pytest.raises(ValueError, match="device"):
        build_granite_encoded(original, mixed, down)
    original.act_fn = None
    with pytest.raises(TypeError, match="activation"):
        build_granite_encoded(original, gate, down)


def test_full_rank_shared_fp16_factor_accuracy(routes):
    original = FixtureExperts()
    compact = build_granite_compact(original, "shared", rank=128, quantize=False, group_size=2)
    x, idx, w = routes
    identity = build_granite_compact(original, "identity")
    assert torch.allclose(compact(x, idx, w), identity(x, idx, w), atol=2e-4, rtol=1e-2)


def test_reject_legacy_shapes_and_invalid_routing(routes):
    original = FixtureExperts()
    with pytest.raises(TypeError, match="fused"):
        extract_granite_experts(nn.Linear(8, 12))
    original.down_proj = nn.Parameter(torch.empty(4, 12, 8))
    with pytest.raises(ValueError, match="shapes"):
        extract_granite_experts(original)
    compact = build_granite_compact(FixtureExperts(), "identity")
    x, idx, w = routes
    bad = idx.clone()
    bad[0, 0] = 5
    with pytest.raises(IndexError):
        compact(x, bad, w)
    with pytest.raises(ValueError, match="shape"):
        compact(x, idx, w[:, :1])
    with pytest.raises(TypeError, match="granitemoe"):
        granite_expert_slots(nn.Linear(8, 12))


def test_loaded_granite_model_identity_preserves_router_and_residual():
    pytest.importorskip("transformers")
    from transformers.models.granitemoe.configuration_granitemoe import GraniteMoeConfig
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeForCausalLM

    config = GraniteMoeConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=32,
        residual_multiplier=0.25, embedding_multiplier=2.0, logits_scaling=2.0,
        use_cache=False,
    )
    config._experts_implementation = "eager"
    torch.manual_seed(17)
    model = GraniteMoeForCausalLM(config).eval()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise AssertionError("this test must remain CPU-only")
    slots = granite_expert_slots(model)
    assert len(slots) == 2
    routers = [(slot.router, slot.router.weight.detach().clone()) for slot in slots]
    weights = [extract_granite_experts(slot.experts) for slot in slots]
    original_modules = [slot.experts for slot in slots]
    token_ids = torch.tensor([[1, 7, 3, 5], [2, 6, 8, 9]])
    with torch.inference_mode():
        base = model(token_ids, use_cache=False).logits
        for slot in slots:
            slot.experts = build_granite_compact(slot.experts, "identity")
        restored_identity = model(token_ids, use_cache=False).logits
        assert torch.allclose(base, restored_identity, atol=1e-6, rtol=2e-5)
        for mode in ("int4", "shared"):
            for slot, original in zip(slots, original_modules):
                slot.experts = build_granite_compact(original, mode, rank=8, group_size=2, quant_group_size=4)
            logits = model(token_ids, use_cache=False).logits
            assert logits.shape == base.shape and torch.isfinite(logits).all()
            assert sum(slot.experts.nbytes for slot in slots) < sum(w.nbytes for w in weights)
            for slot, (router, weight) in zip(slots, routers):
                assert slot.router is router
                assert torch.equal(router.weight, weight)
        for mode in ("vector", "base-first"):
            for slot, original, banks in zip(slots, original_modules, weights):
                gate = fit_fixture_codec(mode, banks.gate_up)
                down = fit_fixture_codec(mode, banks.down)
                slot.experts = build_granite_encoded(original, gate, down)
            logits = model(token_ids, use_cache=False).logits
            assert logits.shape == base.shape and torch.isfinite(logits).all()
            for slot, (router, weight) in zip(slots, routers):
                assert slot.router is router
                assert torch.equal(router.weight, weight)
        for slot, original in zip(slots, original_modules):
            slot.experts = original
        final = model(token_ids, use_cache=False).logits
    assert torch.equal(base, final)
