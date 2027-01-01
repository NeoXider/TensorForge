"""Model-free fixtures for selected-layer Granite vector-codec comparisons."""
from pathlib import Path
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_granite_vector as bench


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


def rows(count, width, offset=0):
    return [" ".join(str(offset + part * 2000 + index) for index in range(width))
            for part in range(count)]


def test_fixed_partition_data_hashes_and_one_context_overlap():
    train_rows, validation_rows = rows(8, 128), rows(4, 65, 200000)
    train, validation, train_meta, validation_meta = bench.select_corpus(train_rows, validation_rows, Tokenizer())
    assert len(train) == 8 and sum(window.numel() for window in train) == 1024
    assert train_meta["window_indices"] == [(part, 0) for part in range(8)]
    assert train_meta["split"] == "train" and train_meta["prediction_targets"] == 0
    assert len(validation) == 8 and validation_meta["prediction_targets"] == 256
    assert validation_meta["window_indices"] == [(part, at) for part in range(4) for at in (0, 32)]
    for part in range(4):
        assert validation[part * 2][0, -1] == validation[part * 2 + 1][0, 0]
    repeat = bench.select_corpus(train_rows, validation_rows, Tokenizer())
    assert repeat[2]["window_ids_sha256"] == train_meta["window_ids_sha256"]
    assert repeat[3]["window_ids_sha256"] == validation_meta["window_ids_sha256"]
    changed = bench.select_corpus(train_rows, rows(4, 65, 300000), Tokenizer())
    assert changed[2]["window_ids_sha256"] == train_meta["window_ids_sha256"]
    assert changed[3]["window_ids_sha256"] != validation_meta["window_ids_sha256"]


def test_corpus_access_only_offline_train_and_validation(monkeypatch, tmp_path):
    calls = []

    def read(split, cache_dir):
        calls.append((split, cache_dir))
        return rows(8, 128) if split == "train" else rows(4, 65)

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    bench.load_corpus(Tokenizer(), tmp_path)
    assert calls == [("train", tmp_path), ("validation", tmp_path)]


def test_cli_fixed_layer_options_required_baselines_and_new_output(monkeypatch, tmp_path):
    assert bench.parse_layers("0") == (0,)
    assert bench.parse_layers("0,6,12,18") == (0, 6, 12, 18)
    assert bench.parse_layers("all") == tuple(range(24))
    assert bench.select_modes("act_hybrid_base_first_vq1x8") == [
        *bench.REQUIRED_MODES, "hybrid_base_first_vq1x8", "act_hybrid_base_first_vq1x8"]
    assert bench.mode_settings("act_vq1x4")["block_size"] == bench.mode_settings("vq1x4")["block_size"] == 4
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    for args in ([], ["--approve-load", "--layers", "0,0"], ["--approve-load", "--layers", "1"],
                 ["--approve-load", "--device", "cuda"], ["--approve-load", "--threads", "3"],
                 ["--approve-load", "--modes", "vq1x4,vq1x4"], ["--approve-load", "--out", str(tmp_path / "outside.json")]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    assert not calls
    assert bench.main(["--approve-load", "--layers", "0,6,12,18"]) == 0
    assert calls[-1].layers == (0, 6, 12, 18)
    assert calls[-1].modes == list(bench.CORE_MODES)
    assert calls[-1].dtype == "bfloat16"
    target = tmp_path / "results" / "existing.json"
    target.parent.mkdir()
    target.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--approve-load", "--out", str(target)])


class Original(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 4
        self.hidden_dim = 8
        self.intermediate_dim = 6
        rng = torch.Generator().manual_seed(13)
        self.gate_up_proj = nn.Parameter((torch.randn(4, 12, 8, generator=rng) * 0.1).bfloat16())
        self.down_proj = nn.Parameter((torch.randn(4, 8, 6, generator=rng) * 0.1).bfloat16())
        self.act_fn = F.silu

    def forward(self, hidden, indices, route_weights):
        return hidden


def test_granite_calibration_preserves_true_bf16_activation_and_skips_sentinel():
    original = Original()
    capture = bench.GraniteLayerCapture(4, 32, 1701)
    hidden = torch.randn(3, 8).bfloat16()
    routes = torch.tensor([[2, 0], [1, 0], [4, 2]])
    route_weights = torch.ones(3, 2, dtype=torch.bfloat16)
    capture.hook(original, (hidden, routes, route_weights))
    assert [r.seen for r in capture.reservoirs] == [2, 1, 2, 0]
    for expert in (0, 1, 2):
        _, indices = torch.where(routes.T == expert)
        expected = hidden[indices]
        gate, up = F.linear(expected, original.gate_up_proj[expert]).chunk(2, dim=-1)
        intermediate = original.act_fn(gate) * up
        reservoir = capture.reservoirs[expert]
        # Reservoir sorts priorities. All rows were retained; compare by paired
        # input values to verify the BF16 intermediate remains associated.
        for observed, down in zip(reservoir.up, reservoir.down, strict=True):
            matches = (expected.float() == observed).all(dim=1).nonzero().flatten()
            assert matches.numel() == 1
            assert torch.equal(down, intermediate[matches[0]].float())
    assert capture.reservoirs[3].up is None
    with pytest.raises(ValueError, match="outside bank"):
        capture.hook(original, (hidden, routes + 1, route_weights))


def test_capture_hooks_only_selected_original_and_restores_registration():
    first, second = Original(), Original()

    class Model(nn.Module):
        def forward(self, input_ids, use_cache):
            hidden = torch.ones(input_ids.numel(), 8, dtype=torch.bfloat16)
            indices = torch.zeros(input_ids.numel(), 1, dtype=torch.long)
            weights = torch.ones(input_ids.numel(), 1, dtype=torch.bfloat16)
            first(hidden, indices, weights)
            second(hidden, indices, weights)

    captures = bench.capture_selected(Model(), [second], [6], [torch.ones(1, 3, dtype=torch.long)])
    assert len(captures) == 1 and captures[0].reservoirs[0].seen == 3
    assert not first._forward_pre_hooks and not second._forward_pre_hooks


def test_partial_model_accounting_counts_untouched_experts_and_tied_weights():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([Original(), Original()])
            self.embed = nn.Embedding(32, 8, dtype=torch.bfloat16)
            self.head = nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
            self.head.weight = self.embed.weight

    model = Model()
    result = bench.model_accounting(model, list(model.experts), (0,))
    selected = (4 * 12 * 8 + 4 * 8 * 6) * 2
    assert result["selected_raw_expert_bytes"] == result["unselected_raw_expert_bytes"] == selected
    assert result["unchanged_nonexpert_bytes"] == 32 * 8 * 2
    assert result["original_model_payload_bytes"] == 2 * selected + 32 * 8 * 2
    serialized = bench.serialize_raw_selected([model.experts[0]])
    assert serialized > selected
    entry = bench.add_full_accounting({"selected_expert_payload_bytes": 100, "selected_expert_serialized_bytes": 150}, result)
    assert entry["full_model_payload_bytes"] == 100 + selected + 32 * 8 * 2
    assert entry["raw_other_plus_serialized_selected_bytes"] == 150 + selected + 32 * 8 * 2


def test_actual_granite_codec_modes_and_equal_rate_activated_pair():
    original = Original()
    capture = bench.GraniteLayerCapture(4, 32, 1701)
    rng = torch.Generator().manual_seed(33)
    hidden = torch.randn(8, 8, generator=rng).bfloat16()
    routes = torch.tensor([[0, 1], [1, 2], [3, 2], [2, 1], [0, 2], [1, 3], [1, 0], [2, 3]])
    weights = torch.softmax(torch.randn(8, 2, generator=rng), dim=-1).bfloat16()
    capture.hook(original, (hidden, routes, weights))
    elements = sum(parameter.numel() for parameter in original.parameters())
    for name in ("expert_int4", "vq1x4", "hybrid_base_first_vq1x4", "act_vq1x4", "act_hybrid_base_first_vq1x4",
                 "hybrid_base_first_vq1x8", "act_hybrid_base_first_vq1x8"):
        compact = bench.build_variant(name, original, capture)
        result = compact(hidden, routes, weights)
        assert result.dtype == torch.bfloat16 and tuple(result.shape) == (8, 8) and torch.isfinite(result).all()
        encoded = bench.encoded_accounting([compact], elements)
        assert encoded["selected_expert_payload_bytes"] == compact.nbytes
        assert encoded["selected_expert_serialized_bytes"] > compact.nbytes
        if name in bench.vector.ACTIVATION_PAIRS:
            ordinary = bench.build_variant(bench.vector.ACTIVATION_PAIRS[name], original, capture)
            reference = bench.encoded_accounting([ordinary], elements)
            assert reference["selected_expert_payload_bytes"] == encoded["selected_expert_payload_bytes"]
            assert reference["selected_expert_serialized_bytes"] == encoded["selected_expert_serialized_bytes"]
    with pytest.raises(ValueError, match="train-only capture"):
        bench.build_variant("act_vq1x4", original)


def test_fit_arguments_use_granite_projection_domains_and_fixed_codec_options(monkeypatch):
    original = Original()
    train = ([torch.ones(3, 8)] * 4, [torch.ones(3, 6)] * 4)
    capture = type("Capture", (), {"inputs": lambda _: train})()
    calls = []

    def fit(projection, calibration, **kwargs):
        calls.append((projection.shape, calibration, kwargs))
        return projection

    monkeypatch.setattr(bench.vector, "_vector_fitter", lambda mode: fit)
    monkeypatch.setattr(bench.adapter, "build_granite_encoded", lambda original, gate, down, device: (gate, down, device))
    gate, down, device = bench.build_variant("act_hybrid_base_first_vq1x4", original, capture)
    assert gate.shape == calls[0][0] == (4, 12, 8) and down.shape == calls[1][0] == (4, 8, 6)
    assert calls[0][1] is train[0] and calls[1][1] is train[1]
    assert calls[0][2] == calls[1][2] and device == "cpu"
    kwargs = calls[0][2]
    assert kwargs["rank"] == 128 and kwargs["group_size"] == 4 and kwargs["order"] == "base-first"
    assert kwargs["block_size"] == 4 and kwargs["codebook_size"] == 256 and kwargs["ridge"] == 0.01
