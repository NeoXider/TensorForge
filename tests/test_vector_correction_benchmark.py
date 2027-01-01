"""Model-free vector correction harness checks with synthetic rows and banks."""
from dataclasses import dataclass
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_vector_correction as bench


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


def test_fresh_validation_offsets_and_train_digest():
    train, validation = rows(8, 1024), rows(4, 1200, 100000)
    calibration, windows, metadata = bench.select_corpus(train, validation, Tokenizer())
    assert calibration.input_tokens == 8192 and len(calibration.windows) == 64
    assert len(windows) == 8 and all(tuple(window.shape) == (1, 129) for window in windows)
    assert metadata["prediction_targets"] == 1024
    assert metadata["split"] == "validation"
    assert metadata["window_indices"] == [(part, at) for part in range(4) for at in (770, 898)]
    for part in range(4):
        assert windows[part * 2][0, 0].item() == 100000 + 2000 * part + 770
        assert windows[part * 2][0, -1].item() == windows[part * 2 + 1][0, 0].item()
    duplicate = bench.select_corpus(train, validation, Tokenizer())
    assert duplicate[0].token_sha256 == calibration.token_sha256
    assert duplicate[2]["window_ids_sha256"] == metadata["window_ids_sha256"]
    different = bench.select_corpus(train, rows(4, 1200, 200000), Tokenizer())
    assert different[0].token_sha256 == calibration.token_sha256
    assert different[2]["window_ids_sha256"] != metadata["window_ids_sha256"]
    with pytest.raises(ValueError, match="insufficient tokens"):
        bench.select_corpus(train, rows(4, 1000), Tokenizer())


def test_corpus_loader_accesses_only_train_and_validation(monkeypatch, tmp_path):
    calls = []

    def read(split, cache_dir):
        calls.append((split, cache_dir))
        return rows(8, 1024) if split == "train" else rows(4, 1200)

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    bench.load_corpus(Tokenizer(), tmp_path)
    assert calls == [("train", tmp_path), ("validation", tmp_path)]


def test_modes_canonical_predeclared_and_cli_no_model(monkeypatch):
    assert bench.select_modes("vq1x8,qr_rank128") == [*bench.REQUIRED_MODES, "qr_rank128", "vq1x8"]
    assert bench.mode_settings("vq1x8")["ideal_index_bits_per_weight"] == 1
    assert bench.mode_settings("vq1x4")["ideal_index_bits_per_weight"] == 2
    assert bench.mode_settings("hybrid_factor_first_vq1x8")["order"] == "factor-first"
    assert bench.mode_settings("hybrid_base_first_vq1x8")["rank"] == 128
    monkeypatch.setattr(bench, "run", lambda *_: pytest.fail("must reject before model load"))
    for args in ([], ["--approve-load", "--threads", "3"], ["--approve-load", "--device", "cuda"],
                 ["--approve-load", "--modes", "vq1x8,vq1x8"], ["--approve-load", "--modes", "bad"]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2


class Original(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8, generator=rng) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(4, 8, 6, generator=rng) * 0.1)
        self.act_fn = F.silu


@dataclass(frozen=True)
class FakeCodec:
    weight: torch.Tensor
    extra_bytes: int = 0

    @property
    def nbytes(self):
        return self.weight.numel() * self.weight.element_size() + self.extra_bytes

    @property
    def shape(self):
        return self.weight.shape

    def apply(self, expert, inputs):
        return F.linear(inputs, self.weight[expert])

    def save(self, path):
        save_file({"weight": self.weight.contiguous()}, str(path))


def test_vector_adapter_routes_only_selected_experts_and_accounts_actual_payload(monkeypatch):
    original = Original()
    fitter_calls = []
    applied = []

    @dataclass(frozen=True)
    class TrackingCodec(FakeCodec):
        def apply(self, expert, inputs):
            applied.append(expert)
            return super().apply(expert, inputs)

    def fitter(matrix, **kwargs):
        fitter_calls.append((tuple(matrix.shape), kwargs))
        return TrackingCodec(matrix.detach().clone())

    monkeypatch.setattr(bench, "_vector_fitter", lambda mode: fitter)
    compact = bench.build_variant("vq1x8", original)
    assert [call[0] for call in fitter_calls] == [(4, 12, 8), (4, 8, 6)]
    assert fitter_calls[0][1]["block_size"] == 8 and fitter_calls[0][1]["stages"] == 1
    x = torch.randn(4, 8)
    routes = torch.tensor([[2, 0], [1, 0], [2, 1], [1, 0]])
    weights = torch.softmax(torch.randn(4, 2), dim=-1)
    identity = bench.base.build_compact(original, "identity", "cpu")
    torch.testing.assert_close(compact(x, routes, weights), identity(x, routes, weights))
    assert applied == [0, 0, 1, 1, 2, 2]
    assert not list(compact.parameters())
    raw = bench.raw_expert_accounting([original])
    record = bench.encoded_accounting([compact], raw["original_elements"])
    assert record["expert_payload_bytes_independent"] == record["expert_payload_bytes_codec"] == raw["expert_payload_bytes_independent"]
    assert record["expert_serialized_bytes"] > record["expert_payload_bytes_independent"]
    compact.basis_gate = FakeCodec(compact.basis_gate.weight, extra_bytes=1)
    with pytest.raises(RuntimeError, match="backing storage"):
        bench.encoded_accounting([compact], raw["original_elements"])


def test_hybrid_receives_distinct_train_capture_domains(monkeypatch):
    original = Original()
    samples = ([torch.zeros(2, 8)] * 4, [torch.ones(2, 6)] * 4)
    capture = type("Capture", (), {"inputs": lambda _: samples})()
    observed = []

    def fitter(matrix, calibration, **kwargs):
        observed.append((matrix.shape, calibration, kwargs))
        return FakeCodec(matrix.clone())

    monkeypatch.setattr(bench, "_vector_fitter", lambda mode: fitter)
    bench.build_variant("hybrid_factor_first_vq1x8", original, capture)
    assert observed[0][1] is samples[0] and observed[1][1] is samples[1]
    assert observed[0][2]["order"] == "factor-first" and observed[0][2]["rank"] == 128
    assert observed[0][2]["ridge"] == 0.01 and observed[0][2]["orthonormalize"]
    with pytest.raises(ValueError, match="train-only calibration"):
        bench.build_variant("hybrid_base_first_vq1x8", original)
    monkeypatch.setattr(bench, "_vector_fitter", lambda mode: lambda matrix, **kwargs: FakeCodec(matrix[:1]))
    with pytest.raises(RuntimeError, match="shape or ordering"):
        bench.build_variant("vq1x8", original)


def test_timing_sample_validation_uses_actual_repeats():
    good = {"median_s": 1.0, "tokens_per_s": 2.0, "times_s": [1.0]}
    timing = {"forward_prefill": good, "decode_4steps": good}
    assert bench.timing_issues(timing, 1) == []
    assert len(bench.timing_issues(timing, 3)) == 2
    assert "cache" in bench.timing_issues(dict(timing, decode_4steps={"error": "cache"}), 1)[0]


def test_real_vector_and_hybrid_codec_integration_tiny():
    original = Original()
    rng = torch.Generator().manual_seed(41)
    samples = ([torch.randn(12, 8, generator=rng) for _ in range(4)],
               [torch.randn(12, 6, generator=rng) for _ in range(4)])
    capture = type("Capture", (), {"inputs": lambda _: samples})()
    x = torch.randn(4, 8, generator=rng)
    routes = torch.tensor([[2, 0], [1, 0], [2, 1], [1, 0]])
    weights = torch.softmax(torch.randn(4, 2, generator=rng), dim=-1)
    raw = bench.raw_expert_accounting([original])
    for name in ("vq1x8", "vq1x4", "hybrid_base_first_vq1x8", "hybrid_factor_first_vq1x8", "vq2x8", "hybrid_base_first_vq1x4"):
        compact = bench.build_variant(name, original, capture)
        dense = bench.base.CompactExperts(original.act_fn, "identity",
                                           gate_up=torch.stack([compact.basis_gate.expert_weight(i) for i in range(4)]),
                                           down=torch.stack([compact.basis_down.expert_weight(i) for i in range(4)]))
        torch.testing.assert_close(compact(x, routes, weights), dense(x, routes, weights), rtol=3e-4, atol=3e-5)
        record = bench.encoded_accounting([compact], raw["original_elements"])
        assert record["expert_payload_bytes_independent"] > 0
        assert record["expert_serialized_bytes"] > record["expert_payload_bytes_independent"]
        if name.startswith("hybrid"):
            assert record["expert_base_payload_bytes"] + record["expert_correction_payload_bytes"] == record["expert_payload_bytes_independent"]


def test_activation_study_fresh_positions_are_disjoint_and_reproducible():
    train, validation = rows(8, 1024), rows(4, 1400, 100000)
    original = bench.select_corpus(train, validation, Tokenizer())
    calibration, windows, metadata = bench.select_corpus(train, validation, Tokenizer(), activation_study=True)
    assert calibration.token_sha256 == original[0].token_sha256
    assert metadata["prediction_targets"] == 1024
    assert metadata["window_indices"] == [(part, at) for part in range(4) for at in (1027, 1155)]
    assert metadata["window_ids_sha256"] != original[2]["window_ids_sha256"]
    assert all(tuple(window.shape) == (1, 129) for window in windows)
    for part in range(4):
        previous_end = original[2]["window_indices"][part * 2 + 1][1] + 128
        assert previous_end == 1026
        assert windows[part * 2][0, 0].item() == 100000 + 2000 * part + 1027
        assert windows[part * 2][0, -1].item() == windows[part * 2 + 1][0, 0].item()
    repeated = bench.select_corpus(train, validation, Tokenizer(), activation_study=True)
    assert repeated[2]["window_ids_sha256"] == metadata["window_ids_sha256"]


def test_activation_study_cli_and_paired_selection(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    assert bench.main(["--approve-load"]) == 0
    assert calls[-1].modes == list(bench.CORE_MODES) and not calls[-1].activation_study
    assert calls[-1].out.name == "benchmark_vector_correction_cpu.json"
    assert bench.main(["--approve-load", "--activation-study"]) == 0
    assert calls[-1].modes == list(bench.ACTIVATION_MODES) and calls[-1].activation_study
    assert calls[-1].out.name == "benchmark_vector_correction_activation_cpu.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--approve-load", "--modes", "act_vq1x4"])
    assert exc.value.code == 2 and len(calls) == 2
    assert bench.main(["--approve-load", "--activation-study", "--modes", "act_hybrid_base_first_vq1x4"]) == 0
    assert calls[-1].modes == [*bench.REQUIRED_MODES, "hybrid_base_first_vq1x4", "act_hybrid_base_first_vq1x4"]
    assert bench.mode_settings("act_vq1x4")["ridge"] == 0.01
    assert bench.mode_settings("act_vq1x4")["codebook_objective"].startswith("diagonal")
    settings = bench.mode_settings("act_hybrid_base_first_vq1x8")
    for key in ("block_size", "scale_group_size", "codebook_size", "seed", "iterations", "rank", "group_size"):
        assert settings[key] == bench.mode_settings("hybrid_base_first_vq1x8")[key]


def test_activation_study_loader_does_not_read_prior_test(monkeypatch, tmp_path):
    calls = []

    def read(split, cache_dir):
        calls.append((split, cache_dir))
        return rows(8, 1024) if split == "train" else rows(4, 1400)

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    _, _, metadata = bench.load_corpus(Tokenizer(), tmp_path, activation_study=True)
    assert calls == [("train", tmp_path), ("validation", tmp_path)]
    assert metadata["window_indices"][0] == (0, 1027)


def test_activation_modes_actual_small_codec_and_exact_pair_bytes():
    original = Original()
    rng = torch.Generator().manual_seed(7)
    samples = ([torch.randn(12, 8, generator=rng) for _ in range(4)],
               [torch.randn(12, 6, generator=rng) for _ in range(4)])
    capture = type("Capture", (), {"inputs": lambda _: samples})()
    x = torch.randn(4, 8, generator=rng)
    routes = torch.tensor([[2, 0], [1, 0], [2, 1], [1, 0]])
    weights = torch.softmax(torch.randn(4, 2, generator=rng), dim=-1)
    raw = bench.raw_expert_accounting([original])
    for activated, ordinary in bench.ACTIVATION_PAIRS.items():
        compact = bench.build_variant(activated, original, capture)
        baseline = bench.build_variant(ordinary, original, capture)
        dense = bench.base.CompactExperts(original.act_fn, "identity",
                                           gate_up=torch.stack([compact.basis_gate.expert_weight(i) for i in range(4)]),
                                           down=torch.stack([compact.basis_down.expert_weight(i) for i in range(4)]))
        torch.testing.assert_close(compact(x, routes, weights), dense(x, routes, weights), rtol=3e-4, atol=3e-5)
        record = bench.encoded_accounting([compact], raw["original_elements"])
        reference = bench.encoded_accounting([baseline], raw["original_elements"])
        assert record["expert_payload_bytes_independent"] == reference["expert_payload_bytes_independent"]
        assert record["expert_serialized_bytes"] == reference["expert_serialized_bytes"]
        with pytest.raises(ValueError, match="train-only calibration"):
            bench.build_variant(activated, original)


def test_matched_pair_report_waits_for_both_and_fails_mismatch():
    active = "act_vq1x4"
    ordinary = bench.ACTIVATION_PAIRS[active]
    q = {"nll": 2.0, "perplexity": 7.4, "kl_teacher_mean": 0.1, "top1_teacher_agreement": 0.9}
    baseline = {"expert_payload_bytes_independent": 100, "full_model_payload_bytes": 200,
                "expert_serialized_bytes": 110, "full_model_weight_files_bytes": 220,
                "quality_vs_fp32_teacher": q}
    other = dict(baseline, quality_vs_fp32_teacher=dict(q, nll=1.5))
    report = {"matched_activation_pairs": {}, "configs": {ordinary: baseline}, "failures": []}
    bench.record_matched_activation_pairs(report)
    assert report["matched_activation_pairs"] == {}
    report["configs"][active] = other
    bench.record_matched_activation_pairs(report)
    pair = report["matched_activation_pairs"][active]
    assert pair["matched_payload_and_serialized_bytes"]
    assert pair["activation_minus_baseline_quality"]["nll"] == -0.5
    assert report["failures"] == []
    bad = {"matched_activation_pairs": {}, "configs": {ordinary: baseline, active: dict(other, expert_serialized_bytes=111)}, "failures": []}
    bench.record_matched_activation_pairs(bad)
    bench.record_matched_activation_pairs(bad)
    assert not bad["matched_activation_pairs"][active]["matched_payload_and_serialized_bytes"]
    assert len(bad["failures"]) == 1
