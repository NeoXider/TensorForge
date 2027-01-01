"""Synthetic-only tests for train-sensitive adaptive orientation benchmark."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_adaptive_oriented as bench
from tensorforge import output_basis, quantized_correction
from tensorforge.rate_allocation import RateOption, evaluate_allocation, select_rate_allocation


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


def test_train_probe_and_validation_positions_disjoint_and_no_test_access(monkeypatch, tmp_path):
    train, validation = rows(8, 2200), rows(4, 2840, 100000)
    calls = []

    def read(split, cache):
        assert cache == tmp_path
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(bench.extended, "_read_rows", read)
    calibration, probes, windows, probe_meta, evaluation = bench.load_corpus(Tokenizer(), tmp_path)
    assert calls == ["train", "validation"]
    assert calibration.input_tokens == 8192
    assert calibration.token_sha256 == bench.wiki.windows_from_rows(train, Tokenizer(), "train").token_sha256
    assert probe_meta["window_indices"] == [(part, 2048) for part in range(8)]
    assert probe_meta["input_tokens"] == 256 and probe_meta["prediction_targets"] == 248
    train_tokens = {int(token) for window in probes for token in window.flatten()}
    assert train_tokens.isdisjoint(int(token) for window in calibration.windows for token in window.flatten())
    assert min(probes[0].flatten()).item() == 2048
    assert evaluation["window_indices"] == [(part, at) for part in range(4) for at in (2569, 2697)]
    assert evaluation["prediction_targets"] == 1024
    for part in range(4):
        assert windows[part * 2][0, 0].item() == 100000 + 10000 * part + 2569
        assert windows[part * 2][0, -1].item() == windows[part * 2 + 1][0, 0].item()
    repeated = bench.select_corpus(train, validation, Tokenizer())
    assert repeated[3]["window_ids_sha256"] == probe_meta["window_ids_sha256"]
    assert repeated[4]["window_ids_sha256"] == evaluation["window_ids_sha256"]


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(2, 12, 4, generator=rng) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(2, 4, 6, generator=rng) * 0.1)
        self.act_fn = F.silu

    def forward(self, hidden, routes, weights):
        return bench.base.CompactExperts(self.act_fn, "identity", gate_up=self.gate_up_proj,
                                         down=self.down_proj)(hidden, routes, weights)


def capture():
    rng = torch.Generator().manual_seed(13)
    gate = [torch.randn(12, 4, generator=rng) for _ in range(2)]
    down = [torch.randn(12, 6, generator=rng) for _ in range(2)]
    return SimpleNamespace(inputs=lambda: (gate, down))


def test_fit_four_unique_projection_codecs_once_share_candidates_and_account(monkeypatch):
    original, specimen = Experts(), capture()
    gate_samples, down_samples = specimen.inputs()
    output_fit = output_basis.fit_output_correction_streamed
    input_fit = quantized_correction.fit_quantized_correction
    calls = []

    def output_spy(source, **kwargs):
        calls.append(("output", source.shape, kwargs))
        return output_fit(source, **kwargs)

    def input_spy(matrix, **kwargs):
        calls.append(("input", tuple(matrix.shape), kwargs))
        return input_fit(matrix, **kwargs)

    monkeypatch.setattr(output_basis, "fit_output_correction_streamed", output_spy)
    monkeypatch.setattr(quantized_correction, "fit_quantized_correction", input_spy)
    candidates, layouts = bench.fit_layer_candidates(original, specimen)
    assert len(calls) == len(layouts) == 4 and set(candidates) == set(bench.OPTIONS)
    assert [(kind, kwargs["block_size"]) for kind, _, kwargs in calls] == [("output", 16), ("output", 8), ("input", 16), ("input", 8)]
    assert all(kwargs["calibration"] is gate_samples for kind, _, kwargs in calls if kind == "output")
    assert all(kwargs["calibration"] is down_samples for kind, _, kwargs in calls if kind == "input")
    assert all(kwargs["rank"] == 128 and kwargs["group_size"] == 4 for _, _, kwargs in calls)
    assert candidates["oriented_vq16_vq16"].basis_gate is candidates["oriented_vq16_vq8"].basis_gate
    assert candidates["oriented_vq8_vq16"].basis_gate is candidates["oriented_vq8_vq8"].basis_gate
    assert candidates["oriented_vq16_vq16"].basis_down is candidates["oriented_vq8_vq16"].basis_down
    assert candidates["oriented_vq16_vq8"].basis_down is candidates["oriented_vq8_vq8"].basis_down
    x = torch.randn(4, 4)
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]])
    weights = torch.softmax(torch.randn(4, 2), dim=-1)
    for compact in candidates.values():
        dense = bench.base.CompactExperts(original.act_fn, "identity",
                                          gate_up=torch.stack([compact.basis_gate.expert_weight(i) for i in range(2)]),
                                          down=torch.stack([compact.basis_down.expert_weight(i) for i in range(2)]))
        torch.testing.assert_close(compact(x, routes, weights), dense(x, routes, weights), rtol=3e-4, atol=3e-5)
        actual = bench.candidate_payload_bytes(compact)
        assert actual == compact.basis_gate.nbytes + compact.basis_down.nbytes
        serialized = bench.vector.encoded_accounting([compact], sum(parameter.numel() for parameter in original.parameters()))
        assert serialized["expert_payload_bytes_independent"] == actual
        assert serialized["expert_serialized_bytes"] > actual
    with pytest.raises(ValueError, match="train-only"):
        bench.fit_layer_candidates(original, None)


class ProbeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 4)
        self.head = nn.Linear(4, 11)
        self.slot = nn.Module()
        self.slot.experts = Experts()

    def forward(self, input_ids, use_cache=False):
        hidden = self.embed(input_ids).reshape(-1, 4)
        routes = torch.arange(2).expand(hidden.shape[0], -1)
        weights = torch.full((hidden.shape[0], 2), 0.5)
        output = hidden + self.slot.experts(hidden, routes, weights)
        return SimpleNamespace(logits=self.head(output).reshape(*input_ids.shape, -1))


def test_real_model_probe_score_and_restore_even_after_error(monkeypatch):
    model = ProbeModel().eval().requires_grad_(False)
    original = model.slot.experts
    candidates, _ = bench.fit_layer_candidates(original, capture())
    inputs = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 4, 5, 6]])]
    teacher = bench.healing.teacher_logits(model, inputs)
    assert bench.probe_kl(model, inputs, teacher) == pytest.approx(0.0, abs=1e-8)
    candidate = candidates[bench.UNIFORM_MODE]
    local = bench.score_layer_candidate(model, model.slot, original, candidate, inputs, teacher)
    joint = bench.score_complete_plan(model, [model.slot], [original], [candidate], inputs, teacher)
    assert local >= 0 and local == pytest.approx(joint, abs=1e-9)
    assert model.slot.experts is original

    def fail(*_):
        assert model.slot.experts is candidate
        raise RuntimeError("synthetic candidate failure")

    monkeypatch.setattr(bench, "probe_kl", fail)
    with pytest.raises(RuntimeError, match="synthetic candidate failure"):
        bench.score_layer_candidate(model, model.slot, original, candidate, inputs, teacher)
    assert model.slot.experts is original
    with pytest.raises(RuntimeError, match="synthetic candidate failure"):
        bench.score_complete_plan(model, [model.slot], [original], [candidate], inputs, teacher)
    assert model.slot.experts is original


def test_fixed_pair_trials_obey_both_caps_and_deterministic_order():
    rows = [[RateOption(name, 10 + bench.d8_units(name) * (2 if index % 2 else 1),
                        float((index + offset) % 4) + 1, units=bench.d8_units(name))
             for offset, name in enumerate(bench.OPTIONS)] for index in range(4)]
    uniform = evaluate_allocation(rows, [bench.UNIFORM_MODE] * len(rows))
    additive = select_rate_allocation(rows, uniform.payload_bytes, unit_budget=uniform.units)
    trials = bench.pair_swap_trials(rows, additive, uniform.payload_bytes, unit_budget=uniform.units)
    assert 0 < len(trials) <= bench.PAIR_SWAP_TRIALS
    assert len({trial.choices for trial in trials}) == len(trials)
    for trial in trials:
        assert trial.payload_bytes <= uniform.payload_bytes and trial.units <= uniform.units
        assert sum(a != b for a, b in zip(trial.choices, additive.choices, strict=True)) == 2
    reversed_trials = bench.pair_swap_trials([list(reversed(row)) for row in rows], additive,
                                             uniform.payload_bytes, unit_budget=uniform.units)
    assert trials == reversed_trials


def test_actual_selected_receipt_digest_budget_and_nano_arithmetic():
    candidates, layouts = bench.fit_layer_candidates(Experts(), capture())
    modes = [RateOption(name, bench.candidate_payload_bytes(compact), float(index), units=bench.d8_units(name))
             for index, (name, compact) in enumerate(candidates.items())]
    uniform = evaluate_allocation([modes], [bench.UNIFORM_MODE])
    selected = select_rate_allocation([modes], uniform.payload_bytes, unit_budget=uniform.units)
    modules = bench.modules_for([candidates], selected)
    nonexperts = {"weight_storage_bytes": 100}
    receipt = bench.allocation_receipt(selected, modules, uniform.payload_bytes, nonexperts, ((), "f" * 64),
                                       0.1, "test", unit_budget=uniform.units)
    assert receipt["layer_modes"] == list(selected.choices)
    assert receipt["selected_expert_payload_bytes"] == selected.payload_bytes
    assert receipt["full_model_payload_bytes"] == selected.payload_bytes + 100
    assert receipt["code_indices_sha256"] == bench.qat.code_index_sha256(modules)
    assert receipt["nonexpert_content_sha256"] == "f" * 64
    assert receipt["selected_d8_units"] <= receipt["d8_unit_budget"]
    assert receipt["nano_arithmetic_estimate"]["within_uniform_nano_size_estimate"]
    expected = bench.nano_plan_estimate([bench.UNIFORM_MODE] * 10)
    assert expected["estimated_text_weight_bytes"] == 18_748_609_184
    assert expected["d8_projection_units"] == 10 and expected["within_uniform_nano_size_estimate"]
    assert not bench.nano_plan_estimate(["oriented_vq8_vq8"] * 10)["within_uniform_nano_size_estimate"]
    assert bench.selected_fit_seconds([{"layer": 0, "projection_fits": layouts}], selected) > 0
    with pytest.raises(RuntimeError, match="budget"):
        bench.allocation_receipt(selected, modules, selected.payload_bytes - 1, nonexperts, ((), "f" * 64),
                                 0.1, "test", unit_budget=uniform.units)


def test_completed_receipt_contract_and_cli_guard(monkeypatch, tmp_path):
    configs = {name: {} for name in ("fp32", "identity_custom", "nonexpert_int4_experts_fp32", "full_int4")}
    configs["uniform_oriented_vq8_vq16"] = {"expert_payload_bytes_independent": 100, "nonexpert_content_sha256": "a" * 64}
    configs["adaptive_oriented"] = {"expert_payload_bytes_independent": 90, "full_model_payload_bytes": 190,
                                    "nonexpert_content_sha256": "a" * 64, "code_indices_sha256": "b" * 64}
    receipt = {"layer_modes": [bench.UNIFORM_MODE] * 10, "expert_budget_bytes": 100,
               "selected_expert_payload_bytes": 90, "full_model_payload_bytes": 190,
               "d8_unit_budget": 10, "selected_d8_units": 10, "nano_arithmetic_estimate": {"within_uniform_nano_size_estimate": True},
               "code_indices_sha256": "b" * 64, "nonexpert_content_sha256": "a" * 64}
    assert bench._completed({"configs": configs, "failures": [], "selected_allocation": receipt})
    assert not bench._completed({"configs": configs, "failures": ["test"], "selected_allocation": receipt})
    assert not bench._completed({"configs": configs, "failures": [], "selected_allocation": dict(receipt, selected_d8_units=11)})
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--out", str(output)]) == 0
    for args in (["--download"], ["--rank", "7"], ["--unit-budget", "20"], ["--out", str(tmp_path / "outside.json")]):
        with pytest.raises(SystemExit) as exc:
            bench.main(args)
        assert exc.value.code == 2
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--out", str(output)])
    assert len(calls) == 1


def test_streamed_per_layer_capture_exact_seed_coverage_and_candidate_bytes(monkeypatch):
    monkeypatch.setattr(bench.wiki, "CAP", 4)

    class TwoLayerBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(11, 4)
            self.experts = nn.ModuleList([Experts(), Experts()])

        def forward(self, input_ids, use_cache=False):
            hidden = self.embed(input_ids).reshape(-1, 4)
            routes = torch.arange(2).expand(hidden.shape[0], -1)
            weights = torch.full((hidden.shape[0], 2), 0.5)
            for expert in self.experts:
                hidden = hidden + expert(hidden, routes, weights)
            return hidden

    torch.manual_seed(17)
    model = TwoLayerBackbone().eval().requires_grad_(False)
    windows = [torch.tensor([[1, 2, 3, 4, 5, 6]]), torch.tensor([[2, 5, 1, 3, 4, 7]])]
    originals = list(model.experts)
    all_captures = bench.activation.capture_model(model, originals, windows, cap=bench.wiki.CAP, seed=1701)
    expected = bench.activation.coverage_summary(all_captures, bench.wiki.CAP)
    summaries = []
    for layer, original in enumerate(originals):
        selected, duration = bench.capture_one_layer(model, original, layer, windows)
        assert duration >= 0
        for actual_samples, baseline_samples in zip(selected.inputs(), all_captures[layer].inputs(), strict=True):
            for a, b in zip(actual_samples, baseline_samples, strict=True):
                assert torch.equal(a, b)
        summaries.append(selected.summary())
    recorded = bench.cumulative_streamed_coverage(summaries)
    assert all(recorded[key] == expected[key] for key in expected)
    assert recorded["max_resident_capture_payload_bytes"] == max(item["bytes"] for item in summaries)
    assert recorded["max_calibration_layers_resident"] == 1 and recorded["capture_passes"] == 2
    streamed_candidates, _ = bench.fit_layer_candidates(originals[-1], selected)
    dense_candidates, _ = bench.fit_layer_candidates(originals[-1], all_captures[-1])
    for name in bench.OPTIONS:
        left, right = streamed_candidates[name], dense_candidates[name]
        assert bench.candidate_payload_bytes(left) == bench.candidate_payload_bytes(right)
        assert bench.qat.code_index_sha256([left]) == bench.qat.code_index_sha256([right])
        assert bench.expert_payload_sha256([left]) == bench.expert_payload_sha256([right])


def test_streamed_validation_indexed_self_quality_cleanup_and_no_eager_iteration(monkeypatch, tmp_path):
    model = ProbeModel().eval().requires_grad_(False)
    inputs = [torch.tensor([[1, 2, 3]]), torch.tensor([[2, 4, 5, 6]])]
    resident = bench.healing.teacher_logits(model, inputs)
    expected = bench.base.compute_quality(resident, resident, inputs)
    monkeypatch.setattr(bench.qat, "_resource_sample", lambda: (2**30, 2**30))
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 4 * 2**30)
    monkeypatch.setattr(bench.base, "rss_bytes", lambda: 2**30)
    monitor = bench.StreamedAdaptiveMonitor()
    with bench.qat.stream_teacher_updates(model, bench.guarded_inputs(inputs, monitor, "validation"), parent_directory=tmp_path) as cached:
        requested = []

        class IndexedOnly:
            def __len__(self):
                return len(cached)

            def __getitem__(self, index):
                requested.append(index)
                return cached[index]

            def __iter__(self):
                pytest.fail("validation teacher cannot be eagerly iterated")

        targets = bench.GuardedTeacherTargets(IndexedOnly(), monitor)
        actual = bench.self_quality_indexed(targets, inputs)
        assert requested == [0, 1]
        assert actual == pytest.approx(expected)
        # Ordinary student scoring consumes the same verified lazy sequence.
        requested.clear()
        scored = bench.wiki.stream_quality(model, targets, inputs)
        assert requested == [0, 1]
        assert scored == pytest.approx(expected)
        assert cached.metadata()["logical_target_bytes"] == sum(item.numel() * item.element_size() for item in resident)
    assert not list(tmp_path.iterdir())
    assert monitor.summary()["min_sampled_free_ram_bytes"] == 4 * 2**30


def test_streamed_adaptive_resource_guards_and_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 2**30))
    monkeypatch.setattr(bench.base, "rss_bytes", lambda: 2**30)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 4 * 2**30)
    monitor = bench.StreamedAdaptiveMonitor()
    assert monitor.sample("startup", starting=True) == 4 * 2**30
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: int(2.5 * 2**30))
    assert bench._check_variant_resources(monitor, "phase") == int(2.5 * 2**30)
    with pytest.raises(RuntimeError, match="host memory pressure"):
        bench._check_variant_resources()
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: int(1.9 * 2**30))
    with pytest.raises(RuntimeError, match="2 GiB.*phase"):
        bench._check_variant_resources(monitor, "phase")
    assert monitor.summary()["min_sampled_free_ram_bytes"] == int(1.9 * 2**30)
    with pytest.raises(RuntimeError, match="3.5 GiB"):
        monitor.sample("startup", starting=True)
    calls = []
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "run", lambda args: calls.append(args) or 0)
    output = tmp_path / "results" / "new.json"
    assert bench.main(["--streamed", "--out", str(output)]) == 0 and calls[-1].streamed
    assert bench.main(["--out", str(output)]) == 0 and not calls[-1].streamed
    output.parent.mkdir()
    output.write_text("{}")
    with pytest.raises(SystemExit):
        bench.main(["--streamed", "--out", str(output)])
    assert len(calls) == 2


def test_full_expert_digest_binds_dictionary_and_factor_bytes():
    candidates, _ = bench.fit_layer_candidates(Experts(), capture())
    compact = candidates[bench.UNIFORM_MODE]
    before = bench.expert_payload_sha256([compact])
    code_before = bench.qat.code_index_sha256([compact])
    compact.basis_gate.base.codebooks[:, 1, 0] += 0.5
    assert bench.expert_payload_sha256([compact]) != before
    assert bench.qat.code_index_sha256([compact]) == code_before
