"""Model-free controls for native runtime selection and timing instrumentation."""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from benchmarks import benchmark_native_model as benchmark
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from tensorforge import factorize_group, pack_int4
from tensorforge.codec import PackedInt4, SharedBasis
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


def _banks(hybrid=False):
    generator = torch.Generator().manual_seed(40)

    def pack(shape):
        weights = torch.randn(shape, generator=generator)
        codec = pack_vector_codebook(weights, block_size=2, scale_group_size=4, codebook_size=8,
                                     sample_size=16, iterations=2, chunk_size=8)
        if not hybrid:
            return codec
        residual = torch.stack([weights[i] - codec.expert_weight(i) for i in range(shape[0])])
        correction = factorize_group(residual, rank=2, group_size=2, quantize=True, quant_group_size=4)
        return QuantizedCorrection(codec, correction)

    return base.CompactExperts(F.silu, "shared", basis_gate=pack((2, 8, 4)), basis_down=pack((2, 4, 4)))


class FakeNative:
    def __init__(self, compact):
        banks = [compact.basis_gate, compact.basis_down]
        codecs = [bank.base if isinstance(bank, QuantizedCorrection) else bank for bank in banks]
        self.weights = {id(codec): [codec.expert_weight(i) for i in range(codec.shape[0])] for codec in codecs}
        self.calls = []

    def apply(self, codec, idx, x, *, fallback=True):
        assert fallback is False
        assert isinstance(codec, VectorCodebook)
        self.calls.append((id(codec), idx, x.shape[0]))
        return F.linear(x, self.weights[id(codec)][idx])


@pytest.mark.parametrize("hybrid", [False, True])
def test_same_packed_objects_threshold_dispatch_and_hybrid_no_decode(hybrid, monkeypatch):
    compact = _banks(hybrid)
    native = FakeNative(compact)
    counter = benchmark.DispatchCounter()
    wrapper = benchmark.NativeExperts(compact, native, counter)
    assert wrapper.basis_gate is compact.basis_gate
    assert wrapper.basis_down is compact.basis_down
    elements = sum(torch.tensor(codec.shape).prod().item() for codec in (compact.basis_gate, compact.basis_down))
    assert vector.encoded_accounting([wrapper], elements) == vector.encoded_accounting([compact], elements)
    x = torch.randn(benchmark.THRESHOLD, 4)
    index = torch.zeros((x.shape[0], 1), dtype=torch.long)
    routing = torch.ones_like(index, dtype=torch.float32)
    expected = compact(x, index, routing)
    torch.testing.assert_close(wrapper(x, index, routing), expected)
    assert counter.snapshot() == {"native_calls": 0, "row_calls": 2,
                                  "native_input_rows": 0, "row_input_rows": 16,
                                  "native_factor_calls": 0, "native_factor_input_rows": 0}
    counter.reset()
    wrapper.native_enabled = True
    large_x = torch.randn(benchmark.THRESHOLD + 1, 4)
    torch.testing.assert_close(wrapper._gate_up(0, large_x), compact._gate_up(0, large_x))
    assert counter.snapshot()["row_calls"] == 1 and not native.calls
    counter.reset()

    def forbidden(*args, **kwargs):
        pytest.fail("eligible native execution must not decode VQ weights")

    monkeypatch.setattr(VectorCodebook, "_decode_rows", forbidden)
    monkeypatch.setattr(VectorCodebook, "expert_weight", forbidden)
    monkeypatch.setattr(VectorCodebook, "apply", forbidden)
    torch.testing.assert_close(wrapper(x, index, routing), expected, rtol=2e-5, atol=2e-5)
    assert counter.snapshot() == {"native_calls": 2, "row_calls": 0,
                                  "native_input_rows": 16, "row_input_rows": 0,
                                  "native_factor_calls": 0, "native_factor_input_rows": 0}
    assert [call[2] for call in native.calls] == [benchmark.THRESHOLD] * 2


def test_runtime_counts_exclude_warmup_and_cache_build():
    counter = benchmark.DispatchCounter()

    class ToyModel:
        def __call__(self, input_ids, use_cache, past_key_values=None):
            counter.record(input_ids.numel() <= benchmark.THRESHOLD, input_ids.numel())
            if use_cache:
                return SimpleNamespace(past_key_values=object())
            return SimpleNamespace(past_key_values=None)

    report = benchmark.measure_runtime(ToyModel(), torch.ones(1, 32, dtype=torch.long), 1, 3, counter)
    prefill = {"native_calls": 0, "row_calls": 1, "native_input_rows": 0, "row_input_rows": 32,
               "native_factor_calls": 0, "native_factor_input_rows": 0}
    decode = {"native_calls": 4, "row_calls": 0, "native_input_rows": 4, "row_input_rows": 0,
              "native_factor_calls": 0, "native_factor_input_rows": 0}
    assert report["forward_prefill"]["actual_dispatch_counts_per_sample"] == [prefill] * 3
    assert report["decode_4steps"]["actual_dispatch_counts_per_sample"] == [decode] * 3
    assert report["decode_4steps"]["includes_prompt_prefill"] is False
    assert not vector.timing_issues(report, 3)


def test_quality_direct_logits_and_counts():
    counter = benchmark.DispatchCounter()
    input_ids = [torch.tensor([[0, 1, 0]])]
    logits = torch.tensor([[[2., 1.], [1., 2.], [0., 1.]]])

    class ToyModel:
        def __call__(self, input_ids, use_cache=False):
            counter.record(True, input_ids.numel())
            return SimpleNamespace(logits=logits)

    measured = benchmark.measure_quality(ToyModel(), [logits], input_ids, counter=counter, retain_logits=True,
                                          row_reference=[logits.clone()])
    assert measured["quality"]["n_tokens"] == 2
    assert measured["dispatch"]["native_calls"] == 1
    assert len(measured["retained_logits"]) == 1
    assert measured["direct_comparison"] == {"max_abs_logit_difference": 0.0,
                                             "relative_squared_logit_error": 0.0, "top1_agreement": 1.0,
                                             "logit_positions_including_final": 3}
    changed = benchmark.LogitComparison()
    changed.add(logits.flip(-1), logits)
    assert changed.report()["top1_agreement"] == 0
    assert changed.report()["max_abs_logit_difference"] == 1


def test_cli_approval_and_new_local_report_required(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    reports = tmp_path / "results"
    reports.mkdir()
    existing = reports / "existing.json"
    existing.write_text("original", encoding="utf-8")

    def fail(*args, **kwargs):
        pytest.fail("guard should stop before loading anything")

    monkeypatch.setattr(benchmark, "run", fail)
    for args in ([], ["--native-library", "unused.dll"],
                 ["--approve-load", "--native-library", "unused.dll", "--native-factors"],
                 ["--approve-load", "--native-library", "unused.dll", "--out", str(existing)],
                 ["--approve-load", "--native-library", "unused.dll", "--out", str(tmp_path / "outside.json")]):
        with pytest.raises(SystemExit) as error:
            benchmark.main(args)
        assert error.value.code == 2
    assert existing.read_text(encoding="utf-8") == "original"

def test_int4_native_pair_same_packed_objects_and_threshold(monkeypatch):
    generator = torch.Generator().manual_seed(9)
    gate = [pack_int4(torch.randn(8, 4, generator=generator), group_size=4) for _ in range(2)]
    down = [pack_int4(torch.randn(4, 4, generator=generator), group_size=4) for _ in range(2)]
    compact = base.CompactExperts(F.silu, "int4", packed_gate=gate, packed_down=down)
    predecoded = {id(codec): codec.dequantize() for codec in (*gate, *down)}

    class FakeInt4:
        def apply(self, codec, x, *, fallback=True):
            assert fallback is False
            return F.linear(x, predecoded[id(codec)])

    counter = benchmark.DispatchCounter()
    wrapper = benchmark.NativeInt4Experts(compact, FakeInt4(), counter)
    assert all(a is b for a, b in zip(vector.codec_objects(compact), vector.codec_objects(wrapper), strict=True))
    elements = sum(torch.tensor(codec.shape).prod().item() for codec in vector.codec_objects(compact))
    assert vector.encoded_accounting([wrapper], elements) == vector.encoded_accounting([compact], elements)
    x = torch.randn(8, 4)
    index = torch.zeros((8, 1), dtype=torch.long)
    routing = torch.ones((8, 1))
    expected = compact(x, index, routing)
    torch.testing.assert_close(wrapper(x, index, routing), expected)
    assert counter.row_calls == 2 and counter.native_calls == 0
    counter.reset()
    wrapper.native_enabled = True
    large = torch.randn(9, 4)
    torch.testing.assert_close(wrapper._gate_up(1, large), compact._gate_up(1, large))
    assert counter.row_calls == 1 and counter.native_calls == 0
    counter.reset()

    def forbidden(*args, **kwargs):
        pytest.fail("native eligible INT4 execution must not materialize decoded weights")

    monkeypatch.setattr(PackedInt4, "dequantize", forbidden)
    torch.testing.assert_close(wrapper(x, index, routing), expected)
    assert counter.native_calls == 2 and counter.row_calls == 0

@pytest.mark.parametrize("actual_library", [False, True])
def test_native_hybrid_factors_use_actual_selected_packed_buffers(monkeypatch, actual_library):
    compact = _banks(hybrid=True)
    packed_factors = [factor for codec in (compact.basis_gate, compact.basis_down)
                      for group in codec.correction.groups for factor in (group.basis, *group.coefficients)]
    predecoded = {id(factor): factor.dequantize() for factor in packed_factors}
    native_base = FakeNative(compact)
    factor_operator = None
    if actual_library:
        path = os.environ.get("TENSORFORGE_NATIVE_LOOKUP")
        if not path:
            pytest.skip("optional trusted library not configured")
        from tensorforge.native_int4 import NativeInt4
        from tensorforge.native_lookup import NativeLookup

        factor_operator = NativeInt4(path)
        native_base = NativeLookup(path)

    class FactorSpy:
        def __init__(self):
            self.calls = []

        def apply(self, codec, x, *, fallback=True):
            assert fallback is False
            assert isinstance(codec, PackedInt4)
            self.calls.append((codec, x.shape))
            if factor_operator is not None:
                return factor_operator.apply(codec, x, fallback=False)
            return F.linear(x, predecoded[id(codec)])

    factors = FactorSpy()
    counter = benchmark.DispatchCounter()
    wrapper = benchmark.NativeExperts(compact, native_base, counter, native_int4=factors)
    assert not wrapper.native_enabled and not wrapper.native_factors_enabled
    elements = sum(torch.tensor(codec.shape).prod().item() for codec in (compact.basis_gate, compact.basis_down))
    assert vector.encoded_accounting([wrapper], elements) == vector.encoded_accounting([compact], elements)
    x = torch.randn(8, 4)
    expected = compact._gate_up(1, x)
    wrapper.native_enabled = True
    torch.testing.assert_close(wrapper._gate_up(1, x), expected, rtol=2e-5, atol=2e-5)
    assert not factors.calls and counter.native_factor_calls == 0
    counter.reset()
    wrapper.native_factors_enabled = True
    large = torch.randn(9, 4)
    torch.testing.assert_close(wrapper._gate_up(1, large), compact._gate_up(1, large))
    assert counter.row_calls == 1 and not factors.calls
    counter.reset()
    basis, coeff = compact.basis_gate.correction._select(1)

    def forbidden(*args, **kwargs):
        pytest.fail("eligible native-factor execution must not decode or call reference correction")

    monkeypatch.setattr(SharedBasis, "apply", forbidden)
    monkeypatch.setattr(PackedInt4, "dequantize", forbidden)
    monkeypatch.setattr(VectorCodebook, "apply", forbidden)
    torch.testing.assert_close(wrapper._gate_up(1, x), expected, rtol=2e-5, atol=2e-5)
    assert len(factors.calls) == 2
    assert factors.calls[0][0] is basis and factors.calls[1][0] is coeff
    assert factors.calls[1][1][-1] == basis.shape[0]
    assert counter.snapshot() == {"native_calls": 1, "row_calls": 0, "native_input_rows": 8,
                                  "row_input_rows": 0, "native_factor_calls": 2, "native_factor_input_rows": 16}


def test_native_factor_dispatch_validation_rejects_missing_call():
    counter = benchmark.DispatchCounter()
    counter.record(True, 1)
    counter.record_native_factor(1)
    counter.record_native_factor(1)
    sample = counter.snapshot()
    stage = {"median_s": 1., "times_s": [1.] * 3, "tokens_per_s": 1.,
             "actual_dispatch_counts_per_sample": [sample] * 3}
    timing = {"forward_prefill": stage, "decode_4steps": stage}
    quality = {"n_tokens": 1024, "perplexity": 1., "nll": 0.,
               "top1_teacher_agreement": 1., "kl_teacher_mean": 0.}
    benchmark._validate_measurement(quality, timing, 3, dispatch_expected=True,
                                    native_factors=True, quality_dispatch=sample)
    with pytest.raises(RuntimeError, match="factor dispatch counters"):
        benchmark._validate_measurement(quality, timing, 3, dispatch_expected=True,
                                        native_factors=True, quality_dispatch={**sample, "native_factor_calls": 1})
