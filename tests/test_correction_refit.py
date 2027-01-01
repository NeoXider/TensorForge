"""Streamed factor refit keeps the complete VQ state fixed."""
from dataclasses import replace

import pytest
import torch

from tensorforge.codec import BasisGroup, SharedBasis, _load_safetensors, pack_int4
from tensorforge.correction_refit import refit_hybrid_correction
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.output_basis import OutputQuantizedCorrection, OutputSharedBasis
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.row_source import RowSource, tensor_row_source
from tensorforge.vector_codebook import VectorCodebook


def fixture(orientation, indexed, quantize):
    shape = (2, 9, 8)
    generator = torch.Generator().manual_seed(4)
    codebooks = torch.randn((2, 4, 4), generator=generator).half()
    codebooks[:, 0] = 0
    codes = torch.randint(1, 4, (2, 2, 9, 2), generator=generator, dtype=torch.uint8)
    scales = torch.full((2, 9, 2), .5, dtype=torch.float16)
    base = VectorCodebook(shape, 4, 4, codebooks, codes, scales)

    def store(value):
        return pack_int4(value, 4) if quantize else value.half()

    if orientation == "input":
        basis = torch.arange(1, 9, dtype=torch.float32).reshape(1, 8) / 8
        coeff = tuple(torch.arange(1, 10, dtype=torch.float32).reshape(9, 1) / (6 + e) for e in range(2))
        factors = SharedBasis(shape, 1, 2, quantize, 4, (BasisGroup(store(basis), tuple(store(c) for c in coeff)),))
        true_factors = replace(factors, groups=(BasisGroup(store(basis), tuple(store(-3 * c) for c in coeff)),))
        codec = QuantizedCorrection(base, factors, "factor-first")
    else:
        basis = torch.arange(1, 10, dtype=torch.float32).reshape(9, 1) / 8
        coeff = tuple(torch.arange(1, 9, dtype=torch.float32).reshape(1, 8) / (6 + e) for e in range(2))
        factors = OutputSharedBasis(shape, 1, 2, quantize, 4, (BasisGroup(store(basis), tuple(store(c) for c in coeff)),))
        true_factors = replace(factors, groups=(BasisGroup(store(basis), tuple(store(-3 * c) for c in coeff)),))
        codec = OutputQuantizedCorrection(base, factors)
    target = torch.stack([base.expert_weight(e) + true_factors.expert_weight(e) for e in range(2)])
    if indexed:
        codec = pack_hybrid_scales(codec)
        assert isinstance(codec, IndexedScaleCorrection)
    return codec, target


@pytest.mark.parametrize("orientation", ["input", "output"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("quantize", [False, True])
def test_refit_exact_base_geometry_payload_and_roundtrip(tmp_path, orientation, indexed, quantize):
    codec, target = fixture(orientation, indexed, quantize)
    reads = []

    def reader(expert, start, stop):
        assert stop - start <= 2
        reads.append((expert, start, stop))
        return target[expert, start:stop]

    original_factor_tensors = {name: tensor.clone() for name, tensor in codec.correction.tensor_state()[0].items()}
    source = RowSource(codec.shape, "cpu", reader)
    result, report = refit_hybrid_correction(source, codec, row_chunk=2, oversample=1, power_iterations=1, seed=5)
    assert reads and report["accepted"] and report["after_sse"] < report["before_sse"]
    assert report["orientation"] == orientation and report["rank"] == 1 and report["ranks"] == [1]
    assert report["payload_bytes_before"] == report["payload_bytes_after"] == codec.nbytes == result.nbytes
    assert report["payload_savings_bytes"] == 0 and report["frozen_base_object_identical"]
    assert result.base is codec.base and result.correction is not codec.correction
    assert result.shape == codec.shape and result.order == codec.order and type(result) is type(codec)
    assert result.correction.nbytes == codec.correction.nbytes and result.correction.ranks == codec.correction.ranks
    assert codec.correction.tensor_state()[1] == result.correction.tensor_state()[1]
    for name, tensor in codec.correction.tensor_state()[0].items():
        assert torch.equal(tensor, original_factor_tensors[name])
    before = torch.stack([codec.expert_weight(i) for i in range(2)])
    after = torch.stack([result.expert_weight(i) for i in range(2)])
    assert report["before_sse"] == pytest.approx(float((before.double() - target.double()).square().sum()))
    assert report["after_sse"] == pytest.approx(float((after.double() - target.double()).square().sum()))
    old, new = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    codec.save(old)
    result.save(new)
    assert old.stat().st_size == new.stat().st_size
    old_state, old_meta = _load_safetensors(old)
    new_state, new_meta = _load_safetensors(new)
    assert old_meta == new_meta
    for name, tensor in old_state.items():
        if name.startswith("vq."):
            assert torch.equal(tensor, new_state[name])
    restored = type(codec).load(new)
    x = torch.randn(2, 8, generator=torch.Generator().manual_seed(8))
    for expert in range(2):
        torch.testing.assert_close(restored.apply(expert, x), result.apply(expert, x), rtol=0, atol=0)
    repeated, other = refit_hybrid_correction(source, codec, row_chunk=2, oversample=1, power_iterations=1, seed=5)
    assert other == report
    for name, tensor in result.correction.tensor_state()[0].items():
        assert torch.equal(tensor, repeated.correction.tensor_state()[0][name])


@pytest.mark.parametrize("orientation", ["input", "output"])
def test_rejects_when_old_reconstruction_is_already_exact(orientation):
    codec, _ = fixture(orientation, True, True)
    target = torch.stack([codec.expert_weight(idx) for idx in range(codec.shape[0])])
    result, report = refit_hybrid_correction(tensor_row_source(target), codec, row_chunk=2, oversample=1, power_iterations=0)
    assert result is codec and not report["accepted"]
    assert report["after_sse"] == report["before_sse"] == 0 and report["candidate_sse"] >= 0


def test_invalid_settings_and_shape_are_rejected_before_reading():
    codec, _ = fixture("input", False, False)
    source = RowSource(codec.shape, "cpu", lambda *_: pytest.fail("invalid options must not read source"))
    for kwargs in ({"row_chunk": 0}, {"oversample": -1}, {"power_iterations": True}, {"seed": 2**64}):
        with pytest.raises(ValueError):
            refit_hybrid_correction(source, codec, **kwargs)
    with pytest.raises(ValueError, match="geometry"):
        refit_hybrid_correction(RowSource((3, 9, 8), "cpu", source.reader), codec)
    with pytest.raises(TypeError, match="RowSource"):
        refit_hybrid_correction(torch.zeros(codec.shape), codec)
