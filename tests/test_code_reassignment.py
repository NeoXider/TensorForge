"""Fixed-byte code reassignment on synthetic input/output hybrids."""
from dataclasses import replace

import pytest
import torch

from tensorforge.code_reassignment import reassign_hybrid_codes
from tensorforge.codec import BasisGroup, SharedBasis, _load_safetensors
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.output_basis import OutputQuantizedCorrection, OutputSharedBasis
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.row_source import RowSource, tensor_row_source
from tensorforge.vector_codebook import VectorCodebook


def hybrid_fixture(orientation, stages, indexed=False, *, scale_group_size=4):
    shape = (2, 9, 5)  # partial VQ block and partial scale group
    books = [[[0, 0], [1, 1], [1, 99]], [[0, 0], [.25, -.25], [-.25, .25]]][:stages]
    codebooks = torch.tensor(books, dtype=torch.float16)
    codes = torch.zeros(stages, 2, 9, 3, dtype=torch.uint8)
    groups = (shape[2] + scale_group_size - 1) // scale_group_size
    scales = torch.where(torch.arange(2 * 9 * groups) % 2 == 0, 0.5, 2.0).half().reshape(2, 9, groups)
    base = VectorCodebook(shape, 2, scale_group_size, codebooks, codes, scales)
    if orientation == "input":
        basis = torch.arange(1, 6, dtype=torch.float16).reshape(1, 5) / 8
        coeff = tuple(torch.full((9, 1), 0.25 * (expert + 1), dtype=torch.float16) for expert in range(2))
        factors = SharedBasis(shape, 1, 2, False, 4, (BasisGroup(basis, coeff),))
        result = QuantizedCorrection(base, factors, "factor-first")
    else:
        basis = torch.arange(1, 10, dtype=torch.float16).reshape(9, 1) / 8
        coeff = tuple(torch.full((1, 5), 0.25 * (expert + 1), dtype=torch.float16) for expert in range(2))
        factors = OutputSharedBasis(shape, 1, 2, False, 4, (BasisGroup(basis, coeff),))
        result = OutputQuantizedCorrection(base, factors)
    if indexed:
        result = pack_hybrid_scales(result)
        assert isinstance(result, IndexedScaleCorrection)
    return result


def target_for(codec):
    wanted = replace(codec, base=replace(codec.base, codes=torch.ones_like(codec.base.codes)))
    return torch.stack([wanted.expert_weight(expert) for expert in range(codec.shape[0])])


@pytest.mark.parametrize("orientation", ["input", "output"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("stages", [1, 2])
def test_reassignment_uses_actual_frozen_factor_and_preserves_storage(tmp_path, orientation, indexed, stages):
    codec = hybrid_fixture(orientation, stages, indexed)
    target = target_for(codec)
    intervals = []

    def reader(expert, start, stop):
        assert stop - start <= 2
        intervals.append((expert, start, stop))
        return target[expert, start:stop]

    saved_codes = codec.base.codes.clone()
    updated, receipt = reassign_hybrid_codes(RowSource(codec.shape, "cpu", reader), codec, row_chunk=2,
                                              assignment_chunk=3, sweeps=2)
    assert intervals == [(expert, start, min(9, start + 2)) for expert in range(2) for start in range(0, 9, 2)]
    assert receipt["accepted"] and receipt["changed_codes"] == codec.base.codes.numel()
    assert receipt["before_sse"] > 0 and receipt["after_sse"] == receipt["candidate_sse"] == 0
    assert receipt["payload_bytes_before"] == receipt["payload_bytes_after"] == codec.nbytes == updated.nbytes
    assert receipt["payload_savings_bytes"] == 0
    assert receipt["source_energy"] == pytest.approx(float(target.double().square().sum()))
    assert type(updated) is type(codec) and updated.order == codec.order and updated.shape == codec.shape
    assert updated.correction is codec.correction and updated.base.codebooks is codec.base.codebooks
    for name, tensor in codec.base.tensor_state()[0].items():
        if name != "codes":
            assert updated.base.tensor_state()[0][name] is tensor
    assert updated.base.codes is not codec.base.codes and torch.equal(codec.base.codes, saved_codes)
    assert torch.equal(updated.base.codes, torch.ones_like(updated.base.codes))
    old_path, new_path = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    codec.save(old_path)
    updated.save(new_path)
    assert old_path.stat().st_size == new_path.stat().st_size
    old_state, old_meta = _load_safetensors(old_path)
    new_state, new_meta = _load_safetensors(new_path)
    assert old_meta == new_meta
    assert sum(t.numel() * t.element_size() for t in new_state.values()) == updated.nbytes
    for key in old_state:
        if key != "vq.codes":
            assert torch.equal(old_state[key], new_state[key])
    restored = type(codec).load(new_path)
    for idx in range(codec.shape[0]):
        torch.testing.assert_close(restored.expert_weight(idx), target[idx], rtol=0, atol=0)
        probes = torch.randn(4, codec.shape[-1], generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(restored.apply(idx, probes), updated.apply(idx, probes), rtol=0, atol=0)
    repeated, other = reassign_hybrid_codes(tensor_row_source(target), codec, row_chunk=3, assignment_chunk=8, sweeps=2)
    assert torch.equal(repeated.base.codes, updated.base.codes) and other["after_sse"] == receipt["after_sse"]


def test_ties_retain_existing_code_even_on_padded_tail():
    original = hybrid_fixture("input", 1)
    labels = torch.ones_like(original.base.codes)
    labels[..., -1] = 2  # codewords 1 and 2 differ only in the ignored padded coordinate
    original = replace(original, base=replace(original.base, codes=labels))
    target = torch.stack([original.expert_weight(idx) for idx in range(original.shape[0])])
    updated, receipt = reassign_hybrid_codes(tensor_row_source(target), original, row_chunk=2, assignment_chunk=1)
    assert updated is original and not receipt["accepted"]
    assert receipt["changed_codes"] == receipt["candidate_changed_codes"] == 0
    assert receipt["before_sse"] == receipt["after_sse"] == 0


def test_arbitrary_finite_target_never_worsens_real_weight_error():
    codec = hybrid_fixture("output", 2, indexed=True)
    target = torch.randn(*codec.shape, generator=torch.Generator().manual_seed(18))
    result, receipt = reassign_hybrid_codes(tensor_row_source(target), codec, row_chunk=3, assignment_chunk=5, sweeps=3)
    before = torch.stack([codec.expert_weight(idx) for idx in range(codec.shape[0])])
    after = torch.stack([result.expert_weight(idx) for idx in range(codec.shape[0])])
    assert receipt["before_sse"] == pytest.approx(float((before.double() - target.double()).square().sum()))
    assert receipt["after_sse"] == pytest.approx(float((after.double() - target.double()).square().sum()))
    assert receipt["after_sse"] <= receipt["before_sse"]


def test_guards_and_byte_policy():
    original = hybrid_fixture("input", 1)
    source = tensor_row_source(target_for(original))
    with pytest.raises(ValueError, match="geometry"):
        reassign_hybrid_codes(tensor_row_source(torch.zeros(1, 9, 5)), original)
    unaligned = hybrid_fixture("input", 1, scale_group_size=3)
    with pytest.raises(ValueError, match="multiple"):
        reassign_hybrid_codes(source, unaligned)
    with pytest.raises(TypeError, match="RowSource"):
        reassign_hybrid_codes(target_for(original), original)
    for setting in ({"row_chunk": 0}, {"assignment_chunk": -1}, {"sweeps": True}):
        with pytest.raises(ValueError):
            reassign_hybrid_codes(source, original, **setting)
