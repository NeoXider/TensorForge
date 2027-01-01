"""Streamed VQ parity with the existing ordinary codec and row-read bounds."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import row_source
from tensorforge.mxfp4 import MXFP4Bank
from tensorforge.row_source import RowSource, mxfp4_row_source, residual_row_source, tensor_row_source
from tensorforge.streamed_codebook import pack_vector_codebook_streamed
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


def _assert_same_payload(a, b):
    assert a.shape == b.shape and a.nbytes == b.nbytes
    for name in ("codes", "scales", "codebooks"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


@pytest.mark.parametrize("block,scale,stages,sample_size", [(4, 8, 1, 23), (4, 3, 2, 100), (5, 64, 2, 11)])
def test_exact_ordinary_parity_tail_crossgroup_and_read_bounds(block, scale, stages, sample_size, tmp_path):
    rng = torch.Generator().manual_seed(7)
    weights = torch.randn(3, 9, 7, generator=rng).transpose(-1, -2)
    original = weights.clone()
    calls = []

    def reader(expert, start, stop):
        calls.append((expert, start, stop))
        assert stop - start <= 2
        return weights[expert, start:stop]

    source = RowSource(tuple(weights.shape), "cpu", reader)
    options = dict(block_size=block, scale_group_size=scale, codebook_size=11, stages=stages,
                   seed=13, sample_size=sample_size, iterations=4, chunk_size=7)
    ordinary = pack_vector_codebook(weights, **options)
    packed = pack_vector_codebook_streamed(source, row_chunk=2, **options)
    _assert_same_payload(packed, ordinary)
    assert torch.equal(weights, original)
    assert len(calls) <= 3 * 3 * 4  # Three passes, at most four tiles/expert per pass.
    assert all(0 <= expert < 3 and start % 2 == 0 and stop - start <= 2 for expert, start, stop in calls)
    assert all(any(e == expert and start == row for e, start, _ in calls)
               for expert in range(3) for row in range(0, 7, 2))
    path = tmp_path / "streamed.safetensors"
    packed.save(path)
    loaded = VectorCodebook.load(path)
    _assert_same_payload(loaded, packed)
    x = torch.randn(2, 3, 9, generator=rng)
    for expert in range(3):
        torch.testing.assert_close(loaded.apply(expert, x), F.linear(x, ordinary.expert_weight(expert)))


def test_dense_half_and_zero_source_determinism():
    rng = torch.Generator().manual_seed(32)
    weights = torch.randn(5, 11, generator=rng).half()
    options = dict(block_size=4, scale_group_size=5, codebook_size=7, stages=2,
                   seed=19, iterations=3, sample_size=12, chunk_size=5)
    ordinary = pack_vector_codebook(weights, **options)
    streamed = pack_vector_codebook_streamed(tensor_row_source(weights), row_chunk=1, **options)
    _assert_same_payload(streamed, ordinary)
    _assert_same_payload(streamed, pack_vector_codebook_streamed(tensor_row_source(weights), row_chunk=4, **options))
    zeros = torch.zeros(2, 5, 11)
    _assert_same_payload(pack_vector_codebook_streamed(tensor_row_source(zeros), row_chunk=2, **options),
                         pack_vector_codebook(zeros, **options))


def test_mxfp4_and_residual_rows_never_materialize_expert_or_bank(monkeypatch):
    rng = torch.Generator().manual_seed(18)
    codes = torch.randint(0, 256, (3, 5, 16), generator=rng, dtype=torch.uint8)
    scales = torch.randint(120, 132, (3, 5, 1), generator=rng, dtype=torch.uint8)
    bank = MXFP4Bank(codes, scales)
    expected_dense = torch.stack([bank.expert_weight(expert) for expert in range(3)])
    decoder = row_source.decode_mxfp4
    calls = []

    def spy(packed, scales, **kwargs):
        calls.append(tuple(packed.shape))
        assert packed.ndim == 2 and packed.shape[0] <= 2
        return decoder(packed, scales, **kwargs)

    def no_full_decode(*args, **kwargs):
        pytest.fail("streaming must not request the complete expert or bank")

    monkeypatch.setattr(row_source, "decode_mxfp4", spy)
    monkeypatch.setattr(MXFP4Bank, "expert_weight", no_full_decode)
    source = mxfp4_row_source(bank)
    options = dict(block_size=6, scale_group_size=7, codebook_size=7, stages=2,
                   sample_size=37, iterations=3, chunk_size=11)
    ordinary = pack_vector_codebook(expected_dense, **options)
    packed = pack_vector_codebook_streamed(source, row_chunk=2, **options)
    _assert_same_payload(packed, ordinary)
    expected_residual = torch.stack([expected_dense[expert] - ordinary.expert_weight(expert)
                                     for expert in range(3)])
    monkeypatch.setattr(VectorCodebook, "expert_weight", no_full_decode)
    residual = residual_row_source(source, packed)
    torch.testing.assert_close(residual.read_rows(1, 1, 3), expected_residual[1, 1:3], rtol=0, atol=0)
    reference = pack_vector_codebook(expected_residual, **options)
    streamed = pack_vector_codebook_streamed(residual, row_chunk=2, **options)
    _assert_same_payload(streamed, reference)
    assert calls and all(len(shape) == 2 and shape[0] <= 2 for shape in calls)


def test_row_source_validates_bounds_shape_device_dtype_and_finiteness():
    source = RowSource((2, 3, 4), "cpu", lambda e, s, t: torch.full((t - s, 4), 2., dtype=torch.float64))
    assert source.device == torch.device("cpu")
    assert source.read_rows(0, 1, 3).dtype == torch.float32
    for args in ((2, 0, 1), (True, 0, 1), (0, -1, 2), (0, 1, 1), (0, 0, 4), (0, False, 2)):
        with pytest.raises(IndexError):
            source.read_rows(*args)
    for reader in (lambda *_: torch.zeros(1, 3), lambda *_: torch.zeros(1, 4, dtype=torch.uint8)):
        with pytest.raises(ValueError, match="matching"):
            RowSource((2, 3, 4), "cpu", reader).read_rows(0, 0, 1)
    with pytest.raises(ValueError, match="wrong device"):
        RowSource((2, 3, 4), "cpu", lambda *_: torch.empty(1, 4, device="meta")).read_rows(0, 0, 1)
    with pytest.raises(ValueError, match="finite"):
        RowSource((2, 3, 4), "cpu", lambda *_: torch.full((1, 4), float("inf"))).read_rows(0, 0, 1)
    with pytest.raises(TypeError, match="callable"):
        RowSource((2, 3, 4), "cpu", None)
    with pytest.raises(ValueError, match="3D"):
        RowSource((3, 4), "cpu", lambda *_: torch.empty(1, 4))
    with pytest.raises(ValueError, match="floating"):
        tensor_row_source(torch.ones(3, dtype=torch.uint8))
    with pytest.raises(ValueError, match="CPU RowSource"):
        pack_vector_codebook_streamed(RowSource((2, 3, 4), "meta", lambda *_: None))


def test_invalid_streamed_settings_and_residual_mismatch():
    source = tensor_row_source(torch.ones(2, 3, 4))
    for kwargs in ({"row_chunk": 0}, {"block_size": True}, {"scale_group_size": 0}, {"codebook_size": 257},
                   {"stages": 3}, {"seed": 1.5}, {"sample_size": 0}, {"iterations": -1}, {"chunk_size": 0}):
        with pytest.raises(ValueError):
            pack_vector_codebook_streamed(source, **kwargs)
    wrong = pack_vector_codebook(torch.ones(3, 3, 4))
    with pytest.raises(ValueError, match="shape/device"):
        residual_row_source(source, wrong)
