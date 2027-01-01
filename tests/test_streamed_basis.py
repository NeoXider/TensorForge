import math

import pytest
import torch
from torch.nn import functional as F

from tensorforge.codec import SharedBasis
from tensorforge.mxfp4 import MXFP4Bank
from tensorforge.randomized_basis import factorize_group_randomized
from tensorforge.row_source import RowSource, mxfp4_row_source, residual_row_source, tensor_row_source
from tensorforge.streamed_basis import factorize_group_randomized_streamed
from tensorforge.vector_codebook import pack_vector_codebook


def all_weights(codec):
    return torch.stack([codec.expert_weight(idx) for idx in range(codec.shape[0])])


def relative_sse(weights, codec):
    return float((all_weights(codec).double() - weights.double()).square().sum() / weights.double().square().sum())


@pytest.mark.parametrize("quantize", [False, True])
def test_streamed_matches_dense_randomized_seed_geometry_and_bytes(tmp_path, quantize):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(5, 11, 37, generator=generator)
    settings = dict(rank=5, group_size=2, oversample=3, power_iterations=1, seed=18,
                    row_chunk=4, quantize=quantize, quant_group_size=5)
    prior = torch.random.get_rng_state().clone()
    streamed = factorize_group_randomized_streamed(tensor_row_source(weights), **settings)
    dense = factorize_group_randomized(weights, **settings)
    again = factorize_group_randomized_streamed(tensor_row_source(weights), **settings)
    assert torch.equal(torch.random.get_rng_state(), prior)
    assert streamed.shape == dense.shape == (5, 11, 37) and streamed.ranks == dense.ranks == (5, 5, 5)
    assert streamed.nbytes == dense.nbytes == again.nbytes
    # Covariance arithmetic matches by row order; coefficient matmuls can use
    # different BLAS tiles in the streamed/dense paths before encoding.
    torch.testing.assert_close(all_weights(streamed), all_weights(dense), rtol=2e-3, atol=2e-3)
    assert relative_sse(weights, streamed) == pytest.approx(relative_sse(weights, dense), rel=5e-4)
    torch.testing.assert_close(all_weights(streamed), all_weights(again), rtol=0, atol=0)
    path = tmp_path / "streamed.safetensors"
    streamed.save(path)
    loaded = SharedBasis.load(path)
    assert loaded.nbytes == streamed.nbytes and loaded.ranks == streamed.ranks
    x = torch.randn(2, 3, 37, generator=generator)
    for idx in range(5):
        torch.testing.assert_close(loaded.apply(idx, x), streamed.apply(idx, x), rtol=0, atol=0)
        torch.testing.assert_close(streamed.apply(idx, x), F.linear(x, streamed.expert_weight(idx)), rtol=2e-5, atol=2e-6)


def test_narrow_range_never_allocates_input_covariance_or_reads_full_expert(monkeypatch):
    weights = torch.randn(3, 10, 41, generator=torch.Generator().manual_seed(5))
    reads = []

    def read(expert, start, stop):
        reads.append((expert, start, stop))
        assert 0 <= expert < 3 and 0 <= start < stop <= 10 and stop - start <= 3
        return weights[expert, start:stop]

    source = RowSource(tuple(weights.shape), "cpu", read)
    original_eigh = torch.linalg.eigh
    original_qr = torch.linalg.qr
    original_zeros = torch.zeros
    eig_shapes, qr_shapes = [], []

    def eigh(value, *args, **kwargs):
        eig_shapes.append(tuple(value.shape))
        assert value.shape == (7, 7)
        return original_eigh(value, *args, **kwargs)

    def qr(value, *args, **kwargs):
        qr_shapes.append(tuple(value.shape))
        assert value.shape == (41, 7)
        return original_qr(value, *args, **kwargs)

    def zeros(*size, **kwargs):
        dims = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        assert dims != (41, 41)
        return original_zeros(*size, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", eigh)
    monkeypatch.setattr(torch.linalg, "qr", qr)
    monkeypatch.setattr(torch, "zeros", zeros)
    codec = factorize_group_randomized_streamed(source, rank=4, group_size=3, oversample=3,
                                                power_iterations=2, row_chunk=3, quantize=False)
    assert codec.ranks == (4,)
    assert eig_shapes == [(7, 7)] and qr_shapes == [(41, 7)] * 3
    assert {expert for expert, _, _ in reads} == {0, 1, 2}
    # Scale, 3 covariance applications, projected Gram and coefficient pass.
    assert len(reads) == 3 * math.ceil(10 / 3) * 6


def test_known_low_rank_zero_tail_and_full_width_paths():
    generator = torch.Generator().manual_seed(17)
    basis = torch.randn(2, 29, generator=generator)
    weights = torch.randn(3, 8, 2, generator=generator) @ basis
    codec = factorize_group_randomized_streamed(tensor_row_source(weights), rank=2, group_size=3,
                                               oversample=3, row_chunk=3, quantize=False)
    assert relative_sse(weights, codec) < 1e-6
    zeros = factorize_group_randomized_streamed(tensor_row_source(torch.zeros(3, 2, 9)), rank=8,
                                               group_size=2, oversample=2, row_chunk=1)
    assert zeros.ranks == (4, 2)
    assert all(not zeros.expert_weight(idx).any() for idx in range(3))

    # Full rank is identity even when a group fits in the full width; a
    # full-width sample with rank < inp takes the streamed exact covariance.
    weights = torch.randn(2, 7, 5, generator=generator)
    for rank in (2, 5):
        settings = dict(rank=rank, group_size=2, oversample=8, row_chunk=2, quantize=False)
        streamed = factorize_group_randomized_streamed(tensor_row_source(weights), **settings)
        dense = factorize_group_randomized(weights, **settings)
        assert streamed.ranks == dense.ranks == (rank,) and streamed.nbytes == dense.nbytes
        torch.testing.assert_close(all_weights(streamed), all_weights(dense), rtol=2e-3, atol=2e-3)
    dense_source = tensor_row_source(weights[0])
    codec = factorize_group_randomized_streamed(dense_source, rank=128, row_chunk=1, quantize=False)
    assert codec.shape == (1, 7, 5) and codec.ranks == (5,)
    assert relative_sse(weights[0].unsqueeze(0), codec) < 1e-6


def test_actual_mxfp4_and_residual_rows_match_dense_small_fixture():
    generator = torch.Generator().manual_seed(9)
    packed = torch.randint(0, 256, (3, 5, 16), generator=generator, dtype=torch.uint8)
    scales = torch.randint(123, 128, (3, 5, 1), generator=generator, dtype=torch.uint8)
    bank = MXFP4Bank(packed, scales)
    source = mxfp4_row_source(bank)
    weights = torch.stack([bank.expert_weight(i) for i in range(3)])
    settings = dict(rank=3, group_size=2, oversample=3, row_chunk=2, seed=1, quant_group_size=4)
    streamed = factorize_group_randomized_streamed(source, **settings)
    dense = factorize_group_randomized(weights, **settings)
    assert streamed.nbytes == dense.nbytes
    torch.testing.assert_close(all_weights(streamed), all_weights(dense), rtol=2e-4, atol=2e-4)
    base = pack_vector_codebook(weights, block_size=8, scale_group_size=32, codebook_size=8,
                                sample_size=64, iterations=2, chunk_size=16)
    residual = weights - torch.stack([base.expert_weight(i) for i in range(3)])
    residual_streamed = factorize_group_randomized_streamed(residual_row_source(source, base), **settings)
    residual_dense = factorize_group_randomized(residual, **settings)
    assert residual_streamed.shape == tuple(weights.shape) and residual_streamed.nbytes == residual_dense.nbytes
    torch.testing.assert_close(all_weights(residual_streamed), all_weights(residual_dense), rtol=2e-4, atol=2e-4)


def test_invalid_parameters_and_source_reader():
    source = tensor_row_source(torch.ones(2, 3, 7))
    for kwargs in ({"rank": 0}, {"group_size": True}, {"row_chunk": 0}, {"quant_group_size": 0},
                   {"oversample": -1}, {"power_iterations": True}, {"seed": 2**64}, {"quantize": 1}):
        with pytest.raises(ValueError):
            factorize_group_randomized_streamed(source, **kwargs)
    with pytest.raises(TypeError, match="RowSource"):
        factorize_group_randomized_streamed(torch.ones(2, 3))
    bad = RowSource((2, 3, 7), "cpu", lambda e, start, stop: torch.full((stop - start, 7), float("nan")))
    with pytest.raises(ValueError, match="finite"):
        factorize_group_randomized_streamed(bad, rank=2, row_chunk=2)
