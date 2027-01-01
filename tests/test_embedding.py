"""Packed table reference tests; fixture weights only, CPU."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorforge.codec import PackedInt4, pack_int4
from tensorforge.embedding import (
    PackedInt4Embedding,
    PackedInt4Weight,
    pack_embedding_and_head,
    same_weight_alias,
    unique_storage_nbytes,
)


@pytest.mark.parametrize("shape,group_size", [((5, 7), 3), ((5, 7), 4), ((4, 9), 3)])
def test_selected_rows_match_global_nibble_reference(shape, group_size, monkeypatch):
    rng = torch.Generator(device="cpu").manual_seed(7)
    weights = torch.randn(*shape, generator=rng)
    packed = pack_int4(weights, group_size)
    table = PackedInt4Weight(packed)
    expected = packed.dequantize()
    assert table.nbytes == packed.nbytes

    def forbidden(*args, **kwargs):
        pytest.fail("selected embedding rows must not decode entire table")

    monkeypatch.setattr(PackedInt4, "dequantize", forbidden)
    ids = torch.tensor([[[shape[0] - 1, 0], [1, 1]]], dtype=torch.int32)
    torch.testing.assert_close(table.selected_rows(ids, torch.float32), expected[ids.long()], rtol=0, atol=0)
    torch.testing.assert_close(
        table.selected_rows(torch.tensor(1), torch.float64), expected[1].double(), rtol=0, atol=0,
    )
    assert table.selected_rows(torch.empty(2, 0, dtype=torch.long), torch.float16).shape == (2, 0, shape[1])
    with pytest.raises(IndexError):
        table.selected_rows(torch.tensor([-1]), torch.float32)
    with pytest.raises(IndexError):
        table.selected_rows(torch.tensor([shape[0]]), torch.float32)
    with pytest.raises(TypeError):
        table.selected_rows(torch.tensor([0.0]), torch.float32)


def test_embedding_matches_padding_row_and_dtype_tracking():
    source = nn.Embedding(5, 7, padding_idx=1)
    with torch.no_grad():
        source.weight[1].fill_(2.0)
    quantized = PackedInt4Embedding.from_embedding(source, group_size=3)
    expected = quantized.encoded.packed().dequantize()
    ids = torch.tensor([1, 3, 0])
    torch.testing.assert_close(quantized(ids), expected[ids], rtol=0, atol=0)
    quantized.to(dtype=torch.float64)
    assert quantized(ids).dtype == torch.float64
    assert quantized.encoded.scale_bits.dtype == torch.int16
    torch.testing.assert_close(quantized(ids), expected[ids].double(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="max_norm"):
        PackedInt4Embedding.from_embedding(nn.Embedding(2, 2, max_norm=1.0))


@pytest.mark.parametrize("tied", [True, False])
def test_embedding_head_shares_only_actual_alias_and_preserves_bias(tied):
    torch.manual_seed(8)
    embedding = nn.Embedding(5, 7)
    head = nn.Linear(7, 5, bias=True)
    if tied:
        head.weight = embedding.weight
    else:
        with torch.no_grad():
            # Identical numerical weights in distinct storage must not count
            # as a pre-existing tie in this experiment.
            head.weight.copy_(embedding.weight)
    first, last, actual_tie = pack_embedding_and_head(embedding, head, group_size=3, chunk_rows=2)
    assert actual_tie is tied
    assert (first.encoded is last.encoded) is tied
    assert same_weight_alias(embedding.weight, head.weight) is tied
    count = unique_storage_nbytes((*first.buffers(), *last.buffers()))
    assert count == first.nbytes + last.nbytes - (first.nbytes if tied else 0)
    torch.testing.assert_close(last.bias, head.bias, rtol=0, atol=0)
    x = torch.randn(2, 3, 7)
    expected = F.linear(x, last.encoded.packed().dequantize(), head.bias)
    torch.testing.assert_close(last(x), expected, rtol=1e-6, atol=1e-6)


def test_storage_bytes_count_backing_storage_once_but_different_views_are_not_tied():
    owner = torch.ones(8, dtype=torch.float32)
    first, last = owner[:4], owner[4:]
    assert unique_storage_nbytes([first, last, first, torch.empty(0)]) == owner.untyped_storage().nbytes()
    assert not same_weight_alias(first, last)
    assert same_weight_alias(first, first.view(4))
