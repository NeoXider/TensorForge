"""Exact dictionary-coded FP16 VQ scale storage and selected decoding."""

from dataclasses import replace

import pytest
import torch

from tensorforge import indexed_scale_codebook as indexed
from tensorforge import vector_codebook as vector
from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook, pack_indexed_scales
from tensorforge.vector_codebook import VectorCodebook


def _python_pack(ids, bits):
    result = bytearray((len(ids) * bits + 7) // 8)
    for index, value in enumerate(ids):
        for bit in range(bits):
            if value & (1 << bit):
                position = index * bits + bit
                result[position // 8] |= 1 << (position % 8)
    return list(result)


def _table(size):
    patterns = torch.arange(1, size + 1, dtype=torch.int16)
    patterns[-1] = 0x7BFF  # include the largest finite positive FP16 value
    return patterns.view(torch.float16)


def _ordinary(experts=3, out=9, inp=11, block=4, scale_group=3, unique=5):
    generator = torch.Generator().manual_seed(7)
    dictionaries = torch.randn(2, 8, block, generator=generator).half()
    dictionaries[:, 0].zero_()
    codes = torch.randint(0, 8, (2, experts, out, (inp + block - 1) // block), generator=generator, dtype=torch.uint8)
    groups = (inp + scale_group - 1) // scale_group
    count = experts * out * groups
    scales = _table(unique)[torch.arange(count) % unique].reshape(experts, out, groups)
    return VectorCodebook((experts, out, inp), block, scale_group, dictionaries, codes, scales)


@pytest.mark.parametrize("bits", [1, 3, 5, 6, 8, 9, 15])
def test_exact_bit_packing_cross_byte_tail_and_large_width(bits, monkeypatch):
    monkeypatch.setattr(indexed, "_INDEX_CHUNK", 37 if bits < 10 else 4093)
    unique = (1 << (bits - 1)) + 1
    table = _table(unique)
    count = unique + 3
    ids = torch.arange(count, dtype=torch.long) % unique
    if count > 4:
        ids[-1] = unique - 1
    codes = indexed._pack_scale_ids(count, bits, lambda start, stop: ids[start:stop])
    assert codes.tolist() == _python_pack(ids.tolist(), bits)
    codec = IndexedScaleVectorCodebook((1, count, 1), 1, 1, torch.zeros(1, 1, 1).half(),
                                        torch.zeros((1, 1, count, 1), dtype=torch.uint8), table, codes, bits)
    assert codec.scale_bits == bits and codec.scale_shape == (1, count, 1)
    assert torch.equal(codec.selected_scales(0).flatten().view(torch.int16), table[ids].view(torch.int16))
    torch.testing.assert_close(codec.selected_scales(0, 1, min(count, 7)), table[ids[1:7]].reshape(-1, 1), rtol=0, atol=0)
    assert codec.selected_scales(0, 2, 2).shape == (0, 1)
    assert codec.nbytes == codec.codebooks.numel() * 2 + codec.codes.numel() + unique * 2 + len(codes)


def test_factory_zero_width_and_strict_fallback():
    ordinary = _ordinary(unique=1)
    result = pack_indexed_scales(ordinary)
    assert isinstance(result, IndexedScaleVectorCodebook)
    assert result.scale_bits == 0 and result.scale_codes.numel() == 0
    assert result.scale_table.numel() == 1 and result.nbytes < ordinary.nbytes
    for idx in range(ordinary.shape[0]):
        assert torch.equal(result.selected_scales(idx).view(torch.int16), ordinary.scales[idx].view(torch.int16))
    tiny = _ordinary(experts=1, out=1, inp=1, block=1, scale_group=1, unique=1)
    assert pack_indexed_scales(tiny) is tiny
    distinct = _ordinary(experts=1, out=32, inp=4, block=1, scale_group=2, unique=64)
    assert pack_indexed_scales(distinct) is distinct


def test_factory_exact_weights_apply_selected_tiles_and_native_view(tmp_path, monkeypatch):
    ordinary = _ordinary()
    result = pack_indexed_scales(ordinary)
    assert isinstance(result, IndexedScaleVectorCodebook)
    assert result.scale_bits == 3
    assert not hasattr(result, "scales")
    assert result.codebooks is ordinary.codebooks and result.codes is ordinary.codes
    assert result.scale_codes.numel() == (ordinary.scales.numel() * result.scale_bits + 7) // 8
    assert result.nbytes == ordinary.codebooks.numel() * 2 + ordinary.codes.numel() + 2 * result.scale_table.numel() + result.scale_codes.numel()
    repeated = pack_indexed_scales(ordinary)
    for attribute in ("scale_table", "scale_codes"):
        assert torch.equal(getattr(result, attribute), getattr(repeated, attribute))
    monkeypatch.setattr(indexed, "_APPLY_TILE_ELEMENTS", 26)
    monkeypatch.setattr(vector, "_APPLY_TILE_ELEMENTS", 26)
    calls = []
    original_selected = IndexedScaleVectorCodebook.selected_scales

    def spy(self, idx, start=0, stop=None):
        calls.append((idx, start, stop))
        return original_selected(self, idx, start, stop)

    monkeypatch.setattr(IndexedScaleVectorCodebook, "selected_scales", spy)
    for dtype in (torch.float32, torch.float64):
        x = torch.randn(2, 3, ordinary.shape[-1], generator=torch.Generator().manual_seed(13)).to(dtype)
        for idx in range(ordinary.shape[0]):
            calls.clear()
            torch.testing.assert_close(result.expert_weight(idx, dtype), ordinary.expert_weight(idx, dtype), rtol=0, atol=0)
            torch.testing.assert_close(result.apply(idx, x), ordinary.apply(idx, x), rtol=0, atol=0)
            assert calls and all(expert == idx and stop - start <= 2 for expert, start, stop in calls)
    # The explicitly selected view is suitable for the existing native lookup
    # API and shares the original packed VQ storage. Indexed scales are decoded
    # for E=1 only; no native library or full bank is required in this fixture.
    view = result.selected_vector_view(2)
    assert view.shape == (1, *ordinary.shape[1:])
    assert view.codebooks is ordinary.codebooks
    assert view.codes.untyped_storage().data_ptr() == ordinary.codes.untyped_storage().data_ptr()
    assert torch.equal(view.scales[0].view(torch.int16), ordinary.scales[2].view(torch.int16))
    torch.testing.assert_close(view.apply(0, torch.ones(11)), ordinary.apply(2, torch.ones(11)), rtol=0, atol=0)
    path = tmp_path / "indexed.safetensors"
    result.save(path)
    loaded = IndexedScaleVectorCodebook.load(path)
    assert loaded.nbytes == result.nbytes and path.stat().st_size > loaded.nbytes
    state, metadata = result.tensor_state()
    actual, actual_metadata = loaded.tensor_state()
    assert metadata == actual_metadata and all(torch.equal(value, actual[key]) for key, value in state.items())
    assert loaded.to("cpu").nbytes == loaded.nbytes
    for idx in range(ordinary.shape[0]):
        torch.testing.assert_close(loaded.apply(idx, torch.randn(11, generator=torch.Generator().manual_seed(idx))),
                                   ordinary.apply(idx, torch.randn(11, generator=torch.Generator().manual_seed(idx))), rtol=0, atol=0)


def test_invalid_table_indices_padding_dtypes_and_metadata():
    ordinary = _ordinary(experts=1, out=5, inp=1, block=1, scale_group=1, unique=3)
    indices = torch.tensor([0, 1, 2, 0, 1])
    code = indexed._pack_scale_ids(5, 2, lambda start, stop: indices[start:stop])
    codec = IndexedScaleVectorCodebook(ordinary.shape, ordinary.block_size, ordinary.scale_group_size,
                                        ordinary.codebooks, ordinary.codes, _table(3), code, 2)
    invalid = code.clone()
    invalid[0] |= 3
    with pytest.raises(ValueError, match="outside the scale dictionary"):
        replace(codec, scale_codes=invalid)
    padding = code.clone()
    padding[-1] |= 0x80
    with pytest.raises(ValueError, match="tail padding"):
        replace(codec, scale_codes=padding)
    with pytest.raises(ValueError, match="unique"):
        replace(codec, scale_table=torch.tensor([1., 1., 2.], dtype=torch.float16))
    with pytest.raises(ValueError, match="finite and positive"):
        replace(codec, scale_table=torch.tensor([0., 1., 2.], dtype=torch.float16))
    with pytest.raises(ValueError, match="bit width"):
        replace(codec, scale_bits=3)
    with pytest.raises(ValueError, match="uint8"):
        replace(codec, scale_codes=code.long())
    with pytest.raises(ValueError, match="code length"):
        replace(codec, scale_codes=code[:-1])
    with pytest.raises(ValueError, match="same device"):
        replace(codec, scale_table=torch.empty(3, dtype=torch.float16, device="meta"))
    with pytest.raises(IndexError):
        codec.selected_scales(1)
    with pytest.raises(IndexError, match="row interval"):
        codec.selected_scales(0, 0, 6)
    with pytest.raises(ValueError, match="geometry"):
        codec.apply(0, torch.ones(2))
    tensors, metadata = codec.tensor_state()
    with pytest.raises(ValueError, match="metadata"):
        IndexedScaleVectorCodebook.from_tensor_state(tensors, {**metadata, "format": "tensorforge-vector-codebook-v1"})
    with pytest.raises(ValueError, match="tensor state"):
        IndexedScaleVectorCodebook.from_tensor_state({**tensors, "scales": torch.ones(1)}, metadata)
