import copy
from dataclasses import replace

import pytest
import torch

from tensorforge.codec import _load_safetensors, _save_safetensors, factorize_group
from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.output_basis import OutputQuantizedCorrection, factorize_group_output_streamed
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.row_source import tensor_row_source
from tensorforge.vector_codebook import VectorCodebook


def repeated_scale_base():
    generator = torch.Generator().manual_seed(7)
    shape = (3, 32, 64)
    codebooks = torch.randn(2, 8, 8, generator=generator).half()
    codebooks[:, 0].zero_()
    codes = torch.randint(0, 8, (2, 3, 32, 8), generator=generator, dtype=torch.uint8)
    table = torch.tensor([.25, .75, 1.5], dtype=torch.float16)
    scales = table[torch.arange(3 * 32 * 8).reshape(3, 32, 8) % 3].contiguous()
    return VectorCodebook(shape, 8, 8, codebooks, codes, scales)


def make_hybrid(orientation, order="base-first", base=None):
    base = repeated_scale_base() if base is None else base
    weights = torch.randn(*base.shape, generator=torch.Generator().manual_seed(13)) * 0.1
    if orientation == "output":
        factor = factorize_group_output_streamed(tensor_row_source(weights), rank=3, group_size=2,
                                                 quant_group_size=8, oversample=3, power_iterations=0, row_chunk=7)
        return OutputQuantizedCorrection(base, factor)
    factor = factorize_group(weights, rank=3, group_size=2, quant_group_size=8)
    return QuantizedCorrection(base, factor, order)


@pytest.mark.parametrize("orientation,order", [("input", "base-first"), ("input", "factor-first"), ("output", "base-first")])
def test_indexed_hybrid_exact_weights_projection_storage_and_roundtrip(tmp_path, orientation, order):
    original = make_hybrid(orientation, order)
    packed = pack_hybrid_scales(original)
    assert isinstance(packed, IndexedScaleCorrection) and isinstance(packed.base, IndexedScaleVectorCodebook)
    assert packed.correction is original.correction
    assert packed.shape == original.shape and packed.order == order and packed.orientation == orientation
    assert packed.rank == original.correction.rank and packed.ranks == original.correction.ranks
    assert packed.device == original.base.codes.device
    assert packed.nbytes == packed.base.nbytes + original.correction.nbytes < original.nbytes
    torch.testing.assert_close(packed.base.codebooks.view(torch.int16), original.base.codebooks.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(packed.base.codes, original.base.codes, rtol=0, atol=0)
    original_path, packed_path = tmp_path / "old.safetensors", tmp_path / "indexed.safetensors"
    original.save(original_path)
    packed.save(packed_path)
    assert packed_path.stat().st_size < original_path.stat().st_size
    tensors, metadata = _load_safetensors(packed_path)
    assert set(metadata) == {"format", "order", "orientation", "vq", "correction"}
    assert metadata["orientation"] == orientation and metadata["order"] == order
    assert all(name.startswith(("vq.", "correction.")) for name in tensors)
    assert sum(value.numel() * value.element_size() for value in tensors.values()) == packed.nbytes
    loaded = IndexedScaleCorrection.load(packed_path).to("cpu")
    assert loaded.shape == packed.shape and loaded.order == order and loaded.orientation == orientation
    assert loaded.nbytes == packed.nbytes and loaded.ranks == packed.ranks
    x = torch.randn(2, 3, 64, generator=torch.Generator().manual_seed(11))
    for idx in range(original.shape[0]):
        torch.testing.assert_close(packed.base.selected_scales(idx).view(torch.int16),
                                   original.base.scales[idx].view(torch.int16), rtol=0, atol=0)
        torch.testing.assert_close(packed.base.selected_scales(idx, 2, 19).view(torch.int16),
                                   original.base.scales[idx, 2:19].view(torch.int16), rtol=0, atol=0)
        torch.testing.assert_close(packed.expert_weight(idx), original.expert_weight(idx), rtol=0, atol=0)
        torch.testing.assert_close(loaded.expert_weight(idx), original.expert_weight(idx), rtol=0, atol=0)
        for dtype in (torch.float32, torch.bfloat16):
            inputs = x.to(dtype)
            torch.testing.assert_close(packed.apply(idx, inputs), original.apply(idx, inputs), rtol=0, atol=0)
            torch.testing.assert_close(loaded.apply(idx, inputs), original.apply(idx, inputs), rtol=0, atol=0)


def test_selected_vector_view_native_dispatch_parity():
    original = make_hybrid("output")
    packed = pack_hybrid_scales(original)
    calls = []

    class Lookup:
        def apply(self, codec, idx, x, *, fallback):
            assert isinstance(codec, VectorCodebook) and codec.shape[0] == 1 and idx == 0 and not fallback
            calls.append(codec.codes.clone())
            return codec.apply(idx, x)

    x = torch.randn(8, 64, generator=torch.Generator().manual_seed(6))
    for idx in range(original.shape[0]):
        selected = packed.base.selected_vector_view(idx)
        torch.testing.assert_close(selected.codes[:, 0], original.base.codes[:, idx], rtol=0, atol=0)
        torch.testing.assert_close(selected.scales[0].view(torch.int16), original.base.scales[idx].view(torch.int16), rtol=0, atol=0)
        actual = Lookup().apply(selected, 0, x, fallback=False) + packed.correction.apply(idx, x)
        torch.testing.assert_close(actual, original.apply(idx, x), rtol=0, atol=0)
    assert len(calls) == original.shape[0]


@pytest.mark.parametrize("orientation", ["input", "output"])
def test_no_saving_falls_back_to_exact_original_hybrid(orientation):
    base = VectorCodebook((1, 1, 4), 4, 4,
                          torch.tensor([[[0., 0., 0., 0.], [1., 1., 1., 1.]]], dtype=torch.float16),
                          torch.ones(1, 1, 1, 1, dtype=torch.uint8), torch.ones(1, 1, 1, dtype=torch.float16))
    original = make_hybrid(orientation, base=base)
    assert pack_hybrid_scales(original) is original


@pytest.mark.parametrize("mutation", ["orientation", "wrong_factor_format", "output_order", "namespace", "missing", "shape"])
def test_rejects_malformed_indexed_hybrid_state(tmp_path, mutation):
    packed = pack_hybrid_scales(make_hybrid("output"))
    tensors, metadata = packed.tensor_state()
    tensors, metadata = dict(tensors), copy.deepcopy(metadata)
    if mutation == "orientation":
        metadata["orientation"] = "other"
    elif mutation == "wrong_factor_format":
        metadata["orientation"] = "input"
    elif mutation == "output_order":
        metadata["order"] = "factor-first"
    elif mutation == "namespace":
        tensors["foreign"] = torch.zeros(1)
    elif mutation == "missing":
        tensors.pop(next(name for name in tensors if name.startswith("vq.")))
    else:
        metadata["correction"]["shape"] = [3, 33, 64]
    path = tmp_path / "bad.safetensors"
    _save_safetensors(path, tensors, metadata)
    with pytest.raises(ValueError):
        IndexedScaleCorrection.load(path)


def test_type_shape_order_and_device_guards():
    original = make_hybrid("input")
    packed = pack_hybrid_scales(original)
    with pytest.raises(TypeError, match="IndexedScaleVectorCodebook"):
        IndexedScaleCorrection(original.base, original.correction)
    with pytest.raises(TypeError, match="input/output shared"):
        IndexedScaleCorrection(packed.base, object())
    with pytest.raises(TypeError, match="quantized correction"):
        pack_hybrid_scales(original.base)
    with pytest.raises(ValueError, match="order"):
        IndexedScaleCorrection(packed.base, original.correction, "other")
    smaller = factorize_group(torch.ones(1, 32, 64), rank=3, group_size=2, quant_group_size=8)
    with pytest.raises(ValueError, match="shapes"):
        IndexedScaleCorrection(packed.base, smaller)
    group = replace(original.correction.groups[0], basis=original.correction.groups[0].basis.to("meta"))
    mixed = replace(original.correction, groups=(group, *original.correction.groups[1:]))
    with pytest.raises(ValueError, match="device"):
        IndexedScaleCorrection(packed.base, mixed)
