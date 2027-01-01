"""Optional ABI1 direct indexed-scale native lookup correctness and safety."""

import ctypes
from dataclasses import replace
import os

import pytest
import torch

from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook, _pack_scale_ids, pack_indexed_scales
from tensorforge.native_lookup import NativeLookup, native_indexed_workspace_bytes
from tensorforge.vector_codebook import pack_vector_codebook


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("TENSORFORGE_NATIVE_LOOKUP")
    if not path:
        pytest.skip("TENSORFORGE_NATIVE_LOOKUP must point to a trusted built library")
    result = NativeLookup(path)
    if not result.supports_indexed_scales:
        pytest.skip("ABI1 library lacks optional indexed-scale export")
    return result


def _fixture(stages=2, unique=5, block_size=4, scale_group_size=8):
    rng = torch.Generator().manual_seed(23)
    shape = (3, 7, 11)
    source = pack_vector_codebook(torch.randn(shape, generator=rng), block_size=block_size,
                                  scale_group_size=scale_group_size, codebook_size=8, stages=stages,
                                  iterations=2, sample_size=30, chunk_size=7)
    count = source.scales.numel()
    table = torch.tensor([2**-24, .25, 1., 2., 65504.], dtype=torch.float16)[:unique]
    scales = table[torch.arange(count) % unique].reshape(source.scales.shape)
    ordinary = replace(source, scales=scales)
    codec = pack_indexed_scales(ordinary)
    assert isinstance(codec, IndexedScaleVectorCodebook)
    return ordinary, codec


@pytest.mark.parametrize("stages,unique", [(1, 1), (1, 5), (2, 5)])
def test_direct_native_bitwise_parity_no_python_scale_materialization(library, stages, unique, monkeypatch):
    original, codec = _fixture(stages=stages, unique=unique)
    inputs = [torch.randn(11), torch.randn(2, 3, 11).transpose(0, 1), torch.empty(2, 0, 11)]
    expected = {(idx, j): library.apply(original, idx, x, fallback=False)
                for idx in range(original.shape[0]) for j, x in enumerate(inputs)}
    assert codec.scale_bits == (unique - 1).bit_length()
    if unique > 1:
        assert codec.shape[1] * codec.scale_shape[-1] * codec.scale_bits % 8 != 0

    def forbidden(*args, **kwargs):
        pytest.fail("indexed native path must not create a selected Python scale view or decode weights")

    for name in ("selected_scales", "selected_vector_view", "expert_weight", "_decode_rows", "apply"):
        monkeypatch.setattr(IndexedScaleVectorCodebook, name, forbidden)
    for idx in range(original.shape[0]):
        for j, x in enumerate(inputs):
            actual = library.apply_indexed(codec, idx, x, fallback=False)
            torch.testing.assert_close(actual, expected[idx, j], rtol=0, atol=0)


@pytest.mark.parametrize("bits", [9, 15])
def test_indexed_large_bit_width_three_byte_selected_gathers(library, bits):
    original, _ = _fixture()
    count = original.scales.numel()
    size = (1 << (bits - 1)) + 1
    table = torch.arange(1, size + 1, dtype=torch.int16).view(torch.float16)
    ids = (torch.arange(count) * 131) % size
    ids[::3] = size - 1
    scale_codes = _pack_scale_ids(count, bits, lambda start, stop: ids[start:stop])
    ordinary = replace(original, scales=table[ids].reshape(original.scales.shape))
    codec = IndexedScaleVectorCodebook(original.shape, original.block_size, original.scale_group_size,
                                       original.codebooks, original.codes, table, scale_codes, bits)
    x = torch.randn(3, original.shape[-1])
    for idx in range(original.shape[0]):
        torch.testing.assert_close(library.apply_indexed(codec, idx, x, fallback=False),
                                   library.apply(ordinary, idx, x, fallback=False), rtol=0, atol=0)


def test_indexed_workspace_and_exotic_packed_views(library):
    original, codec = _fixture()

    def stride_last(tensor):
        padded = torch.empty((*tensor.shape[:-1], 2 * tensor.shape[-1]), dtype=tensor.dtype)
        padded[..., ::2] = tensor
        return padded[..., ::2]

    exotic = replace(codec, codebooks=stride_last(codec.codebooks), codes=stride_last(codec.codes),
                     scale_table=stride_last(codec.scale_table), scale_codes=stride_last(codec.scale_codes))
    x = torch.randn(3, 2, 11).transpose(0, 1)
    normal = native_indexed_workspace_bytes(codec, 1, x.contiguous())
    assert normal["indexed_scale_table_validation_bytes"] == 4096
    assert not normal["scale_table_copy_bytes"] and not normal["packed_scale_codes_copy_bytes"]
    sizes = native_indexed_workspace_bytes(exotic, 1, x)
    assert sizes["selected_code_copy_bytes"] == codec.codes[:, 1].numel()
    assert sizes["selected_code_copy_bytes"] < codec.codes.numel()
    assert sizes["scale_table_copy_bytes"] == codec.scale_table.numel() * 2
    assert sizes["packed_scale_codes_copy_bytes"] == codec.scale_codes.numel()
    assert sizes["dictionary_copy_bytes"] == codec.codebooks.numel() * 2
    assert sizes["input_copy_bytes"] == x.numel() * 4
    assert sizes["fp32_selected_scale_bytes"] == codec.scale_shape[1] * codec.scale_shape[2] * 4
    assert sizes["total_explicit_workspace_bytes"] == sum(v for k, v in sizes.items()
                                                          if k not in ("returned_output_bytes", "total_explicit_workspace_bytes"))
    assert all(v == 0 for v in native_indexed_workspace_bytes(codec, 1, torch.empty(0, 11)).values())
    expected = library.apply(original, 1, x, fallback=False)
    cap = sizes["total_explicit_workspace_bytes"]
    torch.testing.assert_close(library.apply_indexed(exotic, 1, x, max_workspace_bytes=cap, fallback=False),
                               expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="workspace exceeds"):
        library.apply_indexed(exotic, 1, x, max_workspace_bytes=cap - 1, fallback=False)
    torch.testing.assert_close(library.apply_indexed(exotic, 1, x, max_workspace_bytes=cap - 1), exotic.apply(1, x))


def test_old_abi1_optional_symbol_missing(tmp_path, monkeypatch):
    path = tmp_path / "old.dll"
    path.write_bytes(b"fixture")

    class OldABI:
        tf_lookup_abi_version = staticmethod(lambda: 1)
        tf_lookup_fp32 = staticmethod(lambda *_: 0)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: OldABI())
    old = NativeLookup(path)
    assert not old.supports_indexed_scales and old.abi_version == 1
    _, codec = _fixture()
    x = torch.randn(2, 11)
    torch.testing.assert_close(old.apply_indexed(codec, 0, x), codec.apply(0, x))
    with pytest.raises(ValueError, match="export unavailable"):
        old.apply_indexed(codec, 0, x, fallback=False)


def test_indexed_autocast_dtype_alignment_gradients_and_numeric_fallback(library):
    _, codec = _fixture()
    _, unaligned = _fixture(scale_group_size=3)
    x = torch.randn(2, 11)
    for candidate, inputs in ((unaligned, x), (codec, x.double()), (codec, x.clone().requires_grad_()),
                              (codec, torch._neg_view(x))):
        torch.testing.assert_close(library.apply_indexed(candidate, 0, inputs), candidate.apply(0, inputs))
        with pytest.raises(ValueError, match="aligned CPU FP32 inference"):
            library.apply_indexed(candidate, 0, inputs, fallback=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(library.apply_indexed(codec, 0, x), codec.apply(0, x))
        with pytest.raises(ValueError, match="autocast"):
            library.apply_indexed(codec, 0, x, fallback=False)
    grad_input = x.detach().clone().requires_grad_(True)
    library.apply_indexed(codec, 0, grad_input).sum().backward()
    assert grad_input.grad is not None
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        expected = torch.autograd.forward_ad.unpack_dual(codec.apply(0, dual))
        got = torch.autograd.forward_ad.unpack_dual(library.apply_indexed(codec, 0, dual))
        torch.testing.assert_close(got.primal, expected.primal)
        torch.testing.assert_close(got.tangent, expected.tangent)
        with pytest.raises(ValueError, match="active gradients"):
            library.apply_indexed(codec, 0, dual, fallback=False)
    # Finite ordinary output, but the unscaled LUT construction overflows.
    risky = IndexedScaleVectorCodebook((1, 2, 1), 1, 1,
                                      torch.tensor([[[0.], [65504.]]], dtype=torch.float16),
                                      torch.ones(1, 1, 2, 1, dtype=torch.uint8),
                                      torch.tensor([2**-24], dtype=torch.float16), torch.empty(0, dtype=torch.uint8), 0)
    big = torch.tensor([[1e35]])
    assert torch.isfinite(risky.apply(0, big)).all()
    torch.testing.assert_close(library.apply_indexed(risky, 0, big), risky.apply(0, big))
    with pytest.raises(RuntimeError, match="numeric range"):
        library.apply_indexed(risky, 0, big, fallback=False)


def test_native_indexed_abi_geometry_capacity_tail_and_selected_ids(library):
    _, codec = _fixture()
    x = torch.randn(1, 11)
    selected = codec.codes[:, 0]
    stages, out, blocks = selected.shape
    stride = selected.stride(0)
    span = (stages - 1) * stride + out * blocks
    table, packed = codec.scale_table, codec.scale_codes
    output = torch.empty(1, out)
    total = codec.shape[0] * out * codec.scale_shape[-1]
    args = [x.data_ptr(), x.numel(), selected.data_ptr(), span, stride,
            table.data_ptr(), table.numel(), packed.data_ptr(), packed.numel(), codec.scale_bits, total, 0,
            codec.codebooks.data_ptr(), codec.codebooks.numel(), output.data_ptr(), output.numel(),
            1, out, codec.shape[-1], stages, codec.codebook_size, codec.block_size, codec.scale_group_size, 64 * 2**20]

    def call(index, value):
        changed = args.copy()
        changed[index] = value
        return library._indexed_function(*changed)

    assert library._indexed_function(*args) == 0
    assert call(6, 0) == 1  # empty table
    assert call(8, packed.numel() - 1) == 1  # short packed byte buffer
    assert call(9, 4) == 1  # noncanonical width
    assert call(10, total - 1) == 1  # not whole expert bank
    assert call(11, 1) == 1  # non-expert logical offset
    assert call(11, total) == 1  # selected interval out of bounds
    assert call(23, 1) == 2  # insufficient native workspace
    assert call(17, ctypes.c_size_t(-1).value) == 2  # geometry overflow
    table[1] = table[0]
    assert library._indexed_function(*args) == 3  # nonunique table
    table[1] = .25
    table[1] = 0
    assert library._indexed_function(*args) == 3
    table[1] = .25
    packed[0] |= 7  # selected ID >= dictionary size
    assert library._indexed_function(*args) == 3
    with pytest.raises(RuntimeError, match="code index or FP16 payload"):
        library.apply_indexed(codec, 0, x, fallback=True)
    # Other experts are not scanned/decoded. Restore selected bits before
    # testing malformed global tail padding.
    library.apply_indexed(codec, 1, x, fallback=False)
    packed[0] &= 0xF8
    packed[-1] |= 0x80
    assert library._indexed_function(*args) == 3

def test_indexed_payload_gradient_and_forward_dual_fallback(library):
    _, codec = _fixture()
    x = torch.randn(2, 11)
    trainable_table = codec.scale_table.detach().clone().requires_grad_()
    trainable = replace(codec, scale_table=trainable_table)
    library.apply_indexed(trainable, 0, x).sum().backward()
    assert trainable_table.grad is not None
    with pytest.raises(ValueError, match="active gradients"):
        library.apply_indexed(trainable, 0, x, fallback=False)
    with torch.autograd.forward_ad.dual_level():
        for name in ("scale_table", "codebooks"):
            value = getattr(codec, name)
            dual = torch.autograd.forward_ad.make_dual(value, torch.ones_like(value))
            candidate = replace(codec, **{name: dual})
            reference = torch.autograd.forward_ad.unpack_dual(candidate.apply(0, x))
            actual = torch.autograd.forward_ad.unpack_dual(library.apply_indexed(candidate, 0, x))
            torch.testing.assert_close(actual.primal, reference.primal)
            torch.testing.assert_close(actual.tangent, reference.tangent)
            with pytest.raises(ValueError, match="active gradients"):
                library.apply_indexed(candidate, 0, x, fallback=False)


@pytest.mark.parametrize("field,mutation", [
    ("codebooks", lambda value: value.to(torch.uint8)),
    ("codebooks", lambda value: value.reshape(-1)),
    ("codes", lambda value: value.to(torch.float16)),
    ("codes", lambda value: value[:, :, :-1]),
    ("scale_table", lambda value: value.to(torch.uint8)),
    ("scale_table", lambda value: value.reshape(1, -1)),
    ("scale_table", lambda value: value[:-1]),
    ("scale_codes", lambda value: value.to(torch.int16)),
    ("scale_codes", lambda value: value[:-1]),
])
def test_indexed_mutated_payload_rejected_before_native_or_fallback(library, monkeypatch, field, mutation):
    _, codec = _fixture()
    tensor = getattr(codec, field)
    tensor.data = mutation(tensor)

    def forbidden(*args, **kwargs):
        pytest.fail("malformed indexed metadata must not reach native or fallback")

    monkeypatch.setattr(library, "_indexed_function", forbidden)
    monkeypatch.setattr(IndexedScaleVectorCodebook, "apply", forbidden)
    for fallback in (False, True):
        with pytest.raises(ValueError, match="invalid native lookup payload"):
            library.apply_indexed(codec, 0, torch.ones(11), fallback=fallback)
    with pytest.raises(ValueError, match="invalid native lookup payload"):
        native_indexed_workspace_bytes(codec, 0, torch.ones(11))


def test_indexed_mutated_width_device_and_truncated_storage_rejected(library, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("malformed indexed metadata must not reach native")

    monkeypatch.setattr(library, "_indexed_function", forbidden)
    _, codec = _fixture()
    object.__setattr__(codec, "scale_bits", 9)
    with pytest.raises(ValueError, match="scale bit width"):
        library.apply_indexed(codec, 0, torch.ones(11))
    _, codec = _fixture()
    object.__setattr__(codec, "scale_table", torch.empty_like(codec.scale_table, device="meta"))
    with pytest.raises(ValueError, match="indexed scale devices"):
        library.apply_indexed(codec, 0, torch.ones(11))
    _, codec = _fixture()
    packed = codec.scale_codes.clone()
    codec = replace(codec, scale_codes=packed)
    packed.untyped_storage().resize_(packed.untyped_storage().nbytes() - 1)
    with pytest.raises(ValueError, match="storage span"):
        library.apply_indexed(codec, 0, torch.ones(11), fallback=False)
