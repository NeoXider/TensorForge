"""Tests for the optional native ABI; set TENSORFORGE_NATIVE_LOOKUP to run it."""

import ctypes
import os

import pytest
import torch
import torch.nn.functional as F

from tensorforge import native_lookup
from tensorforge.native_lookup import NativeLookup, native_workspace_bytes
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


def _codec(stages=1, block_size=4, scale_group_size=8):
    weights = torch.randn(3, 7, 11, generator=torch.Generator().manual_seed(31))
    return pack_vector_codebook(
        weights, block_size=block_size, scale_group_size=scale_group_size,
        codebook_size=8, stages=stages, sample_size=20, chunk_size=8, iterations=2,
    )


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("TENSORFORGE_NATIVE_LOOKUP")
    if not path:
        pytest.skip("TENSORFORGE_NATIVE_LOOKUP must point to a trusted built library")
    return NativeLookup(path)


def test_explicit_path_and_abi_validation(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        NativeLookup(tmp_path / "missing.dll")
    with pytest.raises(ValueError, match="must be a file"):
        NativeLookup(tmp_path)
    file = tmp_path / "test-library.dll"
    file.write_bytes(b"not loadable machine code")
    with pytest.raises(OSError):
        NativeLookup(file)

    class WrongABI:
        tf_lookup_abi_version = staticmethod(lambda: 99)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: WrongABI())
    with pytest.raises(ValueError, match="ABI mismatch"):
        NativeLookup(file)

    class MissingFunction:
        tf_lookup_abi_version = staticmethod(lambda: native_lookup.ABI_VERSION)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: MissingFunction())
    with pytest.raises(ValueError, match="ABI exports"):
        NativeLookup(file)


def test_native_workspace_exact_components_and_stage_strides():
    codec = _codec(stages=2)
    x = torch.randn(3, 2, 11).transpose(0, 1)
    assert not x.is_contiguous()
    report = native_workspace_bytes(codec, 1, x)
    assert report["transposed_fp32_dictionary_bytes"] == 2 * 8 * 4 * 4
    assert report["fp32_selected_scale_bytes"] == 7 * 2 * 4
    assert report["reused_single_token_lut_bytes"] == 2 * 3 * 8 * 4
    assert report["selected_code_copy_bytes"] == 0
    assert report["selected_scale_copy_bytes"] == 0
    assert report["input_copy_bytes"] == x.numel() * 4
    assert report["returned_output_bytes"] == 6 * 7 * 4
    assert report["total_explicit_workspace_bytes"] == sum(
        v for k, v in report.items() if k not in ("returned_output_bytes", "total_explicit_workspace_bytes")
    )
    empty = native_workspace_bytes(codec, 1, torch.empty(0, 11))
    assert all(value == 0 for value in empty.values())
    with pytest.raises(ValueError, match="aligned"):
        native_workspace_bytes(_codec(scale_group_size=3), 0, torch.randn(1, 11))


def _exotic_storage(codec: VectorCodebook) -> VectorCodebook:
    def stride_last(tensor: torch.Tensor) -> torch.Tensor:
        padded = torch.empty((*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=tensor.dtype)
        padded[..., ::2] = tensor
        return padded[..., ::2]

    return VectorCodebook(codec.shape, codec.block_size, codec.scale_group_size,
                          stride_last(codec.codebooks), stride_last(codec.codes), stride_last(codec.scales))


@pytest.mark.parametrize("stages", [1, 2])
def test_native_tail_shapes_all_experts_no_weight_decode(library, stages, monkeypatch):
    codec = _codec(stages=stages)
    inputs = [torch.randn(11), torch.randn(3, 2, 11).transpose(0, 1), torch.empty(2, 0, 11)]
    expected = {(idx, j): F.linear(x, codec.expert_weight(idx))
                for idx in range(3) for j, x in enumerate(inputs)}

    def forbidden(*args, **kwargs):
        pytest.fail("native aligned path must never decode or fall back")

    monkeypatch.setattr(VectorCodebook, "_decode_rows", forbidden)
    monkeypatch.setattr(VectorCodebook, "expert_weight", forbidden)
    monkeypatch.setattr(VectorCodebook, "apply", forbidden)
    for idx in range(3):
        for j, x in enumerate(inputs):
            actual = library.apply(codec, idx, x, fallback=False)
            torch.testing.assert_close(actual, expected[idx, j], rtol=2e-5, atol=2e-5)


def test_native_strided_payload_copies_only_selected_expert(library):
    codec = _exotic_storage(_codec(stages=2))
    x = torch.randn(2, 11)
    report = native_workspace_bytes(codec, 2, x)
    assert report["selected_code_copy_bytes"] == codec.codes[:, 2].numel()
    assert report["selected_scale_copy_bytes"] == codec.scales[2].numel() * 2
    assert report["dictionary_copy_bytes"] == codec.codebooks.numel() * 2
    assert report["selected_code_copy_bytes"] < codec.codes.numel()
    expected = F.linear(x, codec.expert_weight(2))
    actual = library.apply(codec, 2, x, max_workspace_bytes=report["total_explicit_workspace_bytes"],
                           fallback=False)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_native_binary16_subnormals_and_tail(library):
    # Smallest positive half subnormal survives conversion in both dictionary
    # and row scale, including a two-stage residual and partial last block.
    tiny = 2 ** -24
    codec = VectorCodebook(
        (1, 2, 3), 2, 2,
        torch.tensor([[[0., 0.], [tiny, -tiny]], [[0., 0.], [.5, 1.]]], dtype=torch.float16),
        torch.tensor([[[[1, 1], [1, 0]]], [[[0, 0], [1, 1]]]], dtype=torch.uint8),
        torch.tensor([[[2., 4.], [tiny, tiny]]], dtype=torch.float16),
    )
    x = torch.tensor([[1., -2., 1.]])
    torch.testing.assert_close(library.apply(codec, 0, x, fallback=False),
                               F.linear(x, codec.expert_weight(0)), rtol=0, atol=0)


def test_native_fallback_alignment_dtype_gradient_budget_and_invalid_input(library):
    codec = _codec(stages=2)
    unaligned = _codec(scale_group_size=3)
    x = torch.randn(2, 11)
    for candidate, inputs in ((unaligned, x), (codec, x.double()), (codec, x.clone().requires_grad_())):
        torch.testing.assert_close(library.apply(candidate, 0, inputs), candidate.apply(0, inputs))
        with pytest.raises(ValueError, match="aligned CPU FP32 inference"):
            library.apply(candidate, 0, inputs, fallback=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(library.apply(codec, 0, x), codec.apply(0, x))
        with pytest.raises(ValueError, match="autocast"):
            library.apply(codec, 0, x, fallback=False)
    lazy_negative = torch._neg_view(x)
    torch.testing.assert_close(library.apply(codec, 0, lazy_negative), codec.apply(0, lazy_negative))
    with pytest.raises(ValueError, match="lazy negative"):
        library.apply(codec, 0, lazy_negative, fallback=False)
    requires_grad = x.clone().requires_grad_()
    library.apply(codec, 0, requires_grad).sum().backward()
    assert requires_grad.grad is not None
    with torch.no_grad():
        torch.testing.assert_close(library.apply(codec, 1, requires_grad, fallback=False),
                                   codec.apply(1, requires_grad), rtol=2e-5, atol=2e-5)
    workspace = native_workspace_bytes(codec, 1, x)["total_explicit_workspace_bytes"]
    with pytest.raises(ValueError, match="workspace exceeds"):
        library.apply(codec, 1, x, max_workspace_bytes=workspace - 1, fallback=False)
    torch.testing.assert_close(library.apply(codec, 1, x, max_workspace_bytes=workspace - 1),
                               codec.apply(1, x))
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        library.apply(codec, 0, x, max_workspace_bytes=0)
    with pytest.raises(ValueError, match="size_t"):
        library.apply(codec, 0, x, max_workspace_bytes=2 ** 128)
    with pytest.raises(IndexError):
        library.apply(codec, 3, x)
    with pytest.raises(ValueError, match="input"):
        library.apply(codec, 0, x[..., :-1])
    with pytest.raises(ValueError, match="fallback"):
        library.apply(codec, 0, x, fallback=1)


def test_native_rejects_corrupted_selected_payload(library):
    codec = _codec(stages=2)
    x = torch.randn(2, 11)
    codec.codes[1, 1, 0, 0] = 255
    with pytest.raises(RuntimeError, match="code index or FP16 payload"):
        library.apply(codec, 1, x)
    # A different expert cannot read the corrupted expert's index.
    library.apply(codec, 0, x, fallback=False)
    codec.scales[0, 0, 0] = 0
    with pytest.raises(RuntimeError, match="code index or FP16 payload"):
        library.apply(codec, 0, x)
    codec.scales[0, 0, 0] = 1
    codec.codebooks[0, 1, 0] = float("inf")
    with pytest.raises(RuntimeError, match="code index or FP16 payload"):
        library.apply(codec, 0, x)


def test_native_abi_rejects_capacity_or_overflow_before_access(library):
    # Deliberately null pointers, huge declared geometry. ABI checks the
    # counts/overflow before doing any pointer arithmetic or allocations.
    args = [None, 0, None, 0, 0, None, 0, None, 0, None, 0]
    assert library._function(*args, 1, 2, 4, 1, 8, 2, 3, 8192) == 1
    huge = ctypes.c_size_t(-1).value
    assert library._function(*args, 2, 2, huge, 1, 8, 2, 2, 8192) == 2
    assert library._function(*args, 1, 2, 4, 1, 8, 2, 2, 8192) == 1


def test_native_optional_real_slice_harness_smoke(library):
    from benchmarks.benchmark_codebook_lookup import run_slice

    weights = torch.randn(2, 5, 9, generator=torch.Generator().manual_seed(6))
    report = run_slice(weights, batches=(1, 3), configurations=((4, 2),), warmup=0, repeats=1,
                       fit_settings={"scale_group_size": 8, "codebook_size": 8, "sample_size": 12,
                                     "iterations": 2, "chunk_size": 8}, native=library)
    vq = report["variants"]["vq2x4"]
    assert "error" not in vq, vq
    assert vq["native_lookup_equivalence"]["passed"]
    assert vq["native_lookup_speedup_vs_row_decode"]["1"] > 0
    assert vq["native_lookup_explicit_workspace_bytes"]["1"]["selected_code_copy_bytes"] == 0

def test_native_forward_ad_and_lazy_negative_codes(library):
    codec = _codec(stages=2)
    x = torch.randn(2, 11)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        for candidate, inputs in ((codec, dual), (VectorCodebook(
                codec.shape, codec.block_size, codec.scale_group_size,
                torch.autograd.forward_ad.make_dual(codec.codebooks, torch.ones_like(codec.codebooks)),
                codec.codes, codec.scales), x), (VectorCodebook(
                codec.shape, codec.block_size, codec.scale_group_size, codec.codebooks,
                codec.codes, torch.autograd.forward_ad.make_dual(codec.scales, torch.ones_like(codec.scales))), x)):
            reference = torch.autograd.forward_ad.unpack_dual(candidate.apply(0, inputs))
            fallback = torch.autograd.forward_ad.unpack_dual(library.apply(candidate, 0, inputs))
            torch.testing.assert_close(fallback.primal, reference.primal)
            torch.testing.assert_close(fallback.tangent, reference.tangent)
            with pytest.raises(ValueError, match="active gradients"):
                library.apply(candidate, 0, inputs, fallback=False)
    lazy_codes = torch._neg_view(codec.codes.neg())
    assert lazy_codes.is_neg()
    negative = VectorCodebook(codec.shape, codec.block_size, codec.scale_group_size,
                              codec.codebooks, lazy_codes, codec.scales)
    torch.testing.assert_close(library.apply(negative, 0, x), negative.apply(0, x))
    with pytest.raises(ValueError, match="lazy negative"):
        library.apply(negative, 0, x, fallback=False)


def test_native_extreme_finite_range_uses_reference_or_strictly_rejects(library):
    codec = VectorCodebook(
        (1, 1, 1), 1, 1,
        torch.tensor([[[0.], [65504.]]], dtype=torch.float16),
        torch.tensor([[[[1]]]], dtype=torch.uint8),
        torch.tensor([[[2 ** -24]]], dtype=torch.float16),
    )
    x = torch.tensor([[1e35]])
    expected = codec.apply(0, x)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(library.apply(codec, 0, x), expected)
    with pytest.raises(RuntimeError, match="numeric range"):
        library.apply(codec, 0, x, fallback=False)


@pytest.mark.parametrize("field,mutation", [
    ("codebooks", lambda value: value.to(torch.uint8)),
    ("codebooks", lambda value: value.reshape(-1)),
    ("codes", lambda value: value.to(torch.float16)),
    ("codes", lambda value: value[:, :, :-1]),
    ("scales", lambda value: value.to(torch.uint8)),
    ("scales", lambda value: value.reshape(-1)),
])
def test_ordinary_mutated_payload_rejected_before_native_or_fallback(library, monkeypatch, field, mutation):
    codec = _codec(stages=2)
    tensor = getattr(codec, field)
    tensor.data = mutation(tensor)

    def forbidden(*args, **kwargs):
        pytest.fail("malformed payload must never reach the native pointer call or decoded fallback")

    monkeypatch.setattr(library, "_function", forbidden)
    monkeypatch.setattr(VectorCodebook, "apply", forbidden)
    for fallback in (False, True):
        with pytest.raises(ValueError, match="invalid native lookup payload"):
            library.apply(codec, 0, torch.ones(11), fallback=fallback)
    with pytest.raises(ValueError, match="invalid native lookup payload"):
        native_workspace_bytes(codec, 0, torch.ones(11))


def test_ordinary_mutated_device_and_truncated_storage_rejected(library, monkeypatch):
    from dataclasses import replace

    def forbidden(*args, **kwargs):
        pytest.fail("malformed storage must not reach native")

    monkeypatch.setattr(library, "_function", forbidden)
    codec = _codec(stages=2)
    object.__setattr__(codec, "scales", torch.empty_like(codec.scales, device="meta"))
    with pytest.raises(ValueError, match="scale devices"):
        library.apply(codec, 0, torch.ones(11))
    original = _codec(stages=2)
    # A valid noncontiguous tensor can also have its backing storage resized
    # later. Reject before contiguous() attempts to copy an invalid span.
    padded = torch.empty((*original.codebooks.shape[:-1], 2 * original.codebooks.shape[-1]), dtype=torch.float16)
    padded[..., ::2] = original.codebooks
    codec = replace(original, codebooks=padded[..., ::2])
    padded.untyped_storage().resize_(padded.untyped_storage().nbytes() - 4)
    with pytest.raises(ValueError, match="storage span"):
        library.apply(codec, 0, torch.ones(11), fallback=False)
