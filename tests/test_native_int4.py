"""Native packed INT4 reference tests using the explicitly built shared DLL."""
from __future__ import annotations

import ctypes
import os

import pytest
import torch
import torch.nn.functional as F

from tensorforge.codec import PackedInt4, pack_int4
from tensorforge.native_int4 import NativeInt4, native_int4_workspace_bytes
from tensorforge.native_lookup import ABI_VERSION, NativeLookup


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("TENSORFORGE_NATIVE_LOOKUP")
    if not path:
        pytest.skip("TENSORFORGE_NATIVE_LOOKUP must point to an explicitly trusted, built library")
    return NativeInt4(path)


def _codec(shape=(5, 11), group=3):
    return pack_int4(torch.randn(shape, generator=torch.Generator().manual_seed(13)), group)


def test_explicit_path_and_required_abi_symbol(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        NativeInt4(tmp_path / "missing.dll")
    with pytest.raises(ValueError, match="must be a file"):
        NativeInt4(tmp_path)
    path = tmp_path / "bad.dll"
    path.write_bytes(b"not machine code")
    with pytest.raises(OSError):
        NativeInt4(path)

    class WrongABI:
        tf_lookup_abi_version = staticmethod(lambda: 99)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: WrongABI())
    with pytest.raises(ValueError, match="ABI mismatch"):
        NativeInt4(path)

    class MissingFunction:
        tf_lookup_abi_version = staticmethod(lambda: ABI_VERSION)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: MissingFunction())
    with pytest.raises(ValueError, match="INT4 ABI exports"):
        NativeInt4(path)


@pytest.mark.parametrize("shape,group", [((5, 11), 3), ((3, 9), 3), ((3, 5), 9), ((2, 13), 1), ((7, 16), 8)])
def test_tail_odd_group_cross_row_nibbles_and_batched_shapes(library, shape, group):
    codec = _codec(shape, group)
    generator = torch.Generator().manual_seed(9)
    for leading in ((), (1,), (8,), (2, 3), (0, 3)):
        x = torch.randn((*leading, shape[1]), generator=generator)
        expected = F.linear(x, codec.dequantize())
        result = library.apply(codec, x, fallback=False)
        assert result.shape == (*leading, shape[0])
        torch.testing.assert_close(result, expected, rtol=3e-4, atol=3e-5)


def test_native_path_does_not_decode_weights(library, monkeypatch):
    codec = _codec()
    x = torch.randn(3, 11)
    expected = F.linear(x, codec.dequantize())
    monkeypatch.setattr(PackedInt4, "dequantize", lambda *_: pytest.fail("native INT4 must not decode dense weights"))
    torch.testing.assert_close(library.apply(codec, x, fallback=False), expected, rtol=3e-4, atol=3e-5)


def test_workspace_exact_numerical_scratch_and_selected_payload_copies(library):
    original = _codec()
    codes = torch.empty(original.codes.numel() * 2, dtype=torch.uint8)
    codes[::2] = original.codes
    scales = torch.empty(original.scales.shape[0], original.scales.shape[1] * 2, dtype=torch.float16)
    scales[:, ::2] = original.scales
    codec = PackedInt4(codes[::2], scales[:, ::2], original.shape, original.group_size)
    x = torch.randn(3, 2, 11).transpose(0, 1)
    assert not codec.codes.is_contiguous() and not codec.scales.is_contiguous() and not x.is_contiguous()
    workspace = native_int4_workspace_bytes(codec, x)
    assert workspace["decoded_fp32_scale_bytes"] == 5 * 4 * 4
    assert workspace["selected_code_copy_bytes"] == codec.codes.numel()
    assert workspace["selected_scale_copy_bytes"] == codec.scales.numel() * 2
    assert workspace["input_copy_bytes"] == x.numel() * 4
    assert workspace["returned_output_bytes"] == 6 * 5 * 4
    budget = workspace["total_explicit_workspace_bytes"]
    assert budget == sum(value for key, value in workspace.items() if key not in ("returned_output_bytes", "total_explicit_workspace_bytes"))
    expected = F.linear(x, original.dequantize())
    torch.testing.assert_close(library.apply(codec, x, max_workspace_bytes=budget, fallback=False), expected,
                               rtol=3e-4, atol=3e-5)
    with pytest.raises(ValueError, match="workspace exceeds"):
        library.apply(codec, x, max_workspace_bytes=budget - 1, fallback=False)
    torch.testing.assert_close(library.apply(codec, x, max_workspace_bytes=budget - 1), expected)
    assert all(value == 0 for value in native_int4_workspace_bytes(codec, torch.empty(0, 11)).values())


def test_fp16_subnormal_scales_and_nibble_zero(library):
    codec = PackedInt4(torch.tensor([0xf0, 0x88], dtype=torch.uint8),
                       torch.tensor([[2**-24]], dtype=torch.float16), (1, 3), 3)
    x = torch.tensor([[1., 2., 3.], [100., -20., 2.]])
    expected = F.linear(x, codec.dequantize())
    assert codec.dequantize()[0, 0] == -8 * 2**-24
    torch.testing.assert_close(library.apply(codec, x, fallback=False), expected, rtol=1e-6, atol=1e-10)


def test_fallback_dtype_autocast_lazy_view_reverse_gradient_and_forward_dual(library):
    codec = _codec()
    x = torch.randn(2, 11)
    for other in (x.double(), x.bfloat16(), torch._neg_view(x)):
        expected = F.linear(other, codec.dequantize(other.dtype))
        torch.testing.assert_close(library.apply(codec, other), expected)
        with pytest.raises(ValueError, match="CPU FP32 inference"):
            library.apply(codec, other, fallback=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = F.linear(x, codec.dequantize())
        actual = library.apply(codec, x)
        assert actual.dtype == expected.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="autocast"):
            library.apply(codec, x, fallback=False)
    grad_x = x.clone().requires_grad_()
    actual = library.apply(codec, grad_x)
    actual.sum().backward()
    expected_gradient = codec.dequantize().sum(dim=0).expand_as(x)
    torch.testing.assert_close(grad_x.grad, expected_gradient)
    with pytest.raises(ValueError, match="gradients"):
        library.apply(codec, grad_x, fallback=False)
    with torch.no_grad():
        torch.testing.assert_close(library.apply(codec, grad_x, fallback=False), F.linear(x, codec.dequantize()),
                                   rtol=3e-4, atol=3e-5)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        actual = torch.autograd.forward_ad.unpack_dual(library.apply(codec, dual))
        reference = torch.autograd.forward_ad.unpack_dual(F.linear(dual, codec.dequantize()))
        assert actual.tangent is not None
        torch.testing.assert_close(actual.primal, reference.primal)
        torch.testing.assert_close(actual.tangent, reference.tangent)
        with pytest.raises(ValueError, match="gradients"):
            library.apply(codec, dual, fallback=False)


def test_extreme_group_dot_range_uses_reference(library):
    codec = pack_int4(torch.full((1, 2), 2**-24), 2)
    x = torch.tensor([[3e38, 3e38]])
    expected = F.linear(x, codec.dequantize())
    assert torch.isfinite(expected).all()
    with pytest.raises(RuntimeError, match="numeric range"):
        library.apply(codec, x, fallback=False)
    torch.testing.assert_close(library.apply(codec, x), expected)
    nonfinite = torch.full((1, 2), float("inf"))
    with pytest.raises(RuntimeError, match="numeric range"):
        library.apply(codec, nonfinite, fallback=False)
    torch.testing.assert_close(library.apply(codec, nonfinite), F.linear(nonfinite, codec.dequantize()), equal_nan=True)


def test_invalid_payload_geometry_scale_and_abi_capacity(library):
    codec = _codec()
    x = torch.randn(2, 11)
    for value in (0.0, -1.0, float("inf"), float("nan")):
        mutated = PackedInt4(codec.codes.clone(), codec.scales.clone(), codec.shape, codec.group_size)
        mutated.scales[0, 0] = value
        with pytest.raises(RuntimeError, match="FP16 scale"):
            library.apply(mutated, x)
    mutated = PackedInt4(codec.codes.clone(), codec.scales.clone(), codec.shape, codec.group_size)
    mutated.codes.resize_(1)
    with pytest.raises(ValueError, match="capacity"):
        library.apply(mutated, x)
    with pytest.raises(ValueError, match="2D"):
        library.apply(pack_int4(torch.randn(2, 3, 11), 3), x)
    with pytest.raises(ValueError, match="input dimension"):
        library.apply(codec, torch.randn(2, 10))
    with pytest.raises(ValueError, match="share a device"):
        library.apply(codec, torch.empty(2, 11, device="meta"))
    with pytest.raises(ValueError, match="max_workspace_bytes"):
        library.apply(codec, x, max_workspace_bytes=2**128)
    # Direct ABI checks fail before reading null pointers. Counts are element
    # counts, not bytes, and odd values must round up one nibble.
    status = library._function(None, 0, None, 0, None, 0, None, 0, 1, 3, 9, 3, 64)
    assert status == 1
    huge = ctypes.c_size_t(-1).value
    status = library._function(None, 0, None, 0, None, 0, None, 0, huge, huge, huge, 3, 64)
    assert status == 2


def test_cli_opt_in_and_native_matched_slice_smoke(library, monkeypatch):
    from benchmarks import benchmark_codebook_lookup as benchmark

    monkeypatch.setattr(benchmark, "load_pinned_w2", lambda *_: pytest.fail("invalid CLI must not load model weights"))
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--native-int4"])
    assert exc.value.code == 2
    weights = torch.randn(2, 5, 11, generator=torch.Generator().manual_seed(31))
    native = NativeLookup(library.library)
    report = benchmark.run_slice(weights, batches=(1, 3), configurations=((4, 1),), warmup=0, repeats=1,
                                 fit_settings={"scale_group_size": 8, "codebook_size": 8,
                                               "sample_size": 20, "iterations": 2, "chunk_size": 8},
                                 native=native, native_int4=library)
    int4, vq = report["variants"]["int4"], report["variants"]["vq1x4"]
    assert int4["native_int4_equivalence"]["passed"] and vq["native_lookup_equivalence"]["passed"]
    assert int4["native_int4_execution_timing"]["1"]["expert_calls_per_sample"] == 2
    assert int4["native_int4_explicit_workspace_bytes"]["1"]["decoded_fp32_scale_bytes"] == 5 * 2 * 4
    assert vq["native_lookup_speedup_vs_native_int4"]["1"] > 0
    assert int4["stored_payload_bytes"] == sum(pack_int4(weight, 8).nbytes for weight in weights)
    with pytest.raises(ValueError, match="same explicit local library"):
        benchmark.run_slice(weights, native_int4=library)
