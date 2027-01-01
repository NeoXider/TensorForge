"""Optional explicit-load CPU native activation lookup for VectorCodebook.

The standard codec works without this library. A native library executes local
machine code with this process's privileges. Only load an explicitly selected,
trusted library (for example, the library built from this repository's native
sources). No searching, downloads, installs or automatic loading are performed.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from .codebook_lookup import lookup_supported
from .codec import _positive_int
from .vector_codebook import VectorCodebook, _ceildiv


ABI_VERSION = 1
DEFAULT_WORKSPACE_BYTES = 64 * 1024 * 1024
_STATUS = {
    1: "invalid native lookup geometry or buffer capacity",
    2: "native lookup workspace limit or integer overflow",
    3: "invalid native lookup code index or FP16 payload",
    4: "native lookup allocation failed",
    5: "unexpected native lookup failure",
    6: "native lookup numeric range exceeds conservative FP32 safety bound",
}


def _validate_input(codec: VectorCodebook, idx: int, x: torch.Tensor) -> None:
    if not isinstance(codec, VectorCodebook):
        raise TypeError("codec must be a VectorCodebook")
    codec._check_index(idx)
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or not x.is_floating_point()
            or x.ndim == 0 or x.shape[-1] != codec.shape[-1]):
        raise ValueError("input must be a floating strided tensor with the encoded input dimension")
    if x.device != codec.codes.device:
        raise ValueError("input and codebook must be on the same device")


def _native_codes_layout(codes: torch.Tensor) -> bool:
    stages, rows, blocks = codes.shape
    return (
        (blocks == 1 or codes.stride(-1) == 1)
        and (rows == 1 or codes.stride(-2) == blocks)
        and (stages == 1 or codes.stride(0) >= rows * blocks)
    )


def _native_supported(codec: VectorCodebook, x: torch.Tensor) -> bool:
    # Lazy negative/conjugate views have logical values that can differ from
    # those seen through data_ptr. Autocast changes the reference projection.
    return (lookup_supported(codec, x)
            and not torch.is_autocast_enabled("cpu")
            and not any(tensor.is_neg() or tensor.is_conj()
                        for tensor in (x, codec.codes, codec.codebooks, codec.scales)))


def native_workspace_bytes(codec: VectorCodebook, idx: int, x: torch.Tensor) -> dict[str, int]:
    """Bound explicit native scratch and Python contiguous copies (excluding output).

    For ordinary dense bank storage, stage-strided selected expert codes are
    passed by view and require no copy. A noncontiguous selected code view may
    be copied; the complete bank is never copied. One token LUT is reused for
    any batch size. These are numerical-buffer byte counts, not peak RSS and
    not inclusive of allocator metadata or PyTorch kernel internals.
    """
    _validate_input(codec, idx, x)
    if not _native_supported(codec, x):
        raise ValueError("native workspace requires aligned CPU FP32 geometry without autocast or lazy negative views")
    _, out, inp = codec.shape
    blocks = _ceildiv(inp, codec.block_size)
    groups = _ceildiv(inp, codec.scale_group_size)
    selected_codes = codec.codes[:, idx]
    selected_scales = codec.scales[idx]
    active = x.numel() > 0
    components = {
        "transposed_fp32_dictionary_bytes": codec.codebooks.numel() * 4 if active else 0,
        "fp32_selected_scale_bytes": out * groups * 4 if active else 0,
        "reused_single_token_lut_bytes": codec.stages * blocks * codec.codebook_size * 4 if active else 0,
        "selected_code_copy_bytes": (selected_codes.numel() if active and not _native_codes_layout(selected_codes)
                                     else 0),
        "selected_scale_copy_bytes": (selected_scales.numel() * 2
                                      if active and not selected_scales.is_contiguous() else 0),
        "dictionary_copy_bytes": (codec.codebooks.numel() * 2
                                  if active and not codec.codebooks.is_contiguous() else 0),
        "input_copy_bytes": x.numel() * 4 if active and not x.is_contiguous() else 0,
    }
    components["total_explicit_workspace_bytes"] = sum(components.values())
    components["returned_output_bytes"] = (x.numel() // inp) * out * 4
    return components


class NativeLookup:
    """Native lookup library loaded from a user-specified local path.

    Calls are independent and share no mutable native state. Inputs and packed
    tensors must remain unmodified by other threads while a projection runs.
    """

    def __init__(self, library: str | os.PathLike[str]):
        path = Path(library).resolve(strict=True)
        if not path.is_file():
            raise ValueError("native lookup library must be a file")
        # CDLL assumes the portable C calling convention, including Windows.
        handle = ctypes.CDLL(str(path))
        try:
            version = handle.tf_lookup_abi_version
            version.argtypes = []
            version.restype = ctypes.c_uint32
            actual = version()
            if actual != ABI_VERSION:
                raise ValueError(f"native lookup ABI mismatch: expected {ABI_VERSION}, got {actual}")
            function = handle.tf_lookup_fp32
        except AttributeError as exc:
            raise ValueError("native lookup library lacks required ABI exports") from exc
        p, n = ctypes.c_void_p, ctypes.c_size_t
        function.argtypes = [p, n, p, n, n, p, n, p, n, p, n, n, n, n, n, n, n, n, n]
        function.restype = ctypes.c_int
        self.library = path
        self.abi_version = actual
        self._handle = handle
        self._function = function

    def apply(
        self,
        codec: VectorCodebook,
        idx: int,
        x: torch.Tensor,
        *,
        max_workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
        fallback: bool = True,
    ) -> torch.Tensor:
        """Apply a selected expert; native path is CPU FP32 inference only.

        Unsupported geometry, input type/device, active gradients or explicit
        workspace limit or unsafe numeric range use codec.apply when fallback=True. Invalid native
        payload or ABI errors are reported. A call with fallback=False either
        uses the native path (empty batches return immediately) or raises.
        """
        _validate_input(codec, idx, x)
        _positive_int(max_workspace_bytes, "max_workspace_bytes")
        if max_workspace_bytes > ctypes.c_size_t(-1).value:
            raise ValueError("max_workspace_bytes exceeds native size_t range")
        if type(fallback) is not bool:
            raise ValueError("fallback must be boolean")
        gradient_inputs = (x, codec.scales, codec.codebooks)
        needs_grad = (
            (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in gradient_inputs))
            or any(torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
                   for tensor in gradient_inputs)
        )
        if not _native_supported(codec, x) or needs_grad:
            if fallback:
                return codec.apply(idx, x)
            raise ValueError("native lookup requires aligned CPU FP32 inference without active gradients, autocast or lazy negative views")
        _, out, inp = codec.shape
        leading = x.shape[:-1]
        if x.numel() == 0:
            return x.new_empty((*leading, out))
        workspace = native_workspace_bytes(codec, idx, x)
        if workspace["total_explicit_workspace_bytes"] > max_workspace_bytes:
            if fallback:
                return codec.apply(idx, x)
            raise ValueError("native lookup workspace exceeds max_workspace_bytes")

        # The native ABI understands a strided stage span so a contiguous bank
        # requires no selected-expert code copy. For exotic layouts, only the
        # selected expert's view is made contiguous before passing it.
        inputs = x.contiguous().view(-1, inp)
        codes = codec.codes[:, idx]
        if not _native_codes_layout(codes):
            codes = codes.contiguous()
        scales = codec.scales[idx].contiguous()
        dictionary = codec.codebooks.contiguous()
        result = torch.empty((inputs.shape[0], out), device="cpu", dtype=torch.float32)
        stages, rows, blocks = codes.shape
        stage_stride = codes.stride(0) if stages > 1 else rows * blocks
        code_span = (stages - 1) * stage_stride + rows * blocks
        native_limit = (workspace["transposed_fp32_dictionary_bytes"]
                        + workspace["fp32_selected_scale_bytes"]
                        + workspace["reused_single_token_lut_bytes"])
        status = self._function(
            inputs.data_ptr(), inputs.numel(), codes.data_ptr(), code_span, stage_stride,
            scales.data_ptr(), scales.numel(), dictionary.data_ptr(), dictionary.numel(),
            result.data_ptr(), result.numel(), inputs.shape[0], out, inp,
            stages, codec.codebook_size, codec.block_size, codec.scale_group_size, native_limit,
        )
        if status != 0:
            if status in (2, 4, 6) and fallback:
                return codec.apply(idx, x)
            raise RuntimeError(_STATUS.get(status, f"unknown native lookup status {status}"))
        return result.reshape(*leading, out)
