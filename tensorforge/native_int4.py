"""Explicit-load native CPU FP32 reference for existing PackedInt4 matrices.

Only a trusted local ABI-v1 library is loaded. The standard PackedInt4
reference remains available for unsupported inputs, gradients or budgets.
The native operator reads nibbles directly and never decodes a dense weight.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .codec import PackedInt4, _positive_int
from .native_lookup import ABI_VERSION, DEFAULT_WORKSPACE_BYTES


_STATUS = {
    1: "invalid native INT4 geometry or buffer capacity",
    2: "native INT4 workspace limit or integer overflow",
    3: "invalid native INT4 FP16 scale payload",
    4: "native INT4 allocation failed",
    5: "unexpected native INT4 failure",
    6: "native INT4 numeric range exceeds conservative FP32 safety bound",
}


def _validate_input(codec: PackedInt4, x: torch.Tensor) -> None:
    if not isinstance(codec, PackedInt4):
        raise TypeError("codec must be a PackedInt4")
    # One 2D matrix is the storage unit used by the existing per-expert INT4
    # baseline. A whole bank may share a byte across expert boundaries.
    if len(codec.shape) != 2 or any(type(size) is not int or size <= 0 for size in codec.shape):
        raise ValueError("native INT4 requires a 2D packed expert matrix")
    out, inp = codec.shape
    _positive_int(codec.group_size, "group_size")
    groups = (inp + codec.group_size - 1) // codec.group_size
    values = out * groups * codec.group_size
    if (codec.codes.dtype != torch.uint8 or codec.codes.layout != torch.strided or codec.codes.ndim != 1
            or codec.codes.numel() != (values + 1) // 2 or codec.scales.dtype != torch.float16
            or codec.scales.layout != torch.strided or tuple(codec.scales.shape) != (out, groups)
            or codec.scales.device != codec.codes.device):
        raise ValueError("invalid packed INT4 tensor geometry or capacity")
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or not x.is_floating_point()
            or x.ndim == 0 or x.shape[-1] != inp):
        raise ValueError("input must be a floating strided tensor with the encoded input dimension")
    if x.device != codec.codes.device:
        raise ValueError("input and packed INT4 must share a device")


def _native_supported(codec: PackedInt4, x: torch.Tensor) -> bool:
    return (x.device.type == "cpu" and x.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
            and not any(tensor.is_neg() or tensor.is_conj() for tensor in (x, codec.codes, codec.scales)))


def native_int4_workspace_bytes(codec: PackedInt4, x: torch.Tensor) -> dict[str, int]:
    """Explicit native scratch and input/payload copies, excluding output.

    The native code decodes selected matrix scales into FP32 once per call.
    Codes remain packed. Contiguous copies are needed only for noncontiguous
    selected payload tensors or activations. This is not a process RSS bound.
    """
    _validate_input(codec, x)
    if not _native_supported(codec, x):
        raise ValueError("native INT4 workspace requires CPU FP32 input without autocast or lazy negative views")
    out, inp = codec.shape
    active = x.numel() > 0
    components = {
        "decoded_fp32_scale_bytes": codec.scales.numel() * 4 if active else 0,
        "selected_code_copy_bytes": codec.codes.numel() if active and not codec.codes.is_contiguous() else 0,
        "selected_scale_copy_bytes": codec.scales.numel() * 2 if active and not codec.scales.is_contiguous() else 0,
        "input_copy_bytes": x.numel() * 4 if active and not x.is_contiguous() else 0,
    }
    components["total_explicit_workspace_bytes"] = sum(components.values())
    components["returned_output_bytes"] = (x.numel() // inp) * out * 4
    return components


def _reference(codec: PackedInt4, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, codec.dequantize(x.dtype))


class NativeInt4:
    """Native INT4 projection from an explicitly trusted local ABI-v1 library.

    Concurrent callers have independent numerical scratch. Packed buffers and
    activations must remain unmodified for the duration of a call.
    """

    def __init__(self, library: str | os.PathLike[str]):
        path = Path(library).resolve(strict=True)
        if not path.is_file():
            raise ValueError("native INT4 library must be a file")
        handle = ctypes.CDLL(str(path))
        try:
            version = handle.tf_lookup_abi_version
            version.argtypes = []
            version.restype = ctypes.c_uint32
            actual = version()
            if actual != ABI_VERSION:
                raise ValueError(f"native lookup ABI mismatch: expected {ABI_VERSION}, got {actual}")
            function = handle.tf_int4_fp32
        except AttributeError as error:
            raise ValueError("native library lacks required INT4 ABI exports") from error
        pointer, count = ctypes.c_void_p, ctypes.c_size_t
        function.argtypes = [pointer, count, pointer, count, pointer, count, pointer, count,
                             count, count, count, count, count]
        function.restype = ctypes.c_int
        self.library = path
        self.abi_version = actual
        self._handle = handle
        self._function = function

    def apply(self, codec: PackedInt4, x: torch.Tensor, *, max_workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
              fallback: bool = True) -> torch.Tensor:
        """Apply a single packed INT4 expert to x, native CPU FP32 inference only."""
        _validate_input(codec, x)
        _positive_int(max_workspace_bytes, "max_workspace_bytes")
        if max_workspace_bytes > ctypes.c_size_t(-1).value:
            raise ValueError("max_workspace_bytes exceeds native size_t range")
        if type(fallback) is not bool:
            raise ValueError("fallback must be boolean")
        gradient_inputs = (x, codec.scales)
        needs_grad = ((torch.is_grad_enabled() and any(tensor.requires_grad for tensor in gradient_inputs))
                      or any(torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
                             for tensor in gradient_inputs))
        if not _native_supported(codec, x) or needs_grad:
            if fallback:
                return _reference(codec, x)
            raise ValueError("native INT4 requires CPU FP32 inference without gradients, autocast or lazy negative views")
        out, inp = codec.shape
        leading = x.shape[:-1]
        if x.numel() == 0:
            return x.new_empty((*leading, out))
        workspace = native_int4_workspace_bytes(codec, x)
        if workspace["total_explicit_workspace_bytes"] > max_workspace_bytes:
            if fallback:
                return _reference(codec, x)
            raise ValueError("native INT4 workspace exceeds max_workspace_bytes")

        inputs = x.contiguous().view(-1, inp)
        codes = codec.codes.contiguous()
        scales = codec.scales.contiguous()
        result = torch.empty((inputs.shape[0], out), dtype=torch.float32, device="cpu")
        status = self._function(
            inputs.data_ptr(), inputs.numel(), codes.data_ptr(), codes.numel(),
            scales.data_ptr(), scales.numel(), result.data_ptr(), result.numel(),
            inputs.shape[0], out, inp, codec.group_size, workspace["decoded_fp32_scale_bytes"],
        )
        if status != 0:
            if status in (2, 4, 6) and fallback:
                return _reference(codec, x)
            raise RuntimeError(_STATUS.get(status, f"unknown native INT4 status {status}"))
        return result.reshape(*leading, out)
