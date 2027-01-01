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
from .codec import _positive_int, _shape_tuple
from .indexed_scale_codebook import IndexedScaleVectorCodebook
from .vector_codebook import VectorCodebook, _ceildiv


ABI_VERSION = 1
DEFAULT_WORKSPACE_BYTES = 64 * 1024 * 1024
_INDEXED_SCALE_VALIDATION_BYTES = 512 * 8
_STATUS = {
    1: "invalid native lookup geometry or buffer capacity",
    2: "native lookup workspace limit or integer overflow",
    3: "invalid native lookup code index or FP16 payload",
    4: "native lookup allocation failed",
    5: "unexpected native lookup failure",
    6: "native lookup numeric range exceeds conservative FP32 safety bound",
}


def _payload_tensor(tensor: torch.Tensor, dtype: torch.dtype, name: str) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.dtype != dtype:
        raise ValueError(f"invalid native lookup payload: {name} must be a strided {dtype} tensor")


def _validate_vq_geometry(codec: VectorCodebook | IndexedScaleVectorCodebook) -> tuple[int, int, int]:
    # Tensor contents are mutable despite frozen codec dataclasses. Check the
    # live tensor metadata before any workspace sizing or fallback decision;
    # native pointer capacities must never rely on old constructor validation.
    experts, out, inp = _shape_tuple(codec.shape, ndim=3)
    _positive_int(codec.block_size, "block_size")
    _positive_int(codec.scale_group_size, "scale_group_size")
    _payload_tensor(codec.codebooks, torch.float16, "codebooks")
    _payload_tensor(codec.codes, torch.uint8, "codes")
    if codec.codebooks.ndim != 3:
        raise ValueError("invalid native lookup payload: codebook geometry")
    stages, alphabet, width = codec.codebooks.shape
    if stages not in (1, 2) or not 1 <= alphabet <= 256 or width != codec.block_size:
        raise ValueError("invalid native lookup payload: codebook geometry")
    if tuple(codec.codes.shape) != (stages, experts, out, _ceildiv(inp, codec.block_size)):
        raise ValueError("invalid native lookup payload: VQ code shape")
    if codec.codes.device != codec.codebooks.device:
        raise ValueError("invalid native lookup payload: codebook devices must match")
    _validate_source_span(codec.codebooks)
    _validate_source_span(codec.codes)
    return experts, out, _ceildiv(inp, codec.scale_group_size)


def _validate_projection_input(codec: VectorCodebook | IndexedScaleVectorCodebook, idx: int, x: torch.Tensor) -> None:
    codec._check_index(idx)
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided or not x.is_floating_point()
            or x.ndim == 0 or x.shape[-1] != codec.shape[-1]):
        raise ValueError("input must be a floating strided tensor with the encoded input dimension")
    if x.device != codec.codes.device:
        raise ValueError("input and codebook must be on the same device")
    _validate_source_span(x)


def _validate_input(codec: VectorCodebook, idx: int, x: torch.Tensor) -> None:
    if not isinstance(codec, VectorCodebook):
        raise TypeError("codec must be a VectorCodebook")
    expected_scales = _validate_vq_geometry(codec)
    _payload_tensor(codec.scales, torch.float16, "scales")
    if tuple(codec.scales.shape) != expected_scales:
        raise ValueError("invalid native lookup payload: scale shape")
    if codec.scales.device != codec.codes.device:
        raise ValueError("invalid native lookup payload: scale devices must match")
    _validate_source_span(codec.scales)
    _validate_projection_input(codec, idx, x)


def _validate_addressable(tensor: torch.Tensor, elements: int) -> None:
    """Check the actual storage span after preparing a native argument view."""
    if elements == 0:
        return  # Empty buffers are never dereferenced, regardless of their offset.
    width = tensor.element_size()
    offset = tensor.storage_offset() * width
    capacity = tensor.untyped_storage().nbytes()
    if offset < 0 or offset > capacity or elements < 0 or elements * width > capacity - offset:
        raise ValueError("invalid native lookup payload: tensor storage span exceeds capacity")


def _validate_source_span(tensor: torch.Tensor) -> None:
    # Validate even before contiguous() can read a source view. A manually
    # resized backing storage can otherwise disagree with its live shape.
    if tensor.device.type != "cpu" or tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        span = tensor.numel()
    else:
        span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    _validate_addressable(tensor, span)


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
    return _ordinary_workspace_components(codec, idx, x)


def _ordinary_workspace_components(codec: VectorCodebook, idx: int, x: torch.Tensor) -> dict[str, int]:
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


def _validate_indexed_input(codec: IndexedScaleVectorCodebook, idx: int, x: torch.Tensor) -> None:
    if not isinstance(codec, IndexedScaleVectorCodebook):
        raise TypeError("codec must be an IndexedScaleVectorCodebook")
    experts, out, groups = _validate_vq_geometry(codec)
    _payload_tensor(codec.scale_table, torch.float16, "scale_table")
    _payload_tensor(codec.scale_codes, torch.uint8, "scale_codes")
    table_count = codec.scale_table.numel()
    if codec.scale_table.ndim != 1 or not 1 <= table_count <= 0x7bff:
        raise ValueError("invalid native lookup payload: scale table shape")
    bits = codec.scale_bits
    if type(bits) is not int or bits != (table_count - 1).bit_length() or not 0 <= bits <= 15:
        raise ValueError("invalid native lookup payload: scale bit width")
    expected_bytes = (experts * out * groups * bits + 7) // 8
    if tuple(codec.scale_codes.shape) != (expected_bytes,):
        raise ValueError("invalid native lookup payload: packed scale code length")
    if codec.scale_table.device != codec.codes.device or codec.scale_codes.device != codec.codes.device:
        raise ValueError("invalid native lookup payload: indexed scale devices must match")
    _validate_source_span(codec.scale_table)
    _validate_source_span(codec.scale_codes)
    _validate_projection_input(codec, idx, x)


def _native_indexed_supported(codec: IndexedScaleVectorCodebook, x: torch.Tensor) -> bool:
    return (lookup_supported(codec, x)
            and not any(tensor.is_neg() or tensor.is_conj()
                        for tensor in (x, codec.codes, codec.codebooks, codec.scale_table, codec.scale_codes)))


def native_indexed_workspace_bytes(codec: IndexedScaleVectorCodebook, idx: int, x: torch.Tensor) -> dict[str, int]:
    """Bound indexed native scratch/copies without an FP16 selected scale view.

    Scale IDs are unpacked directly into the same selected FP32 scale scratch
    as the ordinary kernel. A fixed bitmap validates unique FP16 scale table
    values. Noncontiguous scale payload views may require a packed-ID or table
    copy but never a dense scale-bank copy. Component sums are conservative
    explicit buffer counts (not allocator or measured peak RSS).
    """
    _validate_indexed_input(codec, idx, x)
    if not _native_indexed_supported(codec, x):
        raise ValueError("native indexed workspace requires aligned CPU FP32 geometry without autocast or lazy negative views")
    return _indexed_workspace_components(codec, idx, x)


def _indexed_workspace_components(codec: IndexedScaleVectorCodebook, idx: int, x: torch.Tensor) -> dict[str, int]:
    _, out, inp = codec.shape
    blocks = _ceildiv(inp, codec.block_size)
    groups = codec.scale_shape[-1]
    selected_codes = codec.codes[:, idx]
    active = x.numel() > 0
    components = {
        "transposed_fp32_dictionary_bytes": codec.codebooks.numel() * 4 if active else 0,
        "fp32_selected_scale_bytes": out * groups * 4 if active else 0,
        "reused_single_token_lut_bytes": codec.stages * blocks * codec.codebook_size * 4 if active else 0,
        "indexed_scale_table_validation_bytes": _INDEXED_SCALE_VALIDATION_BYTES if active else 0,
        "selected_code_copy_bytes": (selected_codes.numel() if active and not _native_codes_layout(selected_codes)
                                     else 0),
        "scale_table_copy_bytes": (codec.scale_table.numel() * 2
                                   if active and not codec.scale_table.is_contiguous() else 0),
        "packed_scale_codes_copy_bytes": (codec.scale_codes.numel()
                                          if active and not codec.scale_codes.is_contiguous() else 0),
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
        indexed_function = getattr(handle, "tf_lookup_indexed_fp32", None)
        if indexed_function is not None:
            indexed_function.argtypes = [p, n, p, n, n, p, n, p, n, n, n, n, p, n, p, n,
                                         n, n, n, n, n, n, n, n]
            indexed_function.restype = ctypes.c_int
        self.library = path
        self.abi_version = actual
        self._handle = handle
        self._function = function
        self._indexed_function = indexed_function

    @property
    def supports_indexed_scales(self) -> bool:
        """Whether this trusted ABI1 library exports the optional indexed kernel."""
        return self._indexed_function is not None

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
        workspace = _ordinary_workspace_components(codec, idx, x)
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
        for tensor, count in ((inputs, inputs.numel()), (codes, code_span), (scales, scales.numel()),
                              (dictionary, dictionary.numel()), (result, result.numel())):
            _validate_addressable(tensor, count)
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

    def apply_indexed(
        self,
        codec: IndexedScaleVectorCodebook,
        idx: int,
        x: torch.Tensor,
        *,
        max_workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
        fallback: bool = True,
    ) -> torch.Tensor:
        """Apply one indexed-scale expert directly in the optional native kernel.

        Old ABI1 libraries remain usable for ordinary VQ. If their indexed
        export is absent, fallback=True uses the indexed codec's reference
        operator; strict calls raise. No native selected FP16 scale view is
        materialized in Python.
        """
        _validate_indexed_input(codec, idx, x)
        _positive_int(max_workspace_bytes, "max_workspace_bytes")
        size_limit = ctypes.c_size_t(-1).value
        if max_workspace_bytes > size_limit:
            raise ValueError("max_workspace_bytes exceeds native size_t range")
        if type(fallback) is not bool:
            raise ValueError("fallback must be boolean")
        if not self.supports_indexed_scales:
            if fallback:
                return codec.apply(idx, x)
            raise ValueError("native indexed scale export unavailable in this ABI1 library")
        gradient_inputs = (x, codec.scale_table, codec.codebooks)
        needs_grad = (
            (torch.is_grad_enabled() and any(tensor.requires_grad for tensor in gradient_inputs))
            or any(torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
                   for tensor in gradient_inputs)
        )
        if not _native_indexed_supported(codec, x) or needs_grad:
            if fallback:
                return codec.apply(idx, x)
            raise ValueError("native indexed lookup requires aligned CPU FP32 inference without active gradients, autocast or lazy negative views")
        experts, out, inp = codec.shape
        leading = x.shape[:-1]
        if x.numel() == 0:
            return x.new_empty((*leading, out))
        groups = codec.scale_shape[-1]
        logical_count = experts * out * groups
        selected_offset = idx * out * groups
        if logical_count > size_limit or selected_offset > size_limit:
            raise ValueError("indexed scale geometry exceeds native size_t range")
        workspace = _indexed_workspace_components(codec, idx, x)
        if workspace["total_explicit_workspace_bytes"] > max_workspace_bytes:
            if fallback:
                return codec.apply(idx, x)
            raise ValueError("native indexed lookup workspace exceeds max_workspace_bytes")
        inputs = x.contiguous().view(-1, inp)
        codes = codec.codes[:, idx]
        if not _native_codes_layout(codes):
            codes = codes.contiguous()
        scale_table = codec.scale_table.contiguous()
        packed_codes = codec.scale_codes.contiguous()
        dictionary = codec.codebooks.contiguous()
        result = torch.empty((inputs.shape[0], out), device="cpu", dtype=torch.float32)
        stages, rows, blocks = codes.shape
        stage_stride = codes.stride(0) if stages > 1 else rows * blocks
        code_span = (stages - 1) * stage_stride + rows * blocks
        native_limit = (workspace["transposed_fp32_dictionary_bytes"] + workspace["fp32_selected_scale_bytes"]
                        + workspace["reused_single_token_lut_bytes"] + workspace["indexed_scale_table_validation_bytes"])
        for tensor, count in ((inputs, inputs.numel()), (codes, code_span), (scale_table, scale_table.numel()),
                              (packed_codes, packed_codes.numel()), (dictionary, dictionary.numel()),
                              (result, result.numel())):
            _validate_addressable(tensor, count)
        status = self._indexed_function(
            inputs.data_ptr(), inputs.numel(), codes.data_ptr(), code_span, stage_stride,
            scale_table.data_ptr(), scale_table.numel(), packed_codes.data_ptr(), packed_codes.numel(),
            codec.scale_bits, logical_count, selected_offset,
            dictionary.data_ptr(), dictionary.numel(), result.data_ptr(), result.numel(),
            inputs.shape[0], out, inp, stages, codec.codebook_size, codec.block_size, codec.scale_group_size, native_limit,
        )
        if status != 0:
            if status in (2, 4, 6) and fallback:
                return codec.apply(idx, x)
            raise RuntimeError(_STATUS.get(status, f"unknown native indexed lookup status {status}"))
        return result.reshape(*leading, out)