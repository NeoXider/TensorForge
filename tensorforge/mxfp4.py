"""Exact reference decoder for OCP MXFP4 E2M1 with E8M0 block scales.

Each byte stores its earlier logical element in the low nibble. A scale byte
represents 2**(byte-127) for 32 consecutive logical values; 255 is reserved
and rejected. The decoder uses powers of two rather than treating MXFP4 as
uniform integer quantization. No dense weights are retained by MXFP4Bank.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_BLOCK_SIZE = 32
_MAGNITUDES = (0., .5, 1., 1.5, 2., 3., 4., 6.)
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate(packed: torch.Tensor, scales: torch.Tensor) -> None:
    if (not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor)
            or packed.layout != torch.strided or scales.layout != torch.strided
            or packed.dtype != torch.uint8 or scales.dtype != torch.uint8):
        raise ValueError("MXFP4 codes and scales must be strided uint8 tensors")
    if (packed.ndim < 1 or any(size <= 0 for size in packed.shape) or packed.shape[-1] % 16 != 0
            or tuple(scales.shape) != (*packed.shape[:-1], packed.shape[-1] // 16)):
        raise ValueError("MXFP4 requires aligned logical K and one scale per 32 values")
    if packed.device != scales.device:
        raise ValueError("MXFP4 codes and scales must be on the same device")
    if (scales == 255).any().item():
        raise ValueError("MXFP4 E8M0 scale 255 is reserved and invalid")


def decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode low/high E2M1 nibbles and exact E8M0 exponents, aligned K only.

    Float32 arithmetic preserves the full E2M1 precision and smallest E8M0
    products it can represent. Float64 supports the entire finite MX range.
    A requesting dtype that overflows a decoded value raises; smaller finite
    values may round or underflow normally when converted to narrow dtypes.
    """
    _validate(packed, scales)
    if dtype not in _DTYPES:
        raise ValueError("MXFP4 decoder requires float16, bfloat16, float32 or float64 output")
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    logical_shape = (*packed.shape[:-1], packed.shape[-1] * 2)
    # Decode in bounded flattened row chunks. The output itself is allocated
    # once in the requested dtype; the bank API calls this for one expert.
    byte_width = packed.shape[-1]
    blocks = byte_width // 16
    packed_rows = packed.reshape(-1, byte_width)
    scale_rows = scales.reshape(-1, blocks)
    rows = len(packed_rows)
    row_chunk = max(1, (1 << 20) // (byte_width * 2))
    result = torch.empty((rows, byte_width * 2), dtype=dtype, device=packed.device)
    table = torch.tensor((*_MAGNITUDES, *(-value for value in _MAGNITUDES)),
                         dtype=work_dtype, device=packed.device)
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        codes = packed_rows[start:stop]
        # Stack low nibble first and flatten in logical column order.
        indices = torch.stack((codes & 0x0F, codes >> 4), dim=-1).long()
        values = table[indices].reshape(stop - start, blocks, _BLOCK_SIZE)
        exponent = scale_rows[start:stop].to(torch.int32).sub_(127).unsqueeze(-1)
        decoded = torch.ldexp(values, exponent).reshape(stop - start, byte_width * 2).to(dtype)
        if not torch.isfinite(decoded).all().item():
            raise OverflowError("decoded MXFP4 values overflow requested floating dtype")
        result[start:stop].copy_(decoded)
    return result.reshape(logical_shape)


@dataclass(frozen=True)
class MXFP4Bank:
    """Canonical packed expert bank: [experts, out, K/2], scales [E,out,K/32]."""

    packed: torch.Tensor
    scales: torch.Tensor

    def __post_init__(self) -> None:
        _validate(self.packed, self.scales)
        if self.packed.ndim != 3:
            raise ValueError("MXFP4Bank requires canonical 3D expert tensors")

    @property
    def shape(self) -> tuple[int, int, int]:
        experts, out, half_in = self.packed.shape
        return experts, out, 2 * half_in

    @property
    def nbytes(self) -> int:
        return self.packed.numel() + self.scales.numel()

    def _check_index(self, idx: int) -> None:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the MXFP4 bank")

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        self._check_index(idx)
        return decode_mxfp4(self.packed[idx], self.scales[idx], dtype=dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        self._check_index(idx)
        if (not isinstance(x, torch.Tensor) or x.dtype not in _DTYPES or x.ndim == 0
                or x.shape[-1] != self.shape[-1] or x.device != self.packed.device):
            raise ValueError("MXFP4 projection requires matching floating input geometry and device")
        return F.linear(x, self.expert_weight(idx, x.dtype))
