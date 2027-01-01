"""Validated row sources for bounded matrix-bank compression.

A source exposes canonical [expert,out,in] geometry and a callable that reads
one selected expert's contiguous output-row interval. MXFP4 and residual
sources decode only that interval; they retain no dense decoded bank.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .codec import _shape_tuple
from .mxfp4 import MXFP4Bank, decode_mxfp4
from .vector_codebook import VectorCodebook


@dataclass(frozen=True)
class RowSource:
    """A deterministic row reader over a fixed logical expert bank.

    Returned rows are detached, finite FP32 tensors on the declared device.
    Some readers return an existing tensor view; consumers must treat rows
    as read-only. The reader is responsible for stable content across passes.
    """

    shape: tuple[int, int, int]
    device: torch.device | str
    reader: Callable[[int, int, int], torch.Tensor]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _shape_tuple(self.shape, ndim=3))
        device = torch.device(self.device)
        if device.type == "cpu":
            device = torch.device("cpu")
        object.__setattr__(self, "device", device)
        if not callable(self.reader):
            raise TypeError("row source reader must be callable")

    def read_rows(self, expert: int, start: int, stop: int) -> torch.Tensor:
        experts, out, inp = self.shape
        if type(expert) is not int or not 0 <= expert < experts:
            raise IndexError("expert index outside row source")
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= out:
            raise IndexError("row interval outside row source")
        rows = self.reader(expert, start, stop)
        if (not isinstance(rows, torch.Tensor) or rows.layout != torch.strided or not rows.is_floating_point()
                or tuple(rows.shape) != (stop - start, inp)):
            raise ValueError("row reader must return a floating matrix matching its requested row interval")
        if rows.device != self.device:
            raise ValueError("row reader returned a tensor on the wrong device")
        rows = rows.detach().float()
        if not torch.isfinite(rows).all().item():
            raise ValueError("row reader must return finite FP32 values")
        return rows


def tensor_row_source(weights: torch.Tensor) -> RowSource:
    """Expose an existing 2D matrix or 3D expert bank without copying it."""
    if (not isinstance(weights, torch.Tensor) or weights.layout != torch.strided
            or not weights.is_floating_point() or weights.ndim not in (2, 3)):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    bank = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    return RowSource(tuple(bank.shape), bank.device, lambda expert, start, stop: bank[expert, start:stop])


def mxfp4_row_source(bank: MXFP4Bank) -> RowSource:
    """Expose exact selected MXFP4 rows without decoding the entire bank."""
    if not isinstance(bank, MXFP4Bank):
        raise TypeError("bank must be MXFP4Bank")

    def reader(expert: int, start: int, stop: int) -> torch.Tensor:
        return decode_mxfp4(bank.packed[expert, start:stop], bank.scales[expert, start:stop], dtype=torch.float32)

    return RowSource(bank.shape, bank.packed.device, reader)


def residual_row_source(source: RowSource, base: VectorCodebook) -> RowSource:
    """Expose source minus the actual stored VQ projection, row by row."""
    if not isinstance(source, RowSource) or not isinstance(base, VectorCodebook):
        raise TypeError("residual source requires RowSource and VectorCodebook")
    if source.shape != base.shape or source.device != base.codes.device:
        raise ValueError("residual source and codebook shape/device must match")

    def reader(expert: int, start: int, stop: int) -> torch.Tensor:
        return source.read_rows(expert, start, stop) - base._decode_rows(expert, start, stop, torch.float32)

    return RowSource(source.shape, source.device, reader)
