"""Inference-only replacements for a regular torch.nn.Linear.

The wrappers keep packed representations as registered buffers, so moving a
module moves all its storage. Floating factors and scales use lossless integer
views in the buffer registry to prevent dtype casts from changing compression.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .codec import Matrix, PackedInt4, SharedBasis, factorize_group, pack_int4


class _EncodedLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: torch.Tensor | None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._layouts: dict[str, tuple[tuple[int, ...], int | None]] = {}
        if bias is not None and tuple(bias.shape) != (out_features,):
            raise ValueError("bias shape must match out_features")
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def _register_matrix(self, name: str, matrix: Matrix) -> None:
        if isinstance(matrix, PackedInt4):
            self._layouts[name] = (matrix.shape, matrix.group_size)
            self.register_buffer(name + "_codes", matrix.codes.detach().clone())
            self.register_buffer(name + "_scalebits", matrix.scales.detach().view(torch.int16).clone())
        else:
            self._layouts[name] = (tuple(matrix.shape), None)
            self.register_buffer(name + "_bits", matrix.detach().view(torch.int16).clone())

    def _matrix(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        shape, group_size = self._layouts[name]
        if group_size is None:
            return getattr(self, name + "_bits").view(torch.float16).to(dtype)
        packed = PackedInt4(
            getattr(self, name + "_codes"),
            getattr(self, name + "_scalebits").view(torch.float16),
            shape,
            group_size,
        )
        return packed.dequantize(dtype)

    @property
    def nbytes(self) -> int:
        """All encoded buffers, including any bias, in actual resident bytes."""
        return sum(buffer.numel() * buffer.element_size() for buffer in self.buffers())

    def _bias_for(self, x: torch.Tensor) -> torch.Tensor | None:
        return None if self.bias is None else self.bias.to(dtype=x.dtype)


class PackedInt4Linear(_EncodedLinear):
    """Standard INT4 reference linear, with a transient dequantized weight."""

    def __init__(self, packed: PackedInt4, bias: torch.Tensor | None = None):
        if len(packed.shape) != 2:
            raise ValueError("linear weight must be two dimensional")
        out_features, in_features = packed.shape
        super().__init__(in_features, out_features, bias)
        self._register_matrix("packed_weight", packed)

    @classmethod
    def from_linear(cls, source: torch.nn.Linear, group_size: int = 64) -> PackedInt4Linear:
        return cls(pack_int4(source.weight, group_size), source.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._matrix("packed_weight", x.dtype), self._bias_for(x))


class FactorizedLinear(_EncodedLinear):
    """Dense linear converted to a single-expert factorized representation.

    This module operates directly on the factors. Expert banks are served via
    SharedBasis.apply to avoid registering a group's shared basis repeatedly.
    """

    def __init__(self, codec: SharedBasis, bias: torch.Tensor | None = None):
        experts, out_features, in_features = codec.shape
        if experts != 1:
            raise ValueError("FactorizedLinear accepts one matrix; use SharedBasis.apply for banks")
        super().__init__(in_features, out_features, bias)
        self._register_matrix("basis", codec.groups[0].basis)
        self._register_matrix("coefficient", codec.groups[0].coefficients[0])

    @classmethod
    def from_linear(
        cls, source: torch.nn.Linear, rank: int = 128, quantize: bool = True,
        quant_group_size: int = 64,
    ) -> FactorizedLinear:
        codec = factorize_group(
            source.weight, rank, group_size=1, quantize=quantize,
            quant_group_size=quant_group_size,
        )
        return cls(codec, source.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = F.linear(x, self._matrix("basis", x.dtype))
        return F.linear(projected, self._matrix("coefficient", x.dtype), self._bias_for(x))
