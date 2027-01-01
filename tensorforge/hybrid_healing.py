"""Fixed-index FP16 dictionary recovery for existing low-rate hybrid codecs."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .codec import BasisGroup, pack_int4
from .healing import TrainableSharedBasis, _TrainableGroup, fake_int4
from .output_basis import OutputQuantizedCorrection, OutputSharedBasis
from .quantized_correction import QuantizedCorrection
from .vector_codebook import VectorCodebook, _APPLY_TILE_ELEMENTS, _ceildiv


_FP16_MAX = torch.finfo(torch.float16).max
_FP16_MIN_SUBNORMAL = 2 ** -24
_MAX_LOG_SCALE_DELTA = 32.0


def _fake_fp16(value: torch.Tensor) -> torch.Tensor:
    """Use exactly the rounded decoded FP16 values and identity gradients."""
    rounded = value.detach().to(torch.float16).float()
    return rounded + (value - value.detach())


class TrainableVectorCodebook(nn.Module):
    """FP32 dictionary masters and optional scales with fixed uint8 assignments.

    Codeword zero is a fixed buffer. Only entries 1..K-1 can be optimized.
    Initial FP16 scale bits are fixed; the learned log-scale delta is bounded
    before exponentiation and the result is clamped to positive FP16 range.
    ``export`` produces the ordinary, same-size VectorCodebook.
    """

    def __init__(self, initial: VectorCodebook, *, train_scales: bool = True):
        super().__init__()
        if not isinstance(initial, VectorCodebook):
            raise TypeError("initial codec must be VectorCodebook")
        if type(train_scales) is not bool:
            raise ValueError("train_scales must be boolean")
        self.shape = initial.shape
        self.block_size = initial.block_size
        self.scale_group_size = initial.scale_group_size
        self.stages = initial.stages
        self.codebook_size = initial.codebook_size
        self._payload_bytes = initial.nbytes
        self.register_buffer("codes", initial.codes.detach().clone().contiguous())
        # Integer views retain exact fixed FP16 bits across nn.Module dtype
        # conversions and require no gradients or extra deployment metadata.
        self.register_buffer("zero_codeword_bits", initial.codebooks[:, :1].detach().contiguous().view(torch.int16).clone())
        self.register_buffer("initial_scale_bits", initial.scales.detach().contiguous().view(torch.int16).clone())
        self.codebook_master = nn.Parameter(
            initial.codebooks[:, 1:].detach().float().clone().contiguous(), requires_grad=initial.codebook_size > 1,
        )
        if train_scales:
            self.log_scale_delta = nn.Parameter(torch.zeros_like(initial.scales, dtype=torch.float32))
        else:
            self.register_parameter("log_scale_delta", None)

    @property
    def nbytes(self) -> int:
        """Deployment payload bytes; excludes FP32 masters and optimizer state."""
        return self._payload_bytes

    @property
    def initial_scales(self) -> torch.Tensor:
        return self.initial_scale_bits.view(torch.float16)

    def _bounded_codewords(self) -> torch.Tensor:
        master = self.codebook_master.float()
        if not torch.isfinite(master).all().item():
            raise ValueError("nonfinite dictionary master values")
        return master.clamp(-_FP16_MAX, _FP16_MAX)

    def _zero_codewords(self) -> torch.Tensor:
        zero = self.zero_codeword_bits.view(torch.float16)
        if torch.count_nonzero(zero).item():
            raise ValueError("reserved zero codeword must remain zero")
        return zero

    def _codewords(self) -> torch.Tensor:
        zero = self._zero_codewords().float()
        return torch.cat((zero, _fake_fp16(self._bounded_codewords())), dim=1)

    @staticmethod
    def _bounded_scales(initial: torch.Tensor, delta: torch.Tensor | None) -> torch.Tensor:
        scale = initial.float()
        if not torch.isfinite(scale).all().item() or (scale <= 0).any().item():
            raise ValueError("initial scales must be finite and positive")
        if delta is not None:
            delta = delta.float()
            if not torch.isfinite(delta).all().item():
                raise ValueError("nonfinite log-scale delta")
            scale = scale * delta.clamp(-_MAX_LOG_SCALE_DELTA, _MAX_LOG_SCALE_DELTA).exp()
        return scale.clamp(_FP16_MIN_SUBNORMAL, _FP16_MAX)

    def _decode_rows(self, idx: int, start: int, stop: int, codewords: torch.Tensor,
                     column_groups: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        inp = self.shape[-1]
        rows = stop - start
        decoded = torch.zeros((rows, _ceildiv(inp, self.block_size), self.block_size),
                              dtype=torch.float32, device=self.codes.device)
        for stage in range(self.stages):
            labels = self.codes[stage, idx, start:stop].long()
            decoded = decoded + codewords[stage][labels]
        values = decoded.reshape(rows, -1)[:, :inp]
        delta = None if self.log_scale_delta is None else self.log_scale_delta[idx, start:stop]
        scales = _fake_fp16(self._bounded_scales(self.initial_scales[idx, start:stop], delta))
        weight = (values * scales.index_select(-1, column_groups)).to(dtype)
        if not torch.isfinite(weight).all().item():
            raise ValueError("nonfinite decoded codebook weight in input dtype")
        return weight

    def forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the encoded bank")
        if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0:
            raise ValueError("input must be a nonempty floating-point tensor")
        if x.numel() == 0 or x.shape[-1] != self.shape[-1]:
            raise ValueError("input must be finite, nonempty and match encoded input dimension")
        if x.device != self.codes.device:
            raise ValueError("input and codebook must be on the same device")
        if not torch.isfinite(x).all().item():
            raise ValueError("input must be finite")
        codewords = self._codewords()
        column_groups = torch.arange(self.shape[-1], device=self.codes.device) // self.scale_group_size
        padded_in = _ceildiv(self.shape[-1], self.block_size) * self.block_size
        tile = max(1, min(self.shape[1], _APPLY_TILE_ELEMENTS // padded_in))
        result = torch.cat([
            F.linear(x, self._decode_rows(idx, start, min(self.shape[1], start + tile), codewords,
                                          column_groups, x.dtype))
            for start in range(0, self.shape[1], tile)
        ], dim=-1)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite codebook projection output")
        return result

    def apply(self, idx, x=None):
        """Project one expert, or preserve nn.Module.apply(fn) traversal."""
        if callable(idx) and x is None:
            return super().apply(idx)
        return self.forward(idx, x)

    @torch.no_grad()
    def export(self) -> VectorCodebook:
        codebooks = torch.cat((self._zero_codewords(), self._bounded_codewords().half()),
                              dim=1).contiguous()
        scales = self._bounded_scales(self.initial_scales, self.log_scale_delta).half().contiguous()
        result = VectorCodebook(self.shape, self.block_size, self.scale_group_size, codebooks,
                                self.codes.detach().clone().contiguous(), scales)
        if result.nbytes != self.nbytes:
            raise RuntimeError("vector healing changed deployment payload bytes")
        return result


def _verify_canonical_factors(initial, canonical) -> None:
    # The existing INT4 fake quantizer re-packs decoded master tensors in
    # forward. A manually constructed pack may be valid but not canonical for
    # that packer. Reject it instead of changing the initial decoded codec.
    for original_group, exported_group in zip(initial.groups, canonical.groups, strict=True):
        for original_matrix, exported_matrix in zip(
            (original_group.basis, *original_group.coefficients),
            (exported_group.basis, *exported_group.coefficients), strict=True,
        ):
            if not torch.equal(original_matrix.dequantize(), exported_matrix.dequantize()):
                raise ValueError("initial correction factors are not canonical for exact INT4 healing")


class TrainableOutputSharedBasis(nn.Module):
    """FP32 masters in deployed U[O,r] and C_e[r,I] output orientation."""

    def __init__(self, initial: OutputSharedBasis):
        super().__init__()
        if not isinstance(initial, OutputSharedBasis):
            raise TypeError("initial codec must be OutputSharedBasis")
        if not initial.quantize:
            raise ValueError("output basis healing requires existing packed INT4 factors")
        self.shape = initial.shape
        self.rank = initial.rank
        self.group_size = initial.group_size
        self.quant_group_size = initial.quant_group_size
        self._payload_bytes = initial.nbytes
        self.groups = nn.ModuleList(_TrainableGroup(group) for group in initial.groups)
        _verify_canonical_factors(initial, self.export())

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(group.basis.shape[1] for group in self.groups)

    @property
    def nbytes(self) -> int:
        """Deployment payload bytes; excludes FP32 masters and optimizer state."""
        return self._payload_bytes

    def _select(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the output basis bank")
        group, member = divmod(idx, self.group_size)
        return self.groups[group].basis, self.groups[group].coefficients[member]

    def forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0:
            raise ValueError("input must be a nonempty floating-point tensor")
        if x.numel() == 0 or x.shape[-1] != self.shape[-1] or not torch.isfinite(x).all().item():
            raise ValueError("input must be finite, nonempty and match encoded input dimension")
        basis, coefficient = self._select(idx)
        if x.device != basis.device or x.device != coefficient.device:
            raise ValueError("move the trainable output basis and inputs to the same device")
        quantized_basis = fake_int4(basis, self.quant_group_size).to(x.dtype)
        quantized_coefficient = fake_int4(coefficient, self.quant_group_size).to(x.dtype)
        result = F.linear(F.linear(x, quantized_coefficient), quantized_basis)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite output basis projection")
        return result

    def apply(self, idx, x=None):
        """Project one expert, or preserve nn.Module.apply(fn) traversal."""
        if callable(idx) and x is None:
            return super().apply(idx)
        return self.forward(idx, x)

    @torch.no_grad()
    def export(self) -> OutputSharedBasis:
        groups = tuple(
            BasisGroup(pack_int4(group.basis, self.quant_group_size),
                       tuple(pack_int4(c, self.quant_group_size) for c in group.coefficients))
            for group in self.groups
        )
        result = OutputSharedBasis(self.shape, self.rank, self.group_size, True, self.quant_group_size, groups)
        if result.nbytes != self.nbytes:
            raise RuntimeError("output basis healing changed deployment payload bytes")
        return result

class TrainableQuantizedCorrection(nn.Module):
    """Quantization-aware vector and shared-factor recovery at fixed payload size."""

    def __init__(self, initial: QuantizedCorrection | OutputQuantizedCorrection, *,
                 train_scales: bool = True, train_factors: bool = True):
        super().__init__()
        if not isinstance(initial, (QuantizedCorrection, OutputQuantizedCorrection)):
            raise TypeError("initial codec must be QuantizedCorrection or OutputQuantizedCorrection")
        if type(train_factors) is not bool:
            raise ValueError("train_factors must be boolean")
        if not initial.correction.quantize:
            raise ValueError("hybrid healing requires existing packed INT4 correction factors")
        self.shape = initial.shape
        self.order = initial.order
        self._payload_bytes = initial.nbytes
        self.base = TrainableVectorCodebook(initial.base, train_scales=train_scales)
        self._output_oriented = isinstance(initial, OutputQuantizedCorrection)
        if self._output_oriented:
            self.correction = TrainableOutputSharedBasis(initial.correction)
        else:
            self.correction = TrainableSharedBasis(initial.correction)
            _verify_canonical_factors(initial.correction, self.correction.export())
        self.correction.requires_grad_(train_factors)

    @property
    def nbytes(self) -> int:
        """Deployment payload bytes; excludes FP32 parameters and optimizer state."""
        return self._payload_bytes

    def forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        result = self.base(idx, x) + self.correction(idx, x)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite hybrid projection output")
        return result

    def apply(self, idx, x=None):
        """Project one expert, or preserve nn.Module.apply(fn) traversal."""
        if callable(idx) and x is None:
            return super().apply(idx)
        return self.forward(idx, x)

    @torch.no_grad()
    def export(self) -> QuantizedCorrection | OutputQuantizedCorrection:
        result_type = OutputQuantizedCorrection if self._output_oriented else QuantizedCorrection
        result = result_type(self.base.export(), self.correction.export(), self.order)
        if result.nbytes != self.nbytes:
            raise RuntimeError("hybrid healing changed deployment payload bytes")
        return result
