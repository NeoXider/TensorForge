"""Full-rank vector quantization with grouped low-rank error correction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike

import torch

from .activation import ActivationSamples, activation_factorize_group
from .codec import (
    PackedInt4,
    SharedBasis,
    _load_safetensors,
    _positive_int,
    _save_safetensors,
    _shape_tuple,
    factorize_group,
)
from .vector_codebook import VectorCodebook, pack_vector_codebook


_ORDERS = ("base-first", "factor-first")
_FORMAT = "tensorforge-quantized-correction-v1"


@dataclass(frozen=True)
class QuantizedCorrection:
    """An additive full-rank VQ term and a shared-factor term for every expert.

    The fitting order is metadata: both deployed operators always sum the
    selected expert's decoded VQ projection and factorized projection.
    """

    base: VectorCodebook
    correction: SharedBasis
    order: str = "base-first"

    def __post_init__(self) -> None:
        if not isinstance(self.base, VectorCodebook) or not isinstance(self.correction, SharedBasis):
            raise TypeError("expected a vector codebook and a shared basis")
        if self.order not in _ORDERS:
            raise ValueError("order must be base-first or factor-first")
        if self.base.shape != self.correction.shape:
            raise ValueError("VQ and shared correction shapes must match")
        for group in self.correction.groups:
            for matrix in (group.basis, *group.coefficients):
                device = matrix.codes.device if isinstance(matrix, PackedInt4) else matrix.device
                if device != self.base.codes.device:
                    raise ValueError("VQ and shared correction must use the same device")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.base.shape

    @property
    def nbytes(self) -> int:
        """Actual combined stored tensor payload, excluding container metadata."""
        return self.base.nbytes + self.correction.nbytes

    def to(self, device: torch.device | str) -> QuantizedCorrection:
        return QuantizedCorrection(self.base.to(device), self.correction.to(device), self.order)

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.base.expert_weight(idx, dtype) + self.correction.expert_weight(idx, dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self.base.apply(idx, x) + self.correction.apply(idx, x)

    def save(self, path: str | PathLike[str]) -> None:
        """Store both component states in one namespaced safetensors payload."""
        base_tensors, base_info = self.base.tensor_state()
        factor_tensors, factor_info = self.correction.tensor_state()
        tensors = {f"vq.{name}": tensor for name, tensor in base_tensors.items()}
        tensors.update({f"correction.{name}": tensor for name, tensor in factor_tensors.items()})
        _save_safetensors(path, tensors, {"format": _FORMAT, "order": self.order, "vq": base_info, "correction": factor_info})

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> QuantizedCorrection:
        tensors, info = _load_safetensors(path)
        if set(info) != {"format", "order", "vq", "correction"} or info["format"] != _FORMAT or info["order"] not in _ORDERS:
            raise ValueError("invalid quantized correction metadata")
        if not isinstance(info["vq"], dict) or not isinstance(info["correction"], dict):
            raise ValueError("invalid component metadata")
        base_tensors = {name[3:]: value for name, value in tensors.items() if name.startswith("vq.")}
        factor_tensors = {name[11:]: value for name, value in tensors.items() if name.startswith("correction.")}
        if len(base_tensors) + len(factor_tensors) != len(tensors):
            raise ValueError("unexpected quantized correction tensor namespace")
        base = VectorCodebook.from_tensor_state(base_tensors, info["vq"])
        correction = SharedBasis.from_tensor_state(factor_tensors, info["correction"])
        return cls(base, correction, info["order"]).to(device)


def _decoded_residual(weights: torch.Tensor, codec: VectorCodebook | SharedBasis) -> torch.Tensor:
    residual = torch.empty(weights.shape, device=weights.device, dtype=torch.float32)
    for index in range(weights.shape[0]):
        residual[index].copy_(weights[index]).sub_(codec.expert_weight(index, torch.float32))
    if not torch.isfinite(residual).all().item():
        raise ValueError("decoded residual is nonfinite in FP32")
    return residual


@torch.no_grad()
def fit_quantized_correction(
    weights: torch.Tensor,
    calibration: ActivationSamples = None,
    rank: int = 128,
    group_size: int = 4,
    *,
    order: str = "base-first",
    block_size: int = 8,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    quant_group_size: int = 64,
    ridge: float = 0.01,
    orthonormalize: bool = True,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
) -> QuantizedCorrection:
    """Fit either VQ first and factors to its residual, or factors first and residual VQ.

    Calibration changes the shared-factor objective; vector-codebook fitting
    remains weight-space. The second component targets the first component's
    actual decoded storage, including scale and factor rounding. A temporary
    residual bank is used only during fitting; deployment retains only codecs.
    """
    for value, name in ((rank, "rank"), (group_size, "group_size"), (quant_group_size, "quant_group_size")):
        _positive_int(value, name)
    if order not in _ORDERS:
        raise ValueError("order must be base-first or factor-first")
    if type(orthonormalize) is not bool or not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("orthonormalize must be boolean and ridge finite and positive")
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    weights = weights.detach().unsqueeze(0) if weights.ndim == 2 else weights.detach()
    _shape_tuple(tuple(weights.shape), ndim=3)
    if not torch.isfinite(weights).all().item():
        raise ValueError("weights must be finite")

    def vector(source: torch.Tensor) -> VectorCodebook:
        return pack_vector_codebook(
            source, block_size=block_size, scale_group_size=scale_group_size,
            codebook_size=codebook_size, stages=stages, seed=seed,
            sample_size=sample_size, iterations=iterations, chunk_size=chunk_size,
        )

    def factor(source: torch.Tensor) -> SharedBasis:
        if calibration is None:
            return factorize_group(source, rank, group_size, True, quant_group_size=quant_group_size)
        return activation_factorize_group(source, calibration, rank, group_size, True,
                                          quant_group_size=quant_group_size, ridge=ridge,
                                          orthonormalize=orthonormalize)

    if order == "base-first":
        base = vector(weights)
        correction = factor(_decoded_residual(weights, base))
    else:
        correction = factor(weights)
        base = vector(_decoded_residual(weights, correction))
    return QuantizedCorrection(base, correction, order)
