"""Exact scale-index storage wrapper for existing input/output VQ hybrids."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import torch

from .codec import PackedInt4, SharedBasis, _load_safetensors, _save_safetensors
from .indexed_scale_codebook import IndexedScaleVectorCodebook, pack_indexed_scales
from .output_basis import OutputQuantizedCorrection, OutputSharedBasis
from .quantized_correction import QuantizedCorrection


_FORMAT = "tensorforge-indexed-scale-correction-v1"


@dataclass(frozen=True)
class IndexedScaleCorrection:
    """An exact scale-index VQ base with unchanged input/output correction factors.

    This representation changes storage of the VQ scales only. The original
    codebook, assignments, correction orientation, fitting order and logical
    expert bank are preserved. The selected projection still adds the VQ
    output to the existing factorized correction.
    """

    base: IndexedScaleVectorCodebook
    correction: SharedBasis | OutputSharedBasis
    order: str = "base-first"

    def __post_init__(self) -> None:
        if not isinstance(self.base, IndexedScaleVectorCodebook):
            raise TypeError("indexed correction requires an IndexedScaleVectorCodebook")
        if not isinstance(self.correction, (SharedBasis, OutputSharedBasis)):
            raise TypeError("indexed correction requires existing input/output shared factors")
        orders = ("base-first",) if self.orientation == "output" else ("base-first", "factor-first")
        if self.order not in orders:
            raise ValueError("indexed correction fitting order does not match factor orientation")
        if self.base.shape != self.correction.shape:
            raise ValueError("indexed VQ and shared correction shapes must match")
        for group in self.correction.groups:
            for matrix in (group.basis, *group.coefficients):
                device = matrix.codes.device if isinstance(matrix, PackedInt4) else matrix.device
                if device != self.base.codes.device:
                    raise ValueError("indexed VQ and shared correction must use the same device")

    @property
    def orientation(self) -> str:
        return "output" if isinstance(self.correction, OutputSharedBasis) else "input"

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.base.shape

    @property
    def rank(self) -> int:
        return self.correction.rank

    @property
    def ranks(self) -> tuple[int, ...]:
        return self.correction.ranks

    @property
    def device(self) -> torch.device:
        return self.base.codes.device

    @property
    def nbytes(self) -> int:
        """Actual combined stored tensor payload, excluding container metadata."""
        return self.base.nbytes + self.correction.nbytes

    def to(self, device: torch.device | str) -> IndexedScaleCorrection:
        return IndexedScaleCorrection(self.base.to(device), self.correction.to(device), self.order)

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.base.expert_weight(idx, dtype) + self.correction.expert_weight(idx, dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self.base.apply(idx, x) + self.correction.apply(idx, x)

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        vq, vq_metadata = self.base.tensor_state()
        correction, correction_metadata = self.correction.tensor_state()
        tensors = {f"vq.{name}": tensor for name, tensor in vq.items()}
        tensors.update({f"correction.{name}": tensor for name, tensor in correction.items()})
        return tensors, {"format": _FORMAT, "order": self.order, "orientation": self.orientation,
                         "vq": vq_metadata, "correction": correction_metadata}

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], metadata: dict) -> IndexedScaleCorrection:
        required = {"format", "order", "orientation", "vq", "correction"}
        if (not isinstance(metadata, dict) or set(metadata) != required or metadata["format"] != _FORMAT
                or metadata["orientation"] not in ("input", "output")
                or not isinstance(metadata["vq"], dict) or not isinstance(metadata["correction"], dict)):
            raise ValueError("invalid indexed scale correction metadata")
        if not isinstance(tensors, dict) or any(not isinstance(name, str) for name in tensors):
            raise ValueError("invalid indexed scale correction tensor state")
        base_tensors = {name[3:]: value for name, value in tensors.items() if name.startswith("vq.")}
        factor_tensors = {name[11:]: value for name, value in tensors.items() if name.startswith("correction.")}
        if len(base_tensors) + len(factor_tensors) != len(tensors):
            raise ValueError("unexpected indexed scale correction tensor namespace")
        base = IndexedScaleVectorCodebook.from_tensor_state(base_tensors, metadata["vq"])
        factor_class = OutputSharedBasis if metadata["orientation"] == "output" else SharedBasis
        correction = factor_class.from_tensor_state(factor_tensors, metadata["correction"])
        return cls(base, correction, metadata["order"])

    def save(self, path: str | PathLike[str]) -> None:
        tensors, metadata = self.tensor_state()
        _save_safetensors(path, tensors, metadata)

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> IndexedScaleCorrection:
        tensors, metadata = _load_safetensors(path)
        return cls.from_tensor_state(tensors, metadata).to(device)


def pack_hybrid_scales(initial: QuantizedCorrection | OutputQuantizedCorrection
                       ) -> IndexedScaleCorrection | QuantizedCorrection | OutputQuantizedCorrection:
    """Replace only losslessly compressible VQ scales; retain the exact original correction object."""
    if not isinstance(initial, (QuantizedCorrection, OutputQuantizedCorrection)):
        raise TypeError("expected an existing input/output quantized correction")
    base = pack_indexed_scales(initial.base)
    if not isinstance(base, IndexedScaleVectorCodebook):
        return initial
    result = IndexedScaleCorrection(base, initial.correction, initial.order)
    return result if result.nbytes < initial.nbytes else initial
