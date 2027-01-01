"""Quantization-aware recovery of shared factors with fixed expert identities."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .codec import BasisGroup, PackedInt4, SharedBasis, pack_int4


def fake_int4(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    """Use exactly the deployed INT4 codec in forward and an identity gradient."""
    if not tensor.is_floating_point():
        raise TypeError("fake INT4 requires floating-point factors")
    decoded = pack_int4(tensor.detach(), group_size).dequantize(tensor.dtype)
    # Algebraically the usual STE x + (Q(x)-x).detach(). This ordering keeps
    # the forward values identical to the decoder even under FP rounding.
    return decoded + (tensor - tensor.detach())


def _parameter(matrix: PackedInt4 | torch.Tensor) -> nn.Parameter:
    decoded = matrix.dequantize() if isinstance(matrix, PackedInt4) else matrix.detach().float()
    if not torch.isfinite(decoded).all().item():
        raise ValueError("initial factors must be finite")
    return nn.Parameter(decoded.detach().clone().contiguous())


class _TrainableGroup(nn.Module):
    def __init__(self, group: BasisGroup):
        super().__init__()
        self.basis = _parameter(group.basis)
        self.coefficients = nn.ParameterList(_parameter(c) for c in group.coefficients)


class TrainableSharedBasis(nn.Module):
    """FP32 master factors initialized from a SharedBasis, with fake INT4 forward.

    The deployed representation is produced only by export(). Expert count,
    index, grouping, requested rank and effective per-group ranks are fixed.
    """

    def __init__(self, initial: SharedBasis):
        super().__init__()
        if not isinstance(initial, SharedBasis):
            raise TypeError("initial codec must be SharedBasis")
        self.shape = initial.shape
        self.rank = initial.rank
        self.group_size = initial.group_size
        self.quant_group_size = initial.quant_group_size
        self.groups = nn.ModuleList(_TrainableGroup(group) for group in initial.groups)

    def _select(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the encoded bank")
        group, member = divmod(idx, self.group_size)
        selected = self.groups[group]
        return selected.basis, selected.coefficients[member]

    def forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0:
            raise ValueError("input must be a nonempty floating-point tensor")
        if x.numel() == 0 or x.shape[-1] != self.shape[-1] or not torch.isfinite(x).all().item():
            raise ValueError("input must be finite, nonempty and match encoded input dimension")
        basis, coeff = self._select(idx)
        if x.device != basis.device or x.device != coeff.device:
            raise ValueError("move the trainable basis and inputs to the same device")
        quantized_basis = fake_int4(basis, self.quant_group_size).to(x.dtype)
        quantized_coeff = fake_int4(coeff, self.quant_group_size).to(x.dtype)
        return F.linear(F.linear(x, quantized_basis), quantized_coeff)

    def apply(self, idx, x=None):
        """Project one expert, or preserve nn.Module.apply(fn) traversal."""
        if callable(idx) and x is None:
            return super().apply(idx)
        return self.forward(idx, x)

    @torch.no_grad()
    def export(self) -> SharedBasis:
        groups = tuple(
            BasisGroup(
                pack_int4(group.basis, self.quant_group_size),
                tuple(pack_int4(c, self.quant_group_size) for c in group.coefficients),
            )
            for group in self.groups
        )
        return SharedBasis(self.shape, self.rank, self.group_size, True, self.quant_group_size, groups)


ProjectionExample = tuple[int, torch.Tensor, torch.Tensor]


def heal_projection(
    model: TrainableSharedBasis,
    examples: Sequence[ProjectionExample],
    *,
    steps: int = 50,
    learning_rate: float = 0.01,
) -> list[float]:
    """Fit only the supplied factor parameters against fixed teacher outputs.

    Examples are (expert index, inputs, teacher projection outputs). The
    caller owns the training split. Returns initial and post-step train MSE.
    """
    if type(steps) is not int or steps <= 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("steps and learning_rate must be positive and finite")
    if not examples:
        raise ValueError("at least one projection example is required")
    fixed = []
    for idx, x, teacher in examples:
        if not isinstance(x, torch.Tensor) or not isinstance(teacher, torch.Tensor):
            raise ValueError("training examples must contain tensor inputs and teacher outputs")
        if not teacher.is_floating_point() or teacher.shape != (*x.shape[:-1], model.shape[1]):
            raise ValueError("teacher outputs must match the expert projection shape")
        if not torch.isfinite(teacher).all().item() or teacher.device != x.device:
            raise ValueError("teacher outputs must be finite and on the input device")
        fixed.append((idx, x.detach(), teacher.detach()))
    parameters = list(model.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)

    def objective() -> torch.Tensor:
        count = sum(teacher.numel() for _, _, teacher in fixed)
        error = sum((model(idx, x).float() - teacher.float()).square().sum() for idx, x, teacher in fixed)
        loss = error / count
        if not torch.isfinite(loss).item():
            raise ValueError("nonfinite projection training loss")
        return loss

    with torch.no_grad():
        history = [float(objective())]
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        objective().backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in parameters):
            raise ValueError("nonfinite factor gradients")
        optimizer.step()
        with torch.no_grad():
            history.append(float(objective()))
    return history
