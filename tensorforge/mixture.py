"""Feasibility codec for nonlinear mixtures of compact shared bases.

This independent implementation fits normalized weights in small CPU groups.
It preserves expert identity and uses a distinct left transform and mixture
logits per expert, with multiple factored bases shared within each group.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike

import torch
import torch.nn.functional as F

from .codec import (
    Matrix,
    PackedInt4,
    _check_scales,
    _load_safetensors,
    _matrix_bytes,
    _matrix_dtype,
    _positive_int,
    _save_safetensors,
    _shape_tuple,
    _store_matrix,
)


@dataclass(frozen=True)
class MixtureFitStats:
    """Normalized weight MSE, computed on the fitted group."""

    initial_float_mse: float
    best_float_mse: float
    initial_encoded_mse: float
    trained_encoded_mse: float
    encoded_mse: float
    selected_trained: bool

    def __post_init__(self) -> None:
        for value in (self.initial_float_mse, self.best_float_mse,
                      self.initial_encoded_mse, self.trained_encoded_mse, self.encoded_mse):
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid mixture objective")
        if self.best_float_mse > self.initial_float_mse:
            raise ValueError("best float objective exceeds the initial objective")
        if self.encoded_mse > min(self.initial_encoded_mse, self.trained_encoded_mse):
            raise ValueError("selected encoded objective is not the better encoded fit")
        if type(self.selected_trained) is not bool:
            raise ValueError("selected_trained must be boolean")


@dataclass(frozen=True)
class MixtureGroup:
    """Shared U/V factors and expert-private left transforms."""

    expert_coefficients: tuple[Matrix, ...]
    left_bases: tuple[Matrix, ...]
    right_bases: tuple[Matrix, ...]
    mix_logits: torch.Tensor
    weight_scales: torch.Tensor
    stats: MixtureFitStats

    @property
    def nbytes(self) -> int:
        return (
            sum(_matrix_bytes(matrix) for matrix in
                (*self.expert_coefficients, *self.left_bases, *self.right_bases))
            + self.mix_logits.numel() * self.mix_logits.element_size()
            + self.weight_scales.numel() * self.weight_scales.element_size()
        )

    def to(self, device: torch.device | str) -> MixtureGroup:
        return MixtureGroup(
            tuple(matrix.to(device) for matrix in self.expert_coefficients),
            tuple(matrix.to(device) for matrix in self.left_bases),
            tuple(matrix.to(device) for matrix in self.right_bases),
            self.mix_logits.to(device), self.weight_scales.to(device), self.stats,
        )


def _activate(weight: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    return F.silu(weight) if nonlinear else weight


def _mixed_basis(
    left: tuple[Matrix, ...], right: tuple[Matrix, ...], logits: torch.Tensor,
    nonlinear: bool,
) -> torch.Tensor:
    """Materialize one expert's effective basis, always computing it in FP32."""
    alpha = logits.float().softmax(dim=-1)
    m, n = left[0].shape[0], right[0].shape[1]
    mixed = torch.zeros((m, n), dtype=torch.float32, device=logits.device)
    for j, (u, v) in enumerate(zip(left, right)):
        component = _matrix_dtype(u, torch.float32) @ _matrix_dtype(v, torch.float32)
        mixed.add_(component * alpha[j])
    return _activate(mixed, nonlinear)


@dataclass(frozen=True)
class MixtureBasis:
    """Grouped learned basis mixture, with rank cap on each U/V product.

    A group's matrix orientation puts the smaller feature dimension on
    the row side to limit the cost of the square private transform.
    """

    shape: tuple[int, int, int]
    basis_rank: int
    basis_count: int
    group_size: int
    quantize: bool
    nonlinear: bool
    quant_group_size: int
    groups: tuple[MixtureGroup, ...]

    def __post_init__(self) -> None:
        experts, out, inp = _shape_tuple(self.shape, ndim=3)
        for value, name in ((self.basis_rank, "basis_rank"), (self.basis_count, "basis_count"),
                            (self.group_size, "group_size"), (self.quant_group_size, "quant_group_size")):
            _positive_int(value, name)
        if type(self.quantize) is not bool or type(self.nonlinear) is not bool:
            raise ValueError("quantize and nonlinear must be boolean")
        if len(self.groups) != math.ceil(experts / self.group_size):
            raise ValueError("group count does not match shape")
        m, n = min(out, inp), max(out, inp)
        rank = min(self.basis_rank, m)
        for idx, group in enumerate(self.groups):
            count = min(self.group_size, experts - idx * self.group_size)
            bases = min(self.basis_count, count)
            if (len(group.expert_coefficients) != count or len(group.left_bases) != bases
                    or len(group.right_bases) != bases or group.mix_logits.shape != (count, bases)
                    or group.weight_scales.shape != (count,)):
                raise ValueError("group factor counts or mixture dimensions do not match shape")
            if (group.mix_logits.dtype != torch.float16 or group.weight_scales.dtype != torch.float32
                    or not torch.isfinite(group.mix_logits).all().item()
                    or not torch.isfinite(group.weight_scales).all().item()
                    or (group.weight_scales <= 0).any().item()):
                raise ValueError("invalid mix logits or weight scales")
            if group.weight_scales.device != group.mix_logits.device:
                raise ValueError("mixture tensors must share a device")
            for matrices, expected in ((group.expert_coefficients, (m, m)),
                                       (group.left_bases, (m, rank)),
                                       (group.right_bases, (rank, n))):
                for matrix in matrices:
                    if tuple(matrix.shape) != expected:
                        raise ValueError("mixture factor shape does not match metadata")
                    if self.quantize:
                        if not isinstance(matrix, PackedInt4) or matrix.group_size != self.quant_group_size:
                            raise ValueError("expected INT4 factors with matching quant_group_size")
                        _check_scales(matrix.scales)
                        device = matrix.codes.device
                    else:
                        if not isinstance(matrix, torch.Tensor) or matrix.dtype != torch.float16:
                            raise ValueError("expected FP16 factors")
                        if not torch.isfinite(matrix).all().item():
                            raise ValueError("nonfinite FP16 factor")
                        device = matrix.device
                    if device != group.mix_logits.device:
                        raise ValueError("mixture tensors must share a device")

    @property
    def transposed(self) -> bool:
        return self.shape[1] > self.shape[2]

    @property
    def rank(self) -> int:
        """Requested basis product rank, for reference codec compatibility."""
        return self.basis_rank

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(min(self.basis_rank, self.shape[1], self.shape[2]) for _ in self.groups)

    @property
    def nbytes(self) -> int:
        """Actual resident payload, excluding metadata and temporary operands."""
        return sum(group.nbytes for group in self.groups)

    def _select(self, idx: int) -> tuple[MixtureGroup, int]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside encoded bank")
        grp, member = divmod(idx, self.group_size)
        return self.groups[grp], member

    def to(self, device: torch.device | str) -> MixtureBasis:
        return MixtureBasis(
            self.shape, self.basis_rank, self.basis_count, self.group_size,
            self.quantize, self.nonlinear, self.quant_group_size,
            tuple(group.to(device) for group in self.groups),
        )

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct one expert matrix, primarily for quality measurement."""
        if not dtype.is_floating_point:
            raise TypeError("expert_weight requires a floating-point dtype")
        group, member = self._select(idx)
        mixed = _mixed_basis(group.left_bases, group.right_bases, group.mix_logits[member],
                             self.nonlinear).to(dtype)
        weight = _matrix_dtype(group.expert_coefficients[member], dtype) @ mixed
        weight = weight * group.weight_scales[member].to(dtype)
        return weight.T if self.transposed else weight

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply one expert, materializing its mixed basis but not A @ basis."""
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != self.shape[2]:
            raise ValueError("input must be floating point with the encoded input dimension")
        group, member = self._select(idx)
        mixed = _mixed_basis(group.left_bases, group.right_bases, group.mix_logits[member],
                             self.nonlinear).to(x.dtype)
        transform = _matrix_dtype(group.expert_coefficients[member], x.dtype)
        if self.transposed:
            result = F.linear(F.linear(x, transform.T), mixed.T)
        else:
            result = F.linear(F.linear(x, mixed), transform)
        return result * group.weight_scales[member].to(x.dtype)

    def save(self, path: str | PathLike[str]) -> None:
        tensors: dict[str, torch.Tensor] = {}

        def add(name: str, matrix: Matrix) -> None:
            if isinstance(matrix, PackedInt4):
                tensors[name + ".codes"] = matrix.codes
                tensors[name + ".scales"] = matrix.scales
            else:
                tensors[name] = matrix

        for idx, group in enumerate(self.groups):
            for member, coeff in enumerate(group.expert_coefficients):
                add(f"g{idx}.a{member}", coeff)
            for j, (left, right) in enumerate(zip(group.left_bases, group.right_bases)):
                add(f"g{idx}.u{j}", left)
                add(f"g{idx}.v{j}", right)
            tensors[f"g{idx}.logits"] = group.mix_logits
            tensors[f"g{idx}.weight_scales"] = group.weight_scales
        _save_safetensors(path, tensors, {
            "format": "tensorforge-mixture-basis-v1",
            "shape": self.shape, "basis_rank": self.basis_rank, "basis_count": self.basis_count,
            "group_size": self.group_size, "quantize": self.quantize, "nonlinear": self.nonlinear,
            "quant_group_size": self.quant_group_size,
            "stats": [vars(group.stats) for group in self.groups],
        })

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> MixtureBasis:
        tensors, info = _load_safetensors(path)
        if info.get("format") != "tensorforge-mixture-basis-v1":
            raise ValueError("not a TensorForge mixture basis payload")
        experts, out, inp = shape = _shape_tuple(info.get("shape"), ndim=3)
        rank, bases, group_size = info["basis_rank"], info["basis_count"], info["group_size"]
        quantize, nonlinear, qgs = info["quantize"], info["nonlinear"], info["quant_group_size"]
        for value, name in ((rank, "basis_rank"), (bases, "basis_count"),
                            (group_size, "group_size"), (qgs, "quant_group_size")):
            _positive_int(value, name)
        if type(quantize) is not bool or type(nonlinear) is not bool:
            raise ValueError("quantize and nonlinear must be boolean")
        if not isinstance(info["stats"], list) or len(info["stats"]) != math.ceil(experts / group_size):
            raise ValueError("mixture stats must match group count")
        m, n = min(out, inp), max(out, inp)
        actual_rank = min(rank, m)

        def read(name: str, dims: tuple[int, int]) -> Matrix:
            if not quantize:
                return tensors.pop(name)
            packed = PackedInt4(tensors.pop(name + ".codes"), tensors.pop(name + ".scales"), dims, qgs)
            _check_scales(packed.scales)
            return packed

        groups = []
        for idx, start in enumerate(range(0, experts, group_size)):
            count = min(group_size, experts - start)
            num_bases = min(bases, count)
            groups.append(MixtureGroup(
                tuple(read(f"g{idx}.a{e}", (m, m)) for e in range(count)),
                tuple(read(f"g{idx}.u{j}", (m, actual_rank)) for j in range(num_bases)),
                tuple(read(f"g{idx}.v{j}", (actual_rank, n)) for j in range(num_bases)),
                tensors.pop(f"g{idx}.logits"), tensors.pop(f"g{idx}.weight_scales"),
                MixtureFitStats(**info["stats"][idx]),
            ))
        if tensors:
            raise ValueError("unexpected tensors in mixture-basis payload")
        return cls(shape, rank, bases, group_size, quantize, nonlinear, qgs, tuple(groups)).to(device)


def _normalized_weights(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = weights.abs().amax(dim=(1, 2), keepdim=True)
    normalized = weights / torch.where(maximum > 0, maximum, 1)
    rms = (maximum * normalized.square().mean(dim=(1, 2), keepdim=True).sqrt()).reshape(-1)
    scales = torch.where(rms > 0, rms, 1).float()
    targets = weights / scales[:, None, None]
    if not torch.isfinite(targets).all().item() or not torch.isfinite(scales).all().item():
        raise ValueError("weight normalization overflows FP32")
    return targets, scales


def _right_solve(weight: torch.Tensor, basis: torch.Tensor, ridge: float) -> torch.Tensor:
    """Regularized least squares for the private left transform."""
    gram = basis @ basis.T
    scale = gram.diagonal().mean().abs().clamp_min(1.0)
    gram.diagonal().add_(ridge * scale)
    target = basis @ weight.T
    chol, status = torch.linalg.cholesky_ex(gram)
    if status.item() == 0:
        return torch.cholesky_solve(target, chol).T.contiguous()
    return (torch.linalg.pinv(gram, hermitian=True) @ target).T.contiguous()


def _predict(a: torch.Tensor, u: torch.Tensor, v: torch.Tensor, logits: torch.Tensor,
             nonlinear: bool) -> torch.Tensor:
    basis_bank = torch.bmm(u, v)
    mixed = torch.einsum("ek,kmn->emn", logits.softmax(dim=-1), basis_bank)
    return torch.bmm(a, _activate(mixed, nonlinear))


@torch.no_grad()
def _initial_factors(targets: torch.Tensor, rank: int, basis_count: int, nonlinear: bool, ridge: float):
    """Deterministic balanced SVD initialization of simple subgroup means."""
    e = targets.shape[0]
    assignment = torch.arange(e) % basis_count
    left, right = [], []
    for j in range(basis_count):
        members = targets[assignment == j]
        center = members.mean(dim=0)
        if center.abs().amax() == 0 and members[0].abs().amax() > 0:
            center = members[0]
        u, s, vh = torch.linalg.svd(center, full_matrices=False)
        magnitude = s[:rank].clamp_min(0).sqrt()
        left.append((u[:, :rank] * magnitude).contiguous())
        right.append((magnitude[:, None] * vh[:rank]).contiguous())
    u, v = torch.stack(left), torch.stack(right)
    logits = F.one_hot(assignment, basis_count).to(torch.float32) * 4 - 2
    mixed = torch.einsum("ek,kmn->emn", logits.softmax(dim=-1), torch.bmm(u, v))
    a = torch.stack([_right_solve(weight, basis, ridge) for weight, basis in
                     zip(targets, _activate(mixed, nonlinear))])
    return a, u, v, logits


@torch.no_grad()
def _encode_fit(
    params, targets, scales, quantize, nonlinear, quant_group_size, ridge,
):
    a, u, v, logits = params
    left = tuple(_store_matrix(matrix, quantize, quant_group_size) for matrix in u)
    right = tuple(_store_matrix(matrix, quantize, quant_group_size) for matrix in v)
    encoded_logits = logits.half().contiguous()
    if not torch.isfinite(encoded_logits).all().item():
        raise ValueError("mixture logits exceed FP16 range")
    private = []
    total = 0.0
    for member, weight in enumerate(targets):
        mixed = _mixed_basis(left, right, encoded_logits[member], nonlinear)
        trained = _store_matrix(a[member], quantize, quant_group_size)
        refit = _store_matrix(_right_solve(weight, mixed, ridge), quantize, quant_group_size)
        trained_error = float(((_matrix_dtype(trained, torch.float32) @ mixed)
                               - weight).double().square().sum())
        refit_error = float(((_matrix_dtype(refit, torch.float32) @ mixed)
                             - weight).double().square().sum())
        if refit_error < trained_error:
            private.append(refit)
            total += refit_error
        else:
            private.append(trained)
            total += trained_error
    return (tuple(private), left, right, encoded_logits, scales.clone()), total / targets.numel()


def _fit_group(weights, rank, bases, steps, learning_rate, quantize, nonlinear, qgs, ridge) -> MixtureGroup:
    targets, scales = _normalized_weights(weights)
    initial = _initial_factors(targets, rank, bases, nonlinear, ridge)
    with torch.no_grad():
        initial_mse = float((_predict(*initial, nonlinear) - targets).square().mean())
    if not math.isfinite(initial_mse):
        raise ValueError("nonfinite initial mixture objective")
    best_mse = initial_mse
    best = tuple(t.clone() for t in initial)
    if steps:
        with torch.enable_grad():
            params = [torch.nn.Parameter(t.clone()) for t in initial]
            optimizer = torch.optim.Adam(params, lr=learning_rate)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss = (_predict(*params, nonlinear) - targets).square().mean()
                if not torch.isfinite(loss).item():
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
                with torch.no_grad():
                    mse = float((_predict(*params, nonlinear) - targets).square().mean())
                    if mse < best_mse:
                        best_mse = mse
                        best = tuple(t.detach().clone() for t in params)
    encoded_initial, initial_encoded_mse = _encode_fit(
        initial, targets, scales, quantize, nonlinear, qgs, ridge,
    )
    if best_mse < initial_mse:
        encoded_trained, trained_encoded_mse = _encode_fit(
            best, targets, scales, quantize, nonlinear, qgs, ridge,
        )
    else:
        encoded_trained, trained_encoded_mse = encoded_initial, initial_encoded_mse
    if trained_encoded_mse < initial_encoded_mse:
        selected, encoded_mse, selected_trained = encoded_trained, trained_encoded_mse, True
    else:
        selected, encoded_mse, selected_trained = encoded_initial, initial_encoded_mse, False
    return MixtureGroup(*selected, MixtureFitStats(
        initial_mse, best_mse, initial_encoded_mse, trained_encoded_mse, encoded_mse, selected_trained,
    ))


@torch.no_grad()
def fit_mixture_group(
    weights: torch.Tensor,
    basis_rank: int = 128,
    basis_count: int = 2,
    group_size: int = 4,
    steps: int = 20,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    nonlinear: bool = True,
    learning_rate: float = 0.01,
    ridge: float = 1e-4,
) -> MixtureBasis:
    """Fit bounded CPU expert groups on their weight tensors only.

    For each oriented normalized expert, learn a square private transform
    A_e and mixture logits z_e plus group-shared low-rank U_j,V_j:

        W_e = scale_e * A_e @ phi(sum_j softmax(z_e)_j * U_j @ V_j).

    phi is elementwise SiLU, or the identity for the linear ablation.
    Square A_e may be costly, especially for roughly square weights. All
    experts remain separately addressable; the mixed effective basis is
    materialized for one selected expert during reference inference.

    Ranks and basis counts clamp to matrix/group dimensions. The fitter
    chooses the better encoded weight-MSE between initial and trained
    factors, including a private coefficient refit after encoding. This
    guards the measured fitting objective, not downstream model quality.
    """
    for value, name in ((basis_rank, "basis_rank"), (basis_count, "basis_count"),
                        (group_size, "group_size"), (quant_group_size, "quant_group_size")):
        _positive_int(value, name)
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if type(quantize) is not bool or type(nonlinear) is not bool:
        raise ValueError("quantize and nonlinear must be boolean")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("learning_rate and ridge must be finite and positive")
    if weights.device.type != "cpu":
        raise ValueError("mixture fitting is a CPU-only research prototype")
    if not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    experts, out, inp = shape = _shape_tuple(tuple(weights.shape), ndim=3)
    rank = min(basis_rank, out, inp)
    groups = []
    for start in range(0, experts, group_size):
        target = weights[start:start + group_size].detach().float()
        if not torch.isfinite(target).all().item():
            raise ValueError("weights must be finite in FP32")
        if out > inp:
            target = target.transpose(-1, -2).contiguous()
        groups.append(_fit_group(
            target, rank, min(basis_count, len(target)), steps, learning_rate,
            quantize, nonlinear, quant_group_size, ridge,
        ))
    return MixtureBasis(shape, basis_rank, basis_count, group_size, quantize, nonlinear,
                        quant_group_size, tuple(groups))
