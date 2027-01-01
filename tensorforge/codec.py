"""Reference neural tensor codecs with explicit packed storage and direct operators.

The codec keeps expert identity. It uses an input-side orthonormal basis shared
within each group, and a distinct coefficient matrix for every expert.
PyTorch reference operators dequantize compact factors temporarily; they do not
materialize full expert weights in the factorized forward path.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from os import PathLike

import torch
import torch.nn.functional as F


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _shape_tuple(shape: object, ndim: int | None = None) -> tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or not shape:
        raise ValueError("invalid shape")
    result = tuple(shape)
    if any(type(size) is not int or size <= 0 for size in result):
        raise ValueError("shape dimensions must be positive integers")
    if ndim is not None and len(result) != ndim:
        raise ValueError(f"expected a {ndim}D shape")
    return result


@dataclass(frozen=True)
class PackedInt4:
    """Symmetric INT4 values packed two per byte, with one FP16 scale per group.

    Groups run along the final tensor dimension, padding each row as needed.
    Quantized integers are in [-7, 7] and stored with offset 8. Scales and any
    padding count toward nbytes. Shape metadata is accounted for in saved files.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, ...]
    group_size: int

    def __post_init__(self) -> None:
        _positive_int(self.group_size, "group_size")
        _shape_tuple(self.shape)
        rows = math.prod(self.shape[:-1])
        groups = math.ceil(self.shape[-1] / self.group_size)
        values = rows * groups * self.group_size
        if self.codes.dtype != torch.uint8 or self.codes.ndim != 1:
            raise ValueError("codes must be a flat uint8 tensor")
        if self.codes.numel() != (values + 1) // 2:
            raise ValueError("packed code length does not match shape")
        if self.scales.shape != (rows, groups) or self.scales.dtype != torch.float16:
            raise ValueError("scale shape or dtype does not match metadata")
        if self.codes.device != self.scales.device:
            raise ValueError("codes and scales must be on the same device")

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.scales.numel() * self.scales.element_size()

    def to(self, device: torch.device | str) -> PackedInt4:
        return PackedInt4(
            self.codes.to(device), self.scales.to(device), self.shape, self.group_size
        )

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct the original tensor shape in a requested floating dtype."""
        if not dtype.is_floating_point:
            raise TypeError("dequantize requires a floating-point dtype")
        rows, groups = self.scales.shape
        count = rows * groups * self.group_size
        nibbles = torch.stack(
            (self.codes & 0x0F, self.codes >> 4), dim=-1
        ).flatten()[:count]
        values = nibbles.to(torch.int8).sub_(8).reshape(rows, groups, self.group_size)
        result = values.float() * self.scales.float().unsqueeze(-1)
        return result.reshape(rows, -1)[:, : self.shape[-1]].reshape(self.shape).to(dtype)

    def save(self, path: str | PathLike[str]) -> None:
        _save_safetensors(
            path,
            {"codes": self.codes, "scales": self.scales},
            {"format": "tensorforge-int4-v1", "shape": self.shape, "group_size": self.group_size},
        )

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> PackedInt4:
        data, info = _load_safetensors(path)
        if info.get("format") != "tensorforge-int4-v1" or set(data) != {"codes", "scales"}:
            raise ValueError("not a TensorForge INT4 payload")
        packed = cls(
            data["codes"], data["scales"], _shape_tuple(info.get("shape")), info["group_size"]
        )
        _check_scales(packed.scales)
        return packed.to(device)


def _check_scales(scales: torch.Tensor) -> None:
    if not torch.isfinite(scales).all().item() or (scales <= 0).any().item():
        raise ValueError("packed quantization scales must be finite and positive")


@torch.no_grad()
def pack_int4(tensor: torch.Tensor, group_size: int = 64) -> PackedInt4:
    """Pack a finite floating tensor into signed INT4 with FP16 group scales."""
    _positive_int(group_size, "group_size")
    if not tensor.is_floating_point():
        raise TypeError("pack_int4 requires a floating-point tensor")
    shape = _shape_tuple(tuple(tensor.shape))
    values = tensor.detach().reshape(-1, shape[-1]).float()
    if not torch.isfinite(values).all().item():
        raise ValueError("cannot quantize nonfinite weights")
    rows = values.shape[0]
    groups = math.ceil(shape[-1] / group_size)
    padding = groups * group_size - shape[-1]
    if padding:
        values = F.pad(values, (0, padding))
    values = values.reshape(rows, groups, group_size)
    max_abs = values.abs().amax(dim=-1)
    # Choose the scale in the precision used for storage before rounding codes.
    # An all-zero group uses scale 1, and nonzero subnormals clamp to FP16's
    # smallest positive representable value.
    scales = torch.where(
        max_abs == 0,
        torch.ones_like(max_abs),
        (max_abs / 7).clamp(min=2**-24),
    ).half()
    _check_scales(scales)
    q = (values / scales.float().unsqueeze(-1)).round().clamp(-7, 7)
    nibbles = q.to(torch.int8).add_(8).to(torch.uint8).flatten()
    if nibbles.numel() % 2:
        nibbles = F.pad(nibbles, (0, 1), value=8)
    codes = nibbles[0::2] | (nibbles[1::2] << 4)
    return PackedInt4(codes.contiguous(), scales.contiguous(), shape, group_size)


def _save_safetensors(
    path: str | PathLike[str], tensors: dict[str, torch.Tensor], metadata: dict
) -> None:
    from safetensors.torch import save_file

    save_file(
        {name: value.detach().cpu().contiguous() for name, value in tensors.items()},
        str(path),
        metadata={"tensorforge": json.dumps(metadata, sort_keys=True)},
    )


def _load_safetensors(path: str | PathLike[str]) -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as source:
        encoded = (source.metadata() or {}).get("tensorforge")
        if not encoded:
            raise ValueError("TensorForge metadata missing")
        info = json.loads(encoded)
        if not isinstance(info, dict):
            raise ValueError("invalid TensorForge metadata")
        tensors = {name: source.get_tensor(name) for name in source.keys()}
    return tensors, info


Matrix = PackedInt4 | torch.Tensor


def _matrix_bytes(matrix: Matrix) -> int:
    if isinstance(matrix, PackedInt4):
        return matrix.nbytes
    return matrix.numel() * matrix.element_size()


def _matrix_dtype(matrix: Matrix, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(matrix, PackedInt4):
        return matrix.dequantize(dtype)
    return matrix.to(dtype=dtype)


def _store_matrix(matrix: torch.Tensor, quantize: bool, group_size: int) -> Matrix:
    if quantize:
        return pack_int4(matrix, group_size)
    factor = matrix.half().contiguous()
    if not torch.isfinite(factor).all().item():
        raise ValueError("factor exceeds FP16 storage range")
    return factor


@dataclass(frozen=True)
class BasisGroup:
    """One shared basis [rank,in] and one coefficient [out,rank] per expert."""

    basis: Matrix
    coefficients: tuple[Matrix, ...]

    @property
    def nbytes(self) -> int:
        return _matrix_bytes(self.basis) + sum(_matrix_bytes(c) for c in self.coefficients)


@dataclass(frozen=True)
class SharedBasis:
    """Grouped factors for a bank of matrices, stored in INT4 or FP16.

    Shape is always [experts,out,in]. A dense 2D matrix is treated as one expert.
    rank is the requested rank; ranks exposes the actual rank of every group.
    """

    shape: tuple[int, int, int]
    rank: int
    group_size: int
    quantize: bool
    quant_group_size: int
    groups: tuple[BasisGroup, ...]

    def __post_init__(self) -> None:
        experts, out, inp = _shape_tuple(self.shape, ndim=3)
        _positive_int(self.rank, "rank")
        _positive_int(self.group_size, "group_size")
        _positive_int(self.quant_group_size, "quant_group_size")
        if type(self.quantize) is not bool:
            raise ValueError("quantize must be boolean")
        if len(self.groups) != math.ceil(experts / self.group_size):
            raise ValueError("group count does not match shape")
        for idx, group in enumerate(self.groups):
            num = min(self.group_size, experts - idx * self.group_size)
            rank = min(self.rank, inp, num * out)
            if tuple(group.basis.shape) != (rank, inp) or len(group.coefficients) != num:
                raise ValueError("basis shape or expert count does not match metadata")
            if any(tuple(matrix.shape) != (out, rank) for matrix in group.coefficients):
                raise ValueError("coefficient shape does not match metadata")
            for matrix in (group.basis, *group.coefficients):
                if self.quantize:
                    if not isinstance(matrix, PackedInt4) or matrix.group_size != self.quant_group_size:
                        raise ValueError("expected INT4 factors with matching quant_group_size")
                elif not isinstance(matrix, torch.Tensor) or matrix.dtype != torch.float16:
                    raise ValueError("expected FP16 factors")

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(group.basis.shape[0] for group in self.groups)

    @property
    def nbytes(self) -> int:
        """Actual resident factor payload bytes, excluding Python/metadata overhead."""
        return sum(group.nbytes for group in self.groups)

    def to(self, device: torch.device | str) -> SharedBasis:
        groups = tuple(
            BasisGroup(group.basis.to(device), tuple(c.to(device) for c in group.coefficients))
            for group in self.groups
        )
        return SharedBasis(
            self.shape, self.rank, self.group_size, self.quantize, self.quant_group_size, groups
        )

    def _select(self, idx: int) -> tuple[Matrix, Matrix]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the encoded bank")
        group, member = divmod(idx, self.group_size)
        selected = self.groups[group]
        return selected.basis, selected.coefficients[member]

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize one approximate expert weight for inspection/quality tests."""
        basis, coeff = self._select(idx)
        return _matrix_dtype(coeff, dtype) @ _matrix_dtype(basis, dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply one expert projection directly as x @ basis.T @ coeff.T."""
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != self.shape[-1]:
            raise ValueError("input must be floating point with the encoded input dimension")
        basis, coeff = self._select(idx)
        projected = F.linear(x, _matrix_dtype(basis, x.dtype))
        return F.linear(projected, _matrix_dtype(coeff, x.dtype))

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        """Return the existing shared-basis v1 tensor and metadata layout."""
        tensors: dict[str, torch.Tensor] = {}

        def add(name: str, matrix: Matrix) -> None:
            if isinstance(matrix, PackedInt4):
                tensors[name + ".codes"] = matrix.codes
                tensors[name + ".scales"] = matrix.scales
            else:
                tensors[name] = matrix

        for idx, group in enumerate(self.groups):
            add(f"g{idx}.basis", group.basis)
            for expert, coeff in enumerate(group.coefficients):
                add(f"g{idx}.e{expert}", coeff)
        return tensors, {
            "format": "tensorforge-shared-basis-v1",
            "shape": self.shape,
            "rank": self.rank,
            "group_size": self.group_size,
            "quantize": self.quantize,
            "quant_group_size": self.quant_group_size,
        }

    def save(self, path: str | PathLike[str]) -> None:
        tensors, info = self.tensor_state()
        _save_safetensors(path, tensors, info)

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], info: dict) -> SharedBasis:
        """Validate and restore the v1 payload without modifying caller state."""
        if not isinstance(info, dict) or info.get("format") != "tensorforge-shared-basis-v1":
            raise ValueError("not a TensorForge shared basis payload")
        fields = {"format", "shape", "rank", "group_size", "quantize", "quant_group_size"}
        if set(info) != fields:
            raise ValueError("invalid shared basis metadata")
        shape = _shape_tuple(info.get("shape"), ndim=3)
        rank, group_size = info["rank"], info["group_size"]
        quantize, quant_group_size = info["quantize"], info["quant_group_size"]
        for value, name in ((rank, "rank"), (group_size, "group_size"),
                            (quant_group_size, "quant_group_size")):
            _positive_int(value, name)
        if type(quantize) is not bool:
            raise ValueError("quantize must be boolean")

        experts, out, inp = shape
        group_count = (experts + group_size - 1) // group_size
        if not isinstance(tensors, dict) or len(tensors) != (experts + group_count) * (2 if quantize else 1):
            raise ValueError("unexpected shared basis tensor count")
        if any(not isinstance(value, torch.Tensor) for value in tensors.values()):
            raise ValueError("shared basis state must contain tensors")
        data = dict(tensors)

        def read(name: str, dims: tuple[int, int]) -> Matrix:
            try:
                if quantize:
                    packed = PackedInt4(
                        data.pop(name + ".codes"),
                        data.pop(name + ".scales"),
                        dims,
                        quant_group_size,
                    )
                    _check_scales(packed.scales)
                    return packed
                matrix = data.pop(name)
            except KeyError as exc:
                raise ValueError(f"missing shared basis tensor: {name}") from exc
            if tuple(matrix.shape) != dims or matrix.dtype != torch.float16 or not torch.isfinite(matrix).all().item():
                raise ValueError("invalid FP16 shared factor")
            return matrix

        groups: list[BasisGroup] = []
        for idx, start in enumerate(range(0, experts, group_size)):
            num = min(group_size, experts - start)
            actual_rank = min(rank, inp, num * out)
            basis = read(f"g{idx}.basis", (actual_rank, inp))
            coefficients = tuple(read(f"g{idx}.e{e}", (out, actual_rank)) for e in range(num))
            groups.append(BasisGroup(basis, coefficients))
        if data:
            raise ValueError("unexpected tensors in shared basis payload")
        return cls(shape, rank, group_size, quantize, quant_group_size, tuple(groups))

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> SharedBasis:
        tensors, info = _load_safetensors(path)
        return cls.from_tensor_state(tensors, info).to(device)


def _group_basis(weights: torch.Tensor, rank: int) -> torch.Tensor:
    """Compute a deterministic top subspace in FP32, excluding padding."""
    _, out, inp = weights.shape
    scale = weights.abs().amax().float()
    if not torch.isfinite(scale).item():
        raise ValueError("cannot factorize nonfinite weights")
    if scale == 0 or rank == inp:
        return torch.eye(rank, inp, dtype=torch.float32, device=weights.device)
    # Rescale before calculating a covariance to avoid overflow. When there
    # are fewer rows than columns, direct SVD avoids the larger covariance.
    if weights.shape[0] * out < inp:
        rows = weights.float().reshape(-1, inp) / scale.float()
        _, _, vh = torch.linalg.svd(rows, full_matrices=False)
        return vh[:rank].contiguous()
    covariance = torch.zeros((inp, inp), dtype=torch.float32, device=weights.device)
    for expert in weights:
        rows = expert.float() / scale.float()
        covariance.addmm_(rows.T, rows)
    # Eigenvectors are ordered by increasing eigenvalue.
    _, vectors = torch.linalg.eigh(covariance)
    return vectors[:, -rank:].flip(-1).T.contiguous()


def _store_basis_and_inverse(basis: torch.Tensor, quantize: bool,
                             quant_group_size: int) -> tuple[Matrix, torch.Tensor]:
    """Encode a basis and compute the inverse of its actual decoded values."""
    stored_basis = _store_matrix(basis, quantize, quant_group_size)
    # The pseudoinverse is computed once per group in FP32.
    encoded_basis = _matrix_dtype(stored_basis, torch.float32)
    gram = encoded_basis @ encoded_basis.T
    chol, info = torch.linalg.cholesky_ex(gram)
    if info.item() == 0:
        inverse = torch.cholesky_solve(encoded_basis, chol).T.contiguous()
    else:
        inverse = torch.linalg.pinv(encoded_basis)
    return stored_basis, inverse


def _encode_group_basis(members: torch.Tensor, basis: torch.Tensor, quantize: bool,
                        quant_group_size: int) -> BasisGroup:
    """Store a selected basis and refit against its actual encoded values."""
    stored_basis, inverse = _store_basis_and_inverse(basis, quantize, quant_group_size)
    coefficients = tuple(
        _store_matrix(member.float() @ inverse, quantize, quant_group_size)
        for member in members
    )
    return BasisGroup(stored_basis, coefficients)


@torch.no_grad()
def factorize_group(
    weights: torch.Tensor,
    rank: int = 128,
    group_size: int = 4,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
) -> SharedBasis:
    """Fit an input-side basis per contiguous group of experts, retaining IDs.

    Accepts [out,in] or [experts,out,in]. Clamps rank to the group's feasible
    dimensions. Each expert projection is fit separately; there is no router
    alteration or expert selection. Estimation uses weight error alone and
    neither activation-aware calibration nor healing is included.
    """
    _positive_int(rank, "rank")
    _positive_int(group_size, "group_size")
    _positive_int(quant_group_size, "quant_group_size")
    if type(quantize) is not bool:
        raise ValueError("quantize must be boolean")
    if not weights.is_floating_point() or weights.ndim not in (2, 3):
        raise ValueError("weights must be a floating 2D matrix or 3D expert bank")
    if weights.ndim == 2:
        weights = weights.unsqueeze(0)
    shape = _shape_tuple(tuple(weights.shape), ndim=3)
    experts, out, inp = shape
    groups = []
    for start in range(0, experts, group_size):
        members = weights[start : start + group_size].detach()
        actual_rank = min(rank, inp, members.shape[0] * out)
        basis = _group_basis(members, actual_rank)
        groups.append(_encode_group_basis(members, basis, quantize, quant_group_size))
    return SharedBasis(shape, rank, group_size, quantize, quant_group_size, tuple(groups))
