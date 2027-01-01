"""Tensor-train matrix reference codec using sequential TT-SVD.

The dimensions of the input and output factorization are explicit. Each core
has layout [left_rank, out_i, in_i, right_rank]. The reference apply operator
contracts those cores with the input rather than constructing a dense weight.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from os import PathLike
from typing import Sequence

import torch

from .codec import PackedInt4, pack_int4


_FORMAT = "tensorforge-tt-matrix-v1"
_DTYPES = {"float16": torch.float16, "float32": torch.float32}
_Core = torch.Tensor | PackedInt4


def _positive_dims(values: object, label: str) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{label} must be a non-empty sequence")
    if any(type(n) is not int or n <= 0 for n in values):
        raise ValueError(f"{label} must contain positive integers")
    return tuple(values)


def _rank_caps(rank: int | Sequence[int], sites: int) -> tuple[int, ...]:
    if type(rank) is int:
        if rank <= 0:
            raise ValueError("rank must be positive")
        return (rank,) * (sites - 1)
    if not isinstance(rank, (tuple, list)) or len(rank) != sites - 1:
        raise ValueError("rank sequence must have one cap per interior bond")
    if any(type(n) is not int or n <= 0 for n in rank):
        raise ValueError("rank caps must be positive integers")
    return tuple(rank)


def _core_device(core: _Core) -> torch.device:
    return core.codes.device if isinstance(core, PackedInt4) else core.device


def _finite_scales(packed: PackedInt4) -> bool:
    return bool(torch.isfinite(packed.scales).all() and (packed.scales > 0).all())


@dataclass(frozen=True)
class TensorTrainMatrix:
    """Encoded TT matrix. Boundary ranks are included in ranks; caps are not."""

    out_dims: tuple[int, ...]
    in_dims: tuple[int, ...]
    ranks: tuple[int, ...]
    rank_caps: tuple[int, ...]
    cores: tuple[_Core, ...]
    quantize: bool = False
    quant_group_size: int = 64
    storage_dtype: torch.dtype | None = torch.float16

    def __post_init__(self) -> None:
        outs = _positive_dims(self.out_dims, "out_dims")
        ins = _positive_dims(self.in_dims, "in_dims")
        sites = len(outs)
        if len(ins) != sites or len(self.cores) != sites:
            raise ValueError("input, output and core counts must agree")
        ranks = _positive_dims(self.ranks, "ranks")
        if len(ranks) != sites + 1 or ranks[0] != 1 or ranks[-1] != 1:
            raise ValueError("rank sequence must include two boundary ranks equal to one")
        caps = _rank_caps(self.rank_caps, sites)
        if type(self.quantize) is not bool:
            raise ValueError("quantize must be a boolean")
        if type(self.quant_group_size) is not int or self.quant_group_size <= 0:
            raise ValueError("quant_group_size must be positive")
        if self.quantize:
            if self.storage_dtype is not None:
                raise ValueError("INT4 cores do not have a floating storage dtype")
        elif self.storage_dtype not in _DTYPES.values():
            raise ValueError("floating cores require float16 or float32 storage")

        if any(not isinstance(core, (torch.Tensor, PackedInt4)) for core in self.cores):
            raise ValueError("TT cores must be floating tensors or PackedInt4 objects")
        device = _core_device(self.cores[0])
        for i, core in enumerate(self.cores):
            dims = (ranks[i], outs[i], ins[i], ranks[i + 1])
            if i < sites - 1 and ranks[i + 1] > min(
                caps[i], ranks[i] * outs[i] * ins[i],
                math.prod(o * p for o, p in zip(outs[i + 1:], ins[i + 1:])),
            ):
                raise ValueError("actual interior rank exceeds its feasible cap")
            if self.quantize:
                if (
                    not isinstance(core, PackedInt4) or core.shape != (math.prod(dims),)
                    or core.group_size != self.quant_group_size or not _finite_scales(core)
                ):
                    raise ValueError("packed core layout, group size or scales do not match TT metadata")
            elif (
                not isinstance(core, torch.Tensor) or tuple(core.shape) != dims
                or core.dtype != self.storage_dtype or not torch.isfinite(core).all().item()
            ):
                raise ValueError("floating core shape, dtype or values do not match TT metadata")
            if _core_device(core) != device:
                raise ValueError("all cores must be on the same device")

    @property
    def shape(self) -> tuple[int, int]:
        return math.prod(self.out_dims), math.prod(self.in_dims)

    @property
    def nbytes(self) -> int:
        """Exact tensor payload including packed scales and padding."""
        return sum(
            core.nbytes if isinstance(core, PackedInt4) else core.numel() * core.element_size()
            for core in self.cores
        )

    def to(self, device: torch.device | str) -> TensorTrainMatrix:
        return TensorTrainMatrix(
            self.out_dims, self.in_dims, self.ranks, self.rank_caps,
            tuple(core.to(device) for core in self.cores),
            self.quantize, self.quant_group_size, self.storage_dtype,
        )

    def _core(self, i: int, dtype: torch.dtype) -> torch.Tensor:
        core = self.cores[i]
        dims = (self.ranks[i], self.out_dims[i], self.in_dims[i], self.ranks[i + 1])
        return (
            core.dequantize(dtype).reshape(dims)
            if isinstance(core, PackedInt4) else core.to(dtype)
        )

    def reconstruct(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize the approximate [out,in] weight for diagnostics."""
        if not dtype.is_floating_point:
            raise TypeError("reconstruction dtype must be floating point")
        state = self._core(0, dtype).squeeze(0)
        for i in range(1, len(self.cores)):
            state = torch.tensordot(state, self._core(i, dtype), dims=([-1], [0]))
        state = state.squeeze(-1)
        sites = len(self.cores)
        return state.permute(
            *range(0, 2 * sites, 2), *range(1, 2 * sites, 2),
        ).reshape(self.shape)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Compute x @ W.T by contracting one TT core at a time."""
        if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] != self.shape[1]:
            raise ValueError("input must be floating point with the encoded final dimension")
        if x.device != _core_device(self.cores[0]):
            raise ValueError("input and TT cores must share a device")
        batch_shape = tuple(x.shape[:-1])
        if not x.numel():
            return x.new_empty((*batch_shape, self.shape[0]))
        # State layout before step i:
        # [batch, produced output modes, left rank, remaining input modes].
        state = x.reshape(math.prod(batch_shape), 1, *self.in_dims)
        for i in range(len(self.cores)):
            rank_axis = i + 1
            # Consume the left bond and this input mode. torch.tensordot
            # appends the new output mode and right bond at the end.
            contracted = torch.tensordot(
                state, self._core(i, x.dtype), dims=([rank_axis, rank_axis + 1], [0, 2])
            )
            tail = contracted.ndim - 2
            state = contracted.permute(*range(rank_axis), tail, tail + 1, *range(rank_axis, tail))
        return state.squeeze(-1).reshape(*batch_shape, self.shape[0])

    def save(self, path: str | PathLike[str]) -> None:
        """Serialize cores as safetensors, including explicit tensor layout."""
        from safetensors.torch import save_file

        tensors = {}
        for i, core in enumerate(self.cores):
            if isinstance(core, PackedInt4):
                tensors[f"core.{i}.codes"] = core.codes.detach().cpu().contiguous()
                tensors[f"core.{i}.scales"] = core.scales.detach().cpu().contiguous()
            else:
                tensors[f"core.{i}"] = core.detach().cpu().contiguous()
        info = {
            "format": _FORMAT,
            "out_dims": self.out_dims,
            "in_dims": self.in_dims,
            "ranks": self.ranks,
            "rank_caps": self.rank_caps,
            "quantize": self.quantize,
            "quant_group_size": self.quant_group_size,
            "storage_dtype": (None if self.storage_dtype is None else str(self.storage_dtype).removeprefix("torch.")),
        }
        save_file(tensors, str(path), metadata={"tensorforge": json.dumps(info, sort_keys=True)})

    @classmethod
    def load(
        cls, path: str | PathLike[str], device: torch.device | str = "cpu",
    ) -> TensorTrainMatrix:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as source:
            metadata = (source.metadata() or {}).get("tensorforge")
            if not isinstance(metadata, str):
                raise ValueError("TT metadata missing")
            info = json.loads(metadata)
            if not isinstance(info, dict) or info.get("format") != _FORMAT:
                raise ValueError("not a TensorForge TT matrix payload")
            outs = _positive_dims(info.get("out_dims"), "out_dims")
            ins = _positive_dims(info.get("in_dims"), "in_dims")
            ranks = _positive_dims(info.get("ranks"), "ranks")
            if len(outs) != len(ins) or len(ranks) != len(outs) + 1:
                raise ValueError("TT archive dimension/rank count mismatch")
            caps = _rank_caps(info.get("rank_caps"), len(outs))
            quantize = info.get("quantize")
            qgroup = info.get("quant_group_size")
            if type(quantize) is not bool or type(qgroup) is not int or qgroup <= 0:
                raise ValueError("invalid TT encoding metadata")
            dtype_name = info.get("storage_dtype")
            if quantize:
                if dtype_name is not None:
                    raise ValueError("packed TT cores cannot specify a floating storage dtype")
                dtype = None
            else:
                if not isinstance(dtype_name, str) or dtype_name not in _DTYPES:
                    raise ValueError("invalid TT storage dtype")
                dtype = _DTYPES[dtype_name]
            expected_keys = set()
            for i in range(len(outs)):
                expected_keys.update(
                    (f"core.{i}.codes", f"core.{i}.scales") if quantize else (f"core.{i}",)
                )
            if set(source.keys()) != expected_keys:
                raise ValueError("missing or unexpected tensors in TT payload")
            cores = []
            for i, (out, inp) in enumerate(zip(outs, ins)):
                dims = (ranks[i], out, inp, ranks[i + 1])
                if quantize:
                    cores.append(PackedInt4(
                        source.get_tensor(f"core.{i}.codes"), source.get_tensor(f"core.{i}.scales"),
                        (math.prod(dims),), qgroup,
                    ))
                else:
                    cores.append(source.get_tensor(f"core.{i}"))
        return cls(outs, ins, ranks, caps, tuple(cores), quantize, qgroup, dtype).to(device)


@torch.no_grad()
def tensor_train_factorize(
    weights: torch.Tensor, out_dims: Sequence[int], in_dims: Sequence[int],
    rank: int | Sequence[int] = 128, *, quantize: bool = False,
    storage_dtype: torch.dtype = torch.float16, quant_group_size: int = 64,
) -> TensorTrainMatrix:
    """Factor [out,in] into interleaved TT cores by sequential truncated SVD.

    Floating factors fit in FP32 before an optional final storage conversion.
    Packed cores use the existing groupwise INT4 codec on each flattened core.
    """
    outs = _positive_dims(out_dims, "out_dims")
    ins = _positive_dims(in_dims, "in_dims")
    sites = len(outs)
    if sites != len(ins):
        raise ValueError("out_dims and in_dims must have the same number of sites")
    if weights.ndim != 2 or not weights.is_floating_point():
        raise ValueError("TT factorization requires a floating two-dimensional matrix")
    if tuple(weights.shape) != (math.prod(outs), math.prod(ins)):
        raise ValueError("dimension products must match the weight shape")
    caps = _rank_caps(rank, sites)
    if type(quantize) is not bool:
        raise ValueError("quantize must be a boolean")
    if type(quant_group_size) is not int or quant_group_size <= 0:
        raise ValueError("quant_group_size must be positive")
    if storage_dtype not in _DTYPES.values():
        raise ValueError("storage_dtype must be float16 or float32")
    if quantize and storage_dtype != torch.float16:
        raise ValueError("storage_dtype applies only to floating cores; use the default for INT4")
    matrix = weights.detach().float()
    if not torch.isfinite(matrix).all().item():
        raise ValueError("TT factorization requires finite FP32 weights")
    pairing = tuple(axis for i in range(sites) for axis in (i, i + sites))
    pair_dims = tuple(out * inp for out, inp in zip(outs, ins))
    remainder = matrix.reshape(*outs, *ins).permute(*pairing).reshape(pair_dims)
    ranks = [1]
    cores: list[_Core] = []

    def store(core: torch.Tensor) -> _Core:
        if quantize:
            # Flatten per core so a rank-1 boundary does not cause a padded
            # INT4 group for every scalar in the final TT mode.
            return pack_int4(core.reshape(-1), quant_group_size)
        return core.to(storage_dtype).contiguous().clone()

    for i, cap in enumerate(caps):
        unfolded = remainder.reshape(ranks[-1] * pair_dims[i], -1)
        u, singular, vh = torch.linalg.svd(unfolded, full_matrices=False)
        retained = min(cap, singular.numel())
        u = u[:, :retained]
        vh = vh[:retained]
        # Canonicalize sign ambiguity of singular vectors without changing the
        # product. Repeated singular values still permit equivalent subspaces.
        pivots = u.abs().argmax(dim=0)
        signs = u[pivots, torch.arange(retained, device=u.device)].sign()
        u = u * signs.unsqueeze(0)
        vh = vh * signs.unsqueeze(1)
        cores.append(store(u.reshape(ranks[-1], outs[i], ins[i], retained)))
        ranks.append(retained)
        remainder = (singular[:retained, None] * vh).contiguous()
    cores.append(store(remainder.reshape(ranks[-1], outs[-1], ins[-1], 1)))
    ranks.append(1)
    return TensorTrainMatrix(
        outs, ins, tuple(ranks), caps, tuple(cores),
        quantize, quant_group_size, None if quantize else storage_dtype,
    )
