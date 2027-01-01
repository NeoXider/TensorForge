"""Output-side grouped low-rank factors in their deployed matrix orientation.

For each group, W_e ≈ U_g C_e, U_g[out,rank] and C_e[rank,in]. The
left-subspace finder streams selected output rows, without a full decoded
expert bank or full output covariance when the sketch is narrow. Factors
are encoded in the matrices' actual execution orientation and refit against
the stored shared basis. The distinct format preserves all expert IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from os import PathLike

import torch
import torch.nn.functional as F

from .activation import ActivationSamples
from .activation_codebook import _check_ridge
from .codec import (
    BasisGroup,
    Matrix,
    PackedInt4,
    _check_scales,
    _load_safetensors,
    _matrix_dtype,
    _positive_int,
    _save_safetensors,
    _shape_tuple,
    _store_matrix,
)
from .randomized_basis import _normalize
from .row_source import RowSource, residual_row_source
from .streamed_codebook import pack_vector_codebook_streamed
from .vector_codebook import VectorCodebook


_FORMAT = "tensorforge-output-shared-basis-v1"
_HYBRID_FORMAT = "tensorforge-output-vq-correction-v1"


def _matrix_device(matrix: Matrix) -> torch.device:
    return matrix.codes.device if isinstance(matrix, PackedInt4) else matrix.device


@dataclass(frozen=True)
class OutputSharedBasis:
    """Canonical logical E/O/I, stored output-side U[O,r] and C_e[r,I]."""

    shape: tuple[int, int, int]
    rank: int
    group_size: int
    quantize: bool
    quant_group_size: int
    groups: tuple[BasisGroup, ...]

    def __post_init__(self) -> None:
        experts, out, inp = _shape_tuple(self.shape, ndim=3)
        object.__setattr__(self, "shape", (experts, out, inp))
        for value, name in ((self.rank, "rank"), (self.group_size, "group_size"),
                            (self.quant_group_size, "quant_group_size")):
            _positive_int(value, name)
        if type(self.quantize) is not bool:
            raise ValueError("quantize must be boolean")
        if not isinstance(self.groups, tuple) or len(self.groups) != (experts + self.group_size - 1) // self.group_size:
            raise ValueError("output basis group count does not match shape")
        device = None
        for index, group in enumerate(self.groups):
            if not isinstance(group, BasisGroup):
                raise TypeError("output basis groups must be BasisGroup instances")
            num = min(self.group_size, experts - index * self.group_size)
            rank = min(self.rank, out, num * inp)
            if len(group.coefficients) != num:
                raise ValueError("output basis coefficient count does not match expert group")
            for i, matrix in enumerate((group.basis, *group.coefficients)):
                if not isinstance(matrix, (PackedInt4, torch.Tensor)):
                    raise TypeError("output basis factors must be PackedInt4 or FP16 tensors")
                if tuple(matrix.shape) != ((out, rank) if i == 0 else (rank, inp)):
                    raise ValueError("output basis factor shape or orientation mismatch")
                if self.quantize:
                    if not isinstance(matrix, PackedInt4) or matrix.group_size != self.quant_group_size:
                        raise ValueError("output basis requires matching INT4 factors")
                    _check_scales(matrix.scales)
                elif not isinstance(matrix, torch.Tensor) or matrix.dtype != torch.float16 or not torch.isfinite(matrix).all().item():
                    raise ValueError("output basis requires finite FP16 factors")
                if device is None:
                    device = _matrix_device(matrix)
                if _matrix_device(matrix) != device:
                    raise ValueError("output basis factors must use one device")

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(group.basis.shape[1] for group in self.groups)

    @property
    def nbytes(self) -> int:
        return sum(group.nbytes for group in self.groups)

    @property
    def device(self) -> torch.device:
        return _matrix_device(self.groups[0].basis)

    def _select(self, idx: int) -> tuple[Matrix, Matrix]:
        if type(idx) is not int or not 0 <= idx < self.shape[0]:
            raise IndexError("expert index outside the output basis bank")
        group, member = divmod(idx, self.group_size)
        return self.groups[group].basis, self.groups[group].coefficients[member]

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        basis, coefficient = self._select(idx)
        if not dtype.is_floating_point:
            raise ValueError("output basis reconstruction requires a floating dtype")
        return _matrix_dtype(basis, dtype) @ _matrix_dtype(coefficient, dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        basis, coefficient = self._select(idx)
        if (not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim == 0
                or x.shape[-1] != self.shape[-1] or x.device != self.device):
            raise ValueError("output basis input geometry/device mismatch")
        projected = F.linear(x, _matrix_dtype(coefficient, x.dtype))
        return F.linear(projected, _matrix_dtype(basis, x.dtype))

    def to(self, device: torch.device | str) -> OutputSharedBasis:
        return OutputSharedBasis(self.shape, self.rank, self.group_size, self.quantize, self.quant_group_size,
                                 tuple(BasisGroup(group.basis.to(device),
                                                  tuple(c.to(device) for c in group.coefficients))
                                       for group in self.groups))

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        tensors = {}

        def put(name: str, matrix: Matrix) -> None:
            if isinstance(matrix, PackedInt4):
                tensors[name + ".codes"] = matrix.codes
                tensors[name + ".scales"] = matrix.scales
            else:
                tensors[name] = matrix

        for index, group in enumerate(self.groups):
            put(f"g{index}.basis", group.basis)
            for member, coefficient in enumerate(group.coefficients):
                put(f"g{index}.e{member}", coefficient)
        return tensors, {"format": _FORMAT, "shape": self.shape, "rank": self.rank,
                         "group_size": self.group_size, "quantize": self.quantize,
                         "quant_group_size": self.quant_group_size}

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], metadata: dict) -> OutputSharedBasis:
        expected = {"format", "shape", "rank", "group_size", "quantize", "quant_group_size"}
        if (not isinstance(metadata, dict) or set(metadata) != expected or metadata["format"] != _FORMAT
                or not isinstance(tensors, dict) or any(not isinstance(value, torch.Tensor) for value in tensors.values())):
            raise ValueError("invalid output basis state or metadata")
        experts, out, inp = _shape_tuple(metadata["shape"], ndim=3)
        rank, group_size, qgroup = metadata["rank"], metadata["group_size"], metadata["quant_group_size"]
        for value, name in ((rank, "rank"), (group_size, "group_size"), (qgroup, "quant_group_size")):
            _positive_int(value, name)
        quantize = metadata["quantize"]
        if type(quantize) is not bool:
            raise ValueError("quantize must be boolean")
        data = dict(tensors)

        def take(name: str, shape: tuple[int, int]) -> Matrix:
            try:
                if quantize:
                    return PackedInt4(data.pop(name + ".codes"), data.pop(name + ".scales"), shape, qgroup)
                return data.pop(name)
            except KeyError as exc:
                raise ValueError("missing output basis factor") from exc

        groups = []
        for index, begin in enumerate(range(0, experts, group_size)):
            num = min(group_size, experts - begin)
            actual = min(rank, out, num * inp)
            basis = take(f"g{index}.basis", (out, actual))
            coefficients = tuple(take(f"g{index}.e{member}", (actual, inp)) for member in range(num))
            groups.append(BasisGroup(basis, coefficients))
        if data:
            raise ValueError("unexpected output basis factor tensors")
        return cls((experts, out, inp), rank, group_size, quantize, qgroup, tuple(groups))

    def save(self, path: str | PathLike[str]) -> None:
        tensors, metadata = self.tensor_state()
        _save_safetensors(path, tensors, metadata)

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> OutputSharedBasis:
        tensors, metadata = _load_safetensors(path)
        return cls.from_tensor_state(tensors, metadata).to(device)


@dataclass(frozen=True)
class _ActivationMetric:
    sample: torch.Tensor
    maximum: float
    denominator: float
    ridge: float

    def apply(self, projected: torch.Tensor) -> torch.Tensor:
        """H Z without materializing H; Z has only input×sketch dimensions."""
        result = projected * self.ridge
        for chunk in self.sample.split(256):
            normalized = _normalize(chunk.float(), self.maximum)
            result.addmm_(normalized.T, normalized @ projected, alpha=1 / self.denominator)
        if not torch.isfinite(result).all().item():
            raise ValueError("activation-weighted covariance action overflows FP32")
        return result


def _activation_metrics(source: RowSource, calibration: ActivationSamples, ridge: float) -> tuple:
    """One normalized regularized activation metric (or identity) per expert."""
    _check_ridge(ridge)
    experts, _, inp = source.shape
    if calibration is None:
        return (None,) * experts
    if isinstance(calibration, torch.Tensor):
        if calibration.ndim == 2:
            calibration = (calibration,) * experts
        elif calibration.ndim != 3:
            raise ValueError("calibration must be [tokens,in] or [experts,tokens,in]")
    if not hasattr(calibration, "__len__") or len(calibration) != experts:
        raise ValueError("supply one calibration matrix or None per expert")
    result = []
    shared = {}
    for sample in calibration:
        if sample is None:
            result.append(None)
            continue
        if (not isinstance(sample, torch.Tensor) or sample.layout != torch.strided or not sample.is_floating_point()
                or sample.device.type != "cpu" or sample.ndim != 2 or sample.shape[-1] != inp):
            raise ValueError("calibration samples must be floating CPU [tokens,in] matrices")
        if not len(sample):
            result.append(None)
            continue
        if id(sample) in shared:
            result.append(shared[id(sample)])
            continue
        values = sample.detach()
        maximum = 0.0
        for chunk in values.split(256):
            low, high = torch.aminmax(chunk.float())
            minimum, peak = float(low), float(high)
            if not math.isfinite(minimum) or not math.isfinite(peak):
                raise ValueError("calibration samples must be finite in FP32")
            maximum = max(maximum, abs(minimum), abs(peak))
        metric = None
        if maximum > 0:
            # Mean diagonal of X.T X after rescaling by max |X|. Dividing by
            # it eliminates the sample magnitude while retaining correlations.
            energy = 0.0
            for chunk in values.split(256):
                energy += float((chunk.float().double() / maximum).square().sum())
            denominator = energy / inp
            if not math.isfinite(denominator) or denominator <= 0:
                raise ValueError("invalid normalized activation covariance scale")
            metric = _ActivationMetric(values, maximum, denominator, ridge)
        result.append(metric)
        # Preserve shared-sample reuse without relying on identities of
        # ephemeral iteration views from a 3D tensor.
        if isinstance(calibration, (tuple, list)):
            shared[id(sample)] = metric
    return tuple(result)

def _intervals(source: RowSource, row_chunk: int):
    out = source.shape[1]
    for first in range(0, out, row_chunk):
        yield first, min(first + row_chunk, out)


def _group_scale(source: RowSource, first: int, stop: int, row_chunk: int) -> float:
    scale = 0.0
    for expert in range(first, stop):
        for start, end in _intervals(source, row_chunk):
            low, high = torch.aminmax(source.read_rows(expert, start, end))
            scale = max(scale, abs(float(low)), abs(float(high)))
    return scale


def _expert_projected(source: RowSource, expert: int, vectors: torch.Tensor, scale: float,
                      row_chunk: int) -> torch.Tensor:
    """Z=W.T Q, streaming rows; Z has only input×sketch dimensions."""
    result = torch.zeros((source.shape[-1], vectors.shape[1]), dtype=torch.float32, device=source.device)
    for begin, end in _intervals(source, row_chunk):
        rows = _normalize(source.read_rows(expert, begin, end), scale)
        result.addmm_(rows.T, vectors[begin:end])
        del rows
    return result


def _output_covariance_apply(source: RowSource, first: int, stop: int, vectors: torch.Tensor,
                             scale: float, row_chunk: int, metrics: tuple) -> torch.Tensor:
    """Y=Σ W H (W.T Q), with two bounded row passes per expert."""
    result = torch.zeros_like(vectors)
    for expert in range(first, stop):
        projected = _expert_projected(source, expert, vectors, scale, row_chunk)
        metric = metrics[expert]
        if metric is not None:
            projected = metric.apply(projected)
        for begin, end in _intervals(source, row_chunk):
            rows = _normalize(source.read_rows(expert, begin, end), scale)
            result[begin:end].addmm_(rows, projected)
            del rows
    if not torch.isfinite(result).all().item():
        raise ValueError("output covariance action overflows FP32")
    return result


def _output_projected_gram(source: RowSource, first: int, stop: int, vectors: torch.Tensor,
                           scale: float, row_chunk: int, metrics: tuple) -> torch.Tensor:
    width = vectors.shape[1]
    gram = torch.zeros((width, width), dtype=torch.float32, device=source.device)
    for expert in range(first, stop):
        projected = _expert_projected(source, expert, vectors, scale, row_chunk)
        metric = metrics[expert]
        weighted = projected if metric is None else metric.apply(projected)
        gram.addmm_(projected.T, weighted)
    if not torch.isfinite(gram).all().item():
        raise ValueError("projected output covariance overflows FP32")
    symmetric = (gram + gram.T) * 0.5
    if not torch.isfinite(symmetric).all().item():
        raise ValueError("symmetric projected covariance overflows FP32")
    return symmetric


def _basis(source: RowSource, first: int, stop: int, rank: int, oversample: int,
           power_iterations: int, rng: torch.Generator, row_chunk: int, metrics: tuple) -> torch.Tensor:
    _, out, inp = source.shape
    scale = _group_scale(source, first, stop, row_chunk)
    if scale == 0 or rank == out:
        return torch.eye(out, rank, dtype=torch.float32, device=source.device)
    width = min(out, (stop - first) * inp, rank + oversample)
    omega = torch.randn((out, width), generator=rng, dtype=torch.float32, device="cpu").to(source.device)
    vectors = torch.linalg.qr(_output_covariance_apply(source, first, stop, omega, scale, row_chunk, metrics),
                              mode="reduced").Q
    for _ in range(power_iterations):
        vectors = torch.linalg.qr(_output_covariance_apply(source, first, stop, vectors, scale, row_chunk, metrics),
                                  mode="reduced").Q
    gram = _output_projected_gram(source, first, stop, vectors, scale, row_chunk, metrics)
    _, eigenvectors = torch.linalg.eigh(gram)
    return (vectors @ eigenvectors[:, -rank:].flip(-1)).contiguous()


def _refit(source: RowSource, first: int, stop: int, basis: torch.Tensor, quantize: bool,
           quant_group_size: int, row_chunk: int) -> BasisGroup:
    # Store directly in U[O,r] orientation. Refitting decomposes U.T U, not
    # the potentially enormous output covariance U U.T. For positive right
    # metric H, the normal equation U.T (UC-W) H = 0 cancels H; the very
    # same actual encoded-basis refit minimizes the activation-weighted loss.
    stored_basis = _store_matrix(basis, quantize, quant_group_size)
    decoded = _matrix_dtype(stored_basis, torch.float32)
    gram = decoded.T @ decoded
    chol, status = torch.linalg.cholesky_ex(gram)
    inverse = (torch.cholesky_solve(decoded.T.contiguous(), chol) if status.item() == 0
               else torch.linalg.pinv(decoded))
    coefficients = []
    rank = basis.shape[1]
    for expert in range(first, stop):
        coefficient = torch.zeros((rank, source.shape[-1]), dtype=torch.float32, device=source.device)
        for begin, end in _intervals(source, row_chunk):
            coefficient.addmm_(inverse[:, begin:end], source.read_rows(expert, begin, end))
        coefficients.append(_store_matrix(coefficient, quantize, quant_group_size))
    return BasisGroup(stored_basis, tuple(coefficients))


def _validate_fit(source: RowSource, rank: int, group_size: int, quantize: bool, quant_group_size: int,
                  oversample: int, power_iterations: int, seed: int, row_chunk: int) -> None:
    if not isinstance(source, RowSource) or source.device.type != "cpu":
        raise ValueError("output basis fitting requires a CPU RowSource")
    for value, name in ((rank, "rank"), (group_size, "group_size"),
                        (quant_group_size, "quant_group_size"), (row_chunk, "row_chunk")):
        _positive_int(value, name)
    if type(quantize) is not bool:
        raise ValueError("quantize must be boolean")
    if type(oversample) is not int or oversample < 0:
        raise ValueError("oversample must be a nonnegative integer")
    if type(power_iterations) is not int or power_iterations < 0:
        raise ValueError("power_iterations must be a nonnegative integer")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch Generator seed range")


def _fit_with_metrics(source: RowSource, rank: int, group_size: int, quantize: bool,
                      quant_group_size: int, oversample: int, power_iterations: int,
                      seed: int, row_chunk: int, metrics: tuple) -> OutputSharedBasis:
    experts, out, inp = source.shape
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups = []
    for first in range(0, experts, group_size):
        stop = min(first + group_size, experts)
        actual = min(rank, out, (stop - first) * inp)
        basis = _basis(source, first, stop, actual, oversample, power_iterations, rng, row_chunk, metrics)
        groups.append(_refit(source, first, stop, basis, quantize, quant_group_size, row_chunk))
    return OutputSharedBasis(source.shape, rank, group_size, quantize, quant_group_size, tuple(groups))

@torch.no_grad()
def factorize_group_output_streamed(
    source: RowSource,
    rank: int = 128,
    group_size: int = 16,
    quantize: bool = True,
    *,
    quant_group_size: int = 64,
    oversample: int = 32,
    power_iterations: int = 1,
    seed: int = 0,
    row_chunk: int = 128,
    calibration: ActivationSamples = None,
    ridge: float = 0.01,
) -> OutputSharedBasis:
    """Fit grouped output-space bases with bounded CPU row reads and sketch.

    Rank clamps to min(out, group experts × input, requested rank). Narrow
    sketches never form an out×out covariance. The objective is weight-space
    reconstruction by default. Optional train activation matrices define
    per-expert normalized covariance plus ridge and leave the stored
    layout unchanged. Missing/zero samples use the weight-space metric.
    There is no model-quality guarantee.
    """
    _validate_fit(source, rank, group_size, quantize, quant_group_size, oversample, power_iterations, seed, row_chunk)
    metrics = _activation_metrics(source, calibration, ridge)
    return _fit_with_metrics(source, rank, group_size, quantize, quant_group_size,
                             oversample, power_iterations, seed, row_chunk, metrics)


@dataclass(frozen=True)
class OutputQuantizedCorrection:
    """An ordinary VQ base plus distinct output-side grouped residual factors."""

    base: VectorCodebook
    correction: OutputSharedBasis
    order: str = "base-first"

    def __post_init__(self) -> None:
        if not isinstance(self.base, VectorCodebook) or not isinstance(self.correction, OutputSharedBasis):
            raise TypeError("output correction requires VectorCodebook and OutputSharedBasis")
        if self.order != "base-first" or self.base.shape != self.correction.shape or self.base.codes.device != self.correction.device:
            raise ValueError("output correction requires matching shapes/device and base-first order")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.base.shape

    @property
    def nbytes(self) -> int:
        return self.base.nbytes + self.correction.nbytes

    def expert_weight(self, idx: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.base.expert_weight(idx, dtype) + self.correction.expert_weight(idx, dtype)

    def apply(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self.base.apply(idx, x) + self.correction.apply(idx, x)

    def to(self, device: torch.device | str) -> OutputQuantizedCorrection:
        return OutputQuantizedCorrection(self.base.to(device), self.correction.to(device), self.order)

    def tensor_state(self) -> tuple[dict[str, torch.Tensor], dict]:
        vq, vq_metadata = self.base.tensor_state()
        factors, factors_metadata = self.correction.tensor_state()
        tensors = {f"vq.{key}": value for key, value in vq.items()}
        tensors.update({f"output.{key}": value for key, value in factors.items()})
        return tensors, {"format": _HYBRID_FORMAT, "order": self.order, "vq": vq_metadata,
                         "output": factors_metadata}

    @classmethod
    def from_tensor_state(cls, tensors: dict[str, torch.Tensor], metadata: dict) -> OutputQuantizedCorrection:
        if (not isinstance(metadata, dict) or set(metadata) != {"format", "order", "vq", "output"}
                or metadata["format"] != _HYBRID_FORMAT or not isinstance(tensors, dict)
                or any(not isinstance(key, str) for key in tensors)):
            raise ValueError("invalid output correction state or metadata")
        vq = {key[3:]: value for key, value in tensors.items() if key.startswith("vq.")}
        output = {key[7:]: value for key, value in tensors.items() if key.startswith("output.")}
        if len(vq) + len(output) != len(tensors):
            raise ValueError("unexpected output correction tensor namespace")
        return cls(VectorCodebook.from_tensor_state(vq, metadata["vq"]),
                   OutputSharedBasis.from_tensor_state(output, metadata["output"]), metadata["order"])

    def save(self, path: str | PathLike[str]) -> None:
        tensors, metadata = self.tensor_state()
        _save_safetensors(path, tensors, metadata)

    @classmethod
    def load(cls, path: str | PathLike[str], device: torch.device | str = "cpu") -> OutputQuantizedCorrection:
        tensors, metadata = _load_safetensors(path)
        return cls.from_tensor_state(tensors, metadata).to(device)


@torch.no_grad()
def fit_output_correction_streamed(
    source: RowSource,
    rank: int = 128,
    group_size: int = 16,
    *,
    block_size: int = 16,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    quantize: bool = True,
    quant_group_size: int = 64,
    oversample: int = 32,
    power_iterations: int = 1,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
    row_chunk: int = 128,
    calibration: ActivationSamples = None,
    ridge: float = 0.01,
) -> OutputQuantizedCorrection:
    """Fit the normal streamed VQ base then output factors to its decoded residual."""
    _validate_fit(source, rank, group_size, quantize, quant_group_size, oversample, power_iterations, seed, row_chunk)
    metrics = _activation_metrics(source, calibration, ridge)
    base = pack_vector_codebook_streamed(source, block_size, scale_group_size, codebook_size, stages,
                                          seed=seed, sample_size=sample_size, iterations=iterations,
                                          chunk_size=chunk_size, row_chunk=row_chunk)
    correction = _fit_with_metrics(residual_row_source(source, base), rank, group_size, quantize,
                                   quant_group_size, oversample, power_iterations, seed, row_chunk, metrics)
    return OutputQuantizedCorrection(base, correction)
