"""CPU projection-level experiment on real TinyMoE layer-0 down weights.

The fixture is read from the verified local pinned checkpoint without
constructing the model. Synthetic probe inputs are independent of any
routing/calibration data. Output error is a linear projection metric,
not language-model quality. Training and reference execution are timed
separately.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from benchmarks import benchmark_real as baseline
from tensorforge import factorize_group, pack_int4
from tensorforge.mixture import fit_mixture_group


ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SHAPE = (8, 384, 768)
RANK = 128
GROUP_SIZE = 4
QUANT_GROUP_SIZE = 64
BASIS_COUNTS = (1, 2)
TRAINING_STEPS = 8
SEED = 817


def _read_w2_bank(path: Path, shape: tuple[int, int, int] = EXPECTED_SHAPE) -> torch.Tensor:
    experts, out, inp = shape
    with safe_open(str(path), framework="pt", device="cpu") as source:
        weights = []
        for idx in range(experts):
            name = f"model.layers.0.block_sparse_moe.experts.{idx}.w2.weight"
            if name not in source.keys():
                raise ValueError(f"TinyMoE projection not found: {name}")
            weight = source.get_tensor(name)
            if weight.dtype != torch.float32 or tuple(weight.shape) != (out, inp):
                raise ValueError(f"unexpected projection dtype or shape for {name}")
            weights.append(weight)
        bank = torch.stack(weights)
    if not torch.isfinite(bank).all().item():
        raise ValueError("nonfinite weights in TinyMoE projection bank")
    return bank


def load_pinned_w2(cache_dir: Path) -> torch.Tensor:
    folder = f"models--{baseline.MODEL_ID.replace('/', '--')}"
    snapshot = cache_dir / folder / "snapshots" / baseline.PINNED_REVISION
    # Pure local verification of exact pinned files, including the model
    # safetensors SHA-256. No HF API or remote code is invoked.
    baseline.verify_snapshot(str(snapshot), str(cache_dir))
    return _read_w2_bank(snapshot / "model.safetensors")


@dataclass(frozen=True)
class SliceVariant:
    payload_nbytes: int
    fit_seconds: float
    reconstruct: Callable[[int], torch.Tensor]
    apply: Callable[[int, torch.Tensor], torch.Tensor]
    serialized_nbytes: int | None
    serialization_method: str
    metadata: dict


def _serialize(items) -> tuple[int | None, str]:
    size, method = baseline.serialized_bytes(items)
    # Do not publish local exception paths or silently estimate file sizes.
    if method.startswith("save_failed:"):
        method = ":".join(method.split(":")[:2])
    return size, method


def _raw_variant(weights: torch.Tensor) -> SliceVariant:
    payload = weights.numel() * weights.element_size()
    with tempfile.TemporaryDirectory(prefix="tf-mixture-slice-") as directory:
        path = Path(directory) / "raw.safetensors"
        save_file({"w2": weights.contiguous()}, str(path))
        serialized = path.stat().st_size
    return SliceVariant(
        payload, 0.0, lambda idx: weights[idx], lambda idx, x: F.linear(x, weights[idx]),
        serialized, "safetensors_fp32_bank", {},
    )


def _int4_variant(weights: torch.Tensor, qgs: int) -> SliceVariant:
    started = time.perf_counter()
    # Match the existing real-model reference codec, one packed buffer per
    # expert. Reference execution decodes only the requested expert.
    encoded = tuple(pack_int4(weight, group_size=qgs) for weight in weights)
    fit_seconds = time.perf_counter() - started
    serialized, method = _serialize(encoded)
    return SliceVariant(
        sum(weight.nbytes for weight in encoded), fit_seconds,
        lambda idx: encoded[idx].dequantize(torch.float32),
        lambda idx, x: F.linear(x, encoded[idx].dequantize(x.dtype)),
        serialized, method, {"quant_group_size": qgs},
    )


def _shared_variant(weights: torch.Tensor, rank: int, gs: int, qgs: int) -> SliceVariant:
    started = time.perf_counter()
    codec = factorize_group(weights, rank=rank, group_size=gs, quantize=True, quant_group_size=qgs)
    fit_seconds = time.perf_counter() - started
    serialized, method = _serialize([codec])
    return SliceVariant(
        codec.nbytes, fit_seconds, codec.expert_weight, codec.apply, serialized, method,
        {"requested_rank": rank, "actual_group_ranks": list(codec.ranks),
         "group_size": gs, "quant_group_size": qgs},
    )


def _mixture_variant(
    weights: torch.Tensor, rank: int, gs: int, qgs: int, bases: int, steps: int,
) -> SliceVariant:
    started = time.perf_counter()
    codec = fit_mixture_group(
        weights, basis_rank=rank, basis_count=bases, group_size=gs, steps=steps,
        quantize=True, quant_group_size=qgs, nonlinear=True,
    )
    fit_seconds = time.perf_counter() - started
    serialized, method = _serialize([codec])
    return SliceVariant(
        codec.nbytes, fit_seconds, codec.expert_weight, codec.apply, serialized, method,
        {"requested_basis_rank": rank, "actual_basis_ranks": list(codec.ranks),
         "basis_count": bases, "actual_basis_counts": [len(group.left_bases) for group in codec.groups],
         "group_size": gs, "quant_group_size": qgs, "steps": steps, "nonlinear": True,
         "transposed": codec.transposed,
         "fit_settings": {"learning_rate": 0.01, "ridge": 1e-4},
         "group_fit_stats": [asdict(group.stats) for group in codec.groups]},
    )


def _ratio(sse: float, reference_energy: float) -> float | None:
    if reference_energy == 0:
        return 0.0 if sse == 0 else None
    return sse / reference_energy


def _squared_norm(tensor: torch.Tensor) -> float:
    return float(tensor.double().square().sum())


@torch.no_grad()
def projection_metrics(
    weights: torch.Tensor, probes: torch.Tensor, reconstruct: Callable, apply: Callable,
) -> dict:
    """Squared Frobenius errors and reference-energy-normalized errors."""
    weight_sse = weight_energy = output_sse = output_energy = 0.0
    expert_metrics = []
    for idx, weight in enumerate(weights):
        decoded = reconstruct(idx)
        teacher_output = F.linear(probes, weight)
        output = apply(idx, probes)
        if decoded.shape != weight.shape or output.shape != teacher_output.shape:
            raise ValueError("expert reconstruction or projection output has unexpected shape")
        if not (torch.isfinite(decoded).all().item() and torch.isfinite(output).all().item()):
            raise ValueError("nonfinite expert reconstruction or projection output")
        w_sse = _squared_norm(decoded - weight)
        w_energy = _squared_norm(weight)
        y_sse = _squared_norm(output - teacher_output)
        y_energy = _squared_norm(teacher_output)
        weight_sse += w_sse
        weight_energy += w_energy
        output_sse += y_sse
        output_energy += y_energy
        expert_metrics.append({
            "expert_id": idx, "normalized_weight_sse": _ratio(w_sse, w_energy),
            "normalized_projection_output_sse": _ratio(y_sse, y_energy),
        })
    return {
        "weight_sse": weight_sse, "reference_weight_energy": weight_energy,
        "normalized_weight_sse": _ratio(weight_sse, weight_energy),
        "projection_output_sse": output_sse, "reference_projection_output_energy": output_energy,
        "normalized_projection_output_sse": _ratio(output_sse, output_energy),
        "experts": expert_metrics,
    }


@torch.no_grad()
def evaluate_variant(weights, probes, variant: SliceVariant, warmup=1, repeats=3) -> dict:
    metrics = projection_metrics(weights, probes, variant.reconstruct, variant.apply)

    def run_projections():
        return torch.stack([variant.apply(idx, probes) for idx in range(len(weights))])

    median, durations = baseline.median_time(run_projections, warmup, repeats)
    dense_bytes = weights.numel() * weights.element_size()
    rows = len(weights) * len(probes)
    return {
        "stored_payload_bytes": variant.payload_nbytes,
        "serialized_bytes": variant.serialized_nbytes,
        "serialization_method": variant.serialization_method,
        "payload_compression_vs_fp32": dense_bytes / variant.payload_nbytes,
        "payload_bits_per_original_weight": 8 * variant.payload_nbytes / weights.numel(),
        "fit_seconds": variant.fit_seconds,
        "projection_metrics": metrics,
        "reference_execution_timing": {
            "median_seconds": median, "samples_seconds": durations, "projection_rows": rows,
            "projection_rows_per_second": rows / median if median else None,
        },
        "metadata": variant.metadata,
    }


def run_slice(
    weights: torch.Tensor, *, rank: int = RANK, group_size: int = GROUP_SIZE,
    quant_group_size: int = QUANT_GROUP_SIZE, basis_counts: tuple[int, ...] = BASIS_COUNTS,
    steps: int = TRAINING_STEPS, probe_rows: int = 32, seed: int = SEED,
    warmup: int = 1, repeats: int = 3,
) -> dict:
    if (weights.device.type != "cpu" or weights.dtype != torch.float32 or weights.ndim != 3
            or any(size <= 0 for size in weights.shape)
            or not torch.isfinite(weights).all().item()):
        raise ValueError("weights must be finite float32 CPU tensors of shape [E,out,in]")
    if (any(type(value) is not int or value < 1 for value in (rank, group_size, quant_group_size,
                                                              probe_rows, repeats))
            or type(steps) is not int or steps < 0 or type(warmup) is not int or warmup < 0
            or not basis_counts or any(type(count) is not int or count < 1 for count in basis_counts)
            or len(set(basis_counts)) != len(basis_counts)):
        raise ValueError("invalid slice experiment settings")
    probes = torch.randn(probe_rows, weights.shape[-1],
                         generator=torch.Generator().manual_seed(seed))
    factories = [
        ("fp32", lambda: _raw_variant(weights)),
        ("int4", lambda: _int4_variant(weights, quant_group_size)),
        (f"shared_rank{rank}", lambda: _shared_variant(weights, rank, group_size, quant_group_size)),
    ]
    for bases in basis_counts:
        factories.append((
            f"mixture_rank{rank}_bases{bases}",
            lambda bases=bases: _mixture_variant(weights, rank, group_size, quant_group_size, bases, steps),
        ))
    variants = {}
    for label, factory in factories:
        variant = None
        try:
            variant = factory()
            variants[label] = evaluate_variant(weights, probes, variant, warmup, repeats)
        except Exception as exc:
            # Keep all independent candidate results, including a failed
            # fit or reconstruction. Do not silently drop a variant.
            variants[label] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            del variant
        gc.collect()
    return {
        "weight_shape": list(weights.shape),
        "settings": {
            "rank": rank, "group_size": group_size, "quant_group_size": quant_group_size,
            "basis_counts": list(basis_counts), "mixture_training_steps": steps,
            "probe_seed": seed, "probe_rows_per_expert": probe_rows,
            "probe_distribution": "standard normal, common fixed CPU matrix for every expert",
            "warmup": warmup, "repeats": repeats,
        },
        "variants": variants,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface")
    p.add_argument("--out", type=Path, default=ROOT / "results/benchmark_mixture_slice_cpu.json")
    p.add_argument("--steps", type=int, default=TRAINING_STEPS)
    p.add_argument("--probe-rows", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)
    if args.steps < 0 or args.probe_rows < 1 or args.repeats < 1:
        p.error("steps must be nonnegative and probe-rows/repeats positive")
    free = baseline.free_ram_bytes()
    if free is None or free < 4 * (1024 ** 3):
        raise RuntimeError("an observed 4 GiB of free physical RAM is required for this experiment")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.set_num_interop_threads(1)
    weights = load_pinned_w2(args.cache_dir)
    report = {
        "schema": 1,
        "fixture": {"model": baseline.MODEL_ID, "revision": baseline.PINNED_REVISION,
                    "weight_sha256": baseline.PINNED_FILES["model.safetensors"][2],
                    "projection": "model.layers.0.block_sparse_moe.experts.<expert>.w2.weight",
                    "expert_ids": list(range(EXPECTED_SHAPE[0]))},
        "environment": {"device": "CPU", "torch_threads": torch.get_num_threads(),
                        "torch_version": torch.__version__, "free_ram_bytes_start": free,
                        "timing_scope": "per-expert projection loop plus output stacking; "
                                        "PyTorch eager reference, includes selected factor/weight decoding"},
        "metric_scope": "single real weight bank, activation-free fit, synthetic projection inputs; "
                        "not language-model accuracy, generation speed or deployment memory",
        "serialization_scope": "raw/shared/mixture each one bank file, dense INT4 sum of separate "
                               "expert files; use payload bytes for a header-independent comparison",
    }
    report.update(run_slice(weights, steps=args.steps, probe_rows=args.probe_rows, repeats=args.repeats))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return int(any("error" in result or result["serialized_bytes"] is None
                   for result in report["variants"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
