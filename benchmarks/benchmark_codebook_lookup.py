"""CPU codebook lookup timing on a verified local TinyMoE expert bank.

Each reference method visits exactly the same expert IDs using the same fixed
synthetic probes. The benchmark measures one projection bank, not autoregressive
inference or task accuracy. It does not construct or download a full model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from benchmarks import benchmark_real as baseline
from benchmarks.benchmark_mixture_slice import (
    EXPECTED_SHAPE,
    SliceVariant,
    _int4_variant,
    _raw_variant,
    _serialize,
    load_pinned_w2,
    projection_metrics,
)
from tensorforge.codebook_lookup import apply_codebook_lookup, lookup_workspace_bound
from tensorforge.codec import pack_int4
from tensorforge.native_int4 import NativeInt4, native_int4_workspace_bytes
from tensorforge.native_lookup import NativeLookup, native_workspace_bytes
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


ROOT = Path(__file__).resolve().parent.parent
BATCHES = (1, 8, 32)
CONFIGURATIONS = ((4, 1), (4, 2), (8, 1), (8, 2))
SEED = 817
FIT_SETTINGS = {
    "scale_group_size": 64, "codebook_size": 256, "seed": 0,
    "sample_size": 4096, "iterations": 6, "chunk_size": 4096,
}
TILES = {"token_tile": 32, "row_tile": 128, "block_tile": 16}
WIDE_TILES = {**TILES, "row_tile": 1024}
TOLERANCE = {"rtol": 3e-4, "atol": 3e-5}


def _reference_timings(
    apply: Callable[[int, torch.Tensor], torch.Tensor],
    probes: torch.Tensor,
    expert_count: int,
    warmup: int,
    repeats: int,
    calls_per_sample: int,
    batches: tuple[int, ...],
) -> dict:
    timings = {}
    for batch in batches:
        x = probes[:batch]

        def run():
            outputs = None
            for _ in range(calls_per_sample):
                outputs = torch.stack([apply(idx, x) for idx in range(expert_count)])
            return outputs

        median, durations = baseline.median_time(run, warmup, repeats)
        if median <= 0:
            raise RuntimeError("reference timer returned a nonpositive duration")
        calls = expert_count * calls_per_sample
        timings[str(batch)] = {
            "median_seconds": median,
            "samples_seconds": durations,
            "expert_calls_per_sample": calls,
            "milliseconds_per_expert_call": 1000 * median / calls,
            "projected_tokens_per_second": batch * calls / median,
        }
    return timings


def _payload_report(weights: torch.Tensor, payload_bytes: int, serialized_bytes, method: str) -> dict:
    return {
        "stored_payload_bytes": payload_bytes,
        "serialized_bytes": serialized_bytes,
        "serialization_method": method,
        "payload_bits_per_original_weight": 8 * payload_bytes / weights.numel(),
        "payload_compression_vs_fp32": weights.numel() * weights.element_size() / payload_bytes,
    }


def _execution_equivalence(experts: int, reconstruct: Callable, reference: Callable,
                           probes: torch.Tensor, apply: Callable) -> dict:
    max_lookup_vs_dense = max_lookup_vs_row = 0.0
    lookup_vs_row_sse = dense_energy = 0.0
    for idx in range(experts):
        exact = F.linear(probes, reconstruct(idx))
        row_output = reference(idx, probes)
        lookup_output = apply(idx, probes)
        # Both algorithms must agree with the decoded projection; a fallback is
        # disallowed and no quality-only decoded weight survives this loop.
        torch.testing.assert_close(row_output, exact, **TOLERANCE)
        torch.testing.assert_close(lookup_output, exact, **TOLERANCE)
        torch.testing.assert_close(lookup_output, row_output, **TOLERANCE)
        max_lookup_vs_dense = max(max_lookup_vs_dense, float((lookup_output - exact).abs().max()))
        row_difference = (lookup_output - row_output).double()
        max_lookup_vs_row = max(max_lookup_vs_row, float(row_difference.abs().max()))
        lookup_vs_row_sse += float(row_difference.square().sum())
        dense_energy += float(exact.double().square().sum())
    return {
        "passed": True,
        "tolerance": TOLERANCE,
        "max_abs_lookup_vs_dense": max_lookup_vs_dense,
        "max_abs_lookup_vs_row_decode": max_lookup_vs_row,
        "normalized_sse_lookup_vs_row_decode": (
            lookup_vs_row_sse / dense_energy if dense_energy else None
        ),
    }


def _lookup_equivalence(codec: VectorCodebook, probes: torch.Tensor, apply: Callable) -> dict:
    return _execution_equivalence(codec.shape[0], codec.expert_weight, codec.apply, probes, apply)


def _matched_int4_variant(weights: torch.Tensor, group_size: int):
    """Create one identical packed expert tuple for reference and native timing."""
    start = time.perf_counter()
    encoded = tuple(pack_int4(weight, group_size=group_size) for weight in weights)
    fit_seconds = time.perf_counter() - start
    serialized, method = _serialize(encoded)
    variant = SliceVariant(
        sum(codec.nbytes for codec in encoded), fit_seconds,
        lambda idx: encoded[idx].dequantize(torch.float32),
        lambda idx, x: F.linear(x, encoded[idx].dequantize(x.dtype)),
        serialized, method, {"quant_group_size": group_size},
    )
    return variant, encoded


def _evaluate_vq(
    weights: torch.Tensor, probes: torch.Tensor, block_size: int, stages: int,
    warmup: int, repeats: int, calls_per_sample: int, batches: tuple[int, ...],
    fit_settings: dict, native: NativeLookup | None,
) -> dict:
    started = time.perf_counter()
    codec = pack_vector_codebook(weights, block_size=block_size, stages=stages, **fit_settings)
    fit_seconds = time.perf_counter() - started
    serialized, method = _serialize([codec])
    accounted = sum(tensor.numel() * tensor.element_size() for tensor in codec.tensor_state()[0].values())
    if accounted != codec.nbytes:
        raise ValueError("codebook payload accounting mismatch")

    def lookup(idx: int, x: torch.Tensor) -> torch.Tensor:
        return apply_codebook_lookup(codec, idx, x, fallback=False, **TILES)

    def lookup_wide(idx: int, x: torch.Tensor) -> torch.Tensor:
        return apply_codebook_lookup(codec, idx, x, fallback=False, **WIDE_TILES)

    # Compare both execution paths with the same exact stored weights and raw
    # FP32 reference. Reconstruction is never counted as a lookup operation.
    equivalence = _lookup_equivalence(codec, probes, lookup)
    equivalence_wide = _lookup_equivalence(codec, probes, lookup_wide)
    timings = {}
    for name, apply in (("row_decode", codec.apply), ("lookup", lookup), ("lookup_wide", lookup_wide)):
        timings[name] = _reference_timings(
            apply, probes, len(weights), warmup, repeats, calls_per_sample, batches,
        )
    row_tile = codec._tile_rows()
    padded_in = (codec.shape[-1] + codec.block_size - 1) // codec.block_size * codec.block_size
    report = {
        **_payload_report(weights, codec.nbytes, serialized, method),
        "fit_seconds": fit_seconds,
        "actual_codebook_shape": list(codec.codebooks.shape),
        "block_size": codec.block_size,
        "stages": codec.stages,
        "projection_metrics_row_decode": projection_metrics(weights, probes, codec.expert_weight, codec.apply),
        "projection_metrics_lookup": projection_metrics(weights, probes, codec.expert_weight, lookup),
        "lookup_equivalence": equivalence,
        "lookup_wide_equivalence": equivalence_wide,
        "reference_execution_timing": timings,
        "lookup_speedup_vs_row_decode": {
            str(batch): timings["row_decode"][str(batch)]["median_seconds"]
            / timings["lookup"][str(batch)]["median_seconds"] for batch in batches
        },
        "lookup_wide_speedup_vs_row_decode": {
            str(batch): timings["row_decode"][str(batch)]["median_seconds"]
            / timings["lookup_wide"][str(batch)]["median_seconds"] for batch in batches
        },
        "lookup_wide_explicit_workspace_components_bytes": {
            str(batch): lookup_workspace_bound(codec, batch, **WIDE_TILES) for batch in batches
        },
        "lookup_explicit_workspace_components_bytes": {
            str(batch): lookup_workspace_bound(codec, batch, **TILES) for batch in batches
        },
        "row_decode_fp32_padded_weight_tile_bytes": row_tile * padded_in * 4,
        "row_decode_output_rows_per_tile": row_tile,
    }
    if native is not None:
        def native_apply(idx: int, x: torch.Tensor) -> torch.Tensor:
            return native.apply(codec, idx, x, fallback=False)

        report["native_lookup_equivalence"] = _lookup_equivalence(codec, probes, native_apply)
        report["reference_execution_timing"]["native_lookup"] = _reference_timings(
            native_apply, probes, len(weights), warmup, repeats, calls_per_sample, batches,
        )
        report["native_lookup_speedup_vs_row_decode"] = {
            str(batch): timings["row_decode"][str(batch)]["median_seconds"]
            / timings["native_lookup"][str(batch)]["median_seconds"] for batch in batches
        }
        report["projection_metrics_native_lookup"] = projection_metrics(
            weights, probes, codec.expert_weight, native_apply,
        )
        report["native_lookup_explicit_workspace_bytes"] = {
            str(batch): native_workspace_bytes(codec, 0, probes[:batch]) for batch in batches
        }
    return report


@torch.inference_mode()
def run_slice(
    weights: torch.Tensor,
    *,
    batches: tuple[int, ...] = BATCHES,
    configurations: tuple[tuple[int, int], ...] = CONFIGURATIONS,
    fit_settings: dict | None = None,
    warmup: int = 1,
    repeats: int = 5,
    calls_per_sample: int = 1,
    native: NativeLookup | None = None,
    native_int4: NativeInt4 | None = None,
) -> dict:
    """Evaluate a real or synthetic CPU bank using fixed settings per method."""
    if native_int4 is not None and (native is None or native.library != native_int4.library
                                    or native.abi_version != native_int4.abi_version):
        raise ValueError("native INT4 comparison requires VQ and INT4 from the same explicit local library")
    if (weights.device.type != "cpu" or weights.dtype != torch.float32 or weights.ndim != 3
            or any(size <= 0 for size in weights.shape) or not torch.isfinite(weights).all().item()):
        raise ValueError("weights must have finite CPU FP32 shape [E,out,in]")
    if (not batches or len(set(batches)) != len(batches)
            or any(type(value) is not int or value < 1 for value in (*batches, repeats, calls_per_sample))
            or type(warmup) is not int or warmup < 0 or not configurations
            or len(set(configurations)) != len(configurations)):
        raise ValueError("invalid benchmark settings")
    settings = {**FIT_SETTINGS, **(fit_settings or {})}
    probes = torch.randn(max(batches), weights.shape[-1], generator=torch.Generator().manual_seed(SEED))
    variants = {}
    for name, factory in (("fp32", lambda: _raw_variant(weights)),
                          ("int4", lambda: _int4_variant(weights, settings["scale_group_size"]))):
        variant = None
        encoded = None
        try:
            if name == "int4" and native_int4 is not None:
                variant, encoded = _matched_int4_variant(weights, settings["scale_group_size"])
            else:
                variant = factory()
            variants[name] = {
                **_payload_report(weights, variant.payload_nbytes, variant.serialized_nbytes,
                                  variant.serialization_method),
                "fit_seconds": variant.fit_seconds,
                "projection_metrics": projection_metrics(weights, probes, variant.reconstruct, variant.apply),
                "reference_execution_timing": _reference_timings(
                    variant.apply, probes, len(weights), warmup, repeats, calls_per_sample, batches,
                ),
            }
            if name == "int4":
                # Padded FP32 decoded expert payload only. The nibble/scale
                # buffers and PyTorch kernel scratch are additional.
                group = settings["scale_group_size"]
                padded_in = (weights.shape[-1] + group - 1) // group * group
                variants[name]["int4_fp32_padded_decoded_expert_bytes"] = weights.shape[1] * padded_in * 4
                if native_int4 is not None:
                    def native_apply(idx: int, x: torch.Tensor) -> torch.Tensor:
                        return native_int4.apply(encoded[idx], x, fallback=False)

                    entry = variants[name]
                    entry["native_int4_equivalence"] = _execution_equivalence(
                        len(weights), variant.reconstruct, variant.apply, probes, native_apply,
                    )
                    entry["projection_metrics_native_int4"] = projection_metrics(weights, probes, variant.reconstruct, native_apply)
                    native_timing = _reference_timings(native_apply, probes, len(weights), warmup, repeats,
                                                       calls_per_sample, batches)
                    entry["native_int4_execution_timing"] = native_timing
                    entry["native_int4_speedup_vs_row_decode"] = {
                        str(batch): entry["reference_execution_timing"][str(batch)]["median_seconds"]
                        / native_timing[str(batch)]["median_seconds"] for batch in batches
                    }
                    entry["native_int4_explicit_workspace_bytes"] = {
                        str(batch): native_int4_workspace_bytes(encoded[0], probes[:batch]) for batch in batches
                    }
        except Exception as exc:
            variants[name] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            variant = None
            encoded = None
            gc.collect()
    for block, stages in configurations:
        name = f"vq{stages}x{block}"
        try:
            variants[name] = _evaluate_vq(
                weights, probes, block, stages, warmup, repeats, calls_per_sample, batches, settings, native,
            )
        except Exception as exc:
            variants[name] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            gc.collect()
    if native_int4 is not None and "native_int4_execution_timing" in variants["int4"]:
        native_int4_timing = variants["int4"]["native_int4_execution_timing"]
        for name, entry in variants.items():
            if not name.startswith("vq") or "reference_execution_timing" not in entry:
                continue
            native_vq_timing = entry["reference_execution_timing"]["native_lookup"]
            entry["native_lookup_speedup_vs_native_int4"] = {
                str(batch): native_int4_timing[str(batch)]["median_seconds"]
                / native_vq_timing[str(batch)]["median_seconds"] for batch in batches
            }
    return {
        "weight_shape": list(weights.shape),
        "settings": {
            "batch_sizes": list(batches), "fit_settings": settings,
            "configurations_block_size_stages": [list(pair) for pair in configurations],
            "warmup_samples": warmup, "timed_samples": repeats,
            "full_expert_sweeps_per_sample": calls_per_sample,
            "probe_seed": SEED, "probe_distribution": "fixed synthetic standard normal CPU FP32",
            "probe_reuse": "same probe prefix across methods and every expert",
            "lookup_tiles": TILES,
            "lookup_wide_tiles": WIDE_TILES,
        },
        "variants": variants,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_codebook_lookup_cpu.json")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--calls-per-sample", type=int, default=1)
    parser.add_argument("--native-library", type=Path, help="explicit trusted native lookup library path")
    parser.add_argument("--native-int4", action="store_true", help="compare VQ lookup with native packed INT4 from the same library")
    args = parser.parse_args(argv)
    if args.native_int4 and not args.native_library:
        parser.error("--native-int4 requires an explicit --native-library")
    if args.warmup < 0 or args.repeats < 1 or args.calls_per_sample < 1:
        parser.error("warmup must be nonnegative and repeats/calls-per-sample positive")
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results") or out.exists():
        parser.error("out must be a new file under the repository results directory")
    free = baseline.free_ram_bytes()
    if free is None or free < 4 * (1024 ** 3):
        raise RuntimeError("an observed 4 GiB of free physical RAM is required for this experiment")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.set_num_interop_threads(1)
    native = NativeLookup(args.native_library) if args.native_library else None
    native_int4 = NativeInt4(args.native_library) if args.native_int4 else None
    weights = load_pinned_w2(args.cache_dir)
    report = {
        "schema": 1,
        "fixture": {
            "model": baseline.MODEL_ID, "revision": baseline.PINNED_REVISION,
            "weight_sha256": baseline.PINNED_FILES["model.safetensors"][2],
            "projection": "model.layers.0.block_sparse_moe.experts.<expert>.w2.weight",
            "expert_ids": list(range(EXPECTED_SHAPE[0])),
        },
        "environment": {
            "device": "CPU", "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__, "free_ram_bytes_start": free,
            "timing_scope": "eager CPU per-expert projection loop plus output stacking; includes "
                            "selected row/int4 decode or per-call LUT construction and gathering",
        },
        "metric_scope": "one real expert weight bank, synthetic probes, no model accuracy or generation timing",
        "serialization_scope": "single FP32/VQ bank file vs sum of INT4 expert files; payload is header-independent",
        "workspace_scope": "analytic major explicit temporary tensors, excluding packed weights, PyTorch kernel "
                           "internals, allocator, and autograd; neither measured peak RSS nor total workspace bound",
    }
    if native is not None:
        with native.library.open("rb") as source:
            binary_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        report["native_library"] = {"abi_version": native.abi_version, "sha256": binary_sha256,
                                    "native_threads": 1, "fallback": False}
    if native_int4 is not None:
        report["native_library"]["native_int4_enabled"] = True
        report["native_library"]["comparison_scope"] = "one-thread native VQ vs one-thread native packed INT4, identical probes and expert sweeps"
    report.update(run_slice(weights, warmup=args.warmup, repeats=args.repeats,
                            calls_per_sample=args.calls_per_sample, native=native, native_int4=native_int4))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return int(any("error" in variant or variant["serialized_bytes"] is None
                   for variant in report["variants"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
