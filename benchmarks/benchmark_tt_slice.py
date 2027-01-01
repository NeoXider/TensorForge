"""Tensor-train reference experiment on one cached TinyMoE projection bank.

All variants use the exact same first-layer w2 bank and unchanged router.
TT decomposes each of its eight experts independently, with explicit mode
dimensions. Timing excludes file loading, uses warm CPU reference operators,
and does not estimate full-model throughput or optimized CUDA performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from benchmarks import benchmark_archive_slice as source_slice
from tensorforge.codec import PackedInt4, SharedBasis, factorize_group, pack_int4
from tensorforge.embedding import unique_storage_nbytes
from tensorforge.tensor_train import TensorTrainMatrix, tensor_train_factorize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIMS = (8, 8, 6)
IN_DIMS = (8, 8, 12)
TT_RANKS = (16, 32)
SHARED_RANK = 128
GROUP_SIZE = 4
QUANT_GROUP_SIZE = 64


def _storage_tensors(codec) -> list[torch.Tensor]:
    """Enumerate actual storage buffers; never reconstruct a dense weight."""
    if isinstance(codec, torch.Tensor):
        return [codec]
    if isinstance(codec, PackedInt4):
        return [codec.codes, codec.scales]
    if isinstance(codec, SharedBasis):
        return [
            tensor for group in codec.groups
            for component in (group.basis, *group.coefficients)
            for tensor in _storage_tensors(component)
        ]
    if isinstance(codec, TensorTrainMatrix):
        return [tensor for core in codec.cores for tensor in _storage_tensors(core)]
    raise TypeError(f"unknown reference codec: {type(codec).__name__}")


def convert_tt_storage(
    fit: TensorTrainMatrix, *, quantize: bool, quant_group_size: int = QUANT_GROUP_SIZE,
) -> TensorTrainMatrix:
    """Encode the same FP32-fitted cores as FP16 or flattened-core INT4."""
    if fit.quantize or fit.storage_dtype != torch.float32:
        raise ValueError("storage comparison requires one common FP32 TT-SVD fit")
    cores = tuple(
        pack_int4(core.reshape(-1), quant_group_size) if quantize
        else core.to(torch.float16).contiguous().clone()
        for core in fit.cores
    )
    return TensorTrainMatrix(
        fit.out_dims, fit.in_dims, fit.ranks, fit.rank_caps, cores,
        quantize, quant_group_size, None if quantize else torch.float16,
    )


def _relative_sse(actual: torch.Tensor, reference: torch.Tensor) -> float | None:
    denom = reference.double().square().sum().item()
    return (actual.double() - reference.double()).square().sum().item() / denom if denom else None


def _weight_digest(weights: torch.Tensor) -> str:
    return hashlib.sha256(weights.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _single_codec_nbytes(codec) -> int:
    return codec.numel() * codec.element_size() if isinstance(codec, torch.Tensor) else codec.nbytes


def _store_and_load(codec, path: Path):
    """Roundtrip the exact tested representation through its weight file."""
    if isinstance(codec, torch.Tensor):
        save_file({"weight": codec.contiguous()}, str(path))
        return load_file(str(path), device="cpu")["weight"]
    codec.save(path)
    return type(codec).load(path, device="cpu")


def _expert_weight(codecs, expert: int, storage: str) -> torch.Tensor:
    if storage == "raw":
        return codecs[0][expert]
    if storage == "int4":
        return codecs[expert].dequantize(torch.float32)
    if storage == "shared":
        return codecs[0].expert_weight(expert)
    if storage == "tt":
        return codecs[expert].reconstruct(torch.float32)
    raise ValueError("unknown variant")


def _apply(codecs, expert: int, inputs: torch.Tensor, storage: str) -> torch.Tensor:
    if storage == "shared":
        return codecs[0].apply(expert, inputs)
    if storage == "tt":
        return codecs[expert].apply(inputs)
    return F.linear(inputs, _expert_weight(codecs, expert, storage))


def _actual_file_bytes(folder: Path) -> dict[str, int]:
    """Independent inventory of the files created by this experiment."""
    files = sorted(folder.iterdir())
    if not files or any(not path.is_file() or path.suffix != ".safetensors" for path in files):
        raise ValueError("unexpected files in reference slice representation")
    return {path.name: path.stat().st_size for path in files}


def _measure_variant(
    label: str, stored, storage: str, weights: torch.Tensor, router: torch.Tensor,
    inputs: torch.Tensor, expected_outputs: torch.Tensor, scratch: Path,
    warmup: int, repeats: int,
) -> dict:
    folder = scratch / label
    folder.mkdir()
    save_file({"router": router.contiguous()}, str(folder / "router.safetensors"))
    restored_router = load_file(str(folder / "router.safetensors"), device="cpu")["router"]
    router_exact = torch.equal(restored_router, router)
    if not router_exact:
        raise RuntimeError("unchanged router failed raw storage roundtrip")
    codecs = [
        _store_and_load(codec, folder / f"expert-bank-{idx:03d}.safetensors")
        for idx, codec in enumerate(stored)
    ]
    if len(codecs) != len(stored):
        raise RuntimeError("codec count mismatch")
    expert_tensors = [tensor for codec in codecs for tensor in _storage_tensors(codec)]
    expert_payload = unique_storage_nbytes(expert_tensors)
    reported_payload = sum(_single_codec_nbytes(codec) for codec in codecs)
    if expert_payload != reported_payload:
        raise RuntimeError("codec byte accounting disagrees with actual storage")
    file_bytes = _actual_file_bytes(folder)
    if len(file_bytes) != len(codecs) + 1:
        raise RuntimeError("serialization file count mismatch")
    router_payload = unique_storage_nbytes([restored_router])
    total_bytes = sum(file_bytes.values())
    reconstructed = torch.stack([
        _expert_weight(codecs, expert, storage) for expert in range(weights.shape[0])
    ])
    outputs = torch.stack([
        _apply(codecs, expert, inputs, storage) for expert in range(weights.shape[0])
    ])
    dense_outputs = torch.stack([F.linear(inputs, w) for w in reconstructed])
    torch.testing.assert_close(outputs, dense_outputs, rtol=3e-4, atol=3e-5)
    if storage == "raw" and not torch.equal(reconstructed, weights):
        raise RuntimeError("raw baseline changed weights")
    for _ in range(warmup):
        _apply(codecs, 0, inputs, storage)
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        _apply(codecs, 0, inputs, storage)
        elapsed.append(time.perf_counter() - start)
    total_payload = expert_payload + router_payload
    return {
        "storage": storage,
        "expert_payload_bytes_independent": expert_payload,
        "expert_payload_bytes_codec": reported_payload,
        "router_payload_bytes": router_payload,
        "total_payload_bytes": total_payload,
        "serialized_file_bytes": file_bytes,
        "expert_serialized_bytes": total_bytes - file_bytes["router.safetensors"],
        "router_serialized_bytes": file_bytes["router.safetensors"],
        "total_serialized_bytes": total_bytes,
        "router_exact": router_exact,
        "weight_relative_sse": _relative_sse(reconstructed, weights),
        "projection_relative_sse": _relative_sse(outputs, expected_outputs),
        "direct_vs_reconstructed_max_abs_error": float((outputs - dense_outputs).abs().max()),
        "direct_vs_reconstructed_relative_sse": _relative_sse(outputs, dense_outputs),
        "actual_ranks": (
            [list(c.ranks) for c in codecs] if storage in {"shared", "tt"} else None
        ),
        "selected_expert_cpu_seconds": {
            "expert_idx": 0, "tokens": inputs.shape[0], "warmup": warmup, "repeats": repeats,
            "median": statistics.median(elapsed), "samples": elapsed,
        },
    }


@torch.no_grad()
def benchmark_tt_slice(
    weights: torch.Tensor, router: torch.Tensor, scratch: Path, *,
    out_dims: tuple[int, ...] = OUT_DIMS, in_dims: tuple[int, ...] = IN_DIMS,
    tt_ranks: tuple[int, ...] = TT_RANKS, shared_rank: int = SHARED_RANK,
    group_size: int = GROUP_SIZE, quant_group_size: int = QUANT_GROUP_SIZE,
    warmup: int = 2, repeats: int = 5, input_tokens: int = 4,
) -> dict:
    if weights.device.type != "cpu" or router.device.type != "cpu":
        raise ValueError("TT slice experiment must remain CPU-only")
    if (
        weights.ndim != 3 or router.ndim != 2 or not weights.is_floating_point()
        or weights.dtype != torch.float32 or router.dtype != torch.float32
        or router.shape[0] != weights.shape[0] or router.shape[1] != weights.shape[1]
        or math.prod(out_dims) != weights.shape[1] or math.prod(in_dims) != weights.shape[2]
    ):
        raise ValueError("expected FP32 expert bank [E,out,in] and raw router [E,out]")
    if warmup < 0 or repeats < 1 or input_tokens < 1 or not tt_ranks:
        raise ValueError("invalid warmup, repeats, token count or rank sweep")
    if any(type(rank) is not int or rank <= 0 for rank in tt_ranks) or len(set(tt_ranks)) != len(tt_ranks):
        raise ValueError("TT ranks must be positive, distinct caps")
    inputs = torch.randn(
        input_tokens, weights.shape[-1], generator=torch.Generator(device="cpu").manual_seed(128),
        dtype=weights.dtype,
    )
    expected_outputs = torch.stack([F.linear(inputs, matrix) for matrix in weights])
    scratch.mkdir(parents=True, exist_ok=True)
    configs = {}

    def run(label, codecs, storage):
        configs[label] = _measure_variant(
            label, codecs, storage, weights, router, inputs, expected_outputs,
            scratch, warmup, repeats,
        )

    run("raw", [weights], "raw")
    run("int4", [pack_int4(matrix, quant_group_size) for matrix in weights], "int4")
    shared = factorize_group(
        weights, rank=shared_rank, group_size=group_size, quantize=True, quant_group_size=quant_group_size,
    )
    run(f"shared_rank{shared_rank}", [shared], "shared")
    del shared
    fit_seconds = {}
    for rank in tt_ranks:
        start = time.perf_counter()
        fitted = [
            tensor_train_factorize(matrix, out_dims, in_dims, rank, storage_dtype=torch.float32)
            for matrix in weights
        ]
        fit_seconds[str(rank)] = time.perf_counter() - start
        for quantize, suffix in [(False, "fp16"), (True, "int4")]:
            stored = [
                convert_tt_storage(fit, quantize=quantize, quant_group_size=quant_group_size)
                for fit in fitted
            ]
            run(f"tt_rank{rank}_{suffix}", stored, "tt")
            del stored
        del fitted
    baseline = configs["raw"]
    for row in configs.values():
        row["compression_ratio_vs_raw_payload"] = baseline["total_payload_bytes"] / row["total_payload_bytes"]
        row["compression_ratio_vs_raw_serialized"] = baseline["total_serialized_bytes"] / row["total_serialized_bytes"]
    return {
        "schema": 1,
        "scope": "one projection bank and unchanged router; not a full-model benchmark",
        "timing_note": "warm selected-expert CPU reference execution, including dequantization or "
                       "TT contractions but excluding file loading; no production speed claim",
        "bank_shape": list(weights.shape),
        "bank_sha256": _weight_digest(weights),
        "router_sha256": _weight_digest(router),
        "settings": {
            "out_dims": list(out_dims), "in_dims": list(in_dims), "tt_rank_caps": list(tt_ranks),
            "shared_rank_cap": shared_rank, "shared_group_size": group_size,
            "quant_group_size": quant_group_size, "input_seed": 128, "input_tokens": input_tokens,
            "tt_fit": "one independent FP32 fit per expert and rank; same cores converted to FP16 and INT4",
        },
        "fp32_tt_fit_seconds_per_rank": fit_seconds,
        "configs": configs,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approve-run", action="store_true", help="operator has released CPU for this experiment")
    p.add_argument("--out", default="results/benchmark_tt_slice_cpu.json")
    args = p.parse_args(argv)
    if not args.approve_run:
        p.error("--approve-run required after CPU resource coordination")
    out = Path(args.out).resolve()
    if not out.is_relative_to(PROJECT_ROOT / "results") or out.suffix != ".json" or out.exists():
        p.error("--out must be a new JSON path inside project results")
    try:
        from .benchmark_real import download_pinned

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        snapshot = Path(download_pinned(str(PROJECT_ROOT / ".cache" / "huggingface"), local_only=True))
        tensors = source_slice.read_slice(snapshot / "model.safetensors", "w2")
        weights, router = tensors[source_slice.stack_name("w2")], tensors[source_slice.ROUTER_NAME]
        with tempfile.TemporaryDirectory(prefix="tensorforge-tt-slice-") as directory:
            report = benchmark_tt_slice(weights, router, Path(directory))
        report["source"] = {
            "model": source_slice.MODEL_ID, "revision": source_slice.PINNED_REVISION,
            "layer": 0, "projection": "w2",
            "comparison": "same checkpoint tensors, stacking order, group sizes and rank128 as benchmark_archive_slice_cpu.json; timing differs",
        }
        report["environment"] = {"device": "cpu", "torch": torch.__version__, "threads": 2}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"out": str(out.relative_to(PROJECT_ROOT)), "configs": list(report["configs"])}))
        return 0
    except Exception as exc:
        print(f"TT slice benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
