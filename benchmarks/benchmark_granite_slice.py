"""One cached Granite 1B expert bank transfer experiment, CPU-only.

Only first-layer expert down projections and the original router are accessed.
BF16 checkpoint values are preserved in raw storage; all projections, fitting
and reconstruction use FP32. Metrics cover a slice, not language-model quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from benchmarks import benchmark_granite as granite
from benchmarks.benchmark_tt_slice import (
    _actual_file_bytes, _single_codec_nbytes, _storage_tensors, _store_and_load,
)
from tensorforge.codec import factorize_group, pack_int4
from tensorforge.embedding import unique_storage_nbytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREFIX = "model.layers.0.block_sparse_moe."
BANK_KEY = PREFIX + "output_linear.weight"
ROUTER_KEY = PREFIX + "router.layer.weight"
BANK_SHAPE = (32, 1024, 512)
ROUTER_SHAPE = (32, 1024)


def tensor_digest(tensor: torch.Tensor) -> str:
    """Hash exact tensor bytes, including BF16's original representation."""
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read_slice(path: Path, bank_shape=BANK_SHAPE, router_shape=ROUTER_SHAPE):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        tensors = {}
        for name, shape in ((BANK_KEY, bank_shape), (ROUTER_KEY, router_shape)):
            view = source.get_slice(name)
            if tuple(view.get_shape()) != tuple(shape) or view.get_dtype() != "BF16":
                raise ValueError(f"unexpected Granite checkpoint layout for {name}")
            tensors[name] = view[:].contiguous().clone()
    return tensors[BANK_KEY], tensors[ROUTER_KEY]


def _expert_weight(codecs, expert: int, storage: str) -> torch.Tensor:
    if storage == "raw":
        return codecs[0][expert].float()
    if storage == "int4":
        return codecs[expert].dequantize(torch.float32)
    if storage == "shared":
        return codecs[0].expert_weight(expert, dtype=torch.float32)
    raise ValueError("unexpected storage")


def _apply(codecs, expert: int, inputs: torch.Tensor, storage: str) -> torch.Tensor:
    if storage == "shared":
        return codecs[0].apply(expert, inputs)
    return F.linear(inputs, _expert_weight(codecs, expert, storage))


def _sse(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    reference = reference.double()
    return (actual.double() - reference).square().sum().item(), reference.square().sum().item()


def _relative_sse(totals: list[tuple[float, float]]) -> float | None:
    numerator, denominator = map(sum, zip(*totals))
    return numerator / denominator if denominator else None


def _measure_variant(label, stored, storage, weights, router, inputs, scratch, warmup, repeats):
    folder = scratch / label
    folder.mkdir()
    router_path = folder / "router.safetensors"
    save_file({"router": router}, str(router_path))
    loaded_router = load_file(str(router_path), device="cpu")["router"]
    router_digest = tensor_digest(loaded_router)
    if loaded_router.dtype != router.dtype or router_digest != tensor_digest(router):
        raise RuntimeError("raw router bytes changed during serialization")
    codecs = [
        _store_and_load(codec, folder / f"expert-bank-{index:03d}.safetensors")
        for index, codec in enumerate(stored)
    ]
    expert_payload = unique_storage_nbytes([
        tensor for codec in codecs for tensor in _storage_tensors(codec)
    ])
    codec_payload = sum(_single_codec_nbytes(codec) for codec in codecs)
    if expert_payload != codec_payload:
        raise RuntimeError("codec size accounting disagrees with actual storage")
    router_payload = unique_storage_nbytes([loaded_router])
    file_sizes = _actual_file_bytes(folder)
    if len(file_sizes) != len(codecs) + 1:
        raise RuntimeError("unexpected file count")
    if storage == "raw" and (codecs[0].dtype != weights.dtype or tensor_digest(codecs[0]) != tensor_digest(weights)):
        raise RuntimeError("raw source weights changed during serialization")
    weight_sse, output_sse, direct_sse = [], [], []
    direct_max_error = 0.0
    for expert, source in enumerate(weights):
        reference = source.float()
        reconstructed = _expert_weight(codecs, expert, storage)
        output = _apply(codecs, expert, inputs, storage)
        dense = F.linear(inputs, reconstructed)
        torch.testing.assert_close(output, dense, rtol=3e-4, atol=3e-5)
        weight_sse.append(_sse(reconstructed, reference))
        output_sse.append(_sse(output, F.linear(inputs, reference)))
        direct_sse.append(_sse(output, dense))
        direct_max_error = max(direct_max_error, (output - dense).abs().max().item())
    for _ in range(warmup):
        _apply(codecs, 0, inputs, storage)
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        _apply(codecs, 0, inputs, storage)
        elapsed.append(time.perf_counter() - start)
    return {
        "storage": storage,
        "expert_payload_bytes_independent": expert_payload,
        "expert_payload_bytes_codec": codec_payload,
        "router_payload_bytes": router_payload,
        "total_payload_bytes": expert_payload + router_payload,
        "serialized_file_bytes": file_sizes,
        "total_serialized_bytes": sum(file_sizes.values()),
        "router_exact": True,
        "router_sha256": router_digest,
        "weight_relative_sse": _relative_sse(weight_sse),
        "projection_relative_sse": _relative_sse(output_sse),
        "direct_vs_reconstructed_max_abs_error": direct_max_error,
        "direct_vs_reconstructed_relative_sse": _relative_sse(direct_sse),
        "actual_ranks": list(codecs[0].ranks) if storage == "shared" else None,
        "selected_expert_cpu_seconds": {
            "expert_idx": 0, "tokens": inputs.shape[0], "warmup": warmup, "repeats": repeats,
            "median": statistics.median(elapsed), "samples": elapsed,
        },
    }


@torch.no_grad()
def benchmark_granite_slice(weights, router, scratch: Path, *, rank=128, group_size=4,
                            quant_group_size=64, input_tokens=4, warmup=2, repeats=5):
    if (weights.device.type != "cpu" or router.device.type != "cpu" or weights.dtype != torch.bfloat16
            or router.dtype != torch.bfloat16 or weights.ndim != 3 or router.ndim != 2
            or tuple(router.shape) != tuple(weights.shape[:2]) or min(weights.shape) <= 0):
        raise ValueError("expected CPU BF16 expert bank [E,out,in] and router [E,out]")
    if min(rank, group_size, quant_group_size, input_tokens, repeats) < 1 or warmup < 0:
        raise ValueError("invalid rank, group size or timing settings")
    inputs = torch.randn(input_tokens, weights.shape[-1], generator=torch.Generator().manual_seed(128))
    scratch.mkdir(parents=True, exist_ok=True)
    configs = {}

    def run(label, stored, representation):
        configs[label] = _measure_variant(label, stored, representation, weights, router, inputs,
                                          scratch, warmup, repeats)

    run("raw_bf16", [weights], "raw")
    run("int4", [pack_int4(matrix.float(), quant_group_size) for matrix in weights], "int4")
    shared = factorize_group(weights.float(), rank=rank, group_size=group_size, quantize=True,
                             quant_group_size=quant_group_size)
    run(f"shared_rank{rank}", [shared], "shared")
    raw = configs["raw_bf16"]
    for row in configs.values():
        row["compression_ratio_vs_raw_payload"] = raw["total_payload_bytes"] / row["total_payload_bytes"]
        row["compression_ratio_vs_raw_serialized"] = raw["total_serialized_bytes"] / row["total_serialized_bytes"]
    return {
        "schema": 1,
        "scope": "one Granite down projection bank and unchanged router, no full-model inference",
        "source_dtype": "bfloat16",
        "compute_dtype": "float32",
        "timing_note": "warm CPU reference execution on one selected expert, including cast/dequantization; "
                       "not optimized inference throughput",
        "bank_shape": list(weights.shape), "router_shape": list(router.shape),
        "bank_sha256": tensor_digest(weights), "router_sha256": tensor_digest(router),
        "settings": {"shared_rank": rank, "shared_group_size": group_size,
                     "quant_group_size": quant_group_size, "input_seed": 128, "input_tokens": input_tokens},
        "configs": configs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-run", action="store_true", help="CPU slot is available")
    parser.add_argument("--out", default="results/benchmark_granite_slice_cpu.json")
    args = parser.parse_args(argv)
    if not args.approve_run:
        parser.error("--approve-run required after CPU resource coordination")
    out = Path(args.out).resolve()
    if not out.is_relative_to(PROJECT_ROOT / "results") or out.suffix != ".json" or out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        ram = granite.available_ram_bytes()
        if ram is None or ram < 3 * 2**30:
            raise RuntimeError("Granite slice requires at least 3 GiB available RAM")
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        cache = granite.get_cache_dir()
        snapshot = cache / f"models--{granite.MODEL_ID.replace('/', '--')}" / "snapshots" / granite.PINNED_REVISION
        verified_bytes = granite.verify_snapshot(snapshot, cache)
        weights, router = read_slice(snapshot / "model.safetensors")
        with tempfile.TemporaryDirectory(prefix="tensorforge-granite-slice-") as temp:
            report = benchmark_granite_slice(weights, router, Path(temp))
        report["source"] = {"model": granite.MODEL_ID, "revision": granite.PINNED_REVISION,
                            "checkpoint_verified_bytes": verified_bytes, "bank_key": BANK_KEY,
                            "router_key": ROUTER_KEY, "checkpoint_access": "safe_open slices only; streaming digest verified"}
        report["environment"] = {"device": "cpu", "torch": torch.__version__, "threads": 2}
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as destination:
            destination.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"out": str(out.relative_to(PROJECT_ROOT)), "configs": list(report["configs"])}))
        return 0
    except Exception as error:
        print(f"Granite slice benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
