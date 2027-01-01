"""Streamed expert-axis structure of a verified local Nano MXFP4 slice.

This evaluates packed weights only. Each decoded output-row chunk contributes
an FP64 expert Gram; no full dense bank is materialized. Eigenvalue energy,
cosine similarities and shared-anchor residuals characterize the selected
weight bank, not language-model quality or runtime performance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from benchmarks import benchmark_real as baseline
from benchmarks import nano_mxfp4_source as source
from tensorforge.mxfp4 import MXFP4Bank, decode_mxfp4


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROW_CHUNK = 32
MAX_DECODED_TILE_ELEMENTS = 4 * 2**20


def _effective_rows(bank: MXFP4Bank, row_chunk: int) -> int:
    if type(row_chunk) is not int or row_chunk <= 0:
        raise ValueError("row_chunk must be a positive integer")
    experts, out, inp = bank.shape
    max_rows = MAX_DECODED_TILE_ELEMENTS // (experts * inp)
    if max_rows < 1:
        raise ValueError("one decoded row across selected experts exceeds the tile element limit")
    return min(row_chunk, out, max_rows)


def _fraction(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    # Energy fractions are mathematically in [0,1]. Clamp roundoff only.
    return min(1.0, max(0.0, numerator / denominator))


def _cosine_summary(gram: torch.Tensor) -> dict:
    diagonal = gram.diagonal()
    count = gram.shape[0]
    pairs = torch.triu_indices(count, count, offset=1, device=gram.device)
    left, right = pairs[0], pairs[1]
    valid = (diagonal[left] > 0) & (diagonal[right] > 0)
    cosines = (gram[left[valid], right[valid]]
               / (diagonal[left[valid]].sqrt() * diagonal[right[valid]].sqrt())).clamp(-1, 1)
    values = cosines.tolist()
    return {"total_pairs": left.numel(), "defined_pairs": len(values),
            "min": min(values) if values else None, "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None, "max": max(values) if values else None}


@torch.inference_mode()
def expert_axis_structure(bank: MXFP4Bank, row_chunk: int = DEFAULT_ROW_CHUNK) -> dict:
    """Compute exact streamed FP64 Gram statistics on FP32-decoded weights.

    Flatten each expert as a conceptual row. Gram G=WW.T is accumulated
    over output rows, so storage is limited to the small E×E matrix and a
    bounded decoded chunk. A zero reference energy makes normalized metrics
    undefined; a zero-norm expert is excluded only from cosine statistics.
    """
    if not isinstance(bank, MXFP4Bank) or bank.packed.device.type != "cpu":
        raise ValueError("structure benchmark requires a CPU MXFP4Bank")
    experts, out, inp = bank.shape
    chunk_rows = _effective_rows(bank, row_chunk)
    gram = torch.zeros((experts, experts), dtype=torch.float64)
    started = time.perf_counter()
    for begin in range(0, out, chunk_rows):
        end = min(begin + chunk_rows, out)
        decoded = decode_mxfp4(bank.packed[:, begin:end], bank.scales[:, begin:end], dtype=torch.float32)
        if not torch.isfinite(decoded).all().item():
            raise ValueError("nonfinite decoded MXFP4 structure tile")
        flattened = decoded.reshape(experts, -1).double()
        gram.addmm_(flattened, flattened.T)
        del decoded, flattened
    elapsed = time.perf_counter() - started
    if not torch.isfinite(gram).all().item():
        raise ValueError("nonfinite expert Gram matrix")
    trace = float(gram.diagonal().sum())
    if trace < 0:
        raise ValueError("negative expert Gram energy")
    eigenvalues = torch.linalg.eigvalsh((gram + gram.T) * 0.5).flip(0)
    if not torch.isfinite(eigenvalues).all().item() or float(eigenvalues[-1]) < -max(1e-300, trace * 1e-12):
        raise ValueError("expert Gram eigendecomposition is not positive semidefinite")
    eigenvalues = eigenvalues.clamp_min(0)
    ranks = sorted({rank for rank in (1, 2, 4, 8, experts) if rank <= experts})
    captured = {str(rank): _fraction(float(eigenvalues[:rank].sum()), trace) for rank in ranks}
    mean_energy = _fraction(float(gram.sum()) / experts, trace)
    diagonal = gram.diagonal()
    distances = (diagonal[:, None] + diagonal[None, :] - 2 * gram).clamp_min(0)
    per_medoid = distances.sum(dim=1)
    best_idx = int(per_medoid.argmin())
    best_distance = float(per_medoid[best_idx])
    tile_elements = experts * chunk_rows * inp
    return {
        "shape": list(bank.shape), "packed_payload_bytes": bank.nbytes,
        "requested_row_chunk": row_chunk, "effective_row_chunk": chunk_rows,
        "max_explicit_tile_elements": tile_elements,
        "explicit_workspace_components_bytes": {"decoded_fp32_tile": tile_elements * 4,
                                                 "flattened_fp64_tile": tile_elements * 8,
                                                 "expert_gram_fp64": experts * experts * 8},
        "gram_accumulation_seconds": elapsed,
        "expert_axis_gram_fp64": gram.tolist(), "trace_weight_energy": trace,
        "expert_squared_norms": diagonal.tolist(), "gram_eigenvalues_descending": eigenvalues.tolist(),
        "top_r_energy_fraction": captured, "pairwise_cosine": _cosine_summary(gram),
        "shared_mean_anchor_energy_fraction": mean_energy,
        "shared_mean_anchor_relative_sse": None if mean_energy is None else 1.0 - mean_energy,
        "best_medoid": {"local_expert_index": best_idx, "summed_squared_distance": best_distance,
                        "relative_sse": None if trace == 0 else best_distance / trace},
    }


def _require_memory() -> int:
    free = baseline.free_ram_bytes()
    if free is None or free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB observed free host RAM required")
    return free


def run(cache_dir: Path, row_chunk: int) -> dict:
    free = _require_memory()
    w1, w2, manifest = source.load_nano_slice(cache_dir)
    results = {}
    for name, bank in (("w1", w1), ("w2", w2)):
        _require_memory()
        measured = expert_axis_structure(bank, row_chunk)
        measured["best_medoid"]["original_expert_id"] = manifest["expert_ids"][
            measured["best_medoid"]["local_expert_index"]
        ]
        results[name] = measured
    return {
        "schema": 1,
        "scope": "offline exact expert-axis Gram statistics on selected decoded MXFP4 weight banks",
        "source": {key: manifest[key] for key in ("model_id", "revision", "layer", "expert_ids",
                                                   "packed_payload_bytes", "archive", "index", "shards", "tensors")},
        "environment": {"device": "CPU", "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                        "free_ram_at_start_bytes": free},
        "settings": {"row_chunk": row_chunk, "max_decoded_tile_elements": MAX_DECODED_TILE_ELEMENTS,
                     "decoder_dtype": "float32", "gram_accumulation_dtype": "float64"},
        "limitations": [
            "Only the cached selected expert IDs and two projections; no full-model or activation evidence.",
            "Gram summation uses FP64 arithmetic on actual FP32-decoded MXFP4 values.",
            "Workspace components are explicit numerical buffers, not measured peak RSS; decoder/kernel scratch excluded.",
            "Shared mean and medoid are weight-space anchor diagnostics, not deployed compression or model quality.",
        ],
        "banks": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=source.DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_nano_structure_cpu.json")
    parser.add_argument("--row-chunk", type=int, default=DEFAULT_ROW_CHUNK)
    args = parser.parse_args(argv)
    if args.row_chunk <= 0:
        parser.error("--row-chunk must be positive")
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results") or out.suffix != ".json" or out.exists():
        parser.error("--out must be a new JSON path inside project results")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.set_num_interop_threads(1)
    report = run(args.cache_dir, args.row_chunk)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation closes the check/write race without overwriting a
    # previously published or concurrently created experiment report.
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
