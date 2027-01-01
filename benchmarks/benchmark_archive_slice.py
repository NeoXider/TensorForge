"""Model-weight slice experiment; no full model, tokenizer or GPU.

The original TinyMoE checkpoint is pinned and verified from the local cache.
Eight 2D real expert matrices are explicitly stacked into [E,out,in] for the
structural archive experiment, and the original router is stored raw.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from tensorforge.archive import MANIFEST_NAME, int4, open_archive, pack, rank128

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "FlameF0X/TinyMoE-100m-2x8-retrained"
PINNED_REVISION = "0c1d097c964b949bc0092fa8e99c88c325421167"
SOURCE_PREFIX = "model.layers.0.block_sparse_moe"
ROUTER_NAME = f"{SOURCE_PREFIX}.gate.weight"
PROJECTIONS = ("w1", "w2", "w3")


def stack_name(projection: str) -> str:
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown TinyMoE projection: {projection!r}")
    return f"{SOURCE_PREFIX}.experts.{projection}.stack"


def read_slice(
    path: str | Path, projection: str = "w2", *,
    experts: int = 8, hidden_size: int = 384, intermediate_size: int = 768,
) -> dict[str, torch.Tensor]:
    """Read exactly one layer's named projection and router using safe_open."""
    name = stack_name(projection)
    expected_shape = (
        (hidden_size, intermediate_size) if projection == "w2"
        else (intermediate_size, hidden_size)
    )
    weight_names = [f"{SOURCE_PREFIX}.experts.{e}.{projection}.weight" for e in range(experts)]
    with safe_open(str(path), framework="pt", device="cpu") as source:
        weights: list[torch.Tensor] = []
        for key in weight_names:
            meta = source.get_slice(key)
            if tuple(meta.get_shape()) != expected_shape or str(meta.get_dtype()) != "F32":
                raise ValueError(f"unexpected expert shape or dtype: {key}")
            weights.append(source.get_tensor(key))
        router_meta = source.get_slice(ROUTER_NAME)
        if tuple(router_meta.get_shape()) != (experts, hidden_size) or str(router_meta.get_dtype()) != "F32":
            raise ValueError("unexpected router shape or dtype")
        # Clone the small router and combine the individual source tensors in
        # expert-index order. No weights outside this slice are materialized.
        return {name: torch.stack(weights), ROUTER_NAME: source.get_tensor(ROUTER_NAME).clone()}


def _relative_sse(actual: torch.Tensor, reference: torch.Tensor) -> float | None:
    # Use float64 accumulation; zero-reference relative error is undefined.
    error = (actual.double() - reference.double()).square().sum().item()
    denom = reference.double().square().sum().item()
    return error / denom if denom else None


def actual_archive_bytes(root: Path, manifest: dict) -> dict[str, int]:
    """Verify physical file sizes independently of the manifest's totals."""
    payload_sizes = []
    for payload in manifest["payloads"]:
        size = (root / payload["path"]).stat().st_size
        if size != payload["bytes"]:
            raise ValueError("archive payload size mismatch")
        payload_sizes.append(size)
    manifest_size = (root / MANIFEST_NAME).stat().st_size
    sizes = {
        "payload_bytes": sum(payload_sizes), "manifest_bytes": manifest_size,
        "serialized_bytes": sum(payload_sizes) + manifest_size,
    }
    if any(manifest[key] != value for key, value in sizes.items()):
        raise ValueError("archive byte accounting mismatch")
    return sizes


@torch.no_grad()
def benchmark_slice(
    tensors: dict[str, torch.Tensor], expert_name: str, scratch: Path, *,
    rank: int = 128, group_size: int = 4, quant_group_size: int = 64,
    warmup: int = 1, repeats: int = 3, input_tokens: int = 4,
) -> dict:
    """Benchmark raw, INT4 and shared-basis archives on the same small slice."""
    if set(tensors) != {expert_name, ROUTER_NAME}:
        raise ValueError("slice must contain exactly an expert bank and the original router")
    weights, router = tensors[expert_name], tensors[ROUTER_NAME]
    if weights.ndim != 3 or router.ndim != 2 or weights.device.type != "cpu" or router.device.type != "cpu":
        raise ValueError("expected a 3D CPU expert bank and a 2D CPU router")
    if router.shape[0] != weights.shape[0] or not weights.is_floating_point():
        raise ValueError("expected one router row per floating-point expert")
    if warmup < 0 or repeats < 1 or input_tokens < 1:
        raise ValueError("warmup/repeat/input token counts are invalid")
    scratch.mkdir(parents=True, exist_ok=True)
    fixture = scratch / "slice.safetensors"
    if fixture.exists():
        raise FileExistsError("scratch fixture already exists")
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(fixture))
    generator = torch.Generator(device="cpu").manual_seed(128)
    inputs = torch.randn(
        input_tokens, weights.shape[-1], generator=generator, dtype=weights.dtype,
    )
    expected_outputs = torch.stack([F.linear(inputs, matrix) for matrix in weights])
    configs = {}
    pattern = re.escape(expert_name)
    modes = [
        ("raw", [], "raw"),
        ("int4", [int4(pattern, quant_group_size=quant_group_size)], "packed_int4"),
        (f"shared_rank{rank}", [rank128(pattern, dims=3, group_size=group_size,
                                      quant_group_size=quant_group_size)], "shared_basis"),
    ]
    for label, rules, representation in modes:
        archive_root = scratch / label
        manifest = pack(
            fixture, archive_root, rules=rules, rank=rank, group_size=group_size,
            quant_group_size=quant_group_size,
        )
        sizes = actual_archive_bytes(archive_root, manifest)
        with open_archive(archive_root) as arc:
            if set(arc.names()) != set(tensors):
                raise RuntimeError("archive changed the logical tensor set")
            expert_info, router_info = arc.tensor_info(expert_name), arc.tensor_info(ROUTER_NAME)
            if expert_info.representation != representation or router_info.representation != "raw":
                raise RuntimeError("archive encoding policy was not applied exactly")
            router_equal = torch.equal(arc.read_tensor(ROUTER_NAME), router)
            if not router_equal:
                raise RuntimeError("router changed despite raw storage")
            reconstructed = arc.read_tensor(expert_name)
            if label == "raw" and not torch.equal(reconstructed, weights):
                raise RuntimeError("raw expert storage changed weights")
            outputs = torch.stack([
                arc.apply_linear(expert_name, inputs, expert_idx=i)
                for i in range(weights.shape[0])
            ])
            dense_outputs = torch.stack([F.linear(inputs, matrix) for matrix in reconstructed])
            torch.testing.assert_close(outputs, dense_outputs, rtol=2e-4, atol=2e-5)
            lazy_max_diff = float((outputs - dense_outputs).abs().max())

            def timed_projection() -> None:
                # The on-demand archive accessor loads and checks its payload;
                # this measures reference access cost, not a resident kernel.
                arc.apply_linear(expert_name, inputs, expert_idx=0)

            for _ in range(warmup):
                timed_projection()
            timings = []
            for _ in range(repeats):
                start = time.perf_counter()
                timed_projection()
                timings.append(time.perf_counter() - start)
        record = {
            **sizes,
            "compression_ratio_vs_slice_file": fixture.stat().st_size / sizes["serialized_bytes"],
            "router_exact": router_equal,
            "representation": representation,
            "shape": list(expert_info.shape),
            "actual_ranks": (expert_info.details["actual_ranks"] if representation == "shared_basis" else None),
            "weight_relative_sse": _relative_sse(reconstructed, weights),
            "output_relative_sse_vs_original": _relative_sse(outputs, expected_outputs),
            "lazy_vs_reconstructed_max_abs_error": lazy_max_diff,
            "lazy_projection_seconds": {"median": statistics.median(timings), "samples": timings,
                                       "warmup": warmup, "repeats": repeats, "tokens": input_tokens},
        }
        configs[label] = record

    return {
        "schema": 1,
        "scope": "single first-layer projection bank and unchanged router; NOT a full-model benchmark",
        "timing_note": "warmed CPU archive accessor including file/size/hash checks and reconstruction; "
                       "not inference throughput or a comparison of production kernels",
        "source_fixture_bytes": fixture.stat().st_size,
        "source_expert_payload_bytes": weights.numel() * weights.element_size(),
        "source_router_payload_bytes": router.numel() * router.element_size(),
        "configs": configs,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approve-run", action="store_true", help="operator has released CPU for this experiment")
    p.add_argument("--projection", choices=PROJECTIONS, default="w2")
    p.add_argument("--out", default="results/benchmark_archive_slice_cpu.json")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)
    if not args.approve_run:
        p.error("--approve-run required after the resource owner approves")
    try:
        out = Path(args.out).resolve()
        if not out.is_relative_to(PROJECT_ROOT / "results") or out.suffix != ".json":
            raise ValueError("--out must be a JSON file in the project's results directory")
        # This helper validates the already-cached fixture's exact digest
        # manifest. The local-only branch makes no metadata/download requests.
        from .benchmark_real import download_pinned

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        snapshot = Path(download_pinned(str(PROJECT_ROOT / ".cache" / "huggingface"), local_only=True))
        tensors = read_slice(snapshot / "model.safetensors", args.projection)
        with tempfile.TemporaryDirectory(prefix="tensorforge-slice-") as directory:
            report = benchmark_slice(
                tensors, stack_name(args.projection), Path(directory),
                rank=128, group_size=4, quant_group_size=64, repeats=args.repeats,
            )
        report["source"] = {"model": MODEL_ID, "revision": PINNED_REVISION,
                            "layer": 0, "projection": args.projection}
        report["environment"] = {"device": "cpu", "torch": torch.__version__,
                                 "threads": torch.get_num_threads()}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"out": str(out.relative_to(PROJECT_ROOT)), "configs": list(report["configs"])}))
        return 0
    except Exception as exc:
        print(f"Archive slice benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
