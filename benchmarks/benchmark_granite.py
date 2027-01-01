"""Pinned Granite 1B model-level experiment; run as a module from the repo.

--download prepares only the verified checkpoint. --local-only evaluates it
after an explicit --approve-load resource check. The default device is CPU.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

MODEL_ID = "ibm-granite/granite-3.0-1b-a400m-instruct"
PINNED_REVISION = "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
MAX_DOWNLOAD_BYTES = 2_800_000_000
PINNED_FILES = {
    "added_tokens.json": (87, "git-blob", "183eb810668f005a1ed0e0c8be060e5f47c23f2f"),
    "config.json": (888, "git-blob", "9b0f708a78e577737127cfcda0dc2a6dd4a476e6"),
    "generation_config.json": (137, "git-blob", "7deebc860cf6aec74ac8929e1e9fd25bd6bc85c5"),
    "merges.txt": (441810, "git-blob", "f8479fb696fe07332c55300a6accf8cc191acc6a"),
    "model.safetensors": (
        2669283096, "sha256", "f7ae1cee56a9ea6c5360437b1c0407f8d84816b2cc75470f4e7e5236fa2a07dc",
    ),
    "special_tokens_map.json": (701, "git-blob", "386500a5040da66c6db3d8b9c44ccd1ee202c744"),
    "tokenizer.json": (3475806, "git-blob", "11f3f2c66235d30bc9bf04ad7e1b4a19d80e84da"),
    "tokenizer_config.json": (5643, "git-blob", "d74ee73a87b784306471df88cdd53b819b0d3450"),
    "vocab.json": (776995, "git-blob", "0a11f2016e660fd490f7bf168e6d1f9c86a8f744"),
}
UNUSED_FILES = {".gitattributes", "README.md"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CONFIG = {
    "model_type": "granitemoe", "hidden_size": 1024, "intermediate_size": 512,
    "num_local_experts": 32, "num_experts_per_tok": 8, "num_hidden_layers": 24,
    "num_attention_heads": 16, "num_key_value_heads": 8, "vocab_size": 49155,
    "hidden_act": "silu", "tie_word_embeddings": True, "residual_multiplier": 0.22,
}


def verify_remote(info) -> None:
    """Fail closed if the pinned remote size/digest manifest does not match."""
    if info.sha != PINNED_REVISION:
        raise ValueError("remote did not resolve to the pinned Granite revision")
    siblings = {entry.rfilename: entry for entry in info.siblings or []}
    if set(PINNED_FILES) - siblings.keys():
        raise ValueError("remote is missing a pinned Granite file")
    total = sum(size for size, _, _ in PINNED_FILES.values())
    if total > MAX_DOWNLOAD_BYTES:
        raise ValueError("pinned Granite manifest exceeds size cap")
    for name, (size, algorithm, digest) in PINNED_FILES.items():
        entry = siblings[name]
        actual = getattr(entry, "blob_id", None)
        if algorithm == "sha256":
            actual = getattr(getattr(entry, "lfs", None), "sha256", None)
        if size != entry.size or digest != actual:
            raise ValueError(f"remote size/digest mismatch for {name}")


def verify_snapshot(snapshot: str | Path, cache_dir: str | Path) -> int:
    """Check all allowed files by size/digest; HF internal blob links are permitted."""
    cache = Path(cache_dir).resolve()
    repo = cache / f"models--{MODEL_ID.replace('/', '--')}"
    expected = repo / "snapshots" / PINNED_REVISION
    root = Path(snapshot).resolve(strict=True)
    if root != expected or not root.is_dir():
        raise ValueError("checkpoint is outside its pinned cache snapshot")
    extras = {entry.name for entry in root.iterdir()} - set(PINNED_FILES) - UNUSED_FILES
    if extras:
        raise ValueError(f"unexpected files in Granite snapshot: {sorted(extras)}")
    total = 0
    for name, (size, algorithm, digest) in PINNED_FILES.items():
        path = (root / name).resolve(strict=True)
        if not (path.is_relative_to(root) or path.is_relative_to(repo / "blobs")):
            raise ValueError(f"checkpoint file resolves outside cache: {name}")
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"checkpoint size mismatch: {name}")
        total += size
        if total > MAX_DOWNLOAD_BYTES:
            raise ValueError("cached Granite checkpoint exceeds size cap")
        hasher = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
        if algorithm == "git-blob":
            hasher.update(f"blob {size}\0".encode("ascii"))
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(block)
        if hasher.hexdigest() != digest:
            raise ValueError(f"checkpoint digest mismatch: {name}")
    return total


def get_cache_dir() -> Path:
    cache = PROJECT_ROOT / ".cache" / "huggingface"
    moved_cache = PROJECT_ROOT / "temp" / "cache" / "huggingface"
    resolved = cache.resolve()
    if resolved not in (cache, moved_cache) or not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Granite cache must remain in the project's ignored cache directories")
    return resolved


def available_ram_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended", ctypes.c_ulonglong),
                ]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.avail_phys)
        else:
            try:
                return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
            except (OSError, ValueError):
                pass
        return None


def download_or_get_snapshot(download: bool) -> tuple[str, int]:
    # Deliberately import only Hugging Face's download client, not Torch.
    # One worker and conservative Xet range concurrency for the host.
    cache = get_cache_dir()
    os.environ["HF_XET_CACHE"] = str(cache / "xet")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "4")
    from huggingface_hub import HfApi, snapshot_download

    if download:
        ram = available_ram_bytes()
        if ram is None or ram < 5 * 2**30:
            raise RuntimeError("Granite download requires at least 5 GiB free RAM")
        if shutil.disk_usage(PROJECT_ROOT).free < 25 * 2**30:
            raise RuntimeError("Granite download requires at least 25 GiB free disk space")
        verify_remote(HfApi().repo_info(MODEL_ID, revision=PINNED_REVISION, files_metadata=True))
    snapshot = snapshot_download(
        MODEL_ID, revision=PINNED_REVISION, cache_dir=str(cache), local_files_only=not download,
        allow_patterns=sorted(PINNED_FILES), max_workers=1,
    )
    return snapshot, verify_snapshot(snapshot, cache)


def validate_granite_config(config) -> None:
    mismatches = {
        key: (getattr(config, key, None), expected)
        for key, expected in EXPECTED_CONFIG.items() if getattr(config, key, None) != expected
    }
    if mismatches:
        raise ValueError(f"unexpected Granite model configuration: {mismatches}")


def parse_ranks(value: str) -> list[int]:
    try:
        ranks = [int(rank) for rank in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ranks must be positive comma-separated integers") from exc
    if not ranks or any(rank <= 0 for rank in ranks) or len(set(ranks)) != len(ranks):
        raise argparse.ArgumentTypeError("ranks must be positive and unique")
    return ranks


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="download and verify only; no model load")
    source.add_argument("--local-only", action="store_true", help="evaluate an already cached, verified checkpoint")
    p.add_argument("--approve-load", action="store_true", help="operator has checked free resources")
    p.add_argument("--device", choices=["cpu", "cuda", "cuda:0"], default="cpu")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--ranks", type=parse_ranks, default=[128])
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--quant-group-size", type=int, default=64)
    p.add_argument("--max-sentences", type=int, default=12)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results/benchmark_granite.json")
    return p


def check_load_resources(args, torch) -> None:
    if not args.approve_load:
        raise RuntimeError("evaluation requires --approve-load after operator resource check")
    ram = available_ram_bytes()
    minimum = 5 if args.device.startswith("cuda") else (8 if args.dtype == "bfloat16" else 12)
    if ram is None or ram < minimum * 2**30:
        raise RuntimeError(f"Granite evaluation requires at least {minimum} GiB free RAM")
    if args.device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(torch.device(args.device))
        minimum_vram = 8 if args.dtype == "bfloat16" else 12
        if free < minimum_vram * 2**30:
            raise RuntimeError(f"Granite evaluation requires at least {minimum_vram} GiB free VRAM")
    if shutil.disk_usage(PROJECT_ROOT).free < 5 * 2**30:
        raise RuntimeError("Granite serialization and reporting need at least 5 GiB free disk")


def load_original(snapshot, device, dtype):
    from transformers import AutoModelForCausalLM

    model, loading = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=dtype, output_loading_info=True, experts_implementation="eager",
        attn_implementation="eager",
    )
    issues = {
        key: value for key, value in loading.items()
        if key in {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"} and value
    }
    if issues:
        raise RuntimeError(f"Granite checkpoint did not load exactly: {issues}")
    validate_granite_config(model.config)
    return model.eval().to(device)


def _measure_timing(report, name, model, prompt, device, args):
    from . import benchmark_real as common

    timing = common.time_forward_decode(model, prompt, device, args.warmup, args.repeats)
    for phase in ("forward_prefill", "decode_4steps"):
        measurement = timing.get(phase, {})
        rate = measurement.get("tokens_per_s")
        if measurement.get("error") or rate is None or not math.isfinite(rate) or rate <= 0:
            reason = measurement.get("error") or "missing or invalid throughput"
            report["failures"].append(f"{name} {phase}: {reason}")
    return timing


def run_evaluation(snapshot, args):
    import torch
    from transformers import AutoTokenizer
    from . import benchmark_real as common
    from .granite_adapter import build_granite_compact, granite_expert_slots

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    check_load_resources(args, torch)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    sentences = common.SENTENCES[:args.max_sentences]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    inputs = []
    for _, text in sentences:
        ids = tokenizer(text, return_tensors="pt")["input_ids"][:, :64]
        if ids.size(-1) >= 2:
            inputs.append(ids)
    if not inputs:
        raise ValueError("evaluation needs at least one multi-token input")
    prompt = inputs[0][:, :32]
    variants = [("original", None), ("identity_custom", None), ("int4", None)]
    variants += [(f"rank{rank}", rank) for rank in args.ranks]
    report = {
        "schema": 1,
        "model": {"id": MODEL_ID, "revision": PINNED_REVISION,
                  "license": "Apache-2.0", "weight_file_bytes": PINNED_FILES["model.safetensors"][0]},
        "environment": {"device": str(device), "torch": torch.__version__, "dtype": args.dtype,
                        "threads": torch.get_num_threads(),
                        "timing_kind": "PyTorch reference, synchronized CUDA timings when applicable",
                        "group_size": args.group_size, "quant_group_size": args.quant_group_size},
        "evaluation": {"sentences_n": len(inputs), "max_tokens_per_sentence": 64,
                       "sentences_sha256": hashlib.sha256("\n".join(t for _, t in sentences).encode()).hexdigest()},
        "configs": {},
        "failures": [],
    }
    teacher_logits = None
    baseline_accounting = None
    for name, rank in variants:
        # Reload exactly one pinned original per configuration; never keep a
        # second full model or all original expert banks during compact eval.
        check_load_resources(args, torch)
        common.reset_peak(device)
        model = load_original(snapshot, device, dtype)
        slots = []
        try:
            slots = granite_expert_slots(model)
            accounting = common.model_byte_accounting(model, [owner.experts for owner in slots])
            if baseline_accounting is None:
                baseline_accounting = accounting
            elif accounting != baseline_accounting:
                raise RuntimeError("baseline parameter accounting changed between variants")
            expert_bytes, other_bytes = accounting["expert_param_bytes"], accounting["nonexpert_param_bytes"]
            serialized, serialized_method = None, "original_tensor_payload"
            payload = expert_bytes
            if name != "original":
                mode = "identity" if name == "identity_custom" else ("int4" if rank is None else "shared")
                payload = 0
                compact_objects = []
                with torch.no_grad():
                    for owner in slots:
                        replacement = build_granite_compact(
                            owner.experts, mode, device, rank=rank or 128,
                            group_size=args.group_size, quant_group_size=args.quant_group_size,
                        )
                        owner.experts = replacement
                        payload += replacement.nbytes
                        compact_objects.extend(replacement.storage_objects)
                if mode != "identity":
                    serialized, serialized_method = common.serialized_bytes(compact_objects)
                    if serialized is None:
                        raise RuntimeError(f"could not measure actual codec serialization: {serialized_method}")
                del compact_objects, replacement, owner
                if mode != "identity":
                    # Routers, embeddings, non-expert parameters remain; all
                    # original experts have been detached from this model.
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            transition_peak = common.peak_bytes(device)
            common.reset_peak(device)
            logits = common.evaluate_all(model, inputs, device)
            eval_peak = common.peak_bytes(device)
            if teacher_logits is None:
                teacher_logits = logits
                quality = common.compute_quality(logits, logits, inputs)
            else:
                quality = common.compute_quality(logits, teacher_logits, inputs)
            entry = {
                "original_expert_param_bytes": expert_bytes,
                "expert_payload_bytes": payload,
                "expert_serialized_bytes": serialized,
                "serialized_method": serialized_method,
                "nonexpert_param_bytes": other_bytes,
                "model_payload_bytes": payload + other_bytes,
                "model_payload_compression_ratio": (expert_bytes + other_bytes) / (payload + other_bytes),
                "model_bytes_with_serialized_experts": None if serialized is None else other_bytes + serialized,
                "memory_metric": "peak_cuda_allocated" if device.type == "cuda" else "cpu_rss_sample_not_peak",
                "load_and_conversion_memory_bytes": transition_peak,
                "eval_execution_memory_bytes": eval_peak,
                "quality_vs_original": quality,
                "timing": _measure_timing(report, name, model, prompt, device, args),
                "memory_note": "separate single model per variant; teacher logits retained on CPU only",
            }
            if name == "identity_custom":
                maximum = max(float((a.float() - b.float()).abs().max()) for a, b in zip(logits, teacher_logits))
                entry["identity_max_abs_logit_diff"] = maximum
                tolerance = 0.125 if dtype == torch.bfloat16 else 1e-4
                if maximum > tolerance or quality["kl_teacher_mean"] > 1e-4:
                    raise RuntimeError(f"identity adapter differs from original: max abs {maximum}, KL {quality}")
            report["configs"][name] = entry
        finally:
            del slots, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return report


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.download and args.approve_load:
        p.error("--download never loads a model; evaluate separately with --local-only --approve-load")
    if args.local_only and not args.approve_load:
        p.error("evaluation requires --approve-load after resource check")
    if (
        args.group_size <= 0 or args.quant_group_size <= 0 or args.warmup < 0
        or args.repeats <= 0 or not 1 <= args.max_sentences <= 12
    ):
        p.error("group size and repeats must be positive, warmup nonnegative, max sentences in 1..12")
    try:
        snapshot, size = download_or_get_snapshot(args.download)
        print(json.dumps({"checkpoint": MODEL_ID, "revision": PINNED_REVISION,
                          "verified_bytes": size, "download_only": args.download}), flush=True)
        if args.download:
            return 0
        out = Path(args.out).resolve()
        if not out.is_relative_to(PROJECT_ROOT / "results") or out.suffix != ".json":
            raise ValueError("--out must be a JSON file in the project results directory")
        report = run_evaluation(snapshot, args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"out": str(out.relative_to(PROJECT_ROOT)), "configs": list(report["configs"]),
                          "failures": report["failures"]}))
        return 1 if report["failures"] else 0
    except Exception as exc:
        print(f"Granite benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
