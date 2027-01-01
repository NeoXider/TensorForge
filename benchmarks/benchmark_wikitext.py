"""Pinned WikiText-2 CPU experiment with official train/validation/test isolation.

Validation calibrates only on train; explicitly lock configurations from its
completed report before the test split can be fetched or read. The model
checkpoint is the same verified local TinyMoE snapshot as earlier work.
Dataset files are cached under an ignored directory. Reports contain only
sizes, hashes, numeric coverage and quality/timing statistics, never text.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

from benchmarks import benchmark_activation as activation_bench
from benchmarks import benchmark_calibrated_residual as residual_bench
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_real as base


DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_CONFIG = "wikitext-2-raw-v1"
DEFAULT_CACHE = Path(".cache/wikitext")
DEFAULT_MODEL_CACHE = Path(".cache/huggingface")
DEFAULT_VALIDATION_REPORT = Path("results/benchmark_wikitext_validation_cpu.json")
DEFAULT_TEST_REPORT = Path("results/benchmark_wikitext_test_cpu.json")
DEFAULT_LOCK = Path("results/benchmark_wikitext_test_lock.json")
WINDOW_TARGETS = 128
CAP = 768
GROUP_SIZE = 4
QGROUP = 64
VARIANTS = (
    "fp32",
    "int4_group64",
    "qr_rank128",
    "qr_rank192",
    "weight_ternary_rank128",
    "calibrated_ternary_rank128",
)
CHOICES = VARIANTS[2:]
RESIDUAL_VARIANTS = VARIANTS[-2:]


@dataclass(frozen=True)
class Artifact:
    filename: str
    size: int
    sha256: str


ARTIFACTS = {
    "train": Artifact(
        "train-00000-of-00001.parquet", 6357543,
        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    ),
    "validation": Artifact(
        "validation-00000-of-00001.parquet", 657209,
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    ),
    "test": Artifact(
        "test-00000-of-00001.parquet", 732610,
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
}


def _settings() -> dict:
    return {
        "train_partitions": 8, "train_tokens_per_partition": 1024,
        "evaluation_partitions": 4, "evaluation_targets_per_partition": 512,
        "window_targets": WINDOW_TARGETS, "calibration_cap": CAP,
        "reservoir_seed": 1701, "group_size": GROUP_SIZE, "quant_group_size": QGROUP,
        "qr_choices": {"128": 0.01, "192": 0.1},
        "residual_rank": 128, "residual_prefit_ridge": 0.01,
        "residual_bits": 2, "residual_ridge": 0.01, "min_calibration_tokens": 2,
        "residual_row_chunk": 64, "residual_ceiling": "actual_per_projection_int4_payload",
        "cpu_threads": 2, "warmup": 1, "repeats": 3,
    }


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifact(path: Path, artifact: Artifact) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != artifact.size:
        raise ValueError(f"invalid pinned dataset size or file type: {artifact.filename}")
    if file_sha256(path) != artifact.sha256:
        raise ValueError(f"pinned dataset digest mismatch: {artifact.filename}")


def fetch_split(split: str, cache_dir: Path, offline: bool = False, opener=None) -> Path:
    """Stream one explicitly selected split, with hard size and SHA checks.

    An invalid existing cache is reported without replacing it. A newly
    downloaded payload is verified in a temporary file before publication.
    The caller controls when the test split is permitted to reach this API.
    """
    artifact = ARTIFACTS[split]
    cache_dir = cache_dir / DATASET_REVISION / DATASET_CONFIG
    path = cache_dir / artifact.filename
    if path.exists() or path.is_symlink():
        verify_artifact(path, artifact)
        return path
    if offline:
        raise FileNotFoundError(f"pinned dataset split absent from offline cache: {split}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/{DATASET_CONFIG}/{artifact.filename}"
    opener = opener or urllib.request.urlopen
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".partial", delete=False) as handle:
            temporary = Path(handle.name)
            count = 0
            with opener(url, timeout=30) as response:
                for chunk in iter(lambda: response.read(64 * 1024), b""):
                    count += len(chunk)
                    if count > artifact.size:
                        raise ValueError(f"download exceeds pinned size: {artifact.filename}")
                    handle.write(chunk)
        verify_artifact(temporary, artifact)
        if path.exists() or path.is_symlink():
            verify_artifact(path, artifact)
        else:
            temporary.replace(path)
        return path
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@dataclass
class WindowSet:
    windows: list[torch.Tensor]
    partitions: list[tuple[int, int]]
    input_tokens: int
    prediction_targets: int
    token_sha256: str

    def metadata(self) -> dict:
        return {
            "windows": len(self.windows),
            "row_partition_bounds": self.partitions,
            "input_tokens": self.input_tokens,
            "prediction_targets": self.prediction_targets,
            "window_token_ids_sha256": self.token_sha256,
        }


def windows_from_rows(rows, tokenizer, split: str) -> WindowSet:
    """Sample fixed row partitions, tokenize each row with two newline separators.

    The train stream uses nonoverlapping 128-input-token windows; evaluation
    streams use 129-token windows with a one-token overlap, so every target
    is counted once. No windows cross partition boundaries. Text or token
    IDs are never included in the metadata.
    """
    if split not in ARTIFACTS:
        raise ValueError("unknown dataset split")
    train = split == "train"
    parts = 8 if train else 4
    quota = 1024 if train else 512
    limit = quota + (0 if train else 1)
    if len(rows) < parts:
        raise ValueError("insufficient dataset rows")
    windows: list[torch.Tensor] = []
    partitions = []
    hasher = hashlib.sha256()
    for part in range(parts):
        start, end = part * len(rows) // parts, (part + 1) * len(rows) // parts
        partitions.append((start, end))
        tokens = []
        for idx in range(start, end):
            row = rows[idx]
            if hasattr(row, "as_py"):
                row = row.as_py()
            if row is None:
                row = ""
            if not isinstance(row, str):
                raise ValueError("dataset text column must contain strings")
            tokens.extend(tokenizer.encode(row + "\n\n", add_special_tokens=False))
            if len(tokens) >= limit:
                break
        if len(tokens) < limit:
            raise ValueError(f"partition {part} did not contain enough tokens")
        for offset in range(0, quota, WINDOW_TARGETS):
            width = WINDOW_TARGETS if train else WINDOW_TARGETS + 1
            ids = tokens[offset:offset + width]
            if len(ids) != width or any(type(token) is not int or not 0 <= token < 2**32 for token in ids):
                raise ValueError("unexpected token ID or window length")
            hasher.update(struct.pack("<I", len(ids)))
            hasher.update(struct.pack(f"<{len(ids)}I", *ids))
            windows.append(torch.tensor([ids], dtype=torch.long))
    input_count = sum(window.numel() for window in windows)
    targets = 0 if train else input_count - len(windows)
    return WindowSet(windows, partitions, input_count, targets, hasher.hexdigest())


def load_windows(path: Path, tokenizer, split: str) -> WindowSet:
    import pyarrow.parquet as pq

    verify_artifact(path, ARTIFACTS[split])
    table = pq.read_table(path, columns=["text"])
    return windows_from_rows(table.column("text"), tokenizer, split)


def _dataset_identity() -> dict:
    return {
        "id": DATASET_ID,
        "revision": DATASET_REVISION,
        "config": DATASET_CONFIG,
        "artifacts": {
            name: {"filename": item.filename, "size": item.size, "sha256": item.sha256}
            for name, item in ARTIFACTS.items()
        },
    }


def _model_identity() -> dict:
    return {"id": base.MODEL_ID, "revision": base.PINNED_REVISION}


def _validated_selection(selected) -> list[str]:
    if not isinstance(selected, (tuple, list)) or not selected:
        raise ValueError("choose at least one compressed candidate explicitly")
    if len(set(selected)) != len(selected) or any(name not in CHOICES for name in selected):
        raise ValueError("unknown or duplicate compressed test candidate")
    selected = set(selected) | {"fp32", "int4_group64"}
    if selected & set(RESIDUAL_VARIANTS):
        selected.add("qr_rank128")
    return [name for name in VARIANTS if name in selected]


def timing_issues(timing) -> list[str]:
    """Return explicit failures for missing or invalid measured timing data."""
    if not isinstance(timing, dict):
        return ["timing result is missing"]
    issues = []

    def positive(value) -> bool:
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    for stage in ("forward_prefill", "decode_4steps"):
        metrics = timing.get(stage)
        if not isinstance(metrics, dict):
            issues.append(f"{stage}: timing stage is missing")
            continue
        if metrics.get("error"):
            issues.append(f"{stage}: {metrics['error']}")
            continue
        for key in ("median_s", "tokens_per_s"):
            if not positive(metrics.get(key)):
                issues.append(f"{stage}: invalid {key}")
        times = metrics.get("times_s")
        if (
            not isinstance(times, list) or len(times) != _settings()["repeats"]
            or not all(positive(value) for value in times)
        ):
            issues.append(f"{stage}: invalid timing repetitions")
    return issues


def _note_timing(report: dict, name: str, entry: dict) -> None:
    issues = timing_issues(entry.get("timing"))
    if issues:
        entry["timing_errors"] = issues
        report["failures"].extend(f"{name}: {issue}" for issue in issues)


def _plan_from_report(validation_report: Path, selected) -> dict:
    report = json.loads(validation_report.read_text(encoding="utf-8"))
    if (
        report.get("schema") != 1
        or report.get("phase") != "validation"
        or report.get("model") != _model_identity()
        or report.get("dataset") != _dataset_identity()
        or report.get("settings") != _settings()
        or report.get("evaluation_split") != "validation"
        or report.get("failures") != []
    ):
        raise ValueError("completed matching validation report required to lock test choices")
    calibration = report.get("calibration_windows", {})
    evaluation = report.get("evaluation_windows", {})
    if calibration.get("input_tokens") != 8192 or evaluation.get("prediction_targets") != 2048:
        raise ValueError("validation report does not match fixed corpus sizes")
    calibration_hash = calibration.get("window_token_ids_sha256")
    if not isinstance(calibration_hash, str) or len(calibration_hash) != 64:
        raise ValueError("missing validation calibration-window identity")
    choices = _validated_selection(selected)
    for name in choices:
        entry = report.get("configs", {}).get(name, {})
        quality = entry.get("quality_vs_fp32_teacher", {})
        if quality.get("n_tokens") != 2048 or not final._quality_finite(quality):
            raise ValueError(f"validated metrics missing for locked candidate: {name}")
        if entry.get("timing_errors") or timing_issues(entry.get("timing")):
            raise ValueError(f"validated timing missing or failed for locked candidate: {name}")
    return {
        "schema": 1,
        "validation_report_sha256": file_sha256(validation_report),
        "model": _model_identity(),
        "dataset_revision": DATASET_REVISION,
        "calibration_windows_sha256": calibration_hash,
        "selected_variants": choices,
        "settings": _settings(),
    }


def create_lock(validation_report: Path, lock_path: Path, selected) -> dict:
    plan = _plan_from_report(validation_report, selected)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("x", encoding="utf-8") as file:
        json.dump(plan, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return plan


def read_lock(validation_report: Path, lock_path: Path) -> dict:
    plan = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or not isinstance(plan.get("selected_variants"), list):
        raise ValueError("invalid test selection lock")
    # Check that anchors and any dependency were included in the actual lock,
    # and recompute all identities from the untouched validation artifact.
    selected = [name for name in plan["selected_variants"] if name in CHOICES]
    if plan != _plan_from_report(validation_report, selected):
        raise ValueError("test selection lock does not match validation report")
    return plan


@torch.no_grad()
def stream_quality(model, teacher_logits, inputs: list[torch.Tensor], identity: bool = False) -> dict:
    """Score one student window at a time; weighted by actual target counts."""
    if len(teacher_logits) != len(inputs):
        raise ValueError("teacher and evaluation window counts differ")
    sums = dict(nll=0.0, top1_teacher_agreement=0.0, kl_teacher_mean=0.0)
    count = 0
    maximum = 0.0
    for target, ids in zip(teacher_logits, inputs):
        student = model(input_ids=ids, use_cache=False).logits.detach().cpu()
        piece = base.compute_quality([student], [target], [ids])
        for key in sums:
            sums[key] += piece[key] * piece["n_tokens"]
        count += piece["n_tokens"]
        if identity:
            maximum = max(maximum, (student - target).abs().max().item())
    result = {key: value / count for key, value in sums.items()}
    result.update(n_tokens=count, perplexity=math.exp(result["nll"]))
    if identity:
        result["max_abs_logit_difference"] = maximum
    return result


def _run(args, selected: list[str], plan: dict | None) -> int:
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    free = base.free_ram_bytes()
    if free is not None and free < 3.5 * 2**30:
        print("REFUSED: fewer than 3.5 GiB free RAM", file=sys.stderr)
        return 2
    snapshot = activation_bench._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    # A test plan has already been validated before this evaluation-split
    # lookup. Validation never asks for the test split.
    train_path = fetch_split("train", args.cache_dir, args.offline)
    eval_path = fetch_split(args.phase, args.cache_dir, args.offline)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    calibration = load_windows(train_path, tokenizer, "train")
    evaluation = load_windows(eval_path, tokenizer, args.phase)
    if plan is not None and calibration.token_sha256 != plan["calibration_windows_sha256"]:
        raise ValueError("test calibration windows differ from validation")
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=False, local_files_only=True, use_safetensors=True,
        dtype=torch.float32,
    ).to("cpu")
    model.eval()
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")

    prompt = evaluation.windows[0]
    layers = list(model.model.layers)
    originals = [base.get_moe(layer).experts for layer in layers]
    accounting = base.model_byte_accounting(model, originals)
    report = {
        "schema": 1,
        "phase": args.phase,
        "model": _model_identity(),
        "dataset": _dataset_identity(),
        "settings": _settings(),
        "evaluation_split": args.phase,
        "calibration_windows": calibration.metadata(),
        "evaluation_windows": evaluation.metadata(),
        "selected_variants": selected,
        "test_lock": (
            None if plan is None else {
                "plan_sha256": file_sha256(args.lock_file),
                "validation_report_sha256": plan["validation_report_sha256"],
            }
        ),
        "environment": {
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__, "free_ram_bytes_at_start": free,
            "timing_kind": "PyTorch reference factors and transient residual decode; not fused kernels",
        },
        "model_byte_accounting": accounting,
        "configs": {},
        "failures": [],
        "limitations": [
            "WikiText-2 is English Wikipedia prose; this does not establish multilingual/coding/reasoning task accuracy.",
            "A deterministic partitioned subset of the official split was evaluated, not the entire split.",
            "All nonexpert tensors are unchanged FP32. Byte ceilings compare expert payload, not a fully quantized GGUF.",
            "Expert bases and residual choices use the official train split only. Test configurations are frozen in a validation-report-linked selection lock.",
            "RSS observations include original checkpoint, teacher logits and calibration reservoirs, not isolated deployment peak memory.",
        ],
    }

    teacher = []
    with torch.no_grad():
        for ids in evaluation.windows:
            teacher.append(model(input_ids=ids, use_cache=False).logits.detach().cpu())
    report["configs"]["fp32"] = {
        "quality_vs_fp32_teacher": base.compute_quality(teacher, teacher, evaluation.windows),
        "expert_payload_bytes": accounting["expert_param_bytes"],
        "full_model_param_bytes": accounting["full_param_bytes"],
        "timing": activation_bench.measure_speed(model, prompt, 1, 3),
        "rss_bytes": base.rss_bytes(),
    }

    _note_timing(report, "fp32", report["configs"]["fp32"])

    start = time.perf_counter()
    captures = activation_bench.capture_model(
        model, originals, calibration.windows, cap=CAP, seed=1701,
    )
    report["calibration_coverage"] = activation_bench.coverage_summary(captures, CAP)
    report["calibration_coverage"]["capture_seconds"] = time.perf_counter() - start
    activation_bench._write_report(args.out, report)
    print("calibration coverage", report["calibration_coverage"]["samples_per_expert"], flush=True)

    def restore():
        for layer, original in zip(layers, originals):
            base.get_moe(layer).experts = original

    def run(name, constructor, ceiling=None):
        restore()
        gc.collect()
        memory = base.rss_bytes()
        if memory is not None and memory > 4.5 * 2**30:
            raise RuntimeError(f"pre-variant RSS cap exceeded: {name}")
        start = time.perf_counter()
        compacts = [constructor(idx, original) for idx, original in enumerate(originals)]
        fit_seconds = time.perf_counter() - start
        try:
            for layer, encoded in zip(layers, compacts):
                base.get_moe(layer).experts = encoded
            identity = name == "identity_custom"
            if identity:
                payload = accounting["expert_param_bytes"]
                serialized, method = None, "original expert weights"
            else:
                payload = sum(base.compact_bytes(compact) for compact in compacts)
                objects = [
                    obj for compact in compacts for obj in
                    (*compact.packed_gate, *compact.packed_down, compact.basis_gate, compact.basis_down)
                    if obj is not None
                ]
                serialized, method = base.serialized_bytes(objects)
            quality = stream_quality(model, teacher, evaluation.windows, identity)
            if quality["n_tokens"] != 2048 or not final._quality_finite(quality):
                raise ValueError("quality metrics do not match fixed evaluation target count")
            if identity and quality["max_abs_logit_difference"] > 1e-4:
                raise RuntimeError("compact adapter identity failed")
            total = accounting["nonexpert_param_bytes"] + payload
            entry = {
                "quality_vs_fp32_teacher": quality,
                "expert_payload_bytes": payload,
                "full_model_param_bytes": total,
                "compression_ratio_vs_fp32_full_model": accounting["full_param_bytes"] / total,
                "serialized_expert_bytes": serialized,
                "serialized_method": method,
                "fit_seconds": fit_seconds,
                "timing": activation_bench.measure_speed(model, prompt, 1, 3),
                "rss_bytes": base.rss_bytes(),
            }
            if serialized is not None:
                entry["full_model_bytes_with_serialized_experts"] = accounting["nonexpert_param_bytes"] + serialized
            if ceiling is not None:
                entry["budget_match"] = residual_bench._correction_summary(compacts, ceiling)
                entry["budget_match"]["ceiling_reference"] = "int4_group64"
            _note_timing(report, name, entry)
            report["configs"][name] = entry
            print(name, "PPL", quality["perplexity"], "payload", payload,
                  "fit_seconds", round(fit_seconds, 2), flush=True)
        finally:
            restore()
        activation_bench._write_report(args.out, report)
        return compacts

    def attempt(name, constructor, ceiling=None):
        try:
            return run(name, constructor, ceiling)
        except Exception as exc:
            restore()
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
            activation_bench._write_report(args.out, report)
            print(report["failures"][-1], file=sys.stderr, flush=True)
            return None

    if attempt("identity_custom", lambda i, original: base.build_compact(original, "identity", "cpu")) is None:
        return 1
    int4 = attempt(
        "int4_group64",
        lambda i, original: base.build_compact(original, "int4", "cpu", quant_group_size=QGROUP),
    )
    if int4 is None:
        return 1
    ceilings = residual_bench._int4_limits(int4)
    del int4

    prefit128 = None
    for rank, ridge in ((128, 0.01), (192, 0.1)):
        if f"qr_rank{rank}" not in selected:
            continue
        prefitted = attempt(
            f"qr_rank{rank}",
            lambda i, original, r=rank, lam=ridge: final._make_compact(
                *final._qr_pair(original, captures[i], r, lam), original,
            ),
        )
        if prefitted is None:
            return 1
        if rank == 128:
            prefit128 = prefitted

    for calibrated, name in ((False, "weight_ternary_rank128"), (True, "calibrated_ternary_rank128")):
        if name not in selected:
            continue
        if prefit128 is None:
            raise RuntimeError("locked residual experiment requires QR rank128 prefit")
        attempt(
            name,
            lambda i, original, cal=calibrated: residual_bench._residual_pair(
                original, captures[i], prefit128[i], ceilings[i], cal,
            ),
            ceilings,
        )
    activation_bench._write_report(args.out, report)
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("validation", "lock", "test"), required=True)
    parser.add_argument("--approve-load", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--select", help="comma-separated compressed choices for lock only")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.phase == "lock":
        if not args.select:
            parser.error("--select is required to lock test choices")
        try:
            plan = create_lock(args.validation_report, args.lock_file, args.select.split(","))
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    if args.select is not None:
        parser.error("--select is allowed only in lock phase")
    if not args.approve_load:
        parser.error("CPU benchmark requires --approve-load after resource check")
    args.out = args.out or (DEFAULT_VALIDATION_REPORT if args.phase == "validation" else DEFAULT_TEST_REPORT)
    if args.out.exists():
        parser.error("refusing to overwrite an existing corpus report")
    plan = None
    selected = list(VARIANTS)
    if args.phase == "test":
        try:
            plan = read_lock(args.validation_report, args.lock_file)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(f"valid test selection lock required: {exc}")
        selected = plan["selected_variants"]
    return _run(args, selected, plan)


if __name__ == "__main__":
    raise SystemExit(main())
