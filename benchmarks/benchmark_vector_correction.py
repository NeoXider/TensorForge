"""Offline TinyMoE low-rate vector codebooks and rank-128 corrections.

Uses the pinned official WikiText train and fresh validation spans only. An
existing compact expert adapter preserves routing and applies each selected
expert projection without replacing attention or non-expert parameters.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, is_dataclass
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch
from safetensors.torch import save_file

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_real as base
from benchmarks import benchmark_wikitext as wiki
from tensorforge.embedding import unique_storage_nbytes

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_START = 770
ACTIVATION_VALIDATION_START = 1027
VALIDATION_PARTITIONS = 4
VALIDATION_TARGETS = 128
VALIDATION_WINDOWS_PER_PARTITION = 2
RANK = 128
RIDGE = 0.01
SEED = 0
VQ_COMMON = dict(scale_group_size=64, codebook_size=256, seed=SEED,
                 sample_size=4096, iterations=6, chunk_size=4096)


@dataclass(frozen=True)
class Mode:
    kind: str
    block_size: int | None = None
    stages: int | None = None
    order: str | None = None


MODES = {
    "fp32": Mode("original"),
    "identity_custom": Mode("identity"),
    "expert_int4": Mode("int4"),
    "qr_rank128": Mode("qr"),
    "vq1x8": Mode("vq", 8, 1),
    "vq1x4": Mode("vq", 4, 1),
    "hybrid_base_first_vq1x8": Mode("hybrid", 8, 1, "base-first"),
    "hybrid_factor_first_vq1x8": Mode("hybrid", 8, 1, "factor-first"),
    "hybrid_base_first_vq1x4": Mode("hybrid", 4, 1, "base-first"),
    "vq2x8": Mode("vq", 8, 2),
}
REQUIRED_MODES = ("fp32", "identity_custom", "expert_int4")
CORE_MODES = tuple(MODES)[:-2]
SHORTLIST = ("qr_rank128", "vq1x8", "hybrid_base_first_vq1x8")
ACTIVATION_PAIRS = {
    "act_vq1x4": "vq1x4",
    "act_hybrid_base_first_vq1x8": "hybrid_base_first_vq1x8",
    "act_hybrid_base_first_vq1x4": "hybrid_base_first_vq1x4",
}
MODES.update({
    "act_vq1x4": Mode("act_vq", 4, 1),
    "act_hybrid_base_first_vq1x8": Mode("act_hybrid", 8, 1, "base-first"),
    "act_hybrid_base_first_vq1x4": Mode("act_hybrid", 4, 1, "base-first"),
})
ACTIVATION_MODES = (*REQUIRED_MODES, *ACTIVATION_PAIRS.values(), *ACTIVATION_PAIRS)


def select_modes(value: str) -> list[str]:
    requested = value.split(",")
    if any(name not in MODES for name in requested) or len(requested) != len(set(requested)):
        raise argparse.ArgumentTypeError("modes must be known, distinct comma-separated names")
    selected = set(requested) | set(REQUIRED_MODES)
    selected.update(baseline for activated, baseline in ACTIVATION_PAIRS.items() if activated in selected)
    return [name for name in MODES if name in selected]


def mode_settings(name: str) -> dict:
    mode = MODES[name]
    result = {"kind": mode.kind}
    if mode.kind in ("vq", "hybrid", "act_vq", "act_hybrid"):
        result.update(VQ_COMMON, block_size=mode.block_size, stages=mode.stages,
                      ideal_index_bits_per_weight=8 * mode.stages / mode.block_size,
                      input_block_padding_counted=True)
    if mode.kind in ("hybrid", "qr", "act_hybrid"):
        result.update(rank=RANK, group_size=wiki.GROUP_SIZE, quant_group_size=wiki.QGROUP,
                      ridge=RIDGE, orthonormalize=True, calibration="official train only")
    if mode.kind in ("hybrid", "act_hybrid"):
        result["order"] = mode.order
    if mode.kind in ("act_vq", "act_hybrid"):
        result.update(ridge=RIDGE, calibration="official train only",
                      codebook_objective="diagonal activation sensitivity times actual FP16 scale squared",
                      missing_activation="unit importance; exact existing VQ if all absent or zero")
    if mode.kind == "int4":
        result["quant_group_size"] = wiki.QGROUP
    return result


def select_corpus(train_rows, validation_rows, tokenizer, *, activation_study=False):
    validation_start = ACTIVATION_VALIDATION_START if activation_study else VALIDATION_START
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    validation_groups = extended._partition_windows(
        validation_rows, tokenizer, VALIDATION_PARTITIONS, validation_start,
        VALIDATION_TARGETS + 1, VALIDATION_TARGETS, VALIDATION_WINDOWS_PER_PARTITION,
    )
    validation = [window for group in validation_groups for window in group]
    positions = [(part, validation_start + window * VALIDATION_TARGETS)
                 for part in range(VALIDATION_PARTITIONS)
                 for window in range(VALIDATION_WINDOWS_PER_PARTITION)]
    metadata = healing._window_metadata(validation, positions, "validation")
    metadata["prediction_targets"] = sum(window.numel() - 1 for window in validation)
    metadata["window_target_count"] = VALIDATION_TARGETS
    metadata["row_partition_bounds"] = [
        (part * len(validation_rows) // VALIDATION_PARTITIONS,
         (part + 1) * len(validation_rows) // VALIDATION_PARTITIONS)
        for part in range(VALIDATION_PARTITIONS)
    ]
    if calibration.input_tokens != 8192 or metadata["prediction_targets"] != 1024:
        raise ValueError("unexpected fixed WikiText token counts")
    return calibration, validation, metadata


def load_corpus(tokenizer, cache_dir, *, activation_study=False):
    return select_corpus(extended._read_rows("train", cache_dir),
                         extended._read_rows("validation", cache_dir), tokenizer,
                         activation_study=activation_study)


def _vector_fitter(mode: Mode):
    """Import the experimental codec only for its corresponding mode."""
    if mode.kind == "vq":
        from tensorforge.vector_codebook import pack_vector_codebook
        return pack_vector_codebook
    if mode.kind == "hybrid":
        from tensorforge.quantized_correction import fit_quantized_correction
        return fit_quantized_correction
    if mode.kind == "act_vq":
        from tensorforge.activation_codebook import pack_activation_codebook
        return pack_activation_codebook
    if mode.kind == "act_hybrid":
        from tensorforge.activation_codebook import fit_activation_quantized_correction
        return fit_activation_quantized_correction
    raise ValueError("not a vector-codebook mode")


def build_variant(name: str, original, capture=None):
    mode = MODES[name]
    if mode.kind in ("identity", "int4"):
        return base.build_compact(original, mode.kind, "cpu", quant_group_size=wiki.QGROUP)
    if mode.kind == "qr":
        if capture is None:
            raise ValueError("QR requires train-only calibration")
        return final._make_compact(*final._qr_pair(original, capture, RANK, RIDGE), original)
    if mode.kind not in ("vq", "hybrid", "act_vq", "act_hybrid"):
        raise ValueError("original FP32 is not an expert replacement")
    matrices = (original.gate_up_proj.detach(), original.down_proj.detach())
    kwargs = dict(VQ_COMMON, block_size=mode.block_size, stages=mode.stages)
    fitter = _vector_fitter(mode)
    if mode.kind == "vq":
        encoded = [fitter(matrix, **kwargs) for matrix in matrices]
    else:
        if capture is None:
            raise ValueError("activation-sensitive or hybrid mode requires train-only calibration")
        kwargs.update(ridge=RIDGE)
        if mode.kind in ("hybrid", "act_hybrid"):
            kwargs.update(rank=RANK, group_size=wiki.GROUP_SIZE, order=mode.order,
                          quant_group_size=wiki.QGROUP, orthonormalize=True)
        encoded = [fitter(matrix, calibration=samples, **kwargs)
                   for matrix, samples in zip(matrices, capture.inputs(), strict=True)]
    if any(tuple(item.shape) != tuple(matrix.shape) for item, matrix in zip(encoded, matrices, strict=True)):
        raise RuntimeError("vector codec changed expert bank shape or ordering")
    return final._make_compact(*encoded, original)


def _codec_tensors(value):
    """Enumerate resident dataclass payloads independently of codec nbytes."""
    if isinstance(value, torch.Tensor):
        yield value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _codec_tensors(getattr(value, field.name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _codec_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _codec_tensors(item)


def codec_objects(compact) -> list:
    return [item for item in (*compact.packed_gate, *compact.packed_down,
                              compact.basis_gate, compact.basis_down) if item is not None]


def encoded_accounting(compacts, original_elements: int) -> dict:
    objects = [item for compact in compacts for item in codec_objects(compact)]
    payload = unique_storage_nbytes(tensor for item in objects for tensor in _codec_tensors(item))
    claimed = sum(item.nbytes for item in objects)
    if payload != claimed or payload <= 0:
        raise RuntimeError("packed codec payload disagrees with actual backing storage")
    serialized, method = base.serialized_bytes(objects)
    if serialized is None or serialized < payload:
        raise RuntimeError(f"expert serialization measurement failed: {method}")
    result = {
        "expert_payload_bytes_independent": payload,
        "expert_payload_bytes_codec": claimed,
        "expert_serialized_bytes": serialized,
        "expert_serialization_method": method,
        "expert_effective_bpw": payload * 8 / original_elements,
    }
    if all(hasattr(item, "base") and hasattr(item, "correction") for item in objects):
        result["expert_base_payload_bytes"] = sum(item.base.nbytes for item in objects)
        result["expert_correction_payload_bytes"] = sum(item.correction.nbytes for item in objects)
        if result["expert_base_payload_bytes"] + result["expert_correction_payload_bytes"] != payload:
            raise RuntimeError("hybrid component bytes do not add up")
    return result


def raw_expert_accounting(originals) -> dict:
    payload = full.original_expert_bytes(originals)
    elements = sum(parameter.numel() for original in originals for parameter in original.parameters())
    with tempfile.TemporaryDirectory(prefix="tensorforge-vq-raw-") as temp:
        folder = Path(temp)
        for index, original in enumerate(originals):
            path = folder / f"expert-bank-{index:03d}.safetensors"
            save_file({"gate_up": original.gate_up_proj.detach().cpu().contiguous(),
                       "down": original.down_proj.detach().cpu().contiguous()}, str(path))
        serialized = sum(path.stat().st_size for path in folder.glob("*.safetensors"))
    if serialized < payload or payload != 4 * elements:
        raise RuntimeError("FP32 expert source byte accounting disagrees")
    return {"expert_payload_bytes_independent": payload, "expert_payload_bytes_codec": payload,
            "expert_serialized_bytes": serialized, "expert_serialization_method": "raw safetensors banks",
            "expert_effective_bpw": payload * 8 / elements, "original_elements": elements}


def timing_issues(timing, repeats):
    """Validate the actual configured sample count for both timing phases."""
    def positive(value):
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    issues = []
    for key in ("forward_prefill", "decode_4steps"):
        stage = timing.get(key, {})
        if not isinstance(stage, dict) or stage.get("error"):
            issues.append(f"{key}: {stage.get('error') if isinstance(stage, dict) else 'missing timing'}")
            continue
        if not positive(stage.get("median_s")) or not positive(stage.get("tokens_per_s")):
            issues.append(f"{key}: missing or invalid throughput")
        samples = stage.get("times_s")
        if not isinstance(samples, list) or len(samples) != repeats or not all(positive(value) for value in samples):
            issues.append(f"{key}: invalid timing sample count or value")
    return issues


def record_matched_activation_pairs(report):
    """Record same-rate comparisons only once both matched variants finish."""
    pairs = report["matched_activation_pairs"]
    configs = report["configs"]
    keys = ("expert_payload_bytes_independent", "full_model_payload_bytes",
            "expert_serialized_bytes", "full_model_weight_files_bytes")
    for active, baseline in ACTIVATION_PAIRS.items():
        if active in pairs or active not in configs or baseline not in configs:
            continue
        ordinary, activated = configs[baseline], configs[active]
        baseline_bytes = {key: ordinary[key] for key in keys}
        activation_bytes = {key: activated[key] for key in keys}
        matched = baseline_bytes == activation_bytes
        q1, q2 = ordinary["quality_vs_fp32_teacher"], activated["quality_vs_fp32_teacher"]
        pairs[active] = {
            "baseline": baseline,
            "baseline_bytes": baseline_bytes,
            "activation_bytes": activation_bytes,
            "matched_payload_and_serialized_bytes": matched,
            "activation_minus_baseline_quality": {
                key: q2[key] - q1[key] for key in
                ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")
            },
        }
        if not matched:
            report["failures"].append(f"{active}: actual weight bytes differ from matched mode {baseline}")


def measure_variant(name, model, teacher, validation, prompt, nonexperts, raw_experts,
                    compacts, fit_seconds, rss_samples, report, args):
    if name in ("fp32", "identity_custom"):
        expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
    else:
        expert = encoded_accounting(compacts, raw_experts["original_elements"])
    if name == "fp32":
        quality = base.compute_quality(teacher, teacher, validation)
    else:
        quality = wiki.stream_quality(model, teacher, validation, identity=name == "identity_custom")
    if quality["n_tokens"] != 1024 or not final._quality_finite(quality):
        raise RuntimeError("quality did not score the full fixed validation targets")
    if name == "identity_custom" and (quality["max_abs_logit_difference"] > 1e-4 or quality["kl_teacher_mean"] > 1e-4):
        raise RuntimeError("routing identity control failed")
    timing = activation.measure_speed(model, prompt, args.warmup, args.repeats)
    rss_samples.append(base.rss_bytes())
    payload = expert["expert_payload_bytes_independent"] + nonexperts["weight_storage_bytes"]
    total_serialized = expert["expert_serialized_bytes"] + nonexperts["serialized_weight_files_bytes"]
    baseline = raw_experts["expert_payload_bytes_independent"] + nonexperts["weight_storage_bytes"]
    entry = {
        **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
        "full_model_payload_bytes": payload,
        "full_model_weight_files_bytes": total_serialized,
        "compression_ratio_vs_fp32_full_model": baseline / payload,
        "expert_fit_seconds": fit_seconds,
        "max_sampled_combined_rss_bytes": max((value for value in rss_samples if value is not None), default=None),
        "quality_vs_fp32_teacher": quality, "timing": timing,
    }
    for issue in timing_issues(timing, args.repeats):
        report["failures"].append(f"{name} timing: {issue}")
    report["configs"][name] = entry
    if args.activation_study:
        record_matched_activation_pairs(report)
    activation._write_report(args.out, report)
    print(name, "PPL", quality["perplexity"], "expert bytes", expert["expert_payload_bytes_independent"],
          "fit_seconds", round(fit_seconds, 2), flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    free = base.free_ram_bytes()
    if free is None or free < 5 * 2**30:
        raise RuntimeError("at least 5 GiB free host RAM required")
    if shutil.disk_usage(tempfile.gettempdir()).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free temporary disk required")
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, validation, evaluation_meta = load_corpus(tokenizer, args.cache_dir,
                                                            activation_study=args.activation_study)
    if calibration.token_sha256 != extended.CALIBRATION_SHA256:
        raise ValueError("pinned train calibration token hash changed")
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    ).to("cpu").eval()
    model.requires_grad_(False)
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    nonexperts = full.nonexpert_accounting(model, originals)
    nonexperts["serialized_weight_files_bytes"] = full.serialize_nonexperts(model, originals)
    raw_experts = raw_expert_accounting(originals)
    prompt = validation[0][:, :32]
    teacher = healing.teacher_logits(model, validation)
    report = {
        "schema": 1,
        "scope": "exploratory offset-validation CPU model evaluation",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "evaluation": evaluation_meta,
                 "position_definition": "partition index and token offset within its own row stream"},
        "settings": {"modes": {name: mode_settings(name) for name in args.modes}, "rank": RANK,
                     "calibration_cap": wiki.CAP, "reservoir_seed": 1701, "threads": args.threads,
                     "warmup": args.warmup, "repeats": args.repeats, "timing_prompt_tokens": prompt.numel()},
        "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__, "free_ram_at_start_bytes": free},
        "nonexpert_accounting": nonexperts, "raw_expert_accounting": raw_experts,
        "selected_variants": args.modes, "configs": {}, "failures": [],
        "limitations": [
            "New official validation offsets only; English Wikipedia exploratory metrics, no test split access.",
            "Identical FP32 nonexpert tensors are held fixed, with unique underlying storage counted once.",
            "Serialized sizes are separate weight files, with no executable full-model archive manifest.",
            "Runtime uses CPU reference selected-expert decoding; production fused kernels are outside scope.",
            "Sampled RSS includes original experts, teacher logits and activation reservoirs; transient peaks can be missed.",
        ],
    }

    if args.activation_study:
        report["scope"] = "exploratory activation-sensitive VQ on new offset-validation CPU model evaluation"
        report["settings"]["activation_study"] = {
            "validation_start": ACTIVATION_VALIDATION_START,
            "matched_modes": {active: ordinary for active, ordinary in ACTIVATION_PAIRS.items() if active in args.modes},
        }
        report["matched_activation_pairs"] = {}

    def restore():
        for slot, original in zip(slots, originals, strict=True):
            slot.experts = original

    try:
        measure_variant("fp32", model, teacher, validation, prompt, nonexperts, raw_experts,
                        None, 0.0, [base.rss_bytes()], report, args)
        captures = None
        if any(MODES[name].kind in ("qr", "hybrid", "act_vq", "act_hybrid") for name in args.modes):
            started = time.perf_counter()
            captures = activation.capture_model(model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
            report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
            report["calibration_coverage"]["capture_seconds"] = time.perf_counter() - started
            activation._write_report(args.out, report)
        for name in args.modes[1:]:
            restore()
            gc.collect()
            if (available := base.free_ram_bytes()) is None or available < 3 * 2**30:
                raise RuntimeError("host memory pressure; refusing another variant")
            compacts = []
            rss_samples = [base.rss_bytes()]
            started = time.perf_counter()
            try:
                for index, original in enumerate(originals):
                    compact = build_variant(name, original, None if captures is None else captures[index])
                    compacts.append(compact)
                    rss_samples.append(base.rss_bytes())
                fit_seconds = time.perf_counter() - started
                for slot, compact in zip(slots, compacts, strict=True):
                    slot.experts = compact
                measure_variant(name, model, teacher, validation, prompt, nonexperts, raw_experts,
                                compacts, fit_seconds, rss_samples, report, args)
            except Exception as error:
                report["failures"].append(f"{name}: {type(error).__name__}: {error}")
                activation._write_report(args.out, report)
                print(report["failures"][-1], file=sys.stderr, flush=True)
                if name in REQUIRED_MODES:
                    return 1
            finally:
                restore()
                compacts.clear()
                compact = None
                gc.collect()
    except Exception as error:
        report["failures"].append(f"{type(error).__name__}: {error}")
        activation._write_report(args.out, report)
        print(report["failures"][-1], file=sys.stderr, flush=True)
    finally:
        restore()
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true", help="CPU slot and memory available")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--activation-study", action="store_true", help="fixed activated variants on new validation offsets")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--modes", type=select_modes, help="comma-separated fixed modes; baseline controls and matched activation pairs always included")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args(argv)
    if not args.approve_load or args.warmup < 0:
        parser.error("--approve-load and nonnegative warmup required")
    if args.modes is None:
        args.modes = list(ACTIVATION_MODES if args.activation_study else CORE_MODES)
    if not args.activation_study and any(name in ACTIVATION_PAIRS for name in args.modes):
        parser.error("activation-sensitive modes require --activation-study for fresh validation offsets")
    if args.out is None:
        filename = "benchmark_vector_correction_activation_cpu.json" if args.activation_study else "benchmark_vector_correction_cpu.json"
        args.out = ROOT / "results" / filename
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as error:
        print(f"Vector correction benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
