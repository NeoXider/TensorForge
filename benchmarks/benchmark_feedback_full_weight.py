"""Offline full-weight TinyMoE Hessian feedback and shared-correction study.

Every compressed model uses the same installed INT4 nonexpert backbone. The
ordinary VQ16 hybrid and feedback/alternating variants are compared at exact
stored bytes with official train calibration and new validation spans only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_vector_full_weight as previous
from benchmarks import benchmark_wikitext as wiki

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_START = 1541
VALIDATION_PARTITIONS = 4
VALIDATION_TARGETS = 128
WINDOWS_PER_PARTITION = 2
D16_MODE = previous.D16_MODE
D8_MODE = "nonexpert_int4_hybrid_base_first_vq1x8"
REQUIRED_MODES = ("fp32", "identity_custom", "nonexpert_int4_experts_fp32", "full_int4", D16_MODE)
THREADS = 2
WARMUP = 1
REPEATS = 3


@dataclass(frozen=True)
class FeedbackMode:
    block_size: int
    rounds: int
    order: str = "base-first"


FEEDBACK_MODES = {
    "feedback_vq16_r0": FeedbackMode(16, 0),
    "feedback_vq16_r1": FeedbackMode(16, 1),
    "feedback_vq8_r0": FeedbackMode(8, 0),
    "feedback_factor_first_vq16_r0": FeedbackMode(16, 0, "factor-first"),
}
CORE_MODES = (*REQUIRED_MODES, "feedback_vq16_r0", "feedback_vq16_r1")
MODES = (*REQUIRED_MODES, D8_MODE, *FEEDBACK_MODES)
MATCHED_BASELINES = {name: D16_MODE if mode.block_size == 16 else D8_MODE for name, mode in FEEDBACK_MODES.items()}


def select_modes(value: str) -> list[str]:
    names = value.split(",")
    if any(name not in MODES for name in names) or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("modes must be known, distinct comma-separated names")
    selected = set(names) | set(REQUIRED_MODES)
    selected.update(reference for name, reference in MATCHED_BASELINES.items() if name in selected)
    return [name for name in MODES if name in selected]


def mode_settings(name: str) -> dict:
    if name not in FEEDBACK_MODES:
        return previous.mode_settings(name)
    mode = FEEDBACK_MODES[name]
    result = previous.mode_settings(MATCHED_BASELINES[name])
    result.update(kind="feedback_hybrid", block_size=mode.block_size, stages=1,
                  ideal_index_bits_per_weight=8 / mode.block_size, order=mode.order, alternating_rounds=mode.rounds,
                  feedback="block-vector inverse-Cholesky Hessian error feedback",
                  alternation_acceptance="strictly improved train calibration objective, identical payload and ranks")
    return result


def select_corpus(train_rows, validation_rows, tokenizer):
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    groups = extended._partition_windows(validation_rows, tokenizer, VALIDATION_PARTITIONS, VALIDATION_START,
                                         VALIDATION_TARGETS + 1, VALIDATION_TARGETS, WINDOWS_PER_PARTITION)
    validation = [window for group in groups for window in group]
    positions = [(part, VALIDATION_START + window * VALIDATION_TARGETS)
                 for part in range(VALIDATION_PARTITIONS) for window in range(WINDOWS_PER_PARTITION)]
    metadata = healing._window_metadata(validation, positions, "validation")
    metadata["prediction_targets"] = sum(window.numel() - 1 for window in validation)
    metadata["row_partition_bounds"] = [(part * len(validation_rows) // VALIDATION_PARTITIONS,
                                         (part + 1) * len(validation_rows) // VALIDATION_PARTITIONS)
                                        for part in range(VALIDATION_PARTITIONS)]
    if calibration.input_tokens != 8192 or metadata["prediction_targets"] != 1024:
        raise ValueError("unexpected fixed WikiText token counts")
    return calibration, validation, metadata


def load_corpus(tokenizer, cache_dir):
    return select_corpus(extended._read_rows("train", cache_dir),
                         extended._read_rows("validation", cache_dir), tokenizer)


def _objective(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid finite nonnegative feedback objective: {name}")
    return float(value)


def _positive_count(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"invalid positive feedback integer: {name}")
    return value


def _ranks(value):
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError("missing feedback ranks")
    return [_positive_count(rank, "rank") for rank in value]


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)


def validate_diagnostics(record: dict, mode: FeedbackMode, codec) -> dict:
    """Copy only fixed numeric/enumerated diagnostics, enforcing acceptance invariants."""
    if (not isinstance(record, dict) or record.get("order") != mode.order
            or type(record.get("rounds")) is not int or record["rounds"] != mode.rounds):
        raise ValueError("feedback diagnostic mode mismatch")
    initial = _objective(record.get("initial_objective"), "initial_objective")
    final_value = _objective(record.get("final_objective"), "final_objective")
    normalizer = _objective(record.get("objective_normalizer"), "objective_normalizer")
    if normalizer <= 0:
        raise ValueError("feedback objective normalizer must be positive")
    initial_bytes = _positive_count(record.get("initial_payload_bytes"), "initial_payload_bytes")
    payload = _positive_count(record.get("payload_bytes"), "payload_bytes")
    ranks = _ranks(record.get("ranks"))
    if initial_bytes != payload or payload != codec.nbytes or ranks != list(codec.correction.ranks):
        raise ValueError("feedback diagnostics disagree with stored payload or ranks")
    steps = record.get("steps")
    if not isinstance(steps, list) or type(record.get("attempted_updates")) is not int or record["attempted_updates"] != len(steps):
        raise ValueError("feedback diagnostic attempted update count mismatch")
    expected_steps = {(number, component) for number in range(1, mode.rounds + 1) for component in ("base", "correction")}
    accepted_steps = 0
    before = initial
    normalized_steps = []
    seen_steps = set()
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("invalid feedback step record")
        number, component = step.get("round"), step.get("component")
        key = (number, component)
        if type(number) is not int or component not in ("base", "correction") or key not in expected_steps or key in seen_steps:
            raise ValueError("unexpected or duplicate feedback round/component")
        seen_steps.add(key)
        start = _objective(step.get("before_objective"), "before_objective")
        candidate = _objective(step.get("candidate_objective"), "candidate_objective")
        after = _objective(step.get("after_objective"), "after_objective")
        candidate_bytes = _positive_count(step.get("candidate_payload_bytes"), "candidate_payload_bytes")
        stored_bytes = _positive_count(step.get("payload_bytes"), "payload_bytes")
        stored_ranks, candidate_ranks = _ranks(step.get("ranks")), _ranks(step.get("candidate_ranks"))
        accepted, reason = step.get("accepted"), step.get("reason")
        if (type(accepted) is not bool or reason not in ("improved", "objective_not_improved", "payload_changed")
                or not _close(start, before) or stored_bytes != payload or stored_ranks != ranks):
            raise ValueError("feedback update changed retained geometry or objective continuity")
        if accepted:
            if reason != "improved" or candidate >= start or not _close(after, candidate) or candidate_bytes != payload or candidate_ranks != ranks:
                raise ValueError("accepted feedback step violated objective or payload gate")
            accepted_steps += 1
        elif (reason == "improved" or not _close(after, start)
              or (reason == "payload_changed" and candidate_bytes == payload)
              or (reason == "objective_not_improved" and (candidate_bytes != payload or candidate < start))):
            raise ValueError("rejected feedback step violates retained objective or rejection reason")
        normalized_steps.append({
            "round": number, "component": component, "before_objective": start,
            "candidate_objective": candidate, "after_objective": after, "candidate_payload_bytes": candidate_bytes,
            "payload_bytes": stored_bytes, "accepted": accepted, "ranks": stored_ranks,
            "candidate_ranks": candidate_ranks, "reason": reason,
        })
        before = after
    if seen_steps != expected_steps or not _close(before, final_value) or final_value > initial:
        raise ValueError("feedback rounds incomplete or retained objective increased")
    if type(record.get("accepted_updates")) is not int or record["accepted_updates"] != accepted_steps:
        raise ValueError("feedback accepted update count mismatch")
    return {"initial_objective": initial, "final_objective": final_value,
            "objective_delta": final_value - initial, "objective_normalizer": normalizer,
            "initial_payload_bytes": initial_bytes, "payload_bytes": payload,
            "order": mode.order, "rounds": mode.rounds, "ranks": ranks,
            "attempted_updates": len(normalized_steps), "accepted_updates": accepted_steps,
            "steps": normalized_steps}


def build_variant(name, original, capture=None, on_bank=None):
    if name not in FEEDBACK_MODES:
        return previous.build_variant(name, original, capture), []
    if capture is None:
        raise ValueError("feedback hybrid requires train-only calibration from the packed backbone")
    from tensorforge.refined_correction import fit_refined_correction

    mode = FEEDBACK_MODES[name]
    kwargs = dict(vector.VQ_COMMON, block_size=mode.block_size, stages=1, rank=vector.RANK,
                  group_size=wiki.GROUP_SIZE, quant_group_size=wiki.QGROUP, ridge=vector.RIDGE,
                  orthonormalize=True, order=mode.order, rounds=mode.rounds, return_diagnostics=True)
    matrices = (original.gate_up_proj.detach(), original.down_proj.detach())
    codecs, bank_records = [], []
    for projection, matrix, samples in zip(("gate_up", "down"), matrices, capture.inputs(), strict=True):
        started = time.perf_counter()
        codec, diagnostics = fit_refined_correction(matrix, calibration=samples, **kwargs)
        fit_seconds = time.perf_counter() - started
        if tuple(codec.shape) != tuple(matrix.shape):
            raise RuntimeError("feedback codec changed expert bank shape/order")
        codecs.append(codec)
        record = {"projection": projection, "fit_seconds": fit_seconds,
                  **validate_diagnostics(diagnostics, mode, codec)}
        bank_records.append(record)
        if on_bank is not None:
            on_bank(record)
    return final._make_compact(*codecs, original), bank_records


def summarize_banks(records, expected_banks):
    """Retain each bank and combine normalized objectives by their teacher energy."""
    def summary(banks):
        normalizer = sum(record["objective_normalizer"] for record in banks)
        initial = sum(record["initial_objective"] * record["objective_normalizer"] for record in banks)
        final_value = sum(record["final_objective"] * record["objective_normalizer"] for record in banks)
        return {"banks": len(banks), "fit_seconds": sum(record.get("fit_seconds", 0.0) for record in banks),
                "attempted_updates": sum(record["attempted_updates"] for record in banks),
                "accepted_updates": sum(record["accepted_updates"] for record in banks),
                "normalized_initial_objective": initial / normalizer if normalizer else None,
                "normalized_final_objective": final_value / normalizer if normalizer else None,
                "normalized_objective_delta": (final_value - initial) / normalizer if normalizer else None}

    rounds = []
    for projection in ("gate_up", "down"):
        by_round = {}
        for record in records:
            if record["projection"] != projection:
                continue
            for step in record["steps"]:
                by_round.setdefault((step["round"], step["component"]), []).append((step, record["objective_normalizer"]))
        for (number, component), steps in sorted(by_round.items()):
            denominator = sum(energy for _, energy in steps)
            delta = sum((step["after_objective"] - step["before_objective"]) * energy for step, energy in steps)
            rounds.append({"projection": projection, "round": number, "component": component,
                           "attempted_updates": len(steps), "accepted_updates": sum(step["accepted"] for step, _ in steps),
                           "normalized_objective_delta": delta / denominator})
    return {"complete": len(records) == expected_banks, "expected_banks": expected_banks,
            "aggregate": summary(records),
            "by_projection": {projection: summary([record for record in records if record["projection"] == projection])
                              for projection in ("gate_up", "down")},
            "by_round": rounds, "banks": list(records)}


def record_matched_pairs(report):
    pairs, configs = report["matched_feedback_pairs"], report["configs"]
    for name, baseline in MATCHED_BASELINES.items():
        if name in pairs or name not in configs or baseline not in configs:
            continue
        ordinary, feedback = configs[baseline], configs[name]
        payload_keys = ("expert_payload_bytes_independent", "nonexpert_payload_bytes", "full_model_payload_bytes")
        serialized_keys = ("expert_serialized_bytes", "nonexpert_serialized_weight_files_bytes", "full_model_weight_files_bytes")
        identical_payload = all(ordinary[key] == feedback[key] for key in payload_keys)
        identical_serialized = all(ordinary[key] == feedback[key] for key in serialized_keys)
        identical_nonexpert = ordinary["nonexpert_content_sha256"] == feedback["nonexpert_content_sha256"]
        requires_identical_serialized = FEEDBACK_MODES[name].order == "base-first"
        passed = identical_nonexpert and identical_payload and (identical_serialized or not requires_identical_serialized)
        q1, q2 = ordinary["quality_vs_fp32_teacher"], feedback["quality_vs_fp32_teacher"]
        pairs[name] = {"baseline": baseline, "passed": passed, "matched_resident_payload": identical_payload,
                       "matched_serialized_bytes": identical_serialized, "matched_nonexpert_content": identical_nonexpert,
                       "requires_identical_serialized_bytes": requires_identical_serialized,
                       "baseline_bytes": {key: ordinary[key] for key in (*payload_keys, *serialized_keys)},
                       "feedback_bytes": {key: feedback[key] for key in (*payload_keys, *serialized_keys)},
                       "feedback_minus_baseline_quality": {key: q2[key] - q1[key] for key in
                           ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")}}
        if not passed:
            report["failures"].append(f"{name}: exact matched full-weight accounting failed")


def verify_initialization_parity(report):
    diagnostics = report["fit_diagnostics"]
    first, refined = diagnostics.get("feedback_vq16_r0"), diagnostics.get("feedback_vq16_r1")
    if not first or not refined or not first["complete"] or not refined["complete"] or "feedback_initialization_parity" in report:
        return
    pairs = zip(first["banks"], refined["banks"], strict=True)
    matches = all((a["layer"], a["projection"], a["initial_payload_bytes"], a["ranks"]) ==
                  (b["layer"], b["projection"], b["initial_payload_bytes"], b["ranks"])
                  and _close(a["initial_objective"], b["initial_objective"])
                  and _close(a["objective_normalizer"], b["objective_normalizer"]) for a, b in pairs)
    report["feedback_initialization_parity"] = {"matched_initial_objectives_bytes_and_ranks": matches,
                                                "banks": len(first["banks"])}
    if not matches:
        report["failures"].append("feedback_vq16_r0/r1 deterministic initialization mismatch")


def record_failure(report, phase, exc):
    # Full local terminal error details are useful to the operator; published
    # JSON contains only the phase and exception type to avoid local paths.
    report["failures"].append(f"{phase}: {type(exc).__name__}")
    print(f"{phase}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def run(args):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    free = previous.check_resources()
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free project disk required")
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, validation, evaluation = load_corpus(tokenizer, args.cache_dir)
    if calibration.token_sha256 != extended.CALIBRATION_SHA256:
        raise ValueError("pinned train calibration token hash changed")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float32).to("cpu").eval()
    model.requires_grad_(False)
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    original_nonexperts = full.nonexpert_accounting(model, originals)
    original_serialized = full.serialize_nonexperts(model, originals)
    original_snapshot = previous.nonexpert_snapshot(model, originals)
    raw_experts = vector.raw_expert_accounting(originals)
    original_full_payload = previous.complete_payload(model, originals, None, original_nonexperts["weight_storage_bytes"],
                                                      raw_experts["expert_payload_bytes_independent"])
    prompt = validation[0][:, :32]
    teacher = healing.teacher_logits(model, validation)
    report = {
        "schema": 1, "scope": "exploratory whole-model Hessian feedback comparison at matched weight rates",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "evaluation": evaluation,
                 "position_definition": "partition index and token offset within its own row stream"},
        "settings": {"modes": {name: mode_settings(name) for name in args.modes}, "threads": THREADS,
                     "warmup": WARMUP, "repeats": REPEATS, "calibration_cap": wiki.CAP,
                     "reservoir_seed": 1701, "timing_prompt_tokens": prompt.numel()},
        "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__, "free_ram_at_start_bytes": free},
        "original_nonexperts": {**original_nonexperts, "serialized_weight_files_bytes": original_serialized,
                                "content_sha256": original_snapshot[1]},
        "raw_experts": raw_experts, "original_full_model_payload_bytes": original_full_payload,
        "original_full_model_weight_files_bytes": original_serialized + raw_experts["expert_serialized_bytes"],
        "selected_variants": args.modes, "configs": {}, "fit_diagnostics": {}, "matched_feedback_pairs": {}, "failures": [],
        "limitations": [
            "Official validation offsets (1541,1669) per partition, 1024 English WikiText targets; no test access in this study.",
            "All compressed variants share the same packed nonexpert objects/content; calibration captured after their installation.",
            "Alternation diagnostics measure regularized train activation reconstruction only; per-expert initialization feedback gate statistics are not retained.",
            "Whole-model payload is unique stored weights; serialized sum excludes runtime buffers and an executable archive manifest.",
            "RSS observations include original experts, teacher and calibration buffers; transient peaks can be missed.",
            "Timing is CPU reference, true cached decode excluding initial prefill, no fused-kernel inference claim.",
        ],
    }

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module
        model.eval()

    def measure(name, compacts, nonexperts, serialized, snapshot, fit_seconds, rss_samples):
        previous.verify_nonexperts(model, originals, nonexperts, snapshot)
        if compacts is None or name == "identity_custom":
            expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
        else:
            expert = vector.encoded_accounting(compacts, raw_experts["original_elements"])
        payload = previous.complete_payload(model, originals, compacts, nonexperts["weight_storage_bytes"],
                                            expert["expert_payload_bytes_independent"])
        quality = base.compute_quality(teacher, teacher, validation) if name == "fp32" else wiki.stream_quality(
            model, teacher, validation, identity=name == "identity_custom")
        previous.validate_quality(name, quality)
        timing = activation.measure_speed(model, prompt, WARMUP, REPEATS)
        if issues := vector.timing_issues(timing, REPEATS):
            for issue in issues:
                print(f"{name} timing: {issue}", file=sys.stderr, flush=True)
                timing[issue.split(":", 1)[0]] = {"error": "timing validation failed; details in terminal"}
            report["failures"].append(f"{name}: timing validation failed")
        rss_samples.append(base.rss_bytes())
        previous.verify_nonexperts(model, originals, nonexperts, snapshot)
        report["configs"][name] = {
            **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "nonexpert_serialized_weight_files_bytes": serialized, "nonexpert_content_sha256": snapshot[1],
            "full_model_payload_bytes": payload, "full_model_weight_files_bytes": serialized + expert["expert_serialized_bytes"],
            "compression_ratio_vs_fp32_full_model": original_full_payload / payload,
            "expert_fit_seconds": fit_seconds,
            "max_sampled_combined_rss_bytes": max((value for value in rss_samples if value is not None), default=None),
            "quality_vs_fp32_teacher": quality, "timing": timing,
        }
        record_matched_pairs(report)
        activation._write_report(args.out, report)
        print(name, "PPL", quality["perplexity"], "full payload bytes", payload, "fit_seconds", round(fit_seconds, 2), flush=True)

    try:
        measure("fp32", None, original_nonexperts, original_serialized, original_snapshot, 0.0, [base.rss_bytes()])
        started = time.perf_counter()
        identity = [previous.build_variant("identity_custom", original) for original in originals]
        fit_seconds = time.perf_counter() - started
        swap(identity)
        measure("identity_custom", identity, original_nonexperts, original_serialized, original_snapshot,
                fit_seconds, [base.rss_bytes()])
        swap(originals)
        del identity
        gc.collect()
        started = time.perf_counter()
        report["nonexpert_policy"] = full.pack_nonexperts(model)
        report["nonexpert_pack_seconds"] = time.perf_counter() - started
        if any(slot.experts is not original for slot, original in zip(slots, originals, strict=True)):
            raise RuntimeError("nonexpert policy replaced an expert module")
        packed_nonexperts = full.nonexpert_accounting(model, originals)
        packed_serialized = full.serialize_nonexperts(model, originals)
        packed_snapshot = previous.nonexpert_snapshot(model, originals)
        report["fixed_nonexperts"] = {**packed_nonexperts, "serialized_weight_files_bytes": packed_serialized,
                                      "content_sha256": packed_snapshot[1]}
        measure("nonexpert_int4_experts_fp32", None, packed_nonexperts, packed_serialized, packed_snapshot,
                0.0, [base.rss_bytes()])
        started = time.perf_counter()
        captures = activation.capture_model(model.model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
        report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
        report["calibration_coverage"].update(forward_scope="transformer backbone after packing nonexperts, without output head",
                                              capture_seconds=time.perf_counter() - started,
                                              nonexpert_content_sha256=packed_snapshot[1])
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        activation._write_report(args.out, report)
        for name in args.modes[3:]:
            swap(originals)
            gc.collect()
            if (available := base.free_ram_bytes()) is None or available < 3 * 2**30:
                raise RuntimeError("host memory pressure; refusing another variant")
            previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
            compacts, bank_records = [], []
            rss_samples = [base.rss_bytes()]
            fit_seconds = 0.0
            try:
                for layer, (original, capture) in enumerate(zip(originals, captures, strict=True)):
                    def checkpoint_bank(record, layer_index=layer):
                        bank_records.append({"layer": layer_index, **record})
                        report["fit_diagnostics"][name] = summarize_banks(bank_records, 2 * len(originals))
                        verify_initialization_parity(report)
                        activation._write_report(args.out, report)
                        print(name, "layer", layer_index, record["projection"], "fit_seconds",
                              round(record["fit_seconds"], 2), flush=True)

                    started = time.perf_counter()
                    compact, diagnostics = build_variant(name, original, capture, on_bank=checkpoint_bank)
                    fit_seconds += (sum(record["fit_seconds"] for record in diagnostics)
                                    if diagnostics else time.perf_counter() - started)
                    compacts.append(compact)
                    rss_samples.append(base.rss_bytes())
                swap(compacts)
                measure(name, compacts, packed_nonexperts, packed_serialized, packed_snapshot, fit_seconds, rss_samples)
            except Exception as exc:
                record_failure(report, name, exc)
                activation._write_report(args.out, report)
                if name in REQUIRED_MODES:
                    return 1
            finally:
                swap(originals)
                compacts.clear()
                compact = None
                gc.collect()
    except Exception as exc:
        record_failure(report, "benchmark", exc)
    finally:
        swap(originals)
        activation._write_report(args.out, report)
    print(json.dumps({"out": args.out.name, "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_feedback_full_weight_cpu.json")
    parser.add_argument("--modes", type=select_modes, default=list(CORE_MODES), help="fixed variant names; required controls included automatically")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Feedback full-weight benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
