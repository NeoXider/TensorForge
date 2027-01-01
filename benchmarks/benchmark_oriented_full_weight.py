"""Offline TinyMoE full-weight comparison with mixed expert basis orientation.

Every compressed mode shares one installed INT4 nonexpert backbone. Gate/up
uses output-side grouped factors, down uses the existing input-side factors,
and both use ordinary VQ bases and train-only calibrated residual fits.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_feedback_full_weight as feedback
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_vector_full_weight as previous
from benchmarks import benchmark_wikitext as wiki
from tensorforge.embedding import unique_storage_nbytes

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_START = 2055
VALIDATION_PARTITIONS = 4
VALIDATION_TARGETS = 128
WINDOWS_PER_PARTITION = 2
THREADS = 2
WARMUP = 1
REPEATS = 3
D16_MODE = previous.D16_MODE
REQUIRED_MODES = ("fp32", "identity_custom", "nonexpert_int4_experts_fp32", "full_int4", D16_MODE)
ORIENTED_MODES = {"oriented_vq16_vq16": (16, 16), "oriented_vq8_vq16": (8, 16),
                  "oriented_vq16_vq8": (16, 8), "oriented_vq8_vq8": (8, 8)}
MODES = (*REQUIRED_MODES, *ORIENTED_MODES)


@dataclass(frozen=True)
class OrientedRate:
    gate_block: int
    down_block: int
    scale_group_size: int
    stages: int


EXTREME_ORIENTED_MODES = {
    "oriented_vq32_sg256": OrientedRate(32, 32, 256, 1),
    "oriented_vq64x2_sg256": OrientedRate(64, 64, 256, 2),
    "oriented_vq64_sg256": OrientedRate(64, 64, 256, 1),
}
ALL_ORIENTED_MODES = (*ORIENTED_MODES, *EXTREME_ORIENTED_MODES)
AVAILABLE_MODES = (*REQUIRED_MODES, *ALL_ORIENTED_MODES)
OUTPUT_OPTIONS = {"oversample": 32, "power_iterations": 1, "row_chunk": 128}
NANO_GROUPS = 28 * 32
NANO_FIXED_TEXT_BYTES = 5_466_821_280


def select_modes(value: str) -> list[str]:
    names = value.split(",")
    if any(name not in AVAILABLE_MODES for name in names) or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("modes must be known, distinct comma-separated names")
    selected = set(names) | set(REQUIRED_MODES)
    return [name for name in AVAILABLE_MODES if name in selected]


def resolve_oriented_rate(name: str) -> OrientedRate:
    if name in ORIENTED_MODES:
        return OrientedRate(*ORIENTED_MODES[name], wiki.QGROUP, 1)
    return EXTREME_ORIENTED_MODES[name]


def mode_settings(name: str) -> dict:
    if name not in ALL_ORIENTED_MODES:
        return previous.mode_settings(name)
    rate = resolve_oriented_rate(name)
    result = previous.mode_settings(D16_MODE)
    # The inherited single block width/rate is replaced by per-bank settings.
    del result["block_size"], result["ideal_index_bits_per_weight"], result["orthonormalize"]
    result.update(kind="oriented_hybrid", gate_up_block_size=rate.gate_block, down_block_size=rate.down_block,
                  gate_up_index_bits_per_weight=8 * rate.stages / rate.gate_block,
                  down_index_bits_per_weight=8 * rate.stages / rate.down_block,
                  gate_up_correction_orientation="output", down_correction_orientation="input",
                  gate_up_output_sketch=OUTPUT_OPTIONS, down_orthonormalize=True,
                  calibration="official train only, after packing nonexperts",
                  gate_up_calibration_objective="normalized per-expert input covariance plus ridge in output subspace")
    if name in EXTREME_ORIENTED_MODES:
        result.update(scale_group_size=rate.scale_group_size, stages=rate.stages, experimental_low_rate=True)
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


def _projected_nano_bank_bytes(shape, block_size, orientation):
    experts, out, inp = shape
    # One uint8 index per block, shared K256 FP16 dictionary, FP16 row-group scales.
    vq_bytes = experts * out * ((inp + block_size - 1) // block_size)
    vq_bytes += 2 * experts * out * ((inp + wiki.QGROUP - 1) // wiki.QGROUP) + 2 * 256 * block_size
    if orientation == "output":
        rank = min(vector.RANK, out, experts * inp)
        factors = activation.packed_matrix_bytes(out, rank, wiki.QGROUP)
        factors += experts * activation.packed_matrix_bytes(rank, inp, wiki.QGROUP)
    else:
        rank = min(vector.RANK, inp, experts * out)
        factors = activation.packed_matrix_bytes(rank, inp, wiki.QGROUP)
        factors += experts * activation.packed_matrix_bytes(out, rank, wiki.QGROUP)
    return vq_bytes + factors


def nano_arithmetic():
    """Independent format geometry estimate, never a full Nano conversion or quality result."""
    variants = {D16_MODE: (16, 16, "input"), **{name: (*blocks, "output") for name, blocks in ORIENTED_MODES.items()}}
    estimates = {}
    for name, (gate, down, orientation) in variants.items():
        w1 = _projected_nano_bank_bytes((16, 4096, 768), gate, orientation)
        w2 = _projected_nano_bank_bytes((16, 768, 4096), down, "input")
        estimates[name] = {"w1_payload_bytes": w1, "w2_payload_bytes": w2, "paired_group_payload_bytes": w1 + w2,
                           "estimated_text_weight_bytes": (w1 + w2) * NANO_GROUPS + NANO_FIXED_TEXT_BYTES}
    return {"scope": "Nano text-weight arithmetic from fixed group geometry; no actual model weights, quality or archive measured",
            "rank": vector.RANK, "experts_per_group": 16, "main_routed_groups": NANO_GROUPS,
            "fixed_text_remainder_bytes": NANO_FIXED_TEXT_BYTES, "estimates": estimates}


def projection_record(codec, matrix, *, orientation, block_size, projection, scale_group_size=wiki.QGROUP, stages=1):
    from tensorforge.output_basis import OutputQuantizedCorrection, OutputSharedBasis
    from tensorforge.quantized_correction import QuantizedCorrection
    from tensorforge.codec import SharedBasis

    codec_type, factor_type = ((OutputQuantizedCorrection, OutputSharedBasis) if orientation == "output"
                               else (QuantizedCorrection, SharedBasis))
    if not isinstance(codec, codec_type) or not isinstance(codec.correction, factor_type):
        raise RuntimeError("hybrid codec orientation or factor type mismatch")
    experts, out, inp = matrix.shape
    factors, vq = codec.correction, codec.base
    if (tuple(codec.shape) != tuple(matrix.shape) or codec.order != "base-first" or tuple(vq.shape) != tuple(matrix.shape)
            or vq.block_size != block_size or vq.scale_group_size != scale_group_size or vq.codebook_size != 256 or vq.stages != stages
            or tuple(factors.shape) != tuple(matrix.shape) or factors.rank != vector.RANK or factors.group_size != wiki.GROUP_SIZE
            or factors.quant_group_size != wiki.QGROUP or not factors.quantize):
        raise RuntimeError("hybrid codec changed projection geometry or fixed fitting settings")
    group_records = []
    for group_index, group in enumerate(factors.groups):
        first = group_index * wiki.GROUP_SIZE
        members = min(wiki.GROUP_SIZE, experts - first)
        actual_rank = min(vector.RANK, out, members * inp) if orientation == "output" else min(vector.RANK, inp, members * out)
        basis_shape, coefficient_shape = ((out, actual_rank), (actual_rank, inp)) if orientation == "output" else ((actual_rank, inp), (out, actual_rank))
        if (tuple(group.basis.shape) != basis_shape or len(group.coefficients) != members
                or any(tuple(item.shape) != coefficient_shape for item in group.coefficients)
                or factors.ranks[group_index] != actual_rank):
            raise RuntimeError("hybrid factor dimensions, ranks or expert grouping changed")
        group_records.append({"expert_ids": list(range(first, first + members)), "rank": actual_rank,
                              "basis_shape": list(basis_shape), "coefficient_shape": list(coefficient_shape)})
    if sum(len(group["expert_ids"]) for group in group_records) != experts:
        raise RuntimeError("hybrid factor layout lost expert IDs")
    payload = unique_storage_nbytes(vector._codec_tensors(codec))
    if payload != codec.nbytes or payload != vq.nbytes + factors.nbytes:
        raise RuntimeError("hybrid per-projection payload differs from backing tensor storage")
    record = {"projection": projection, "orientation": orientation, "shape": list(matrix.shape), "block_size": block_size,
              "expert_ids": list(range(experts)), "ranks": list(factors.ranks), "groups": group_records,
              "expert_payload_bytes": payload, "vq_payload_bytes": vq.nbytes, "correction_payload_bytes": factors.nbytes}
    if scale_group_size != wiki.QGROUP or stages != 1:
        record.update(scale_group_size=scale_group_size, stages=stages, ideal_index_bits_per_weight=8 * stages / block_size)
    return record


def build_variant(name, original, capture=None):
    if name not in ALL_ORIENTED_MODES:
        compact = previous.build_variant(name, original, capture)
        if name != D16_MODE:
            return compact, []
        records = [projection_record(codec, matrix, orientation="input", block_size=16, projection=projection)
                   for projection, matrix, codec in (("gate_up", original.gate_up_proj, compact.basis_gate),
                                                      ("down", original.down_proj, compact.basis_down))]
        return compact, records
    if capture is None:
        raise ValueError("mixed orientation requires train-only paired activation captures")
    from tensorforge.output_basis import fit_output_correction_streamed
    from tensorforge.quantized_correction import fit_quantized_correction
    from tensorforge.row_source import tensor_row_source

    rate = resolve_oriented_rate(name)
    gate_samples, down_samples = capture.inputs()
    gate, down = original.gate_up_proj.detach(), original.down_proj.detach()
    common = dict(vector.VQ_COMMON, rank=vector.RANK, group_size=wiki.GROUP_SIZE,
                  quant_group_size=wiki.QGROUP, ridge=vector.RIDGE, scale_group_size=rate.scale_group_size, stages=rate.stages)
    gate_codec = fit_output_correction_streamed(tensor_row_source(gate), calibration=gate_samples,
                                                 block_size=rate.gate_block, **common, **OUTPUT_OPTIONS)
    down_codec = fit_quantized_correction(down, calibration=down_samples, block_size=rate.down_block,
                                           order="base-first", orthonormalize=True, **common)
    records = [projection_record(gate_codec, gate, orientation="output", block_size=rate.gate_block, projection="gate_up",
                                 scale_group_size=rate.scale_group_size, stages=rate.stages),
               projection_record(down_codec, down, orientation="input", block_size=rate.down_block, projection="down",
                                 scale_group_size=rate.scale_group_size, stages=rate.stages)]
    return final._make_compact(gate_codec, down_codec, original), records


def summarize_layouts(records, expected_banks):
    summaries = {}
    for projection in ("gate_up", "down"):
        selected = [record for record in records if record["projection"] == projection]
        summaries[projection] = {"banks": len(selected), "expert_payload_bytes": sum(item["expert_payload_bytes"] for item in selected),
                                 "vq_payload_bytes": sum(item["vq_payload_bytes"] for item in selected),
                                 "correction_payload_bytes": sum(item["correction_payload_bytes"] for item in selected)}
    return {"complete": len(records) == expected_banks, "expected_banks": expected_banks,
            "by_projection": summaries, "banks": list(records)}


def record_size_comparisons(report):
    baseline = report["configs"].get(D16_MODE)
    if baseline is None:
        return
    comparisons = report["size_comparisons_vs_input_vq16"]
    for name in ALL_ORIENTED_MODES:
        if name in comparisons or name not in report["configs"]:
            continue
        actual = report["configs"][name]
        keys = ("expert_payload_bytes_independent", "expert_serialized_bytes", "full_model_payload_bytes", "full_model_weight_files_bytes")
        baseline_bytes = {key: baseline[key] for key in keys}
        oriented_bytes = {key: actual[key] for key in keys}
        nonexpert_match = baseline["nonexpert_content_sha256"] == actual["nonexpert_content_sha256"]
        qb, qa = baseline["quality_vs_fp32_teacher"], actual["quality_vs_fp32_teacher"]
        comparisons[name] = {"matched_nonexpert_content": nonexpert_match,
                             "baseline_bytes": baseline_bytes, "oriented_bytes": oriented_bytes,
                             "oriented_minus_baseline_bytes": {key: actual[key] - baseline[key] for key in keys},
                             "oriented_full_payload_ratio": actual["full_model_payload_bytes"] / baseline["full_model_payload_bytes"],
                             "same_or_smaller_full_payload": actual["full_model_payload_bytes"] <= baseline["full_model_payload_bytes"],
                             "oriented_minus_baseline_quality": {key: qa[key] - qb[key] for key in
                                 ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")}}
        if not nonexpert_match:
            report["failures"].append(f"{name}: fixed nonexpert content differs from input VQ16 baseline")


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
        "schema": 1, "scope": "exploratory full-weight mixed orientation TinyMoE model validation",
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
        "selected_variants": args.modes, "configs": {}, "fit_layouts": {}, "size_comparisons_vs_input_vq16": {},
        "nano_arithmetic_estimates": nano_arithmetic(), "failures": [],
        "limitations": [
            "New official validation offsets (2055,2183) per partition, 1024 English WikiText targets; no test access in this study.",
            "Every compressed variant holds the same packed nonexpert objects/content and uses train activation captures from that backbone.",
            "Mixed output/input factors are stored at fixed requested rank 128; actual resident/file bytes differ with orientation and VQ rate.",
            "Whole-model payload is unique stored weights and separate serialized file sum, excluding model manifest and runtime buffers.",
            "RSS includes original experts, teacher and calibration buffers; transient peaks can be missed.",
            "CPU reference true cached decode excludes initial prefill; no optimized kernel or full Nano quality/speed claims.",
        ],
    }
    if any(name in EXTREME_ORIENTED_MODES for name in args.modes):
        report["limitations"].append("Experimental low-rate modes reuse orientation-validation offsets; no final test or Nano quality result.")

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module
        model.eval()

    def measure(name, compacts, nonexperts, serialized, weight_snapshot, fit_seconds, rss_samples):
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        if compacts is None or name == "identity_custom":
            expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
        else:
            expert = vector.encoded_accounting(compacts, raw_experts["original_elements"])
        if name in report["fit_layouts"]:
            layout = report["fit_layouts"][name]
            if not layout["complete"] or sum(item["expert_payload_bytes"] for item in layout["banks"]) != expert["expert_payload_bytes_independent"]:
                raise RuntimeError("per-projection orientation records disagree with total actual codec bytes")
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
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        report["configs"][name] = {
            **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "nonexpert_serialized_weight_files_bytes": serialized, "nonexpert_content_sha256": weight_snapshot[1],
            "full_model_payload_bytes": payload, "full_model_weight_files_bytes": serialized + expert["expert_serialized_bytes"],
            "compression_ratio_vs_fp32_full_model": original_full_payload / payload,
            "expert_fit_seconds": fit_seconds,
            "max_sampled_combined_rss_bytes": max((value for value in rss_samples if value is not None), default=None),
            "quality_vs_fp32_teacher": quality, "timing": timing,
        }
        record_size_comparisons(report)
        activation._write_report(args.out, report)
        print(name, "PPL", quality["perplexity"], "full payload bytes", payload, "fit_seconds", round(fit_seconds, 2), flush=True)

    try:
        measure("fp32", None, original_nonexperts, original_serialized, original_snapshot, 0.0, [base.rss_bytes()])
        started = time.perf_counter()
        identity = [previous.build_variant("identity_custom", original) for original in originals]
        fit_seconds = time.perf_counter() - started
        swap(identity)
        measure("identity_custom", identity, original_nonexperts, original_serialized, original_snapshot, fit_seconds, [base.rss_bytes()])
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
        report["calibration_coverage"].update(forward_scope="transformer backbone after packing nonexperts, no output head",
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
            compacts, layout_records = [], []
            rss_samples = [base.rss_bytes()]
            fit_seconds = 0.0
            try:
                for layer, (original, capture) in enumerate(zip(originals, captures, strict=True)):
                    started = time.perf_counter()
                    compact, layouts = build_variant(name, original, capture)
                    duration = time.perf_counter() - started
                    fit_seconds += duration
                    compacts.append(compact)
                    rss_samples.append(base.rss_bytes())
                    if layouts:
                        layout_records.extend({"layer": layer, **layout} for layout in layouts)
                        report["fit_layouts"][name] = summarize_layouts(layout_records, 2 * len(originals))
                        activation._write_report(args.out, report)
                        print(name, "layer", layer, "fit_seconds", round(duration, 2), flush=True)
                swap(compacts)
                measure(name, compacts, packed_nonexperts, packed_serialized, packed_snapshot, fit_seconds, rss_samples)
            except Exception as exc:
                feedback.record_failure(report, name, exc)
                activation._write_report(args.out, report)
                if name in REQUIRED_MODES:
                    return 1
            finally:
                swap(originals)
                compacts.clear()
                compact = None
                gc.collect()
    except Exception as exc:
        feedback.record_failure(report, "benchmark", exc)
    finally:
        swap(originals)
        activation._write_report(args.out, report)
    print(json.dumps({"out": args.out.name, "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_oriented_full_weight_cpu.json")
    parser.add_argument("--modes", type=select_modes, default=list(MODES), help="fixed variant names; required controls included automatically")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Oriented full-weight benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
