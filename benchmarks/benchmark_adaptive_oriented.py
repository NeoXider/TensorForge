"""Train-only model-sensitivity allocation of mixed-orientation expert rates.

Fit four projection codecs per layer once, share them across four candidate
combinations, score each one-layer substitution on train-only model probes,
and choose a complete plan under the exact uniform d8/d16 expert byte budget.
Independent fresh validation is used only after allocation is frozen.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from fractions import Fraction
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_feedback_full_weight as feedback
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_hybrid_healing as qat
from benchmarks import benchmark_oriented_full_weight as oriented
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_vector_full_weight as previous
from benchmarks import benchmark_wikitext as wiki
from tensorforge.embedding import unique_storage_nbytes
from tensorforge.rate_allocation import RateAllocation, RateOption, evaluate_allocation, select_rate_allocation

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = tuple(oriented.ORIENTED_MODES)
UNIFORM_MODE = "oriented_vq8_vq16"
TRAIN_PROBE_PARTITIONS = 8
TRAIN_PROBE_START = 2048
TRAIN_PROBE_WIDTH = 32
VALIDATION_PARTITIONS = 4
VALIDATION_START = 2569
VALIDATION_TARGETS = 128
VALIDATION_WINDOWS = 2
PAIR_SWAP_TRIALS = 8
THREADS = 2
WARMUP = 1
REPEATS = 3
STREAM_START_FREE_BYTES = int(3.5 * 2**30)
STREAM_PHASE_FREE_BYTES = 2 * 2**30
STREAM_POLL_INTERVAL = 1.0


def select_corpus(train_rows, validation_rows, tokenizer):
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    train_groups = extended._partition_windows(train_rows, tokenizer, TRAIN_PROBE_PARTITIONS, TRAIN_PROBE_START,
                                                TRAIN_PROBE_WIDTH, TRAIN_PROBE_WIDTH, 1)
    validation_groups = extended._partition_windows(validation_rows, tokenizer, VALIDATION_PARTITIONS, VALIDATION_START,
                                                     VALIDATION_TARGETS + 1, VALIDATION_TARGETS, VALIDATION_WINDOWS)
    probes = [window for group in train_groups for window in group]
    validation = [window for group in validation_groups for window in group]
    probe_meta = healing._window_metadata(probes, [(part, TRAIN_PROBE_START) for part in range(TRAIN_PROBE_PARTITIONS)], "train")
    evaluation = healing._window_metadata(validation, [(part, VALIDATION_START + window * VALIDATION_TARGETS)
                                                      for part in range(VALIDATION_PARTITIONS)
                                                      for window in range(VALIDATION_WINDOWS)], "validation")
    probe_meta["prediction_targets"] = sum(window.numel() - 1 for window in probes)
    evaluation["prediction_targets"] = sum(window.numel() - 1 for window in validation)
    evaluation["row_partition_bounds"] = [(part * len(validation_rows) // VALIDATION_PARTITIONS,
                                           (part + 1) * len(validation_rows) // VALIDATION_PARTITIONS)
                                          for part in range(VALIDATION_PARTITIONS)]
    if (calibration.input_tokens != 8192 or probe_meta["input_tokens"] != 256 or probe_meta["prediction_targets"] != 248
            or evaluation["prediction_targets"] != 1024):
        raise ValueError("unexpected fixed WikiText calibration/probe/validation counts")
    return calibration, probes, validation, probe_meta, evaluation


def load_corpus(tokenizer, cache_dir):
    return select_corpus(extended._read_rows("train", cache_dir),
                         extended._read_rows("validation", cache_dir), tokenizer)


def candidate_payload_bytes(compact):
    objects = vector.codec_objects(compact)
    actual = unique_storage_nbytes(tensor for obj in objects for tensor in vector._codec_tensors(obj))
    claimed = sum(obj.nbytes for obj in objects)
    if len(objects) != 2 or actual != claimed or actual <= 0:
        raise RuntimeError("candidate payload does not match independent expert storage")
    return actual


def fit_layer_candidates(original, capture, *, phase_guard=None):
    """Fit each projection/block-size bank only once and share across candidates."""
    from tensorforge.output_basis import fit_output_correction_streamed
    from tensorforge.quantized_correction import fit_quantized_correction
    from tensorforge.row_source import tensor_row_source

    if capture is None:
        raise ValueError("candidate fitting requires train-only paired activation captures")
    gate_samples, down_samples = capture.inputs()
    gate, down = original.gate_up_proj.detach(), original.down_proj.detach()
    common = dict(vector.VQ_COMMON, rank=vector.RANK, group_size=wiki.GROUP_SIZE,
                  quant_group_size=wiki.QGROUP, ridge=vector.RIDGE)
    gate_source = tensor_row_source(gate)
    gate_codecs, down_codecs, layouts = {}, {}, []
    for block in (16, 8):
        if phase_guard is not None:
            phase_guard(f"gate_up_d{block}_before")
        started = time.perf_counter()
        gate_codecs[block] = fit_output_correction_streamed(gate_source, calibration=gate_samples,
                                                           block_size=block, **common, **oriented.OUTPUT_OPTIONS)
        duration = time.perf_counter() - started
        if phase_guard is not None:
            phase_guard(f"gate_up_d{block}_after")
        layouts.append({**oriented.projection_record(gate_codecs[block], gate, orientation="output", block_size=block,
                                                      projection="gate_up"), "fit_seconds": duration})
    for block in (16, 8):
        if phase_guard is not None:
            phase_guard(f"down_d{block}_before")
        started = time.perf_counter()
        down_codecs[block] = fit_quantized_correction(down, calibration=down_samples, block_size=block,
                                                     order="base-first", orthonormalize=True, **common)
        duration = time.perf_counter() - started
        if phase_guard is not None:
            phase_guard(f"down_d{block}_after")
        layouts.append({**oriented.projection_record(down_codecs[block], down, orientation="input", block_size=block,
                                                      projection="down"), "fit_seconds": duration})
    candidates = {name: final._make_compact(gate_codecs[gate_block], down_codecs[down_block], original)
                  for name, (gate_block, down_block) in oriented.ORIENTED_MODES.items()}
    # Each candidate's physical bytes include exactly its chosen two banks,
    # independently counted despite the candidate objects sharing codecs.
    return candidates, layouts


def _shifted_target_count(inputs):
    if not inputs or any(ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2 for ids in inputs):
        raise ValueError("train probes must contain fixed single-batch multi-token inputs")
    return sum(ids.shape[1] - 1 for ids in inputs)


@torch.no_grad()
def probe_kl(model, inputs, teacher):
    count = _shifted_target_count(inputs)
    if len(inputs) != len(teacher):
        raise ValueError("train probe teacher windows differ from probe inputs")
    pieces = []
    for ids, target in zip(inputs, teacher, strict=True):
        logits = model(input_ids=ids, use_cache=False).logits.detach().cpu()
        if logits.shape != target.shape or not torch.isfinite(logits).all().item() or not torch.isfinite(target).all().item():
            raise RuntimeError("nonfinite or mismatched train probe logits")
        loss = healing.distillation_loss(logits, target)
        if not torch.isfinite(loss).item():
            raise RuntimeError("nonfinite train probe teacher KL")
        pieces.append(float(loss) * (ids.shape[1] - 1))
    score = math.fsum(pieces) / count
    if not math.isfinite(score):
        raise RuntimeError("nonfinite aggregate train probe KL")
    # Mathematical KL is nonnegative; match the project's existing treatment
    # of minute negative FP32 cancellation in the aggregate.
    return max(0.0, score)


def score_layer_candidate(model, slot, original, candidate, inputs, teacher):
    if slot.experts is not original:
        raise RuntimeError("single-layer sensitivity must start with original experts")
    slot.experts = candidate
    try:
        return probe_kl(model, inputs, teacher)
    finally:
        slot.experts = original


def _swap(slots, modules):
    for slot, module in zip(slots, modules, strict=True):
        slot.experts = module


def modules_for(all_candidates, allocation: RateAllocation):
    return [candidates[name] for candidates, name in zip(all_candidates, allocation.choices, strict=True)]


def score_complete_plan(model, slots, originals, modules, inputs, teacher):
    if any(slot.experts is not original for slot, original in zip(slots, originals, strict=True)):
        raise RuntimeError("joint sensitivity must start with original experts")
    try:
        _swap(slots, modules)
        return probe_kl(model, inputs, teacher)
    finally:
        _swap(slots, originals)


def pair_swap_trials(rows, allocation: RateAllocation, budget, limit=PAIR_SWAP_TRIALS, *, unit_budget=None):
    """Predeclare top feasible two-layer changes by additive score, bytes, lex order.

    This list is generated once around the additive optimum. No measured joint
    score or validation output determines which neighbors are tried.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("invalid pair trial count")
    reference = evaluate_allocation(rows, allocation.choices)
    if (reference.payload_bytes > budget or reference.payload_bytes != allocation.payload_bytes
            or reference.units != allocation.units or (unit_budget is not None and reference.units > unit_budget)):
        raise ValueError("pair trials require a feasible measured starting allocation")
    by_name = [{option.name: option for option in row} for row in rows]
    candidates = []
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            for first in rows[left]:
                if first.name == allocation.choices[left]:
                    continue
                for second in rows[right]:
                    if second.name == allocation.choices[right]:
                        continue
                    choices = list(allocation.choices)
                    choices[left], choices[right] = first.name, second.name
                    selected = [options[name] for options, name in zip(by_name, choices, strict=True)]
                    cost = sum(option.payload_bytes for option in selected)
                    units = sum(option.units for option in selected)
                    if cost > budget or (unit_budget is not None and units > unit_budget):
                        continue
                    score = sum((Fraction(option.score) for option in selected), Fraction(0))
                    candidates.append((score, cost, tuple(choices)))
    return [evaluate_allocation(rows, names) for _, _, names in sorted(candidates)[:limit]]


def d8_units(name):
    return sum(block_size == 8 for block_size in oriented.ORIENTED_MODES[name])


def nano_plan_estimate(choices):
    """Hypothetical Nano average across Tiny layers; keep exact byte arithmetic."""
    if not choices or any(name not in OPTIONS for name in choices):
        raise ValueError("Nano arithmetic requires declared oriented modes")
    source = oriented.nano_arithmetic()
    paired_sum = sum(source["estimates"][name]["paired_group_payload_bytes"] for name in choices)
    average = Fraction(paired_sum, len(choices))
    total = average * source["main_routed_groups"] + source["fixed_text_remainder_bytes"]
    uniform = source["estimates"][UNIFORM_MODE]["estimated_text_weight_bytes"]
    return {"scope": "hypothetical average Tiny layer-mode allocation applied across Nano routed groups; no Nano quality measurement",
            "d8_projection_units": sum(d8_units(name) for name in choices),
            "average_paired_group_payload_bytes": float(average),
            "estimated_text_weight_bytes": math.ceil(total), "exact_text_byte_numerator": total.numerator,
            "exact_text_byte_denominator": total.denominator, "estimated_decimal_gb": float(total) / 1e9,
            "uniform_estimated_text_weight_bytes": uniform, "within_uniform_nano_size_estimate": total <= uniform}


def expert_payload_sha256(compacts):
    """Canonical digest of all selected packed experts, including tensor bytes and codec metadata."""
    digest = hashlib.sha256()

    def header(value):
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)

    for layer, compact in enumerate(compacts):
        for projection, codec in zip(("gate_up", "down"), (compact.basis_gate, compact.basis_down), strict=True):
            header([layer, projection, type(codec).__name__, codec.order, list(codec.shape)])
            for component_name, component in (("base", codec.base), ("correction", codec.correction)):
                tensors, metadata = component.tensor_state()
                header([component_name, metadata])
                for name in sorted(tensors):
                    tensor = tensors[name].detach().cpu().contiguous()
                    header([name, str(tensor.dtype), list(tensor.shape)])
                    digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def allocation_receipt(allocation, modules, expert_budget, nonexperts, nonexpert_snapshot, joint_kl, selection_method, *, unit_budget):
    actual = unique_storage_nbytes(tensor for compact in modules for obj in vector.codec_objects(compact)
                                  for tensor in vector._codec_tensors(obj))
    units = sum(d8_units(name) for name in allocation.choices)
    if (len(modules) != len(allocation.choices) or actual != allocation.payload_bytes or actual > expert_budget
            or units != allocation.units or units > unit_budget):
        raise RuntimeError("selected allocation violates actual expert byte accounting, byte budget or target unit budget")
    return {"layer_modes": list(allocation.choices), "expert_budget_bytes": expert_budget,
            "d8_unit_budget": unit_budget, "selected_d8_units": units,
            "nano_arithmetic_estimate": nano_plan_estimate(allocation.choices),
            "selected_expert_payload_bytes": actual, "unused_expert_budget_bytes": expert_budget - actual,
            "full_model_payload_bytes": nonexperts["weight_storage_bytes"] + actual,
            "code_indices_sha256": qat.code_index_sha256(modules),
            "expert_payload_sha256": expert_payload_sha256(modules),
            "nonexpert_content_sha256": nonexpert_snapshot[1], "selected_score": allocation.score,
            "joint_train_probe_kl": joint_kl, "selection_method": selection_method}


class StreamedAdaptiveMonitor:
    """Bounded resource checks for the explicit low-memory execution path."""

    def __init__(self):
        self.observations = []
        self.last = None

    def sample(self, phase, *, starting=False, force=True):
        now = time.monotonic()
        if not force and self.last is not None and now - self.last < STREAM_POLL_INTERVAL:
            return
        self.last = now
        free, rss = base.free_ram_bytes(), base.rss_bytes()
        self.observations.append((phase, free, rss))
        threshold = STREAM_START_FREE_BYTES if starting else STREAM_PHASE_FREE_BYTES
        if free is None or free < threshold:
            raise RuntimeError(f"streamed adaptive requires {threshold / 2**30:g} GiB free host RAM at {phase}")
        if starting and shutil.disk_usage(tempfile.gettempdir()).free < 2 * 2**30:
            raise RuntimeError("at least 2 GiB free temporary disk required")
        return free

    def summary(self):
        free = [amount for _, amount, _ in self.observations if amount is not None]
        rss = [amount for _, _, amount in self.observations if amount is not None]
        return {"samples": len(self.observations), "min_sampled_free_ram_bytes": min(free, default=None),
                "max_sampled_combined_rss_bytes": max(rss, default=None)}


def guarded_inputs(inputs, monitor, phase):
    for ids in inputs:
        monitor.sample(phase, force=False)
        yield ids


class GuardedTeacherTargets(Sequence):
    """Index-bounded, periodically resource-checked view of cached validation logits."""

    def __init__(self, targets, monitor):
        self.targets = targets
        self.monitor = monitor

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError("validation teacher requires an indexed target")
        index = index + len(self) if index < 0 else index
        if not 0 <= index < len(self):
            raise IndexError("validation teacher index outside fixed windows")
        self.monitor.sample("validation_target_read")
        return self.targets[index]


def self_quality_indexed(teacher, inputs):
    """Score the original teacher itself, loading only one target window at a time."""
    if len(teacher) != len(inputs) or not inputs:
        raise ValueError("teacher and validation input counts differ")
    weighted = {"nll": 0.0, "kl_teacher_mean": 0.0, "top1_teacher_agreement": 0.0}
    count = 0
    for index, ids in enumerate(inputs):
        target = teacher[index]
        piece = base.compute_quality([target], [target], [ids])
        for key in weighted:
            weighted[key] += piece[key] * piece["n_tokens"]
        count += piece["n_tokens"]
        del target
    result = {key: value / count for key, value in weighted.items()}
    result.update(n_tokens=count, perplexity=math.exp(result["nll"]) if result["nll"] < 700 else None)
    return result


def capture_one_layer(backbone, original, global_layer, windows, monitor=None):
    """Use exactly the original all-layer capture's private seed for this layer."""
    phase = f"capture_layer_{global_layer}"
    if monitor is not None:
        monitor.sample(phase + "_before")
    started = time.perf_counter()
    inputs = windows if monitor is None else guarded_inputs(windows, monitor, phase)
    captures = activation.capture_model(backbone, [original], inputs, cap=wiki.CAP, seed=1701 + 1009 * global_layer)
    if len(captures) != 1:
        raise RuntimeError("streamed capture must retain exactly one original layer")
    duration = time.perf_counter() - started
    if monitor is not None:
        monitor.sample(phase + "_after")
    return captures[0], duration


def cumulative_streamed_coverage(layer_summaries):
    # Reuse the same aggregation formula using records, without retaining any
    # activation reservoirs from a completed layer.
    recorded = [SimpleNamespace(summary=lambda item=record: item) for record in layer_summaries]
    result = activation.coverage_summary(recorded, wiki.CAP)
    result["total_sequential_capture_payload_bytes"] = result["capture_payload_bytes"]
    result["max_resident_capture_payload_bytes"] = max((item["bytes"] for item in layer_summaries), default=0)
    result["max_calibration_layers_resident"] = 1
    result["capture_passes"] = len(layer_summaries)
    return result


def _check_variant_resources(monitor=None, phase="variant"):
    if monitor is not None:
        return monitor.sample(phase)
    if (available := base.free_ram_bytes()) is None or available < 3 * 2**30:
        raise RuntimeError("host memory pressure; refusing another candidate measurement")
    return available


def _plan_record(allocation):
    return {"layer_modes": list(allocation.choices), "expert_payload_bytes": allocation.payload_bytes,
            "additive_train_score": allocation.score, "d8_projection_units": allocation.units}


def selected_fit_seconds(fit_layouts, allocation):
    """Sum measured construction time of the two selected banks per layer."""
    if len(fit_layouts) != len(allocation.choices):
        raise ValueError("fit records and selected allocation layer counts differ")
    durations = []
    for layer, (item, name) in enumerate(zip(fit_layouts, allocation.choices, strict=True)):
        if item["layer"] != layer:
            raise ValueError("fit records are not in layer order")
        gate, down = oriented.ORIENTED_MODES[name]
        for projection, block in (("gate_up", gate), ("down", down)):
            matches = [record["fit_seconds"] for record in item["projection_fits"]
                       if record["projection"] == projection and record["block_size"] == block]
            if len(matches) != 1:
                raise ValueError("missing or duplicate selected projection fit timing")
            durations.extend(matches)
    return math.fsum(durations)


def _completed(report):
    required = {"fp32", "identity_custom", "nonexpert_int4_experts_fp32", "full_int4", "uniform_oriented_vq8_vq16", "adaptive_oriented"}
    if report.get("joint_refinement", {}).get("changed_allocation"):
        required.add("adaptive_additive")
    if report["failures"] or not required.issubset(report["configs"]) or "selected_allocation" not in report:
        return False
    receipt, selected = report["selected_allocation"], report["configs"]["adaptive_oriented"]
    uniform = report["configs"]["uniform_oriented_vq8_vq16"]
    return (len(receipt["layer_modes"]) == 10 and all(name in OPTIONS for name in receipt["layer_modes"])
            and receipt["expert_budget_bytes"] == uniform["expert_payload_bytes_independent"]
            and receipt["expert_budget_bytes"] >= receipt["selected_expert_payload_bytes"]
            and receipt["d8_unit_budget"] == 10 and receipt["selected_d8_units"] <= receipt["d8_unit_budget"]
            and receipt["nano_arithmetic_estimate"]["within_uniform_nano_size_estimate"]
            and receipt["selected_expert_payload_bytes"] == selected["expert_payload_bytes_independent"]
            and receipt["full_model_payload_bytes"] == selected["full_model_payload_bytes"]
            and receipt["code_indices_sha256"] == selected["code_indices_sha256"]
            and ("expert_payload_sha256" not in receipt or receipt["expert_payload_sha256"] == selected.get("expert_payload_sha256"))
            and receipt["nonexpert_content_sha256"] == selected["nonexpert_content_sha256"] == uniform["nonexpert_content_sha256"])


def run(args):
    with ExitStack() as validation_storage:
        return _run(args, validation_storage)


def _run(args, validation_storage):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    monitor = StreamedAdaptiveMonitor() if args.streamed else None
    free = monitor.sample("startup", starting=True) if monitor is not None else previous.check_resources()
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free project disk required")
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, probes, validation, probe_meta, evaluation = load_corpus(tokenizer, args.cache_dir)
    if calibration.token_sha256 != extended.CALIBRATION_SHA256:
        raise ValueError("pinned train calibration token hash changed")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float32).to("cpu").eval()
    model.requires_grad_(False)
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    if len(originals) != 10:
        raise RuntimeError("unexpected TinyMoE layer count")
    original_nonexperts = full.nonexpert_accounting(model, originals)
    original_serialized = full.serialize_nonexperts(model, originals)
    original_snapshot = previous.nonexpert_snapshot(model, originals)
    raw_experts = vector.raw_expert_accounting(originals)
    original_payload = previous.complete_payload(model, originals, None, original_nonexperts["weight_storage_bytes"],
                                                 raw_experts["expert_payload_bytes_independent"])
    prompt = validation[0][:, :32]
    validation_teacher_metadata = None
    if monitor is None:
        teacher_validation = healing.teacher_logits(model, validation)
    else:
        monitor.sample("validation_teacher_capture_before")
        started = time.perf_counter()
        cached = validation_storage.enter_context(qat.stream_teacher_updates(
            model, guarded_inputs(validation, monitor, "validation_teacher_capture"),
        ))
        validation_teacher_metadata = cached.metadata()
        validation_teacher_metadata.pop("training_target_file_io_included_in_timing", None)
        validation_teacher_metadata.update(scope="original FP32 validation teacher", capture_seconds=time.perf_counter() - started,
                                           validation_quality_reads_cache=True, measured_inference_timing_reads_cache=False)
        teacher_validation = GuardedTeacherTargets(cached, monitor)
        monitor.sample("validation_teacher_capture_after")
    report = {
        "schema": 1, "scope": "exploratory train-only model-sensitivity adaptive orientation allocation",
        "completed": False, "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "sensitivity_probes": probe_meta,
                 "evaluation": evaluation, "position_definition": "partition index and token offset within its own row stream"},
        "settings": {"candidate_modes": {name: oriented.mode_settings(name) for name in OPTIONS}, "uniform_mode": UNIFORM_MODE,
                     "pair_swap_trials": PAIR_SWAP_TRIALS, "d8_unit_budget_policy": "at most uniform mix's D8 projection count",
                     "threads": THREADS, "warmup": WARMUP, "repeats": REPEATS,
                     "calibration_cap": wiki.CAP, "reservoir_seed": 1701, "timing_prompt_tokens": prompt.numel(),
                     "sensitivity_teacher": "packed nonexperts and original FP32 experts; one modified layer per score"},
        "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__, "free_ram_at_start_bytes": free},
        "original_nonexperts": {**original_nonexperts, "serialized_weight_files_bytes": original_serialized,
                                "content_sha256": original_snapshot[1]},
        "raw_experts": raw_experts, "original_full_model_payload_bytes": original_payload,
        "original_full_model_weight_files_bytes": original_serialized + raw_experts["expert_serialized_bytes"],
        "fit_layouts": [], "layer_sensitivity": [], "configs": {}, "failures": [],
        "limitations": [
            "Model-level single-layer train KL is an additive allocation proxy; fixed joint pair-swap trials account for a subset of interactions.",
            "Allocation uses the actual TinyMoE byte ceiling and the uniform D8 projection count cap; analogous Nano average-rate size is arithmetic only.",
            "Calibration, sensitivity probes and selection use train-only data; fresh official validation (2569,2697) and no test access in this study.",
            "All compressed variants share the same packed nonexpert objects/content; whole-model byte comparisons independently count storage.",
            "Serialized totals sum separate measured weight files, with no executable archive manifest, optimizer or runtime buffers.",
            "Sampled RSS includes original experts, all candidate codecs, teacher logits and activation reservoirs; transient peaks can be missed.",
            "Eager CPU true cached decode excludes initial prefill; no downstream reasoning or specialized-kernel inference claim.",
        ],
    }

    if monitor is not None:
        report["settings"].update(streamed=True, streamed_start_free_bytes=STREAM_START_FREE_BYTES,
                                  streamed_phase_free_bytes=STREAM_PHASE_FREE_BYTES, calibration_layers_resident=1,
                                  validation_teacher_storage=validation_teacher_metadata)
        report["limitations"][5] = (
            "Streamed RSS samples include original experts, all candidate codecs, one calibration layer, cached validation targets loaded individually, "
            "resident train probe teacher and conversion scratch; transient peaks can be missed."
        )
        report["streamed_resource_samples"] = monitor.summary()

    def publish():
        if monitor is not None:
            report["streamed_resource_samples"] = monitor.summary()
        activation._write_report(args.out, report)

    def swap(modules):
        _swap(slots, modules)
        model.eval()

    def measure(name, compacts, nonexperts, serialized, weight_snapshot, fit_seconds, rss_samples):
        if monitor is not None:
            monitor.sample(f"measure_{name}_before")
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        if compacts is None or name == "identity_custom":
            expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
        else:
            expert = vector.encoded_accounting(compacts, raw_experts["original_elements"])
        payload = previous.complete_payload(model, originals, compacts, nonexperts["weight_storage_bytes"],
                                            expert["expert_payload_bytes_independent"])
        if name == "fp32":
            quality = (self_quality_indexed(teacher_validation, validation) if monitor is not None else
                       base.compute_quality(teacher_validation, teacher_validation, validation))
        else:
            quality = wiki.stream_quality(model, teacher_validation, validation, identity=name == "identity_custom")
        previous.validate_quality(name, quality)
        if monitor is not None:
            monitor.sample(f"measure_{name}_before_timing")
        timing = activation.measure_speed(model, prompt, WARMUP, REPEATS)
        if monitor is not None:
            monitor.sample(f"measure_{name}_after_timing")
        if issues := vector.timing_issues(timing, REPEATS):
            for issue in issues:
                print(f"{name} timing: {issue}", file=sys.stderr, flush=True)
                timing[issue.split(":", 1)[0]] = {"error": "timing validation failed; details in terminal"}
            report["failures"].append(f"{name}: timing validation failed")
        rss_samples.append(base.rss_bytes())
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        entry = {
            **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "nonexpert_serialized_weight_files_bytes": serialized, "nonexpert_content_sha256": weight_snapshot[1],
            "full_model_payload_bytes": payload, "full_model_weight_files_bytes": serialized + expert["expert_serialized_bytes"],
            "compression_ratio_vs_fp32_full_model": original_payload / payload,
            "expert_fit_seconds": fit_seconds,
            "max_sampled_combined_rss_bytes": max((value for value in rss_samples if value is not None), default=None),
            "quality_vs_fp32_teacher": quality, "timing": timing,
        }
        report["configs"][name] = entry
        publish()
        print(name, "PPL", quality["perplexity"], "full payload bytes", payload, flush=True)
        return entry

    try:
        measure("fp32", None, original_nonexperts, original_serialized, original_snapshot, 0.0, [base.rss_bytes()])
        started = time.perf_counter()
        identity = [previous.build_variant("identity_custom", original) for original in originals]
        swap(identity)
        measure("identity_custom", identity, original_nonexperts, original_serialized, original_snapshot,
                time.perf_counter() - started, [base.rss_bytes()])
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
        measure("nonexpert_int4_experts_fp32", None, packed_nonexperts, packed_serialized, packed_snapshot, 0.0, [base.rss_bytes()])
        _check_variant_resources(monitor, "full_int4_before")
        started = time.perf_counter()
        int4 = [previous.build_variant("full_int4", original) for original in originals]
        swap(int4)
        measure("full_int4", int4, packed_nonexperts, packed_serialized, packed_snapshot,
                time.perf_counter() - started, [base.rss_bytes()])
        swap(originals)
        del int4
        gc.collect()
        _check_variant_resources(monitor, "capture_before")
        captures = None
        layer_capture_summaries = []
        capture_seconds = 0.0
        if monitor is None:
            started = time.perf_counter()
            captures = activation.capture_model(model.model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
            report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
            report["calibration_coverage"].update(capture_seconds=time.perf_counter() - started,
                                                  forward_scope="packed nonexpert transformer backbone, no output head",
                                                  nonexpert_content_sha256=packed_snapshot[1])
        else:
            monitor.sample("probe_teacher_before")
        teacher_probes = healing.teacher_logits(model, probes)
        if monitor is not None:
            monitor.sample("probe_teacher_after")
        report["packed_teacher_self_probe_kl"] = probe_kl(model, probes, teacher_probes)
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        publish()
        candidates_by_layer, rows = [], []
        fit_seconds = 0.0
        sensitivity_seconds = 0.0
        allocation_rss_samples = [base.rss_bytes()]
        for layer, (slot, original) in enumerate(zip(slots, originals, strict=True)):
            _check_variant_resources(monitor, f"layer_{layer}_before")
            if monitor is None:
                capture = captures[layer]
                guard = None
            else:
                if any(owner.experts is not source for owner, source in zip(slots, originals, strict=True)):
                    raise RuntimeError("streamed layer capture requires all original experts installed")
                capture, duration = capture_one_layer(model.model, original, layer, calibration.windows, monitor)
                capture_seconds += duration
                layer_capture_summaries.append(capture.summary())
                report["calibration_coverage"] = cumulative_streamed_coverage(layer_capture_summaries)
                report["calibration_coverage"].update(capture_seconds=capture_seconds,
                    forward_scope="packed nonexpert backbone, one original layer capture per pass, no output head",
                    layer_seed_policy="1701 + 1009 * global layer index", nonexpert_content_sha256=packed_snapshot[1])
                publish()
                def guard(phase, index=layer):
                    return monitor.sample(f"layer_{index}_{phase}")
            candidates, layouts = fit_layer_candidates(original, capture, phase_guard=guard)
            if monitor is not None:
                del capture
                gc.collect()
                monitor.sample(f"layer_{layer}_capture_released")
            fit_seconds += sum(layout["fit_seconds"] for layout in layouts)
            candidates_by_layer.append(candidates)
            report["fit_layouts"].append({"layer": layer, "projection_fits": layouts})
            allocation_rss_samples.append(base.rss_bytes())
            row, records = [], []
            report["layer_sensitivity"].append({"layer": layer, "candidates": records})
            for name in OPTIONS:
                _check_variant_resources(monitor, f"layer_{layer}_{name}_probe_before")
                started = time.perf_counter()
                score = score_layer_candidate(model, slot, original, candidates[name], probes, teacher_probes)
                duration = time.perf_counter() - started
                if monitor is not None:
                    monitor.sample(f"layer_{layer}_{name}_probe_after")
                sensitivity_seconds += duration
                payload = candidate_payload_bytes(candidates[name])
                units = d8_units(name)
                row.append(RateOption(name, payload, score, units=units))
                records.append({"mode": name, "expert_payload_bytes": payload, "train_probe_kl": score, "d8_projection_units": units,
                                "probe_seconds": duration})
                report["allocation_progress"] = {"fit_seconds": fit_seconds, "sensitivity_seconds": sensitivity_seconds}
                publish()
                print("sensitivity layer", layer, name, "KL", score, "bytes", payload, flush=True)
            rows.append(row)
            allocation_rss_samples.append(base.rss_bytes())
        del captures
        gc.collect()
        if monitor is not None:
            monitor.sample("after_all_layer_sensitivity")
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        uniform = evaluate_allocation(rows, [UNIFORM_MODE] * len(rows))
        budget, unit_budget = uniform.payload_bytes, uniform.units
        started = time.perf_counter()
        unconstrained = select_rate_allocation(rows, budget)
        additive = select_rate_allocation(rows, budget, unit_budget=unit_budget)
        neighbors = pair_swap_trials(rows, additive, budget, unit_budget=unit_budget)
        selection_seconds = time.perf_counter() - started
        report["unconstrained_additive_allocation"] = {**_plan_record(unconstrained), "diagnostic_only": True,
                                                        "nano_arithmetic_estimate": nano_plan_estimate(unconstrained.choices)}
        report["additive_allocation"] = {**_plan_record(additive), "frontier_sizes": list(additive.frontier_sizes),
                                         "expert_budget_bytes": budget, "d8_unit_budget": unit_budget,
                                         "nano_arithmetic_estimate": nano_plan_estimate(additive.choices),
                                         "selection_seconds": selection_seconds}
        trials = []
        report["joint_refinement"] = {"method": "fixed top feasible two-layer changes by additive score, bytes, lexicographic choices",
                                      "trial_limit": PAIR_SWAP_TRIALS, "d8_unit_budget": unit_budget, "trials": trials}
        plans = [additive, *neighbors]
        scores = []
        joint_seconds = 0.0
        for index, allocation in enumerate(plans):
            _check_variant_resources(monitor, f"joint_trial_{index}_before")
            started = time.perf_counter()
            score = score_complete_plan(model, slots, originals, modules_for(candidates_by_layer, allocation), probes, teacher_probes)
            duration = time.perf_counter() - started
            if monitor is not None:
                monitor.sample(f"joint_trial_{index}_after")
            joint_seconds += duration
            scores.append(score)
            trials.append({**_plan_record(allocation), "trial_index": index, "joint_train_probe_kl": score,
                           "probe_seconds": duration})
            allocation_rss_samples.append(base.rss_bytes())
            publish()
            print("joint trial", index, "KL", score, "expert bytes", allocation.payload_bytes, flush=True)
        chosen_index = min(range(len(plans)), key=lambda index: (scores[index], plans[index].payload_bytes, plans[index].choices))
        selected = plans[chosen_index]
        changed = selected.choices != additive.choices
        report["joint_refinement"].update(changed_allocation=changed, selected_trial_index=chosen_index,
                                           original_joint_train_probe_kl=scores[0], selected_joint_train_probe_kl=scores[chosen_index],
                                           total_joint_probe_seconds=joint_seconds)
        selected_modules = modules_for(candidates_by_layer, selected)
        report["selected_allocation"] = allocation_receipt(selected, selected_modules, budget, packed_nonexperts, packed_snapshot,
                                                            scores[chosen_index], "exact dual-budget Pareto DP plus fixed joint train KL trials",
                                                            unit_budget=unit_budget)
        report["allocation_timing"] = {"unique_projection_fits": sum(len(item["projection_fits"]) for item in report["fit_layouts"]),
                                       "candidate_sensitivity_probes": sum(len(row) for row in rows),
                                       "fit_seconds": fit_seconds, "sensitivity_seconds": sensitivity_seconds,
                                       "selection_seconds": selection_seconds, "joint_probe_seconds": joint_seconds,
                                       "max_sampled_combined_rss_bytes": max((value for value in allocation_rss_samples if value is not None), default=None)}
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        publish()
        del teacher_probes
        gc.collect()
        # Allocation and any joint refinement are now frozen, before accessing
        # validation for these complete mixed-rate candidate models.
        evaluations = [("uniform_oriented_vq8_vq16", uniform)]
        if changed:
            evaluations.append(("adaptive_additive", additive))
        evaluations.append(("adaptive_oriented", selected))
        for name, allocation in evaluations:
            _check_variant_resources(monitor, f"{name}_before")
            compacts = modules_for(candidates_by_layer, allocation)
            swap(compacts)
            try:
                chosen_fit_seconds = selected_fit_seconds(report["fit_layouts"], allocation)
                entry = measure(name, compacts, packed_nonexperts, packed_serialized, packed_snapshot, chosen_fit_seconds, [base.rss_bytes()])
                if entry["expert_payload_bytes_independent"] != allocation.payload_bytes:
                    raise RuntimeError("complete measured expert bytes differ from selected layer-byte sum")
                entry["code_indices_sha256"] = qat.code_index_sha256(compacts)
                entry["expert_payload_sha256"] = expert_payload_sha256(compacts)
                entry["selected_d8_units"] = allocation.units
                publish()
            finally:
                swap(originals)
        report["uniform_vs_adaptive"] = {
            "expert_budget_bytes": budget, "d8_unit_budget": unit_budget, "selected_d8_units": selected.units,
            "uniform_nano_arithmetic_estimate": nano_plan_estimate(uniform.choices),
            "adaptive_nano_arithmetic_estimate": nano_plan_estimate(selected.choices),
            "uniform_full_model_payload_bytes": report["configs"]["uniform_oriented_vq8_vq16"]["full_model_payload_bytes"],
            "adaptive_full_model_payload_bytes": report["configs"]["adaptive_oriented"]["full_model_payload_bytes"],
            "adaptive_minus_uniform_quality": {key: report["configs"]["adaptive_oriented"]["quality_vs_fp32_teacher"][key]
                                              - report["configs"]["uniform_oriented_vq8_vq16"]["quality_vs_fp32_teacher"][key]
                                              for key in ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")},
        }
        report["completed"] = _completed(report)
        if not report["completed"] and not report["failures"]:
            report["failures"].append("completed allocation receipt or required measurements failed validation")
    except Exception as exc:
        feedback.record_failure(report, "adaptive benchmark", exc)
    finally:
        swap(originals)
        publish()
    print(json.dumps({"out": args.out.name, "completed": report["completed"], "failures": report["failures"]}), flush=True)
    return 0 if report["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streamed", action="store_true", help="capture one calibration layer at a time and cache validation teacher targets to disk")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_adaptive_oriented_cpu.json")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Adaptive oriented benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
