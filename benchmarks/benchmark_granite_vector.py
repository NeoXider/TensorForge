"""Offline Granite BF16 selected-layer model evaluation of vector codecs.

Use the verified Granite 3.0 1B-a400m instruct checkpoint, official cached
WikiText train/validation and the native Granite expert-routing adapter. No
model or dataset download is available from this benchmark.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_granite as granite
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_wikitext as wiki
from benchmarks import granite_adapter as adapter
from tensorforge.embedding import unique_storage_nbytes

ROOT = Path(__file__).resolve().parents[1]
LAYER_OPTIONS = {"0": (0,), "0,6,12,18": (0, 6, 12, 18), "all": tuple(range(24))}
REQUIRED_MODES = ("original", "identity_custom", "expert_int4")
CORE_MODES = (*REQUIRED_MODES, "vq1x4", "hybrid_base_first_vq1x4")
MODES = (*CORE_MODES, "vq1x8", "hybrid_base_first_vq1x8", "act_vq1x4",
         "act_hybrid_base_first_vq1x4", "act_hybrid_base_first_vq1x8")
TRAIN_PARTITIONS = 8
TRAIN_WINDOW = 128
VALIDATION_PARTITIONS = 4
VALIDATION_TARGETS = 32
VALIDATION_WINDOWS = 2
CAP = 128
SEED = 1701
WARMUP = 1
REPEATS = 3


def parse_layers(value: str) -> tuple[int, ...]:
    if value not in LAYER_OPTIONS:
        raise argparse.ArgumentTypeError("layers must be exactly 0, 0,6,12,18 or all")
    return LAYER_OPTIONS[value]


def select_modes(value: str) -> list[str]:
    names = value.split(",")
    if any(name not in MODES for name in names) or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("modes must be distinct known comma-separated names")
    selected = set(names) | set(REQUIRED_MODES)
    selected.update(ordinary for active, ordinary in vector.ACTIVATION_PAIRS.items() if active in selected)
    return [name for name in MODES if name in selected]


def mode_settings(name: str) -> dict:
    if name == "original":
        return {"kind": "original", "dtype": "bfloat16"}
    return vector.mode_settings(name)


def _corpus_metadata(windows, positions, rows, partitions, split):
    metadata = healing._window_metadata(windows, positions, split)
    metadata["row_partition_bounds"] = [(part * len(rows) // partitions, (part + 1) * len(rows) // partitions)
                                        for part in range(partitions)]
    metadata["prediction_targets"] = 0 if split == "train" else sum(window.numel() - 1 for window in windows)
    return metadata


def select_corpus(train_rows, validation_rows, tokenizer):
    # Each partition has its own row-tokenized stream. The train and validation
    # artifacts are different official splits; the TinyMoE tokenizer is unused.
    train_groups = extended._partition_windows(train_rows, tokenizer, TRAIN_PARTITIONS, 0,
                                               TRAIN_WINDOW, TRAIN_WINDOW, 1)
    validation_groups = extended._partition_windows(validation_rows, tokenizer, VALIDATION_PARTITIONS, 0,
                                                    VALIDATION_TARGETS + 1, VALIDATION_TARGETS, VALIDATION_WINDOWS)
    train = [window for group in train_groups for window in group]
    validation = [window for group in validation_groups for window in group]
    train_meta = _corpus_metadata(train, [(part, 0) for part in range(TRAIN_PARTITIONS)],
                                  train_rows, TRAIN_PARTITIONS, "train")
    validation_meta = _corpus_metadata(validation, [(part, window * VALIDATION_TARGETS)
                                                    for part in range(VALIDATION_PARTITIONS)
                                                    for window in range(VALIDATION_WINDOWS)],
                                       validation_rows, VALIDATION_PARTITIONS, "validation")
    if train_meta["input_tokens"] != 1024 or validation_meta["prediction_targets"] != 256:
        raise ValueError("unexpected fixed Granite corpus token counts")
    return train, validation, train_meta, validation_meta


def load_corpus(tokenizer, cache_dir):
    return select_corpus(extended._read_rows("train", cache_dir),
                         extended._read_rows("validation", cache_dir), tokenizer)


class GraniteLayerCapture(activation.LayerCapture):
    """Reuse bounded reservoirs with the native Granite flattened routing order."""

    @torch.no_grad()
    def hook(self, module, args):
        hidden, indices, route_weights = args
        weights = adapter.extract_granite_experts(module)
        count = weights.num_experts
        if (count != len(self.reservoirs) or hidden.ndim != 2 or hidden.shape[1] != weights.hidden_size
                or indices.ndim != 2 or indices.shape[0] != hidden.shape[0] or indices.shape != route_weights.shape
                or indices.dtype != torch.long or hidden.device.type != "cpu" or indices.device.type != "cpu"
                or route_weights.device.type != "cpu" or hidden.dtype != weights.gate_up.dtype):
            raise ValueError("unexpected Granite calibration dispatch shape, dtype or device")
        if indices.numel() and (indices.min() < 0 or indices.max() > count):
            raise ValueError("Granite calibration route outside bank or padding sentinel")
        for expert in indices.unique(sorted=True).tolist():
            if expert == count:
                continue
            # The native Granite expert module consumes slot-major token order.
            _slot, token = torch.where(indices.T == expert)
            inputs = hidden[token]
            gate, up = F.linear(inputs, weights.gate_up[expert]).chunk(2, dim=-1)
            intermediate = module.act_fn(gate) * up
            self.reservoirs[expert].add(inputs, intermediate)


@torch.no_grad()
def capture_selected(model, originals, indices, inputs):
    captures = [GraniteLayerCapture(adapter.extract_granite_experts(module).num_experts, CAP, SEED + 1009 * index)
                for index, module in zip(indices, originals, strict=True)]
    handles = []
    try:
        for module, capture in zip(originals, captures, strict=True):
            handles.append(module.register_forward_pre_hook(capture.hook))
        for ids in inputs:
            model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return captures


def build_variant(name, original, capture=None):
    if name in ("identity_custom", "expert_int4"):
        return adapter.build_granite_compact(original, "identity" if name == "identity_custom" else "int4",
                                             "cpu", quant_group_size=wiki.QGROUP)
    if name not in MODES or name == "original":
        raise ValueError("invalid Granite compact mode")
    mode = vector.MODES[name]
    weights = adapter.extract_granite_experts(original)
    projections = (weights.gate_up, weights.down)
    kwargs = dict(vector.VQ_COMMON, block_size=mode.block_size, stages=mode.stages)
    fitter = vector._vector_fitter(mode)
    if mode.kind == "vq":
        encoded = [fitter(projection, **kwargs) for projection in projections]
    else:
        if capture is None:
            raise ValueError("activation-sensitive or hybrid Granite codec requires train-only capture")
        kwargs.update(ridge=vector.RIDGE)
        if mode.kind in ("hybrid", "act_hybrid"):
            kwargs.update(rank=vector.RANK, group_size=wiki.GROUP_SIZE, order=mode.order,
                          quant_group_size=wiki.QGROUP, orthonormalize=True)
        encoded = [fitter(projection, calibration=samples, **kwargs)
                   for projection, samples in zip(projections, capture.inputs(), strict=True)]
    return adapter.build_granite_encoded(original, *encoded, device="cpu")


def _expert_tensors(originals):
    return [tensor for original in originals for tensor in
            (original.gate_up_proj, original.down_proj)]


def model_accounting(model, originals, selected):
    all_tensors = _expert_tensors(originals)
    chosen = _expert_tensors([originals[index] for index in selected])
    total = unique_storage_nbytes(model.parameters())
    expert = unique_storage_nbytes(all_tensors)
    selected_bytes = unique_storage_nbytes(chosen)
    if (selected_bytes > expert or expert > total or not selected_bytes
            or any(tensor.dtype != torch.bfloat16 for tensor in all_tensors)
            or selected_bytes != sum(tensor.numel() * tensor.element_size() for tensor in chosen)):
        raise ValueError("unexpected Granite source expert byte accounting")
    return {"original_model_payload_bytes": total, "original_expert_payload_bytes": expert,
            "selected_raw_expert_bytes": selected_bytes, "unselected_raw_expert_bytes": expert - selected_bytes,
            "unchanged_nonexpert_bytes": total - expert,
            "selected_original_elements": sum(tensor.numel() for tensor in chosen),
            "accounting_scope": "unique underlying weight storage; tied weights counted once"}


def serialize_raw_selected(originals) -> int:
    total = 0
    for original in originals:
        # One temporary bank at a time bounds disk use even for all 24 layers.
        with tempfile.TemporaryDirectory(prefix="tensorforge-granite-raw-") as temp:
            path = Path(temp) / "expert.safetensors"
            save_file({"gate_up": original.gate_up_proj.detach().cpu().contiguous(),
                       "down": original.down_proj.detach().cpu().contiguous()}, str(path))
            total += path.stat().st_size
    return total


def encoded_accounting(compacts, original_elements):
    objects = [obj for compact in compacts for obj in compact.storage_objects]
    payload = unique_storage_nbytes(tensor for obj in objects for tensor in vector._codec_tensors(obj))
    reported = sum(obj.nbytes for obj in objects)
    if not payload or payload != reported or reported != sum(compact.nbytes for compact in compacts):
        raise RuntimeError("Granite compact payload disagrees with backing tensor storage")
    serialized, method = base.serialized_bytes(objects)
    if serialized is None or serialized < payload:
        raise RuntimeError(f"Granite selected expert serialization failed: {method}")
    result = {"selected_expert_payload_bytes": payload, "selected_expert_codec_bytes": reported,
              "selected_expert_serialized_bytes": serialized, "selected_expert_serialization_method": method,
              "selected_expert_effective_bpw": 8 * payload / original_elements}
    if all(hasattr(obj, "base") and hasattr(obj, "correction") for obj in objects):
        result["selected_vq_payload_bytes"] = sum(obj.base.nbytes for obj in objects)
        result["selected_correction_payload_bytes"] = sum(obj.correction.nbytes for obj in objects)
        if result["selected_vq_payload_bytes"] + result["selected_correction_payload_bytes"] != payload:
            raise RuntimeError("Granite hybrid component payload mismatch")
    return result


def _raw_entry(accounting):
    payload = accounting["selected_raw_expert_bytes"]
    return {"selected_expert_payload_bytes": payload, "selected_expert_codec_bytes": payload,
            "selected_expert_serialized_bytes": accounting["selected_raw_serialized_bytes"],
            "selected_expert_serialization_method": "separate raw BF16 expert banks",
            "selected_expert_effective_bpw": 8 * payload / accounting["selected_original_elements"]}


def add_full_accounting(entry, accounting):
    other = accounting["unselected_raw_expert_bytes"] + accounting["unchanged_nonexpert_bytes"]
    full = entry["selected_expert_payload_bytes"] + other
    return dict(entry, unselected_raw_expert_bytes=accounting["unselected_raw_expert_bytes"],
                unchanged_nonexpert_bytes=accounting["unchanged_nonexpert_bytes"], full_model_payload_bytes=full,
                raw_other_plus_serialized_selected_bytes=other + entry["selected_expert_serialized_bytes"],
                selected_compression_ratio=accounting["selected_raw_expert_bytes"] / entry["selected_expert_payload_bytes"],
                full_model_compression_ratio=accounting["original_model_payload_bytes"] / full)


def matched_pairs(report):
    pairs = report["matched_activation_pairs"]
    configs = report["configs"]
    keys = ("selected_expert_payload_bytes", "selected_expert_serialized_bytes",
            "full_model_payload_bytes", "raw_other_plus_serialized_selected_bytes")
    for activated, baseline in vector.ACTIVATION_PAIRS.items():
        if activated in pairs or activated not in configs or baseline not in configs:
            continue
        ordinary, active = configs[baseline], configs[activated]
        matched = all(ordinary[key] == active[key] for key in keys)
        q1, q2 = ordinary["quality_vs_bf16_teacher"], active["quality_vs_bf16_teacher"]
        pairs[activated] = {"baseline": baseline, "matched_payload_and_serialized_bytes": matched,
                            "baseline_bytes": {key: ordinary[key] for key in keys},
                            "activation_bytes": {key: active[key] for key in keys},
                            "activation_minus_baseline_quality": {key: q2[key] - q1[key] for key in
                                ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")}}
        if not matched:
            report["failures"].append(f"{activated}: actual bytes differ from {baseline}")


def record_failure(report, phase, error):
    # The local terminal carries full diagnostics. Published reports carry the
    # phase and exception type; arbitrary exception text can contain local paths.
    report["failures"].append(f"{phase}: {type(error).__name__}")
    print(f"{phase}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)


def measure_variant(name, model, teacher, validation, prompt, accounting, compacts,
                    fit_seconds, rss_samples, report, args):
    raw = name in ("original", "identity_custom")
    entry = _raw_entry(accounting) if raw else encoded_accounting(compacts, accounting["selected_original_elements"])
    entry = add_full_accounting(entry, accounting)
    if name == "original":
        quality = base.compute_quality(teacher, teacher, validation)
    else:
        quality = wiki.stream_quality(model, teacher, validation, identity=name == "identity_custom")
    if quality["n_tokens"] != 256 or not final._quality_finite(quality):
        raise RuntimeError("Granite evaluation must score 256 finite targets")
    if name == "identity_custom" and (quality["max_abs_logit_difference"] > 0.125 or quality["kl_teacher_mean"] > 1e-4):
        raise RuntimeError("Granite BF16 identity adapter failed")
    timing = activation.measure_speed(model, prompt, WARMUP, REPEATS)
    if issues := vector.timing_issues(timing, REPEATS):
        for issue in issues:
            print(f"{name} timing: {issue}", file=sys.stderr, flush=True)
        for issue in issues:
            phase = issue.split(":", 1)[0]
            timing[phase] = {"error": "timing validation failed; details in local terminal"}
        report["failures"].append(f"{name}: timing validation failed")
    rss_samples.append(base.rss_bytes())
    entry.update(expert_fit_seconds=fit_seconds, quality_vs_bf16_teacher=quality, timing=timing,
                 max_sampled_combined_rss_bytes=max((value for value in rss_samples if value is not None), default=None))
    report["configs"][name] = entry
    matched_pairs(report)
    activation._write_report(args.out, report)
    print(name, "PPL", quality["perplexity"], "selected expert bytes", entry["selected_expert_payload_bytes"],
          "fit_seconds", round(fit_seconds, 2), flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    granite.check_load_resources(args, torch)
    if shutil.disk_usage(tempfile.gettempdir()).free < 5 * 2**30:
        raise RuntimeError("Granite selected-bank serialization requires 5 GiB free temporary disk")
    cache = granite.get_cache_dir()
    snapshot = cache / f"models--{granite.MODEL_ID.replace('/', '--')}" / "snapshots" / granite.PINNED_REVISION
    verified = granite.verify_snapshot(snapshot, cache)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    train, validation, train_metadata, validation_metadata = load_corpus(tokenizer, args.cache_dir)
    model = granite.load_original(snapshot, torch.device("cpu"), torch.bfloat16)
    model.requires_grad_(False)
    slots = adapter.granite_expert_slots(model)
    all_originals = [slot.experts for slot in slots]
    if len(slots) != 24:
        raise ValueError("unexpected Granite layer count")
    indices = args.layers
    selected_slots = [slots[index] for index in indices]
    originals = [all_originals[index] for index in indices]
    routers = [slot.router for slot in selected_slots]
    router_weights = [router.weight.detach().clone() for router in routers]
    accounting = model_accounting(model, all_originals, indices)
    accounting["selected_raw_serialized_bytes"] = serialize_raw_selected(originals)
    prompt = validation[0][:, :32]
    teacher = healing.teacher_logits(model, validation)
    report = {
        "schema": 1, "scope": "Granite BF16 selected-layer exploratory model comparison",
        "model": {"id": granite.MODEL_ID, "revision": granite.PINNED_REVISION, "verified_checkpoint_bytes": verified},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": train_metadata, "evaluation": validation_metadata,
                 "position_definition": "partition index and offset in its independent Granite-tokenized row stream"},
        "settings": {"selected_layers": list(indices), "modes": {name: mode_settings(name) for name in args.modes},
                     "calibration_cap": CAP, "reservoir_seed": SEED, "threads": args.threads,
                     "warmup": WARMUP, "repeats": REPEATS, "timing_prompt_tokens": prompt.numel()},
        "environment": {"device": "cpu", "dtype": "bfloat16", "torch": torch.__version__},
        "model_byte_accounting": accounting,
        "selected_variants": args.modes, "configs": {}, "matched_activation_pairs": {}, "failures": [],
        "limitations": [
            "Official train and validation only; 256 English Wikipedia targets, no test split access in this experiment.",
            "Only explicitly selected expert layers are replaced; original BF16 parameters remain in all other layers.",
            "Selected serialized files are measured; adding raw untouched weight bytes is a size accounting sum, not a complete archive.",
            "RSS samples include retained original experts, teacher logits and selected calibration buffers; transient peaks can be missed.",
            "Three warm CPU reference timing observations use true cached decode with prefill excluded; no fused-kernel claim.",
        ],
    }

    def restore():
        for slot, original, router, weight in zip(selected_slots, originals, routers, router_weights, strict=True):
            slot.experts = original
            if slot.router is not router or not torch.equal(slot.router.weight, weight):
                raise RuntimeError("Granite router changed during expert replacement")

    try:
        measure_variant("original", model, teacher, validation, prompt, accounting, None,
                        0.0, [base.rss_bytes()], report, args)
        captures = None
        if any(name not in REQUIRED_MODES and vector.MODES[name].kind != "vq" for name in args.modes):
            started = time.perf_counter()
            captures = capture_selected(model, originals, indices, train)
            report["calibration_coverage"] = activation.coverage_summary(captures, CAP)
            report["calibration_coverage"]["capture_seconds"] = time.perf_counter() - started
            report["calibration_coverage"]["selected_layer_indices"] = list(indices)
            activation._write_report(args.out, report)
        for name in args.modes[1:]:
            restore()
            gc.collect()
            available = granite.available_ram_bytes()
            if available is None or available < 4 * 2**30:
                raise RuntimeError("Granite selected-layer comparison requires 4 GiB free RAM before each variant")
            compacts = []
            samples = [base.rss_bytes()]
            started = time.perf_counter()
            try:
                for index, original in enumerate(originals):
                    compact = build_variant(name, original, None if captures is None else captures[index])
                    compacts.append(compact)
                    samples.append(base.rss_bytes())
                fit_seconds = time.perf_counter() - started
                for slot, compact in zip(selected_slots, compacts, strict=True):
                    slot.experts = compact
                measure_variant(name, model, teacher, validation, prompt, accounting,
                                compacts, fit_seconds, samples, report, args)
            except Exception as error:
                record_failure(report, name, error)
                activation._write_report(args.out, report)
                if name in REQUIRED_MODES:
                    return 1
            finally:
                restore()
                compacts.clear()
                compact = None
                gc.collect()
    except Exception as error:
        record_failure(report, "benchmark", error)
        activation._write_report(args.out, report)
    finally:
        restore()
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--layers", type=parse_layers, default=LAYER_OPTIONS["0"])
    parser.add_argument("--modes", type=select_modes, default=list(CORE_MODES))
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_granite_vector_cpu.json")
    parser.set_defaults(dtype="bfloat16")
    args = parser.parse_args(argv)
    if not args.approve_load:
        parser.error("--approve-load required after operator resource check")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as error:
        print(f"Granite vector benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
