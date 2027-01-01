"""Offline TinyMoE comparison of complete model weight payloads on CPU.

All compact variants share one installed INT4 nonexpert policy. Hybrid
correction factors use train activations collected in that deployed domain.
Only new validation offsets are evaluated; the test artifact is never read.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_wikitext as wiki
from tensorforge.embedding import unique_storage_nbytes


ROOT = Path(__file__).resolve().parents[1]
VALIDATION_START = 1284
VALIDATION_PARTITIONS = 4
VALIDATION_TARGETS = 128
WINDOWS_PER_PARTITION = 2
D16_MODE = "nonexpert_int4_hybrid_base_first_vq1x16"
MODE_SOURCE = {
    "full_int4": "expert_int4",
    "nonexpert_int4_vq1x4": "vq1x4",
    "nonexpert_int4_hybrid_base_first_vq1x8": "hybrid_base_first_vq1x8",
    "nonexpert_int4_hybrid_base_first_vq1x4": "hybrid_base_first_vq1x4",
}
MODES = ("fp32", "identity_custom", "nonexpert_int4_experts_fp32", *MODE_SOURCE, D16_MODE)


def select_corpus(train_rows, validation_rows, tokenizer):
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    groups = extended._partition_windows(validation_rows, tokenizer, VALIDATION_PARTITIONS, VALIDATION_START,
                                         VALIDATION_TARGETS + 1, VALIDATION_TARGETS, WINDOWS_PER_PARTITION)
    validation = [window for group in groups for window in group]
    positions = [(part, VALIDATION_START + i * VALIDATION_TARGETS)
                 for part in range(VALIDATION_PARTITIONS) for i in range(WINDOWS_PER_PARTITION)]
    metadata = healing._window_metadata(validation, positions, "validation")
    metadata["prediction_targets"] = sum(window.numel() - 1 for window in validation)
    metadata["row_partition_bounds"] = [(part * len(validation_rows) // VALIDATION_PARTITIONS,
                                         (part + 1) * len(validation_rows) // VALIDATION_PARTITIONS)
                                        for part in range(VALIDATION_PARTITIONS)]
    if calibration.input_tokens != 8192 or metadata["prediction_targets"] != 1024:
        raise ValueError("unexpected fixed calibration or validation token counts")
    return calibration, validation, metadata


def load_corpus(tokenizer, cache_dir):
    return select_corpus(extended._read_rows("train", cache_dir), extended._read_rows("validation", cache_dir), tokenizer)


def mode_settings(name):
    if name in ("fp32", "identity_custom", "nonexpert_int4_experts_fp32"):
        result = {"kind": "identity" if name == "identity_custom" else "original"}
    elif name == D16_MODE:
        result = vector.mode_settings("hybrid_base_first_vq1x8")
        result.update(block_size=16, ideal_index_bits_per_weight=0.5)
    else:
        result = vector.mode_settings(MODE_SOURCE[name])
    result["nonexpert_policy"] = "original_fp32" if name in ("fp32", "identity_custom") else "fixed_packed_int4"
    if result.get("kind") == "hybrid":
        result["calibration"] = "official train only, after packing nonexperts"
    return result


def build_variant(name, original, capture=None):
    if name == "identity_custom":
        return vector.build_variant("identity_custom", original)
    if name in MODE_SOURCE:
        return vector.build_variant(MODE_SOURCE[name], original, capture)
    if name != D16_MODE:
        raise ValueError("mode does not replace the expert bank")
    if capture is None:
        raise ValueError("d16 hybrid requires train-only calibration")
    from tensorforge.quantized_correction import fit_quantized_correction

    matrices = (original.gate_up_proj.detach(), original.down_proj.detach())
    kwargs = dict(vector.VQ_COMMON, block_size=16, stages=1, order="base-first", rank=vector.RANK,
                  group_size=wiki.GROUP_SIZE, quant_group_size=wiki.QGROUP, ridge=vector.RIDGE, orthonormalize=True)
    encoded = [fit_quantized_correction(matrix, calibration=samples, **kwargs)
               for matrix, samples in zip(matrices, capture.inputs(), strict=True)]
    if any(tuple(item.shape) != tuple(matrix.shape) for item, matrix in zip(encoded, matrices, strict=True)):
        raise RuntimeError("d16 hybrid changed the expert bank shape")
    return final._make_compact(*encoded, original)


def nonexpert_snapshot(model, originals):
    """Check actual retained nonexpert objects and exact weight bytes across variants.

    Object identities are internal only; the report includes a content digest.
    """
    raw, tables = full._nonexpert_state(model, originals)
    records = [(f"raw:{name}", value) for name, value in sorted(raw.items())]
    records.extend((f"table:{i}:{name}", value) for i, table in enumerate(tables)
                   for name, value in table.named_buffers())
    digest = hashlib.sha256()
    identities = []
    for name, tensor in records:
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(data))
        identities.append((name, id(tensor), full._weight_key(tensor)))
    return (tuple(id(table) for table in tables), tuple(identities)), digest.hexdigest()


def verify_nonexperts(model, originals, expected_accounting, expected_snapshot):
    if full.nonexpert_accounting(model, originals) != expected_accounting:
        raise RuntimeError("nonexpert weight accounting changed between variants")
    if nonexpert_snapshot(model, originals) != expected_snapshot:
        raise RuntimeError("nonexpert weight objects or content changed between variants")


def _expert_tensors(originals, compacts):
    if compacts is None:
        return [p for original in originals for p in original.parameters()]
    if all(compact.mode == "identity" for compact in compacts):
        return [t for compact in compacts for t in (compact.gate_up, compact.down)]
    return [tensor for compact in compacts for obj in vector.codec_objects(compact)
            for tensor in vector._codec_tensors(obj)]


def complete_payload(model, originals, compacts, nonexpert_bytes, expert_bytes):
    """Independently count backing storage across both parts of the full model."""
    raw, tables = full._nonexpert_state(model, originals)
    tensors = [*raw.values(), *(t for table in tables for t in table.buffers()), *_expert_tensors(originals, compacts)]
    actual = unique_storage_nbytes(tensors)
    if actual != nonexpert_bytes + expert_bytes:
        raise RuntimeError("independent full-model unique storage differs from the component counts")
    return actual


def validate_quality(name, quality):
    if quality["n_tokens"] != 1024 or not final._quality_finite(quality):
        raise RuntimeError("quality did not score all fixed validation targets")
    if name == "identity_custom":
        difference = quality.get("max_abs_logit_difference", float("inf"))
        if not math.isfinite(difference) or difference > 1e-4 or quality["kl_teacher_mean"] > 1e-4:
            raise RuntimeError("routing identity control failed")


def check_resources():
    free = base.free_ram_bytes()
    if free is None or free < 5 * 2**30:
        raise RuntimeError("at least 5 GiB free host RAM required")
    if shutil.disk_usage(tempfile.gettempdir()).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free temporary disk required")
    return free


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    free = check_resources()
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, validation, evaluation = load_corpus(tokenizer, args.cache_dir)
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
    original_nonexperts = full.nonexpert_accounting(model, originals)
    original_nonexpert_serialized = full.serialize_nonexperts(model, originals)
    original_snapshot = nonexpert_snapshot(model, originals)
    raw_experts = vector.raw_expert_accounting(originals)
    baseline_payload = complete_payload(model, originals, None, original_nonexperts["weight_storage_bytes"],
                                        raw_experts["expert_payload_bytes_independent"])
    prompt = validation[0][:, :32]
    teacher = healing.teacher_logits(model, validation)
    report = {
        "schema": 1, "scope": "exploratory complete-weight CPU evaluation on new validation offsets",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "evaluation": evaluation,
                 "position_definition": "row partition index and token offset within its own stream"},
        "settings": {"modes": {name: mode_settings(name) for name in MODES}, "threads": 2, "warmup": 1, "repeats": 3,
                     "calibration_cap": wiki.CAP, "reservoir_seed": 1701, "timing_prompt_tokens": prompt.numel()},
        "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__, "free_ram_at_start_bytes": free},
        "original_nonexperts": {**original_nonexperts, "serialized_weight_files_bytes": original_nonexpert_serialized,
                                "content_sha256": original_snapshot[1]},
        "raw_experts": raw_experts, "original_full_model_payload_bytes": baseline_payload,
        "original_full_model_weight_files_bytes": original_nonexpert_serialized + raw_experts["expert_serialized_bytes"],
        "selected_variants": list(MODES), "configs": {}, "failures": [],
        "limitations": [
            "New official validation offsets (1284 and 1412) in each partition; English Wikipedia exploratory metrics, no test split access.",
            "All compressed variants hold one identical packed INT4 nonexpert policy, with raw routers, norms, biases and small tensors retained.",
            "Hybrid factors use the official train activation reservoir captured after installing packed nonexperts. No validation data fits factors.",
            "Full-model bytes count unique resident weight storage and measured separate safetensors weight files; runtime buffers, KV cache and model manifest are excluded.",
            "RSS samples include original experts, teacher logits and calibration reservoirs; they are not deployment peak memory.",
            "CPU reference operators and selected-expert decoding, with no fused kernels or optimized GGUF runtime.",
        ],
    }

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module
        model.eval()

    def measure(name, compacts, nonexperts, serialized, expected_snapshot, fit_seconds, rss_samples):
        verify_nonexperts(model, originals, nonexperts, expected_snapshot)
        if compacts is None or name == "identity_custom":
            expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
        else:
            expert = vector.encoded_accounting(compacts, raw_experts["original_elements"])
        payload = complete_payload(model, originals, compacts, nonexperts["weight_storage_bytes"],
                                   expert["expert_payload_bytes_independent"])
        quality = base.compute_quality(teacher, teacher, validation) if name == "fp32" else wiki.stream_quality(
            model, teacher, validation, identity=name == "identity_custom")
        validate_quality(name, quality)
        timing = activation.measure_speed(model, prompt, 1, 3)
        rss_samples.append(base.rss_bytes())
        verify_nonexperts(model, originals, nonexperts, expected_snapshot)
        entry = {
            **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "nonexpert_serialized_weight_files_bytes": serialized, "nonexpert_content_sha256": expected_snapshot[1],
            "full_model_payload_bytes": payload, "full_model_weight_files_bytes": serialized + expert["expert_serialized_bytes"],
            "compression_ratio_vs_fp32_full_model": baseline_payload / payload,
            "expert_fit_seconds": fit_seconds, "max_sampled_combined_rss_bytes": max((v for v in rss_samples if v is not None), default=None),
            "quality_vs_fp32_teacher": quality, "timing": timing,
        }
        report["configs"][name] = entry
        report["failures"].extend(f"{name} timing: {issue}" for issue in vector.timing_issues(timing, 3))
        activation._write_report(args.out, report)
        print(name, "PPL", quality["perplexity"], "full payload bytes", payload, flush=True)

    try:
        measure("fp32", None, original_nonexperts, original_nonexpert_serialized, original_snapshot, 0.0, [base.rss_bytes()])
        start = time.perf_counter()
        identity = [build_variant("identity_custom", o) for o in originals]
        fit_seconds = time.perf_counter() - start
        swap(identity)
        measure("identity_custom", identity, original_nonexperts, original_nonexpert_serialized, original_snapshot,
                fit_seconds, [base.rss_bytes()])
        swap(originals)
        del identity
        gc.collect()
        start = time.perf_counter()
        report["nonexpert_policy"] = full.pack_nonexperts(model)
        report["nonexpert_pack_seconds"] = time.perf_counter() - start
        if any(slot.experts is not original for slot, original in zip(slots, originals, strict=True)):
            raise RuntimeError("nonexpert policy replaced an expert module")
        packed_nonexperts = full.nonexpert_accounting(model, originals)
        packed_serialized = full.serialize_nonexperts(model, originals)
        packed_snapshot = nonexpert_snapshot(model, originals)
        report["fixed_nonexperts"] = {**packed_nonexperts, "serialized_weight_files_bytes": packed_serialized,
                                      "content_sha256": packed_snapshot[1]}
        measure("nonexpert_int4_experts_fp32", None, packed_nonexperts, packed_serialized, packed_snapshot,
                0.0, [base.rss_bytes()])
        start = time.perf_counter()
        captures = activation.capture_model(model.model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
        report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
        report["calibration_coverage"]["forward_scope"] = "transformer backbone without output head"
        report["calibration_coverage"]["capture_seconds"] = time.perf_counter() - start
        report["calibration_coverage"]["nonexpert_content_sha256"] = packed_snapshot[1]
        verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        activation._write_report(args.out, report)
        for name in MODES[3:]:
            swap(originals)
            gc.collect()
            if (available := base.free_ram_bytes()) is None or available < 3 * 2**30:
                raise RuntimeError("host memory pressure; refusing another variant")
            verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
            compacts = []
            rss_samples = [base.rss_bytes()]
            start = time.perf_counter()
            try:
                for original, capture in zip(originals, captures, strict=True):
                    compacts.append(build_variant(name, original, capture))
                    rss_samples.append(base.rss_bytes())
                fit_seconds = time.perf_counter() - start
                swap(compacts)
                measure(name, compacts, packed_nonexperts, packed_serialized, packed_snapshot, fit_seconds, rss_samples)
            except Exception as exc:
                report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
                activation._write_report(args.out, report)
                print(report["failures"][-1], file=sys.stderr, flush=True)
                if name == "full_int4":
                    return 1
            finally:
                swap(originals)
                compacts.clear()
                gc.collect()
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
        print(report["failures"][-1], file=sys.stderr, flush=True)
    finally:
        swap(originals)
        activation._write_report(args.out, report)
    print(json.dumps({"out": args.out.name, "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=wiki.DEFAULT_CACHE)
    parser.add_argument("--model-cache", type=Path, default=wiki.DEFAULT_MODEL_CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_vector_full_weight_cpu.json")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Vector full-weight benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
