"""Fixed rank-128 QAT study on distinct cached WikiText train/validation spans.

Calibration preserves the earlier 8192 train tokens; optimizer windows use
the following 4096 tokens. Validation starts after the previously observed
validation span. The official test artifact is never accessed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_real as base
from benchmarks import benchmark_wikitext as wiki


ROOT = Path(__file__).resolve().parents[1]
RANK = 128
RIDGE = 0.01
LEARNING_RATE = 0.0001
TRAIN_PARTITIONS = 8
TRAIN_START = 1024
TRAIN_WINDOW = 32
UPDATES_PER_PARTITION = 16
VALIDATION_PARTITIONS = 4
VALIDATION_START = 513
VALIDATION_TARGETS = 128
VALIDATION_WINDOWS_PER_PARTITION = 2
CHECKPOINTS = (32, 64, 96, 128)
CALIBRATION_SHA256 = "075dac9055ce512985457239615b9559f1a4881c26f2e785145785a3544bef7a"
UPDATE_SHA256 = "2bfee1a0f23c76c466eafeec302670e07827cee154b1a113fe82c8caf07ea24c"
VALIDATION_SHA256 = "649e9494614905929944b73803e768b67689f25cf5489738087422fe437738e6"


def _partition_windows(rows, tokenizer, parts, start, width, stride, count):
    result = []
    required = start + stride * (count - 1) + width
    for part in range(parts):
        left, right = part * len(rows) // parts, (part + 1) * len(rows) // parts
        tokens = []
        for i in range(left, right):
            row = rows[i]
            if hasattr(row, "as_py"):
                row = row.as_py()
            if row is None:
                row = ""
            if not isinstance(row, str):
                raise ValueError("dataset text column must contain strings")
            tokens.extend(tokenizer.encode(row + "\n\n", add_special_tokens=False))
            if len(tokens) >= required:
                break
        if len(tokens) < required:
            raise ValueError(f"partition {part} has insufficient tokens for offset windows")
        group = []
        for offset in range(start, start + stride * count, stride):
            ids = tokens[offset:offset + width]
            if any(type(token) is not int or not 0 <= token < 2**32 for token in ids):
                raise ValueError("unexpected token ID")
            group.append(torch.tensor([ids], dtype=torch.long))
        result.append(group)
    return result


def select_corpus(train_rows, validation_rows, tokenizer):
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    updates_by_partition = _partition_windows(
        train_rows, tokenizer, TRAIN_PARTITIONS, TRAIN_START, TRAIN_WINDOW, TRAIN_WINDOW,
        UPDATES_PER_PARTITION,
    )
    validation_by_partition = _partition_windows(
        validation_rows, tokenizer, VALIDATION_PARTITIONS, VALIDATION_START, VALIDATION_TARGETS + 1,
        VALIDATION_TARGETS, VALIDATION_WINDOWS_PER_PARTITION,
    )
    # One new window from each partition per eight consecutive updates.
    updates = [updates_by_partition[p][i] for i in range(UPDATES_PER_PARTITION) for p in range(TRAIN_PARTITIONS)]
    validation = [window for group in validation_by_partition for window in group]
    if calibration.input_tokens != 8192 or sum(w.numel() for w in updates) != 4096:
        raise ValueError("unexpected fixed training token counts")
    return calibration, updates, validation


def _read_rows(split, cache_dir):
    if split not in ("train", "validation"):
        raise ValueError("extended healing permits train and validation only")
    import pyarrow.parquet as pq

    path = wiki.fetch_split(split, cache_dir, offline=True)
    wiki.verify_artifact(path, wiki.ARTIFACTS[split])
    return pq.read_table(path, columns=["text"]).column("text")


def load_corpus(tokenizer, cache_dir):
    return select_corpus(_read_rows("train", cache_dir), _read_rows("validation", cache_dir), tokenizer)


def train_once(model, parameters, inputs, teacher, checkpoint, *, learning_rate=LEARNING_RATE,
               checkpoints=CHECKPOINTS, probe_count=TRAIN_PARTITIONS):
    """One fixed pass through update windows, recording comparable probe/validation curves."""
    params = list(parameters)
    expected = {id(p) for p in params}
    actual = {id(p) for p in model.parameters() if p.requires_grad}
    if not expected or actual != expected or len(params) != len(expected):
        raise ValueError("only distinct supplied factor parameters may be trainable")
    if (not inputs or len(inputs) != len(teacher) or not math.isfinite(learning_rate) or learning_rate <= 0
            or not 1 <= probe_count <= len(inputs) or tuple(sorted(set(checkpoints))) != checkpoints
            or not checkpoints or checkpoints[0] <= 0 or checkpoints[-1] != len(inputs)):
        raise ValueError("invalid fixed training schedule")
    frozen = [p for p in model.parameters() if id(p) not in expected]
    if any(p.grad is not None for p in frozen):
        raise ValueError("frozen parameters already have gradients")
    model.eval()
    targets = [t.detach() for t in teacher]
    optimizer = torch.optim.Adam(params, lr=learning_rate)

    def objective(index):
        loss = healing.distillation_loss(model(input_ids=inputs[index], use_cache=False).logits, targets[index])
        if not torch.isfinite(loss).item():
            raise RuntimeError("nonfinite distillation loss")
        return loss

    def probe():
        with torch.no_grad():
            return sum(float(objective(i)) for i in range(probe_count)) / probe_count

    trace = []
    curve = [{"step": 0, "mean_train_probe_kl": probe(), "validation": checkpoint(0)}]
    elapsed_updates = 0.0
    peak_rss = base.rss_bytes()
    trained = set()
    for index in range(len(inputs)):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(index)
        loss.backward()
        step_parameters = set()
        for p in params:
            if p.grad is not None:
                if not torch.isfinite(p.grad).all().item():
                    raise RuntimeError("nonfinite factor gradient")
                step_parameters.add(id(p))
        if not step_parameters or any(p.grad is not None for p in frozen):
            raise RuntimeError("invalid distillation gradient routing")
        trained.update(step_parameters)
        optimizer.step()
        elapsed_updates += time.perf_counter() - start
        trace.append({"step": index + 1, "train_window": index, "kl_before_update": float(loss.detach())})
        rss = base.rss_bytes()
        if rss is not None:
            peak_rss = max(peak_rss or 0, rss)
            if rss > 4.5 * 2**30:
                raise RuntimeError("combined training RSS safety cap exceeded")
        free = base.free_ram_bytes()
        if free is not None and free < 1 * 2**30:
            raise RuntimeError("free host RAM fell below 1 GiB during training")
        if index + 1 in checkpoints:
            optimizer.zero_grad(set_to_none=True)
            curve.append({"step": index + 1, "mean_train_probe_kl": probe(),
                          "validation": checkpoint(index + 1)})
    return {
        "step_trace": trace, "curve": curve, "update_seconds": elapsed_updates,
        "sampled_max_training_rss_bytes": peak_rss, "trainable_parameter_count": sum(p.numel() for p in params),
        "trainable_parameter_bytes": sum(p.numel() * p.element_size() for p in params),
        "trainable_tensor_count": len(params), "tensors_receiving_gradients": len(trained),
    }


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    free = base.free_ram_bytes()
    if free is None or free < 5 * 2**30:
        print("REFUSED: fewer than 5 GiB free host RAM", file=sys.stderr)
        return 2
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, updates, validation = load_corpus(tokenizer, args.cache_dir)
    if calibration.token_sha256 != CALIBRATION_SHA256:
        raise ValueError("original calibration token hash changed")
    update_positions = [(p, TRAIN_START + i * TRAIN_WINDOW) for i in range(UPDATES_PER_PARTITION)
                        for p in range(TRAIN_PARTITIONS)]
    validation_positions = [(p, VALIDATION_START + i * VALIDATION_TARGETS) for p in range(VALIDATION_PARTITIONS)
                            for i in range(VALIDATION_WINDOWS_PER_PARTITION)]
    update_metadata = healing._window_metadata(updates, update_positions, "train")
    validation_metadata = healing._window_metadata(validation, validation_positions, "validation")
    if update_metadata["window_ids_sha256"] != UPDATE_SHA256 or validation_metadata["window_ids_sha256"] != VALIDATION_SHA256:
        raise ValueError("pinned offset-window token hashes changed")
    validation_metadata["prediction_targets"] = sum(w.numel() - 1 for w in validation)
    update_metadata["prediction_targets"] = sum(w.numel() - 1 for w in updates)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    ).to("cpu").eval()
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    model.requires_grad_(False)
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    accounting = base.model_byte_accounting(model, originals)
    prompt = validation[0][:, :32]
    validation_teacher = healing.teacher_logits(model, validation)
    update_teacher = healing.teacher_logits(model, updates)
    report = {
        "schema": 1, "scope": "exploratory CPU train-to-offset-validation recovery, no test split",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {
            "calibration": {"split": "train", **calibration.metadata()},
            "distillation": update_metadata,
            "evaluation": validation_metadata,
            "position_definition": "(row partition index, token offset within its independently tokenized stream)",
        },
        "settings": {"rank": RANK, "qr_ridge": RIDGE, "calibration_cap": wiki.CAP,
                     "group_size": wiki.GROUP_SIZE, "quant_group_size": wiki.QGROUP,
                     "steps": len(updates), "learning_rate": LEARNING_RATE, "optimizer": "Adam",
                     "objective": "teacher KL over shifted next-token logits, one distinct train window per step",
                     "train_probe_indices": list(range(TRAIN_PARTITIONS)), "checkpoints": list(CHECKPOINTS),
                     "warmup": 1, "repeats": 3, "seed": 1701},
        "environment": {"device": "cpu", "torch": torch.__version__, "threads": 2,
                        "free_ram_at_start_bytes": free},
        "model_byte_accounting": accounting, "configs": {}, "failures": [],
        "limitations": [
            "Offset validation spans follow all previously observed 0..512 token offsets of each row partition. This is exploratory validation, not a final test.",
            "Calibration uses the original first 1024 tokens of each train partition. Optimizer windows use subsequent nonoverlapping positions and each window is used once for gradient updates.",
            "Fixed checkpoints are measured without editing the schedule or selecting a best checkpoint.",
            "The training RSS maximum is sampled; original weights, CPU teacher logits, gradients and optimizer state contribute.",
            "Only expert factors are compressed; timed inference uses the real packed CPU reference, not fused kernels.",
        ],
    }

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module
        model.eval()

    def quality():
        result = wiki.stream_quality(model, validation_teacher, validation)
        if result["n_tokens"] != 1024 or not final._quality_finite(result):
            raise RuntimeError("invalid fixed validation metrics")
        return result

    def measure(name, compacts=None):
        if compacts is not None:
            swap(compacts)
            payload = sum(base.compact_bytes(c) for c in compacts)
            serialized = healing.compact_serialized(compacts)
        else:
            payload, serialized = accounting["expert_param_bytes"], None
        entry = {
            "quality_vs_fp32_teacher": quality(), "expert_payload_bytes": payload,
            "expert_serialized_bytes": serialized, "full_model_payload_bytes": accounting["nonexpert_param_bytes"] + payload,
            "timing": activation.measure_speed(model, prompt, 1, 3), "combined_rss_bytes": base.rss_bytes(),
        }
        wiki._note_timing(report, name, entry)
        report["configs"][name] = entry
        activation._write_report(args.out, report)
        print(name, "PPL", entry["quality_vs_fp32_teacher"]["perplexity"], "expert bytes", payload, flush=True)

    try:
        measure("fp32")
        int4 = [base.build_compact(o, "int4", "cpu", quant_group_size=wiki.QGROUP) for o in originals]
        measure("int4_group64", int4)
        swap(originals)
        del int4
        gc.collect()
        start = time.perf_counter()
        captures = activation.capture_model(model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
        report["calibration"] = activation.coverage_summary(captures, wiki.CAP)
        prefit = [final._make_compact(*final._qr_pair(o, c, RANK, RIDGE), o) for o, c in zip(originals, captures)]
        report["prefit_seconds"] = time.perf_counter() - start
        del captures
        gc.collect()
        measure("qr_rank128_before", prefit)
        trainable = healing.build_trainable(prefit)
        swap(trainable)
        parameters = [p for c in trainable for basis in (c.basis_gate, c.basis_down) for p in basis.parameters()]
        payload_before = report["configs"]["qr_rank128_before"]["expert_payload_bytes"]

        def checkpoint(step):
            if step == 0:
                # The prefit and initial QAT represent the same fixed INT4 factors.
                return report["configs"]["qr_rank128_before"]["quality_vs_fp32_teacher"]
            packed = healing.export_trainable(trainable)
            if sum(base.compact_bytes(c) for c in packed) != payload_before:
                raise RuntimeError("checkpoint changed fixed expert payload bytes")
            swap(packed)
            try:
                result = quality()
                print("step", step, "validation PPL", result["perplexity"], "KL", result["kl_teacher_mean"], flush=True)
                return result
            finally:
                swap(trainable)

        training_start = time.perf_counter()
        report["training"] = train_once(model, parameters, updates, update_teacher, checkpoint)
        report["training"]["including_fixed_evaluations_seconds"] = time.perf_counter() - training_start
        qat_logits = healing.teacher_logits(model, [validation[0]])[0]
        recovered = healing.export_trainable(trainable)
        swap(recovered)
        del parameters, trainable, prefit
        gc.collect()
        packed_logits = healing.teacher_logits(model, [validation[0]])[0]
        maximum = float((qat_logits - packed_logits).abs().max())
        report["export_equivalence"] = {"validation_position": validation_positions[0],
                                        "input_tokens": validation[0].numel(),
                                        "max_abs_logit_difference": maximum, "tolerance": 1e-4}
        if not math.isfinite(maximum) or maximum > 1e-4:
            raise RuntimeError("packed export differs from fake-quantized model logits")
        measure("qr_rank128_healed_export", recovered)
        before, after = (report["configs"][name] for name in ("qr_rank128_before", "qr_rank128_healed_export"))
        if (before["expert_payload_bytes"] != after["expert_payload_bytes"]
                or before["expert_serialized_bytes"] != after["expert_serialized_bytes"]):
            raise RuntimeError("fixed-rank expert size changed after export")
        report["same_expert_payload_and_serialized_bytes"] = True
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
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_healing_extended_cpu.json")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
