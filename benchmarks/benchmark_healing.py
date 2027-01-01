"""Exploratory TinyMoE CPU factor recovery from the pinned WikiText train split.

No test split access, downloading, remote model code, GPU or full-model training.
Only rank-128 factor master parameters receive optimization updates.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import torch
from torch.nn import functional as F

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_real as base
from benchmarks import benchmark_wikitext as wiki
from tensorforge.healing import TrainableSharedBasis


ROOT = Path(__file__).resolve().parents[1]
RANK = 128
RIDGE = 0.01
CAPTURE_CAP = 192
STEPS = 12
LEARNING_RATE = 0.0004
CALIBRATION_INDICES = tuple(i * 8 + offset for i in range(8) for offset in (0, 1))
UPDATE_INDICES = (2, 18, 34, 50)
VALIDATION_INDICES = (0, 4, 8, 12)
UPDATE_LENGTH = 32


def select_windows(train, validation):
    if len(train) != 64 or len(validation) != 16:
        raise ValueError("unexpected pinned WikiText partition window counts")
    if set(CALIBRATION_INDICES) & set(UPDATE_INDICES):
        raise ValueError("calibration and distillation windows must be distinct")
    if any(w.shape != (1, 128) for w in train) or any(w.shape != (1, 129) for w in validation):
        raise ValueError("unexpected WikiText window dimensions")
    return (
        [train[i] for i in CALIBRATION_INDICES],
        [train[i][:, :UPDATE_LENGTH].contiguous() for i in UPDATE_INDICES],
        [validation[i] for i in VALIDATION_INDICES],
    )


def load_corpora(tokenizer, cache_dir):
    train = wiki.load_windows(wiki.fetch_split("train", cache_dir, offline=True), tokenizer, "train")
    validation = wiki.load_windows(wiki.fetch_split("validation", cache_dir, offline=True), tokenizer, "validation")
    return select_windows(train.windows, validation.windows)


def _window_metadata(windows, indices, split):
    digest = hashlib.sha256()
    for window in windows:
        tokens = window.flatten().tolist()
        digest.update(struct.pack("<I", len(tokens)))
        digest.update(struct.pack(f"<{len(tokens)}I", *tokens))
    return {
        "split": split, "window_indices": list(indices), "input_tokens": sum(w.numel() for w in windows),
        "window_ids_sha256": digest.hexdigest(),
    }


def distillation_loss(student, teacher):
    if student.shape != teacher.shape or student.ndim != 3 or student.size(1) < 2:
        raise ValueError("teacher and student must have matching multi-token logits")
    s = student[:, :-1, :].float().flatten(0, 1).log_softmax(dim=-1)
    t = teacher[:, :-1, :].detach().float().flatten(0, 1).log_softmax(dim=-1)
    return F.kl_div(s, t, reduction="batchmean", log_target=True)


def train_distillation(model, parameters, inputs, teacher, *, steps=STEPS, learning_rate=LEARNING_RATE):
    """Fixed round-robin train split updates; no validation inputs accepted."""
    params = list(parameters)
    expected = {id(p) for p in params}
    actual = {id(p) for p in model.parameters() if p.requires_grad}
    if not expected or actual != expected or len(params) != len(expected):
        raise ValueError("only distinct supplied factor parameters may be trainable")
    if (not inputs or len(inputs) != len(teacher) or type(steps) is not int or steps <= 0
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("invalid distillation training inputs or settings")
    frozen = [p for p in model.parameters() if id(p) not in expected]
    if any(p.grad is not None for p in frozen):
        raise ValueError("frozen model parameters must not contain gradients before distillation")
    model.eval()
    targets = [t.detach() for t in teacher]
    optimizer = torch.optim.Adam(params, lr=learning_rate)

    def objective(index):
        logits = model(input_ids=inputs[index], use_cache=False).logits
        loss = distillation_loss(logits, targets[index])
        if not torch.isfinite(loss).item():
            raise RuntimeError("nonfinite distillation loss")
        return loss

    def train_mean():
        with torch.no_grad():
            return sum(float(objective(i)) for i in range(len(inputs))) / len(inputs)

    before = train_mean()
    trace = []
    start = time.perf_counter()
    peak_rss = base.rss_bytes()
    trained_parameters = set()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        index = step % len(inputs)
        loss = objective(index)
        loss.backward()
        step_parameters = set()
        for p in params:
            if p.grad is not None:
                if not torch.isfinite(p.grad).all().item():
                    raise RuntimeError("nonfinite distillation gradient")
                step_parameters.add(id(p))
        if not step_parameters:
            raise RuntimeError("no factor gradients reached loss")
        if any(p.grad is not None for p in frozen):
            raise RuntimeError("a frozen model parameter received a gradient")
        trained_parameters.update(step_parameters)
        optimizer.step()
        trace.append({"step": step + 1, "train_window": index, "kl_before_update": float(loss.detach())})
        rss = base.rss_bytes()
        if rss is not None:
            peak_rss = max(peak_rss or 0, rss)
            if rss > 4.5 * 2**30:
                raise RuntimeError("combined training RSS safety cap exceeded")
        free = base.free_ram_bytes()
        if free is not None and free < 1 * 2**30:
            raise RuntimeError("free host RAM fell below 1 GiB during training")
    elapsed = time.perf_counter() - start
    after = train_mean()
    optimizer.zero_grad(set_to_none=True)
    return {
        "mean_train_kl_before": before, "mean_train_kl_after": after,
        "step_trace": trace, "update_seconds": elapsed,
        "sampled_max_training_rss_bytes": peak_rss,
        "trainable_parameter_count": sum(p.numel() for p in params),
        "trainable_parameter_bytes": sum(p.numel() * p.element_size() for p in params),
        "trainable_tensor_count": len(params), "tensors_receiving_gradients": len(trained_parameters),
    }


@torch.no_grad()
def teacher_logits(model, inputs):
    return [model(input_ids=window, use_cache=False).logits.detach().cpu() for window in inputs]


def build_trainable(compacts):
    return [base.CompactExperts(
        c.act_fn, "shared", basis_gate=TrainableSharedBasis(c.basis_gate),
        basis_down=TrainableSharedBasis(c.basis_down),
    ) for c in compacts]


def export_trainable(compacts):
    return [base.CompactExperts(
        c.act_fn, "shared", basis_gate=c.basis_gate.export(), basis_down=c.basis_down.export(),
    ) for c in compacts]


def compact_serialized(compacts):
    objects = [obj for c in compacts for obj in (*c.packed_gate, *c.packed_down, c.basis_gate, c.basis_down)
               if obj is not None]
    size, method = base.serialized_bytes(objects)
    if size is None:
        raise RuntimeError(f"actual serialized measurement unavailable: {method}")
    return size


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

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    calibration, updates, validation = load_corpora(tokenizer, args.cache_dir)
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
    validation_teacher = teacher_logits(model, validation)
    update_teacher = teacher_logits(model, updates)
    report = {
        "schema": 1, "scope": "exploratory CPU train-to-validation recovery, no test split",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {
            "calibration": _window_metadata(calibration, CALIBRATION_INDICES, "train"),
            "distillation": _window_metadata(updates, UPDATE_INDICES, "train"),
            "evaluation": _window_metadata(validation, VALIDATION_INDICES, "validation"),
        },
        "settings": {"rank": RANK, "qr_ridge": RIDGE, "calibration_reservoir_cap": CAPTURE_CAP,
                     "group_size": wiki.GROUP_SIZE, "quant_group_size": wiki.QGROUP,
                     "steps": STEPS, "learning_rate": LEARNING_RATE, "optimizer": "Adam",
                     "objective": "teacher KL over shifted next-token logits; train-only round-robin windows",
                     "warmup": 1, "repeats": 3, "seed": 1701},
        "environment": {"device": "cpu", "torch": torch.__version__, "threads": 2,
                        "free_ram_at_start_bytes": free},
        "model_byte_accounting": accounting, "configs": {}, "failures": [],
        "limitations": [
            "Validation windows were used in earlier exploratory research; this is not a fresh final test.",
            "Only expert factors are compacted; nonexpert tensors remain original FP32.",
            "Training uses only fixed official train windows, with distinct calibration and distillation windows.",
            "RSS includes teacher logits, retained original weights, and temporary training storage; not compact deployment memory.",
            "Packed CPU timings use the same reference prefill and cache decode protocol as the WikiText baseline.",
        ],
    }

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module

    def measure(name, compacts=None):
        if compacts is not None:
            swap(compacts)
            payload = sum(base.compact_bytes(c) for c in compacts)
            serialized = compact_serialized(compacts)
        else:
            payload = accounting["expert_param_bytes"]
            serialized = None
        quality = wiki.stream_quality(model, validation_teacher, validation)
        if quality["n_tokens"] != 512 or not final._quality_finite(quality):
            raise RuntimeError("invalid validation metrics")
        entry = {
            "quality_vs_fp32_teacher": quality, "expert_payload_bytes": payload,
            "expert_serialized_bytes": serialized, "full_model_payload_bytes": accounting["nonexpert_param_bytes"] + payload,
            "timing": activation.measure_speed(model, prompt, 1, 3), "combined_rss_bytes": base.rss_bytes(),
        }
        wiki._note_timing(report, name, entry)
        report["configs"][name] = entry
        activation._write_report(args.out, report)
        print(name, "PPL", quality["perplexity"], "expert bytes", payload, flush=True)

    try:
        measure("fp32")
        int4 = [base.build_compact(o, "int4", "cpu", quant_group_size=wiki.QGROUP) for o in originals]
        measure("int4_group64", int4)
        swap(originals)
        del int4
        gc.collect()
        start = time.perf_counter()
        captures = activation.capture_model(model, originals, calibration, cap=CAPTURE_CAP, seed=1701)
        report["calibration"] = activation.coverage_summary(captures, CAPTURE_CAP)
        prefit = [final._make_compact(*final._qr_pair(o, c, RANK, RIDGE), o) for o, c in zip(originals, captures)]
        report["prefit_seconds"] = time.perf_counter() - start
        del captures
        gc.collect()
        measure("qr_rank128_before", prefit)
        trainable = build_trainable(prefit)
        swap(trainable)
        parameters = [p for c in trainable for basis in (c.basis_gate, c.basis_down) for p in basis.parameters()]
        report["training"] = train_distillation(model, parameters, updates, update_teacher)
        qat_logits = teacher_logits(model, [validation[0]])[0]
        recovered = export_trainable(trainable)
        swap(recovered)
        del parameters, trainable, prefit
        gc.collect()
        packed_logits = teacher_logits(model, [validation[0]])[0]
        max_abs = float((qat_logits - packed_logits).abs().max())
        report["export_equivalence"] = {"validation_window_index": VALIDATION_INDICES[0],
                                        "input_tokens": validation[0].numel(), "max_abs_logit_difference": max_abs,
                                        "tolerance": 1e-4}
        if not math.isfinite(max_abs) or max_abs > 1e-4:
            raise RuntimeError("packed export differs from fake-quantized full-model logits")
        measure("qr_rank128_healed_export", recovered)
        before = report["configs"]["qr_rank128_before"]
        after = report["configs"]["qr_rank128_healed_export"]
        if before["expert_payload_bytes"] != after["expert_payload_bytes"]:
            raise RuntimeError("healed export changed fixed-rank expert payload bytes")
        report["same_expert_payload_bytes"] = True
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
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_healing_cpu.json")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
