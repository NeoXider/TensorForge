"""Offline CPU exploratory validation of calibrated private ternary residuals.

Fresh authored texts are disjoint from the original calibration, early
holdout, conditioning validation, and fixed final holdout corpora. Both
residual methods reuse the same QR prefits and exact per-projection ceilings.
No hyperparameter selection on the already observed final test is performed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

from benchmarks import benchmark_activation as activation_bench
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_real as base
from tensorforge.calibrated_residual import calibrated_residual_factorize_group
from tensorforge.residual import residual_factorize_group


PREFIT_RIDGE = 1e-2
RESIDUAL_RIDGE = 1e-2
MIN_CALIBRATION_TOKENS = 2
ROW_CHUNK = 64
GROUP_SIZE = 4
QUANT_GROUP_SIZE = 64

# This new exploratory corpus was authored only after the residual method
# was implemented. It never supplies calibration observations, and is not
# a revision or repetition of any previous evaluated set.
EXPLORATORY_SENTENCES = [
    ("en", "The clockmaker replaced a worn spring and tested the mechanism against a reliable pendulum."),
    ("en", "Each section of the manual explains how to adjust one setting and return it to its original value."),
    ("en", "A distribution may have a larger variance than another distribution even when both share the same mean."),
    ("en", "The machine counted incoming packages and generated an alarm whenever a label could not be decoded."),
    ("de", "Die Wandergruppe wartete unter einem Dach, bis der heftige Regenschauer vorbei war."),
    ("fr", "Au bord du lac, une famille a observé les oiseaux avant de prendre le chemin du retour."),
    ("es", "La científica colocó las muestras en recipientes separados para evitar que se mezclaran."),
    ("it", "Il musicista chiuse la custodia dello strumento e controllò di avere tutti gli spartiti."),
    ("pt", "A professora pediu aos alunos que desenhassem os planetas nas posições indicadas pelo diagrama."),
    ("nl", "De monteur verwijderde het beschadigde onderdeel en vergeleek het met de nieuwe versie."),
    ("pl", "Obserwator zapisał porę zachodu słońca i temperaturę powietrza w swoim zeszycie."),
    ("ja", "図書館で借りた本を読み終えた学生は、返却の日付を手帳に書き込んだ。"),
    ("zh", "摄影师把相机固定在三脚架上，等待太阳从远处的云层后面升起。"),
    ("ar", "وضعت المعلمة أوراق الأسئلة على الطاولة وطلبت من الطلاب قراءة التعليمات بعناية."),
    ("hi", "मकान के सामने खड़े पेड़ पर कई पक्षी बैठे थे और सुबह की रोशनी में गा रहे थे।"),
    ("ru", "Лаборант отмерил необходимый объём жидкости и аккуратно перелил его в мерный цилиндр."),
    ("ru", "Если массив содержит повторяющиеся элементы, можно вычислить число различных значений с помощью множества."),
    ("python", "def average(numbers):\n    if not numbers:\n        return None\n    return sum(numbers) / len(numbers)"),
    ("javascript", "const total = prices.reduce((acc, value) => acc + value, 0);\nconsole.log(total);"),
    ("json", '{"action":"lookup","query":"weather symbols","count":3,"format":"compact"}'),
]


def validate_disjoint() -> None:
    current = {text for _, text in EXPLORATORY_SENTENCES}
    if len(current) != 20:
        raise ValueError("the new exploratory corpus must contain twenty unique sentences")
    previous_sets = (
        base.SENTENCES,
        activation_bench.CALIBRATION_SENTENCES,
        activation_bench.VALIDATION_SENTENCES,
        final.FINAL_SENTENCES,
    )
    if any(not current.isdisjoint(text for _, text in rows) for rows in previous_sets):
        raise ValueError("exploratory corpus overlaps an earlier calibration or evaluation set")


def _int4_limits(compacts: list[base.CompactExperts]) -> list[tuple[int, int]]:
    return [
        (sum(item.nbytes for item in compact.packed_gate),
         sum(item.nbytes for item in compact.packed_down))
        for compact in compacts
    ]


def _basis_limits(compacts: list[base.CompactExperts]) -> list[tuple[int, int]]:
    return [(compact.basis_gate.nbytes, compact.basis_down.nbytes) for compact in compacts]


def _residual_pair(original, capture, prefit: base.CompactExperts,
                   budgets: tuple[int, int], calibrated: bool) -> base.CompactExperts:
    samples = capture.inputs()
    factory = calibrated_residual_factorize_group if calibrated else residual_factorize_group
    encoded = []
    for weight, activation_samples, basis, budget in zip(
        (original.gate_up_proj, original.down_proj), samples,
        (prefit.basis_gate, prefit.basis_down), budgets,
    ):
        kwargs = dict(
            calibration=activation_samples, quant_group_size=QUANT_GROUP_SIZE,
            residual_bits=2, prefit=basis, byte_budget=budget,
        )
        if calibrated:
            kwargs.update(
                residual_ridge=RESIDUAL_RIDGE, min_calibration_tokens=MIN_CALIBRATION_TOKENS,
                row_chunk=ROW_CHUNK,
            )
        result = factory(weight.detach(), **kwargs)
        if result.nbytes > budget or result.base.nbytes != basis.nbytes:
            raise RuntimeError("residual differs from fixed prefit or exceeds budget")
        encoded.append(result)
    return final._make_compact(*encoded, original)


def _correction_summary(compacts: list[base.CompactExperts],
                        limits: list[tuple[int, int]]) -> dict:
    summary = final._budget_summary(compacts, limits)
    for position, field in enumerate(("basis_gate", "basis_down")):
        codecs = [getattr(compact, field) for compact in compacts]
        summary[("gate_up" if position == 0 else "down") + "_calibration"] = {
            "corrected_experts": sum(sum(r is not None for r in c.residuals) for c in codecs),
            "expert_count": sum(len(c.residuals) for c in codecs),
            "error_before": sum(c.base_error for c in codecs),
            "error_after": sum(c.error for c in codecs),
        }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--out", type=Path, default=Path("results/benchmark_calibrated_residual_cpu.json"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if not args.approve_load:
        parser.error("offline benchmark requires --approve-load after resource check")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("invalid timing repetition count")
    if args.out.exists():
        parser.error("refusing to overwrite an existing exploratory benchmark report")
    validate_disjoint()
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    free = base.free_ram_bytes()
    if free is not None and free < 3 * 2**30:
        print("REFUSED: fewer than 3 GiB free RAM", file=sys.stderr)
        return 2
    snapshot = activation_bench._snapshot_path(args.cache_dir)
    base.verify_snapshot(str(snapshot), str(args.cache_dir))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=False, local_files_only=True, use_safetensors=True,
        dtype=torch.float32,
    ).to("cpu")
    model.eval()
    issues = base.validate_config(model.config)
    if issues:
        raise ValueError(f"pinned model config mismatch: {issues}")
    calibration = activation_bench._tokenize(tokenizer, activation_bench.CALIBRATION_SENTENCES)
    inputs = activation_bench._tokenize(tokenizer, EXPLORATORY_SENTENCES)
    prompt = inputs[0][:, :32]
    layers = list(model.model.layers)
    originals = [base.get_moe(layer).experts for layer in layers]
    accounting = base.model_byte_accounting(model, originals)
    report = {
        "schema": 1,
        "model": {
            "id": base.MODEL_ID, "revision": base.PINNED_REVISION,
            "evaluation_scope": "new_exploratory_validation_calibrated_residual",
            "evaluation_sentences_sha256": activation_bench._hash_texts(EXPLORATORY_SENTENCES),
            "evaluation_sentences": len(EXPLORATORY_SENTENCES),
            "evaluation_langs": sorted({key for key, _ in EXPLORATORY_SENTENCES}),
            "calibration_sentences_sha256": activation_bench._hash_texts(activation_bench.CALIBRATION_SENTENCES),
            "calibration_sentences": len(calibration),
            "calibration_input_tokens": sum(int(ids.numel()) for ids in calibration),
        },
        "settings": {
            "prefit_ranks": (64, 128), "prefit_ridge": PREFIT_RIDGE, "orthonormalize": True,
            "residual_ridge": RESIDUAL_RIDGE, "min_calibration_tokens": MIN_CALIBRATION_TOKENS,
            "row_chunk": ROW_CHUNK, "group_size": GROUP_SIZE, "quant_group_size": QUANT_GROUP_SIZE,
            "ceilings": ("actual_rank128_packed_payload_for_rank64_prefit", "actual_int4_payload_for_rank128_prefit"),
            "reservoir_seed": 1701, "calibration_cap": 192,
            "warmup": args.warmup, "repeats": args.repeats,
        },
        "environment": {
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__, "free_ram_bytes_at_start": free,
            "offline": True, "timing_kind": "PyTorch reference factors and transient residual decode",
        },
        "model_byte_accounting": accounting,
        "limitations": [
            "The original calibration/router inputs are unchanged for every method.",
            "One new exploratory authored validation set, disjoint from all previously evaluated and calibration sets; not a new final test after selection.",
            "Both methods use identical stored QR prefits, equal per-projection byte ceilings, and accepted correction choices fitted only on calibration activations.",
            "The 2-bit residual retains the existing ternary codec; calibrated scale fitting changes encode-time training only.",
            "RSS observations include the teacher and retained calibration/prefit objects, not isolated deployment peak memory.",
            "No custom runtime kernels or actual coding-task execution are evaluated.",
        ],
        "configs": {},
        "failures": [],
    }

    teacher = base.evaluate_all(model, inputs, "cpu")
    report["configs"]["fp32"] = {
        "quality_vs_fp32_teacher": base.compute_quality(teacher, teacher, inputs),
        "expert_payload_bytes": accounting["expert_param_bytes"],
        "full_model_param_bytes": accounting["full_param_bytes"],
        "timing": activation_bench.measure_speed(model, prompt, args.warmup, args.repeats),
        "rss_bytes": base.rss_bytes(),
    }

    start = time.perf_counter()
    captures = activation_bench.capture_model(model, originals, calibration, cap=192, seed=1701)
    report["calibration"] = activation_bench.coverage_summary(captures, cap=192)
    report["calibration"]["capture_seconds"] = time.perf_counter() - start
    activation_bench._write_report(args.out, report)
    print("calibration", report["calibration"]["samples_per_expert"], flush=True)

    def restore():
        for layer, original in zip(layers, originals):
            base.get_moe(layer).experts = original

    def evaluate(name, compacts, fit_seconds, *, ceiling=None, reuse_quality=None):
        restore()
        gc.collect()
        memory = base.rss_bytes()
        if memory is not None and memory > 4.5 * 2**30:
            raise RuntimeError(f"benchmark RSS cap exceeded before {name}")
        try:
            for layer, compact in zip(layers, compacts):
                base.get_moe(layer).experts = compact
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

            # If no corrections are selected, the reference ResidualBasis
            # forward is exactly the same prefit.apply on identical inputs.
            # Reuse its quality metrics, but measure actual runtime timing.
            if reuse_quality is not None:
                quality = report["configs"][reuse_quality]["quality_vs_fp32_teacher"]
                student = None
            else:
                student = base.evaluate_all(model, inputs, "cpu")
                quality = base.compute_quality(student, teacher, inputs)
            if not final._quality_finite(quality):
                raise ValueError("nonfinite model quality metrics")
            total = accounting["nonexpert_param_bytes"] + payload
            entry = {
                "quality_vs_fp32_teacher": quality,
                "expert_payload_bytes": payload,
                "full_model_param_bytes": total,
                "compression_ratio_vs_fp32_full_model": accounting["full_param_bytes"] / total,
                "serialized_expert_bytes": serialized,
                "serialized_method": method,
                "fit_seconds": fit_seconds,
                "timing": activation_bench.measure_speed(model, prompt, args.warmup, args.repeats),
                "rss_bytes": base.rss_bytes(),
            }
            if serialized is not None:
                entry["full_model_bytes_with_serialized_experts"] = accounting["nonexpert_param_bytes"] + serialized
            if reuse_quality is not None:
                entry["quality_reused"] = reuse_quality
                entry["quality_reuse_reason"] = "no private corrections accepted; same stored prefit and exact operator path"
            if ceiling is not None:
                entry["budget_match"] = _correction_summary(compacts, ceiling)
            if identity:
                entry["max_abs_logit_difference"] = max(
                    (after - before).abs().max().item() for after, before in zip(student, teacher)
                )
                if entry["max_abs_logit_difference"] > 1e-4:
                    raise RuntimeError("compact adapter identity failed")
            report["configs"][name] = entry
            print(name, "PPL", quality["perplexity"], "payload", payload,
                  "fit_seconds", round(fit_seconds, 2), flush=True)
        finally:
            restore()
        activation_bench._write_report(args.out, report)

    def run(name, constructor, *, ceiling=None, reuse_if_uncorrected=None):
        try:
            restore()
            gc.collect()
            start = time.perf_counter()
            compacts = [constructor(idx, original) for idx, original in enumerate(originals)]
            fit_seconds = time.perf_counter() - start
            reused = None
            if reuse_if_uncorrected is not None and all(
                codec.residual_bytes == 0
                for compact in compacts for codec in (compact.basis_gate, compact.basis_down)
            ):
                reused = reuse_if_uncorrected
            evaluate(name, compacts, fit_seconds, ceiling=ceiling, reuse_quality=reused)
            return compacts
        except Exception as exc:
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
            restore()
            activation_bench._write_report(args.out, report)
            print(report["failures"][-1], file=sys.stderr, flush=True)
            return None

    if run("identity_custom", lambda i, original: base.build_compact(original, "identity", "cpu")) is None:
        return 1
    int4 = run(
        "int4_group64",
        lambda i, original: base.build_compact(original, "int4", "cpu", quant_group_size=QUANT_GROUP_SIZE),
    )
    if int4 is None:
        return 1
    int4_limits = _int4_limits(int4)
    int4_payload = sum(g + d for g, d in int4_limits)
    del int4

    prefits: dict[int, list[base.CompactExperts]] = {}
    for rank in (64, 128):
        prefitted = run(
            f"activation_qr_rank{rank}_prefit",
            lambda i, original, r=rank: final._make_compact(
                *final._qr_pair(original, captures[i], r, PREFIT_RIDGE), original,
            ),
        )
        if prefitted is None:
            return 1
        prefits[rank] = prefitted

    rank128_limits = _basis_limits(prefits[128])
    for rank in (64, 128):
        limits = rank128_limits if rank == 64 else int4_limits
        ceiling_name = "rank128" if rank == 64 else "int4"
        for calibrated in (False, True):
            method = "calibrated_ternary" if calibrated else "weight_ternary"
            name = f"activation_qr_rank{rank}_{method}_budget_{ceiling_name}"
            run(
                name,
                lambda i, original, r=rank, cal=calibrated, budgets=limits: _residual_pair(
                    original, captures[i], prefits[r][i], budgets[i], cal,
                ),
                ceiling=limits,
                reuse_if_uncorrected=f"activation_qr_rank{rank}_prefit",
            )
            if name in report["configs"]:
                report["configs"][name]["budget_match"]["ceiling_reference"] = ceiling_name
                specialist = report["configs"][name]
                specialist["expert_payload_ratio_to_int4"] = specialist["expert_payload_bytes"] / int4_payload
                # Both methods must fit the identical encoded base cost.
                base_payload = sum(g + d for g, d in _basis_limits(prefits[rank]))
                if specialist["expert_payload_bytes"] - specialist["budget_match"]["residual_bytes"] != base_payload:
                    raise RuntimeError("residual payload does not reuse the fixed prefit")
                activation_bench._write_report(args.out, report)

    activation_bench._write_report(args.out, report)
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
