"""Independent final TinyMoE holdout after exploratory QR/ridge selection.

All configurations are fixed before evaluating the new authored test corpus.
Adaptive ranks and residual choices use only original calibration activations.
The benchmark is CPU-only, offline, with the same pinned checkpoint and
nonexpert parameters across all methods.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from benchmarks import benchmark_activation as activation_bench
from benchmarks import benchmark_real as base
from tensorforge.activation import activation_factorize_group
from tensorforge.adaptive import (
    AdaptiveBasis,
    _add_residuals,
    _validate_calibration,
    adaptive_factorize_group,
)


# Fixed choices from the earlier, separate conditioning validation sweep.
SELECTED_QR = ((128, 1e-2), (192, 1e-1))
RANK_CANDIDATES = (64, 96, 128, 192, 256)
GROUP_SIZE = 4
QUANT_GROUP_SIZE = 64
BUDGET_RANK = 128
SPARSE_BASE_BUDGET_FRACTION = 0.9

# Authored independently of all three previous sets; no test sentence
# participates in basis fitting, rank allocation or residual selection.
FINAL_SENTENCES = [
    ("en", "The archivist examined a faded train ticket and noted the departure date in the collection ledger."),
    ("en", "After the storm passed, the shopkeeper replaced a cracked window and repainted the sign."),
    ("en", "A rectangle can have equal area to another rectangle while having a different perimeter."),
    ("en", "The sorting procedure compares adjacent numbers and swaps them whenever they appear in descending order."),
    ("en", "A sensor reported five voltage readings at regular intervals; the median reading represents the middle observation."),
    ("de", "Am Samstag verteilten die Helfer warme Decken und Suppe an die wartenden Familien."),
    ("fr", "La chercheuse nota les coordonnées des étoiles avant de refermer le carnet de bord."),
    ("es", "Una vecina dejó las llaves sobre la mesa y salió de casa para comprar verduras."),
    ("it", "Il bibliotecario scoprì una lettera nascosta tra le pagine di un vecchio atlante illustrato."),
    ("pt", "A criança colocou pedrinhas numa fila e contou quantas precisavam ser retiradas."),
    ("nl", "De leerling controleerde het antwoord van zijn rekenopgave met een tweede berekening."),
    ("pl", "Kucharz obrał jabłka i przygotował ciasto dla gości, którzy mieli przyjść wieczorem."),
    ("ja", "雨が止むと、商店街の店員は入り口の傘立てを片づけ、看板を外に出した。"),
    ("zh", "工作人员核对名单后，把不同颜色的标签贴在对应的文件夹上，方便日后查找。"),
    ("ar", "عاد المسافر من المطار وفي حقيبته خريطة صغيرة وبعض الهدايا لأفراد أسرته."),
    ("hi", "छात्रों ने पहाड़ी रास्ते की दूरी नापी और वापसी के लिए एक छोटा मार्ग चुना।"),
    ("ru", "Мастер разложил детали на столе, сверился с инструкцией и приступил к сборке прибора."),
    ("ru", "Чтобы получить среднее арифметическое, нужно сложить измеренные значения и разделить сумму на их количество."),
    ("en", "A cache retains frequently requested results so the application can avoid recomputing the same expensive operation."),
    ("python", "def running_total(values):\n    total = 0\n    for value in values:\n        total += value\n        yield total"),
    ("javascript", "const positives = readings.filter(x => x > 0);\nconst first = positives.length ? positives[0] : null;"),
    ("sql", "SELECT category, COUNT(*) AS items FROM inventory WHERE active = 1 GROUP BY category;"),
    ("csharp", "public int ClampToZero(int value) { return value < 0 ? 0 : value; }"),
    ("json", '{"action":"summarize","target":"report.txt","max_items":5,"include_statistics":true}'),
]


def validate_disjoint() -> None:
    final = {text for _, text in FINAL_SENTENCES}
    if len(final) != 24:
        raise ValueError("final corpus must have 24 unique sentences")
    for previous in (base.SENTENCES, activation_bench.CALIBRATION_SENTENCES,
                     activation_bench.VALIDATION_SENTENCES):
        if not final.isdisjoint(text for _, text in previous):
            raise ValueError("final test corpus overlaps prior evaluated or calibration texts")


def _make_compact(gate, down, original) -> base.CompactExperts:
    return base.CompactExperts(original.act_fn, "shared", basis_gate=gate, basis_down=down)


def _qr_pair(original, capture, rank: int, ridge: float):
    gate_samples, down_samples = capture.inputs()
    kwargs = dict(
        rank=rank, group_size=GROUP_SIZE, quantize=True,
        quant_group_size=QUANT_GROUP_SIZE, ridge=ridge, orthonormalize=True,
    )
    return (
        activation_factorize_group(original.gate_up_proj.detach(), gate_samples, **kwargs),
        activation_factorize_group(original.down_proj.detach(), down_samples, **kwargs),
    )


def adaptive_pair(original, capture, budgets: tuple[int, int], residual: bool):
    gate_samples, down_samples = capture.inputs()
    result = []
    for weight, calibration, budget in (
        (original.gate_up_proj, gate_samples, budgets[0]),
        (original.down_proj, down_samples, budgets[1]),
    ):
        # The adaptive reference selector requires a nonempty sample matrix
        # for each expert. The pinned real capture has complete coverage.
        # Fail explicitly if a different capture is incomplete rather than
        # silently switching its objective to weight-space error.
        if any(sample is None or sample.shape[0] == 0 for sample in calibration):
            raise ValueError("adaptive comparison requires samples for every expert")
        factor_budget = budget * 9 // 10 if residual else budget
        encoded = adaptive_factorize_group(
            weight.detach(), byte_budget=factor_budget, candidate_ranks=RANK_CANDIDATES,
            group_size=GROUP_SIZE, quantize=True, quant_group_size=QUANT_GROUP_SIZE,
            calibration=calibration,
        )
        if residual:
            # Reserve a fixed tenth of the ceiling before rank allocation.
            # Reuse the codec's calibration-accepted sparse corrections on
            # those chosen factors within the original total byte ceiling.
            samples = _validate_calibration(weight, calibration)
            corrections, improvement = _add_residuals(
                weight.detach(), encoded.groups, GROUP_SIZE, samples, budget - encoded.nbytes,
            )
            encoded = replace(
                encoded, byte_budget=budget, residuals=corrections,
                error=max(encoded.base_error - improvement, 0.0),
            )
        if encoded.nbytes > budget:
            raise RuntimeError("adaptive codec exceeded its per-projection ceiling")
        result.append(encoded)
    return tuple(result)


def ternary_pair(original, capture, budgets: tuple[int, int], prefit_rank: int):
    """Optional fixed-rank private 2-bit corrections, dormant unless requested."""
    from tensorforge.residual import residual_factorize_group

    prefitted = _qr_pair(original, capture, prefit_rank, 1e-2)
    gate_samples, down_samples = capture.inputs()
    result = []
    for weight, samples, budget, prefit in (
        (original.gate_up_proj, gate_samples, budgets[0], prefitted[0]),
        (original.down_proj, down_samples, budgets[1], prefitted[1]),
    ):
        encoded = residual_factorize_group(
            weight.detach(), calibration=samples, byte_budget=budget,
            residual_bits=2, quant_group_size=QUANT_GROUP_SIZE, prefit=prefit,
        )
        if encoded.nbytes > budget:
            raise RuntimeError("private residual codec exceeded its ceiling")
        result.append(encoded)
    return tuple(result)


def _budget_summary(compacts, budgets: list[tuple[int, int]]) -> dict:
    by_layer = []
    totals = Counter()
    up_ranks: Counter = Counter()
    down_ranks: Counter = Counter()
    for compact, (gate_budget, down_budget) in zip(compacts, budgets):
        layer = {}
        for label, codec, budget, rank_counts in (
            ("gate_up", compact.basis_gate, gate_budget, up_ranks),
            ("down", compact.basis_down, down_budget, down_ranks),
        ):
            actual = codec.nbytes
            if actual > budget:
                raise RuntimeError("per-projection byte budget violated")
            layer[label] = {"budget_bytes": budget, "actual_bytes": actual, "ranks": list(codec.ranks)}
            rank_counts.update(codec.ranks)
            totals["budget"] += budget
            totals["actual"] += actual
            if isinstance(codec, AdaptiveBasis):
                sparse = [r for r in codec.residuals if r is not None]
                layer[label].update({
                    "residual_bytes": sum(r.nbytes for r in sparse),
                    "residual_entries": sum(r.indices.numel() for r in sparse),
                    "calibration_error_before_residual": codec.base_error,
                    "calibration_error_after_residual": codec.error,
                })
                totals["residual_bytes"] += layer[label]["residual_bytes"]
                totals["residual_entries"] += layer[label]["residual_entries"]
            elif hasattr(codec, "residual_bytes"):
                layer[label].update({
                    "residual_bytes": codec.residual_bytes,
                    "corrected_experts": sum(r is not None for r in codec.residuals),
                    "calibration_error_before_residual": codec.base_error,
                    "calibration_error_after_residual": codec.error,
                })
                totals["residual_bytes"] += codec.residual_bytes
                totals["corrected_experts"] += layer[label]["corrected_experts"]
        by_layer.append(layer)
    return {
        "budget_bytes": totals["budget"],
        "actual_bytes": totals["actual"],
        "unused_bytes": totals["budget"] - totals["actual"],
        "sparse_residual_entries": totals["residual_entries"],
        "residual_bytes": totals["residual_bytes"],
        "ternary_corrected_experts": totals["corrected_experts"],
        "gate_up_ranks": dict(sorted(up_ranks.items())),
        "down_ranks": dict(sorted(down_ranks.items())),
        "layers": by_layer,
        "scope": "equal per-projection rank128 ceilings, stronger than whole-model aggregate budget",
    }


def _quality_finite(quality: dict) -> bool:
    keys = ("nll", "perplexity", "top1_teacher_agreement", "kl_teacher_mean")
    return all(isinstance(quality.get(key), (int, float)) and math.isfinite(quality[key]) for key in keys)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--out", type=Path, default=Path("results/benchmark_final_holdout_cpu.json"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ternary-residual", action="store_true",
                        help="include predeclared QR-rank64/2-bit residual variant if ready")
    args = parser.parse_args(argv)
    if not args.approve_load:
        parser.error("offline benchmark requires --approve-load after resource check")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("invalid speed repetitions")
    if args.out.exists():
        parser.error("refusing to overwrite an existing final holdout report")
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
    inputs = activation_bench._tokenize(tokenizer, FINAL_SENTENCES)
    prompt = inputs[0][:, :32]
    layers = list(model.model.layers)
    originals = [base.get_moe(layer).experts for layer in layers]
    accounting = base.model_byte_accounting(model, originals)
    report = {
        "schema": 1,
        "model": {
            "id": base.MODEL_ID, "revision": base.PINNED_REVISION,
            "evaluation_scope": "new_final_holdout_fixed_choices",
            "final_sentences_sha256": activation_bench._hash_texts(FINAL_SENTENCES),
            "final_sentences": len(FINAL_SENTENCES),
            "final_langs": sorted({key for key, _ in FINAL_SENTENCES}),
            "calibration_sentences_sha256": activation_bench._hash_texts(activation_bench.CALIBRATION_SENTENCES),
            "calibration_sentences": len(calibration),
            "calibration_input_tokens": sum(int(ids.numel()) for ids in calibration),
        },
        "settings": {
            "selected_qr_ranks_and_ridge": SELECTED_QR,
            "adaptive_rank_candidates": RANK_CANDIDATES,
            "group_size": GROUP_SIZE,
            "quant_group_size": QUANT_GROUP_SIZE,
            "uniform_budget_rank": BUDGET_RANK,
            "sparse_base_budget_fraction": SPARSE_BASE_BUDGET_FRACTION,
            "reservoir_seed": 1701,
            "calibration_cap": 192,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "optional_ternary_residual": {
                "enabled": args.ternary_residual, "prefit_ranks": (128, 64),
                "ceilings": ("actual_int4_payload", "actual_rank128_payload"),
                "prefit_ridge": 1e-2, "bits": 2,
            },
        },
        "environment": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
            "free_ram_bytes_at_start": free,
            "offline": True,
            "timing_kind": "PyTorch reference factors or transient expert dequantization, no fused kernels",
        },
        "model_byte_accounting": accounting,
        "limitations": [
            "QR/ridge options were fixed from earlier distinct exploratory validation. No hyperparameters selected from this final corpus.",
            "All nonexpert tensors are unchanged FP32; full-model bytes therefore include the same nonexpert payload in every configuration.",
            "The allocator uses measured calibration error and exact packed factor bytes. The per-projection ceilings are stricter than a global ceiling.",
            "Sparse-residual variant reserves a fixed 10% of the rank128 ceiling before rank selection, then buys calibration-improving sparse entries with remaining bytes.",
            "Optional ternary variants fit whole private two-bit expert corrections under actual per-projection INT4 or rank128 byte ceilings.",
            "This is a small synthetic-authored multilingual text/code holdout measuring teacher fidelity, not executable coding accuracy or broad LLM ability.",
            "Reported RSS contains teacher model/logits, activation reservoirs, and current compact factors; it is not isolated deployment peak memory.",
            "Adaptive factors lack a serialized archive method, so actual resident tensor payload bytes are reported; serialized size is unavailable for those variants.",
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

    per_projection_budgets: list[tuple[int, int]] = []
    int4_budgets: list[tuple[int, int]] = []

    def run(name, constructor, mode, *, establish_budget=False, compare_budget=False,
            compare_int4_budget=False):
        restore()
        gc.collect()
        memory = base.rss_bytes()
        if memory is not None and memory > 4.5 * 2**30:
            raise RuntimeError(f"benchmark RSS cap exceeded before {name}")
        start = time.perf_counter()
        compacts = [constructor(idx, original) for idx, original in enumerate(originals)]
        fit_seconds = time.perf_counter() - start
        if mode == "identity":
            encoded_bytes = accounting["expert_param_bytes"]
            serialized, method = None, "original expert weights"
        else:
            encoded_bytes = sum(base.compact_bytes(compact) for compact in compacts)
            objects = [
                obj for compact in compacts for obj in
                (*compact.packed_gate, *compact.packed_down, compact.basis_gate, compact.basis_down)
                if obj is not None
            ]
            serialized, method = base.serialized_bytes(objects)

        if establish_budget:
            per_projection_budgets.extend(
                (compact.basis_gate.nbytes, compact.basis_down.nbytes) for compact in compacts
            )
        if mode == "int4":
            int4_budgets.extend(
                (sum(item.nbytes for item in compact.packed_gate),
                 sum(item.nbytes for item in compact.packed_down)) for compact in compacts
            )

        try:
            if compare_budget or compare_int4_budget:
                ceilings = int4_budgets if compare_int4_budget else per_projection_budgets
                budget = _budget_summary(compacts, ceilings)
                budget["ceiling_reference"] = "int4" if compare_int4_budget else "shared_rank128"
                if name == "adaptive_sparse_budget_rank128":
                    budget["sparse_base_budget_fraction"] = SPARSE_BASE_BUDGET_FRACTION
                if name == "adaptive_sparse_budget_rank128" and budget["residual_bytes"] == 0:
                    # No residual fit can be bought without exceeding the
                    # existing greedy rank allocation. Avoid re-evaluating
                    # numerically identical factors and report infeasibility.
                    report["configs"][name] = {
                        "status": "infeasible_no_residual_bytes",
                        "note": "fixed residual reservation yielded no calibration-improving sparse entries",
                        "expert_payload_bytes": encoded_bytes,
                        "full_model_param_bytes": accounting["nonexpert_param_bytes"] + encoded_bytes,
                        "budget_match": budget,
                        "fit_seconds": fit_seconds,
                    }
                    activation_bench._write_report(args.out, report)
                    print(name, "no retained residual fits", flush=True)
                    return

            for layer, compact in zip(layers, compacts):
                base.get_moe(layer).experts = compact
            student = base.evaluate_all(model, inputs, "cpu")
            quality = base.compute_quality(student, teacher, inputs)
            if not _quality_finite(quality):
                raise ValueError("nonfinite model quality metrics")
            total = accounting["nonexpert_param_bytes"] + encoded_bytes
            entry = {
                "quality_vs_fp32_teacher": quality,
                "expert_payload_bytes": encoded_bytes,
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
            if establish_budget:
                entry["rank128_projection_budgets"] = per_projection_budgets
            if mode == "int4":
                entry["int4_projection_budgets"] = int4_budgets
            if compare_budget or compare_int4_budget:
                entry["budget_match"] = budget
            if mode == "identity":
                entry["max_abs_logit_difference"] = max(
                    (after - before).abs().max().item() for after, before in zip(student, teacher)
                )
                if entry["max_abs_logit_difference"] > 1e-4:
                    raise RuntimeError("compact adapter identity failed")
            report["configs"][name] = entry
            print(name, "PPL", quality["perplexity"], "payload", encoded_bytes,
                  "fit_seconds", round(fit_seconds, 2), flush=True)
        finally:
            restore()
        activation_bench._write_report(args.out, report)

    def attempt(name, constructor, mode, **kwargs):
        try:
            run(name, constructor, mode, **kwargs)
            return True
        except Exception as exc:
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
            restore()
            activation_bench._write_report(args.out, report)
            print(report["failures"][-1], file=sys.stderr, flush=True)
            return False

    if not attempt("identity_custom", lambda i, original: base.build_compact(original, "identity", "cpu"), "identity"):
        return 1
    int4_ok = attempt(
        f"int4_group{QUANT_GROUP_SIZE}",
        lambda i, original: base.build_compact(
            original, "int4", "cpu", quant_group_size=QUANT_GROUP_SIZE,
        ),
        "int4",
    )
    budget_ok = attempt(
        "shared_rank128_group4",
        lambda i, original: base.build_compact(
            original, "shared", "cpu", rank=BUDGET_RANK,
            group_size=GROUP_SIZE, quant_group_size=QUANT_GROUP_SIZE,
        ),
        "shared",
        establish_budget=True,
    )
    for rank, ridge in SELECTED_QR:
        attempt(
            f"activation_qr_rank{rank}_group4_ridge{ridge:g}",
            lambda i, original, r=rank, lam=ridge: _make_compact(
                *_qr_pair(original, captures[i], r, lam), original,
            ),
            "activation",
        )

    if budget_ok:
        for residual in (False, True):
            attempt(
                "adaptive_sparse_budget_rank128" if residual else "adaptive_budget_rank128",
                lambda i, original, res=residual: _make_compact(
                    *adaptive_pair(original, captures[i], per_projection_budgets[i], res), original,
                ),
                "adaptive",
                compare_budget=True,
            )
        if args.ternary_residual:
            attempt(
                "activation_qr_rank64_ternary_budget_rank128",
                lambda i, original: _make_compact(
                    *ternary_pair(original, captures[i], per_projection_budgets[i], 64), original,
                ),
                "residual",
                compare_budget=True,
            )
    if args.ternary_residual and int4_ok:
        attempt(
            "activation_qr_rank128_ternary_budget_int4",
            lambda i, original: _make_compact(
                *ternary_pair(original, captures[i], int4_budgets[i], 128), original,
            ),
            "residual",
            compare_int4_budget=True,
        )

    activation_bench._write_report(args.out, report)
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
