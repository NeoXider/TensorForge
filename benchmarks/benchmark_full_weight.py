"""TinyMoE full-weight fairness experiment on the existing local checkpoint.

All eligible nonexpert matrices, including embeddings and output head, are
packed INT4 for the compared compact variants. Original FP32 routers, norms,
biases and other small tensors remain unchanged. CPU reference only.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

from benchmarks import benchmark_activation as activation_bench
from benchmarks import benchmark_final_holdout as final
from benchmarks import benchmark_real as base
from tensorforge.embedding import (
    PackedInt4Embedding,
    PackedInt4OutputHead,
    PackedInt4Weight,
    pack_embedding_and_head,
    unique_storage_nbytes,
)
from tensorforge.residual import residual_factorize_group


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUANT_GROUP_SIZE = 64
GROUP_SIZE = 4
MIN_LINEAR_ELEMENTS = 4096
HEAD_CHUNK_ROWS = 32768
CALIBRATION_CAP = 192
RIDGE = 1e-2
TARGET_RANK = 128
PRIVATE_SMALL_RANK = 64

# Independent authored evaluation set, fixed before running this experiment;
# earlier calibration, exploratory and final text sets are checked for overlap.
FULL_WEIGHT_HOLDOUT = [
    ("en", "The coach drew three arrows on a chalkboard to illustrate how players could pass around a defender."),
    ("en", "A scale with an empty bowl reads forty grams, so the bowl's mass must be removed from later readings."),
    ("en", "The committee postponed the meeting until Tuesday because the printed agenda contained an incorrect address."),
    ("en", "A circular buffer overwrites the oldest entry when a write arrives after all available slots are occupied."),
    ("en", "The observatory technician adjusted the mirror until a point of light appeared near the center of the image."),
    ("de", "Beim Öffnen der alten Schublade fand die Restauratorin einen sorgfältig gefalteten Zettel mit einer Zeichnung."),
    ("fr", "Un mécanicien compara les deux pièces et remarqua que leur diamètre extérieur était exactement identique."),
    ("es", "La niña separó las semillas en tres montones antes de contarlas para repartirlas entre sus amigos."),
    ("it", "Il pescivendolo sistemò la lavagna davanti alla porta e scrisse i prezzi del mattino."),
    ("pt", "O guarda anotou o número da identificação do veículo antes de abrir o portão."),
    ("nl", "De fotograaf wachtte tot de schaduw van de wolk voorbij was en maakte daarna nog een opname."),
    ("pl", "Pracownik zapisał na tablicy numery paczek, które miały trafić do innego magazynu."),
    ("ja", "工場の担当者は新しい部品の寸法を測り、結果を検査表の空欄に書き込んだ。"),
    ("zh", "维修人员在断开电源以后拆开外壳，并逐一检查连接线是否松动。"),
    ("ar", "قارن المهندس بين الرسمين ثم أشار إلى الموضع الذي ينبغي تعديل زاويته قبل التنفيذ."),
    ("hi", "दुकानदार ने रसीद पढ़कर डिब्बों की संख्या गिनी और बाकी सामान अलग रख दिया।"),
    ("ru", "Исследователь сравнил показания двух приборов, отметил расхождение и повторил измерение при одинаковой температуре."),
    ("ru", "Если очередь ограничена по длине, при переполнении необходимо либо отклонить новую задачу, либо освободить место."),
    ("python", "def unique_in_order(values):\n    seen = set()\n    return [v for v in values if not (v in seen or seen.add(v))]"),
    ("javascript", "const totalCost = entries.reduce((sum, entry) => sum + entry.quantity * entry.price, 0);"),
    ("sql", "SELECT region, SUM(amount) AS total FROM transactions GROUP BY region ORDER BY total DESC;"),
    ("csharp", "public bool InRange(int n, int lo, int hi) { return n >= lo && n <= hi; }"),
    ("json", '{"action":"create_chart","series":[4,8,2],"format":"svg","include_legend":false}'),
    ("bash", 'for item in "$@"; do\n    printf "%s\\n" "$item"\ndone'),
]


def validate_disjoint() -> None:
    current = {text for _, text in FULL_WEIGHT_HOLDOUT}
    if len(current) != 24:
        raise ValueError("full-weight holdout must contain 24 unique texts")
    for previous in (
        base.SENTENCES, activation_bench.CALIBRATION_SENTENCES,
        activation_bench.VALIDATION_SENTENCES, final.FINAL_SENTENCES,
    ):
        if not current.isdisjoint(text for _, text in previous):
            raise ValueError("full-weight holdout overlaps a previous text set")


def _weight_key(t: torch.Tensor) -> tuple:
    return (t.device, t.dtype, t.untyped_storage().data_ptr(),
            t.storage_offset(), tuple(t.shape), tuple(t.stride()))


def pack_nonexperts(model: nn.Module, min_elements: int = MIN_LINEAR_ELEMENTS,
                    group_size: int = QUANT_GROUP_SIZE, head_chunk_rows: int = HEAD_CHUNK_ROWS) -> dict:
    """Replace embedding/head and eligible dense linears outside MoE blocks.

    Every expert/router remains the original module while this policy is
    installed. Check real storage identity for a tied embedding and head.
    """
    if type(min_elements) is not int or min_elements <= 0:
        raise ValueError("min_elements must be a positive integer")
    source_embedding = model.model.embed_tokens
    source_head = model.lm_head
    if not isinstance(source_embedding, nn.Embedding) or not isinstance(source_head, nn.Linear):
        raise TypeError("expected original Mixtral embedding and linear output head")
    embedding, head, tied = pack_embedding_and_head(source_embedding, source_head, group_size, head_chunk_rows)
    if hasattr(model, "config") and bool(model.config.tie_word_embeddings) != tied:
        raise ValueError("configured tie_word_embeddings disagrees with actual storage alias")
    # Capture original objects before replacing any module; keep the original
    # storages alive until the alias table is complete, avoiding pointer reuse.
    originals = list(model.named_modules(remove_duplicate=False))
    encodings = {
        _weight_key(source_embedding.weight): embedding.encoded,
        _weight_key(source_head.weight): head.encoded,
    }
    replacements: dict[int, nn.Module] = {id(source_embedding): embedding, id(source_head): head}
    names = ["model.embed_tokens", "lm_head"]
    model.model.embed_tokens, model.lm_head = embedding, head
    for name, module in originals:
        if not name or name in names:
            continue
        parts = name.split(".")
        if "block_sparse_moe" in parts or "experts" in parts or "router" in parts or "gate" in parts:
            # Preserve the routing and expert parameterization.
            continue
        if not isinstance(module, nn.Linear) or module.weight.numel() < min_elements:
            continue
        if id(module) not in replacements:
            key = _weight_key(module.weight)
            encoded = encodings.get(key)
            if encoded is None:
                encoded = PackedInt4Weight.from_weight(module.weight, group_size)
                encodings[key] = encoded
            replacements[id(module)] = PackedInt4OutputHead(encoded, module.bias, head_chunk_rows)
        owner_name, _, attribute = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        setattr(owner, attribute, replacements[id(module)])
        names.append(name)
    return {
        "packed_module_names": sorted(names),
        "actual_tied_embedding_and_head": tied,
        "encoded_weight_tables": len(encodings),
        "min_linear_elements": min_elements,
        "quant_group_size": group_size,
        "head_chunk_rows": head_chunk_rows,
        "policy": "input/output matrix and eligible outside-MoE linears INT4; routers, norms and other tensors unchanged",
    }


def _nonexpert_state(model: nn.Module, originals: list[nn.Module]) -> tuple:
    excluded = {id(param) for expert in originals for param in expert.parameters()}
    raw = {name: param for name, param in model.named_parameters() if id(param) not in excluded}
    tables = [table for table in model.modules() if isinstance(table, PackedInt4Weight)]
    for name, module in model.named_modules():
        if isinstance(module, PackedInt4OutputHead) and module.bias is not None:
            raw[f"{name}.bias"] = module.bias
    return raw, tables


def nonexpert_accounting(model: nn.Module, originals: list[nn.Module]) -> dict:
    raw, tables = _nonexpert_state(model, originals)
    encoded = [tensor for table in tables for tensor in table.buffers()]
    raw_tensors = list(raw.values())
    dtypes = sorted(set(str(t.dtype) for t in raw_tensors))
    weight_storage = unique_storage_nbytes((*raw_tensors, *encoded))
    runtime_storage = unique_storage_nbytes((*raw_tensors, *encoded, *model.buffers()))
    return {
        "raw_weight_bytes": unique_storage_nbytes(raw_tensors),
        "raw_weight_bytes_by_dtype": {
            dtype: unique_storage_nbytes(t for t in raw_tensors if str(t.dtype) == dtype)
            for dtype in dtypes
        },
        "packed_weight_bytes": unique_storage_nbytes(encoded),
        "weight_storage_bytes": weight_storage,
        "additional_model_buffer_bytes": runtime_storage - weight_storage,
        "unique_encoded_weight_tables": len(tables),
        "weight_note": "actual unique backing tensor storage; tied tables and aliased buffers counted once",
    }


def original_expert_bytes(originals: list[nn.Module]) -> int:
    return unique_storage_nbytes(param for expert in originals for param in expert.parameters())


def serialize_nonexperts(model: nn.Module, originals: list[nn.Module]) -> int:
    """Measure separate packed table files and one raw safetensors file.

    Identical raw views are stored only once. This measured archive payload
    includes headers but intentionally has no full-model runtime manifest.
    """
    from safetensors.torch import save_file
    import tempfile

    raw, tables = _nonexpert_state(model, originals)
    with tempfile.TemporaryDirectory(prefix="tensorforge-nonexperts-") as directory:
        folder = Path(directory)
        for idx, table in enumerate(tables):
            table.packed().save(folder / f"table{idx:03d}.safetensors")
        deduped = {}
        keys = set()
        for name, value in raw.items():
            key = _weight_key(value)
            if key not in keys:
                keys.add(key)
                deduped[name] = value.detach().cpu().contiguous().clone()
        if deduped:
            save_file(deduped, str(folder / "raw.safetensors"))
        return sum(path.stat().st_size for path in folder.glob("*.safetensors"))


def total_payload(nonexperts: dict, experts_bytes: int, expert_serialized: int | None = None,
                  nonexpert_serialized: int | None = None) -> dict:
    return {
        "expert_payload_bytes": experts_bytes,
        "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
        "full_model_payload_bytes": experts_bytes + nonexperts["weight_storage_bytes"],
        "expert_serialized_bytes": expert_serialized,
        "nonexpert_serialized_bytes": nonexpert_serialized,
        "full_model_weight_files_bytes": (
            expert_serialized + nonexpert_serialized
            if expert_serialized is not None and nonexpert_serialized is not None else None
        ),
    }


def _expert_pair(compact) -> tuple:
    return compact.basis_gate, compact.basis_down


def build_private_pair(original, capture, prefit, budgets: tuple[int, int]) -> tuple:
    up, down = capture.inputs()
    result = []
    for weights, calibration, basis, ceiling in (
        (original.gate_up_proj, up, prefit[0], budgets[0]),
        (original.down_proj, down, prefit[1], budgets[1]),
    ):
        codec = residual_factorize_group(
            weights.detach(), calibration=calibration, byte_budget=ceiling,
            residual_bits=2, quant_group_size=QUANT_GROUP_SIZE, prefit=basis,
        )
        if codec.nbytes > ceiling:
            raise RuntimeError("private residual exceeded the predeclared expert payload ceiling")
        result.append(codec)
    return tuple(result)


def budget_summary(compacts, ceilings: list[tuple[int, int]]) -> dict:
    if len(compacts) != len(ceilings):
        raise ValueError("expert budget layer count mismatch")
    actual = 0
    unused = 0
    private = 0
    corrected = 0
    for compact, pair in zip(compacts, ceilings):
        for codec, budget in zip(_expert_pair(compact), pair):
            if codec.nbytes > budget:
                raise RuntimeError("expert codec exceeded budget")
            actual += codec.nbytes
            unused += budget - codec.nbytes
            private += codec.residual_bytes
            corrected += sum(residual is not None for residual in codec.residuals)
    return {"actual_expert_bytes": actual, "unused_expert_bytes": unused,
            "ceiling_expert_bytes": actual + unused,
            "private_residual_bytes": private, "corrected_experts": corrected}


def _measure_timing(report, name, model, prompt, args):
    timing = base.time_forward_decode(model, prompt, "cpu", args.warmup, args.repeats)
    for phase in ("forward_prefill", "decode_4steps"):
        measurement = timing.get(phase, {})
        rate = measurement.get("tokens_per_s")
        if measurement.get("error") or rate is None or not math.isfinite(rate) or rate <= 0:
            reason = measurement.get("error") or "missing or invalid throughput"
            report["failures"].append(f"{name} {phase}: {reason}")
    return timing


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approve-load", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / ".cache" / "huggingface")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "benchmark_full_weight_cpu.json")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args(argv)
    if not args.approve_load:
        p.error("--approve-load required after CPU resource coordination")
    if args.warmup < 0 or args.repeats <= 0:
        p.error("invalid timing repetitions")
    out = args.out.resolve()
    if not out.is_relative_to(PROJECT_ROOT / "results") or out.suffix != ".json" or out.exists():
        p.error("--out must be a new JSON path inside project results")
    validate_disjoint()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    free = base.free_ram_bytes()
    if free is None or free < 3 * 2**30:
        print("REFUSED: needs at least 3 GiB free RAM", file=sys.stderr)
        return 2
    snapshot = activation_bench._snapshot_path(args.cache_dir)
    base.verify_snapshot(str(snapshot), str(args.cache_dir))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=False, local_files_only=True, use_safetensors=True,
        dtype=torch.float32,
    ).to("cpu").eval()
    issues = base.validate_config(model.config)
    if issues:
        raise RuntimeError(f"pinned TinyMoE configuration mismatch: {issues}")
    inputs = activation_bench._tokenize(tokenizer, FULL_WEIGHT_HOLDOUT)
    calibration = activation_bench._tokenize(tokenizer, activation_bench.CALIBRATION_SENTENCES)
    prompt = inputs[0][:, :32]
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    original_experts = original_expert_bytes(originals)
    original_nonexperts = nonexpert_accounting(model, originals)
    teacher = base.evaluate_all(model, inputs, "cpu")
    report = {
        "schema": 1,
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION,
                  "original_fp32_checkpoint_file_bytes": (snapshot / "model.safetensors").stat().st_size,
                  "holdout_sha256": activation_bench._hash_texts(FULL_WEIGHT_HOLDOUT),
                  "holdout_sentences": len(FULL_WEIGHT_HOLDOUT),
                  "holdout_langs": sorted({key for key, _ in FULL_WEIGHT_HOLDOUT}),
                  "calibration_sha256": activation_bench._hash_texts(activation_bench.CALIBRATION_SENTENCES)},
        "settings": {"target_qr_rank": TARGET_RANK, "private_rank": PRIVATE_SMALL_RANK,
                     "ridge": RIDGE, "quant_group_size": QUANT_GROUP_SIZE, "shared_group_size": GROUP_SIZE,
                     "calibration_cap": CALIBRATION_CAP, "calibration_seed": 1701,
                     "warmup": args.warmup, "repeats": args.repeats,
                     "calibration_uses": "original FP32 experts in the same fixed INT4 nonexpert model"},
        "environment": {"device": "cpu", "torch": torch.__version__, "threads": 2},
        "limitations": [
            "New small authored holdout measures teacher fidelity and next-token perplexity only.",
            "Original expert parameters remain resident for rebuilding variants; RSS is combined reference process memory.",
            "Encoded weights are real packed tensor storage. Separate measured safetensors payload files lack a complete runtime manifest.",
            "INT4 reference dense projection transiently decodes weights. Timings are not GGUF or fused kernels.",
            "Router, norms, small tensors and biases remain original FP32; this is comparable within this experiment, not an exact GGUF policy.",
        ],
        "configs": {"fp32": {
            **total_payload(original_nonexperts, original_experts),
            "nonexpert_accounting": original_nonexperts,
            "quality_vs_fp32_teacher": base.compute_quality(teacher, teacher, inputs),
        }},
        "failures": [],
    }
    report["configs"]["fp32"]["timing"] = _measure_timing(report, "fp32", model, prompt, args)
    policy = pack_nonexperts(model)
    nonexperts = nonexpert_accounting(model, originals)
    serialized_nonexperts = serialize_nonexperts(model, originals)
    report["nonexpert_policy"] = policy
    report["fixed_nonexpert_accounting"] = nonexperts
    report["fixed_nonexpert_serialized_bytes"] = serialized_nonexperts

    def restore():
        for slot, original in zip(slots, originals):
            slot.experts = original

    def measure(name, experts_bytes, expert_serialized=None, **extra):
        # The exact same packed nonexpert objects remain in place throughout.
        if nonexpert_accounting(model, originals) != nonexperts:
            raise RuntimeError("nonexpert weights changed across compact variants")
        start = time.perf_counter()
        logits = base.evaluate_all(model, inputs, "cpu")
        elapsed = time.perf_counter() - start
        quality = base.compute_quality(logits, teacher, inputs)
        if not all(math.isfinite(quality[key]) for key in ("nll", "perplexity", "top1_teacher_agreement", "kl_teacher_mean")):
            raise RuntimeError("invalid quality metric")
        entry = {
            **total_payload(nonexperts, experts_bytes, expert_serialized, serialized_nonexperts),
            "quality_vs_fp32_teacher": quality,
            "quality_eval_seconds": elapsed,
            "timing": _measure_timing(report, name, model, prompt, args),
            "combined_rss_bytes": base.rss_bytes(),
            **extra,
        }
        entry["compression_ratio_vs_fp32_payload"] = report["configs"]["fp32"]["full_model_payload_bytes"] / entry["full_model_payload_bytes"]
        report["configs"][name] = entry
        activation_bench._write_report(out, report)
        print(name, "PPL", quality["perplexity"], "full payload", entry["full_model_payload_bytes"], flush=True)

    def run(name, compacts, **extra):
        try:
            restore()
            objects = []
            for slot, compact in zip(slots, compacts):
                slot.experts = compact
                objects.extend(compact.packed_gate)
                objects.extend(compact.packed_down)
                if compact.basis_gate is not None:
                    objects.extend(_expert_pair(compact))
            size = sum(base.compact_bytes(c) for c in compacts)
            serialized, method = base.serialized_bytes(objects)
            if serialized is None:
                raise RuntimeError(f"actual expert codec serialization unavailable: {method}")
            measure(name, size, serialized, expert_serialized_method=method, **extra)
        finally:
            restore()

    try:
        measure("nonexpert_int4_experts_fp32", original_experts)
        # Calibrate on quantized nonexpert activations; never on the holdout.
        captures = activation_bench.capture_model(
            model, originals, calibration, cap=CALIBRATION_CAP, seed=1701,
        )
        report["calibration"] = activation_bench.coverage_summary(captures, cap=CALIBRATION_CAP)
        activation_bench._write_report(out, report)
        start = time.perf_counter()
        int4 = [base.build_compact(original, "int4", "cpu", quant_group_size=QUANT_GROUP_SIZE)
                for original in originals]
        int4_budgets = [
            (sum(o.nbytes for o in c.packed_gate), sum(o.nbytes for o in c.packed_down))
            for c in int4
        ]
        run("full_int4", int4, fit_seconds=time.perf_counter() - start)
        del int4
        gc.collect()

        start = time.perf_counter()
        qr128_pairs = [final._qr_pair(original, capture, TARGET_RANK, RIDGE)
                       for original, capture in zip(originals, captures)]
        qr_budgets = [tuple(codec.nbytes for codec in pair) for pair in qr128_pairs]
        qr128 = [final._make_compact(*pair, original) for pair, original in zip(qr128_pairs, originals)]
        run("nonexpert_int4_qr128", qr128, fit_seconds=time.perf_counter() - start)
        del qr128
        gc.collect()

        start = time.perf_counter()
        private_large = [final._make_compact(
            *build_private_pair(original, capture, prefit, budget), original)
            for original, capture, prefit, budget in zip(originals, captures, qr128_pairs, int4_budgets)]
        run("nonexpert_int4_qr128_private_budget_int4", private_large,
            budget_match=budget_summary(private_large, int4_budgets),
            fit_seconds=time.perf_counter() - start)
        del private_large, qr128_pairs
        gc.collect()

        start = time.perf_counter()
        private_small = []
        for original, capture, budget in zip(originals, captures, qr_budgets):
            prefit = final._qr_pair(original, capture, PRIVATE_SMALL_RANK, RIDGE)
            private_small.append(final._make_compact(
                *build_private_pair(original, capture, prefit, budget), original,
            ))
        run("nonexpert_int4_qr64_private_budget_rank128", private_small,
            budget_match=budget_summary(private_small, qr_budgets),
            fit_seconds=time.perf_counter() - start)
        del private_small
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
        activation_bench._write_report(out, report)
        print(report["failures"][-1], file=sys.stderr, flush=True)
        return 1
    finally:
        restore()
    print(json.dumps({"out": str(out), "configs": list(report["configs"]), "failures": report["failures"]}))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
