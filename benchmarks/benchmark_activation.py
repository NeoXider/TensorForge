"""Offline CPU evaluation of calibration-weighted shared bases on pinned TinyMoE.

The calibration set is authored independently of the baseline's held-out set.
Capture occurs on the original routed model, with bounded per-expert reservoirs
for each input domain (pre-activation gate/up and post-activation down).
No downloads, server ports, GPU allocations, or persistent environment changes.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks import benchmark_real as base
from tensorforge.activation import activation_factorize_group


# Original calibration prompts, fixed for reproducibility and disjoint from
# benchmark_real.SENTENCES. Multiple domains and languages give the tiny
# model's expert router varied examples without external data collection.
CALIBRATION_SENTENCES = [
    ("en", "The engineer inspected the pressure gauge twice before recording the measurements in a notebook."),
    ("en", "A graph with twelve vertices has several cycles; we can traverse it using a queue or a stack."),
    ("en", "To reverse the order of the elements in a Python list, use a slice with a negative step."),
    ("en", "The recipe requires two cups of flour, a spoonful of salt, warm water and a little olive oil."),
    ("en", "Assume every triangle in the drawing has three equal sides. Calculate the length of the perimeter."),
    ("en", "The program reads configuration values from a JSON document and validates their types before starting."),
    ("en", "During the winter festival, children hung paper lanterns along the narrow streets near the town hall."),
    ("en", "A class implements an interface by providing every required method and preserving the documented contracts."),
    ("en", "When dividing a collection into disjoint subsets, the sum of their sizes equals the size of the original set."),
    ("en", "The laboratory assistant labeled the glass bottles and stored the samples at a constant temperature."),
    ("de", "Im Herbst fallen die gelben Blätter von den Bäumen und bedecken die Wege im Stadtpark."),
    ("de", "Für die Berechnung der Fläche multiplizieren wir die Länge des Rechtecks mit seiner Breite."),
    ("fr", "Le cuisinier mélangea les légumes avec du riz avant de présenter le plat à ses invités."),
    ("fr", "Pour télécharger ce fichier, vérifiez d'abord le nom et la taille indiqués dans le catalogue."),
    ("es", "Los estudiantes compararon los mapas y eligieron una ruta diferente para llegar al museo."),
    ("es", "Una función recibe dos números enteros y devuelve el mayor de ambos sin modificar las variables."),
    ("it", "La squadra ha studiato i diagrammi prima di correggere il problema nel circuito elettronico."),
    ("pt", "O fotógrafo ajustou a distância focal e esperou que as nuvens revelassem a luz do sol."),
    ("nl", "De onderzoeker schreef elke observatie op nadat de proef met de vloeistof was afgelopen."),
    ("pl", "Kierowca zatrzymał autobus na przystanku i zaczekał, aż wszyscy pasażerowie wysiądą."),
    ("ja", "雨のあと、子どもたちは公園で水たまりを飛び越えながら家へ帰った。"),
    ("ja", "関数は整数を受け取り、偶数か奇数かを判定して結果を返す。"),
    ("zh", "研究员把实验结果逐条写在表格里，然后比较不同条件下的测量误差。"),
    ("zh", "我们先读取整数数组，再按照大小排序，并输出排在第一位的元素。"),
    ("ar", "فتح الطبيب النافذة ليدخل الهواء النقي ثم نظّم المواعيد في دفتر صغير."),
    ("ar", "إذا كان طول المستطيل خمسة أمتار وعرضه مترين فإن مساحته عشرة أمتار مربعة."),
    ("hi", "शोधकर्ता ने प्रयोग के दौरान तापमान और दबाव को नियमित अंतराल पर दर्ज किया।"),
    ("hi", "कार्यालय का कंप्यूटर चालू होने से पहले सभी फाइलों की सूची जाँचता है।"),
    ("ru", "Инженер проверил чертёж механизма и пересчитал расстояние между креплениями."),
    ("ru", "Функция возвращает список уникальных чисел, сохраняя первоначальный порядок элементов."),
    ("python", "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"),
    ("json", '{"action":"inspect","path":"example.txt","limit":30,"options":{"recursive":false}}'),
]


# Additional validation set authored after the initial holdout experiment.
# It is deliberately separate from both the calibration and earlier holdout.
VALIDATION_SENTENCES = [
    ("en", "The museum curator gently lifted the wooden frame and examined the signature along its edge."),
    ("de", "Zwei Freunde wanderten zum Gipfel und teilten dort ihre mitgebrachten Äpfel."),
    ("fr", "Un enfant observa les fourmis qui transportaient de petites graines jusqu'à leur nid."),
    ("es", "El reloj del ayuntamiento marcó las nueve cuando llegaron los músicos a la plaza."),
    ("it", "La sarta scelse il tessuto azzurro e segnò le misure con un piccolo gesso."),
    ("pt", "O carteiro encontrou uma fotografia antiga entre as cartas que precisava entregar."),
    ("nl", "Een vrijwilliger zette de stoelen in een kring voordat de bijeenkomst begon."),
    ("pl", "Krawcowa nawlekła nitkę na igłę i przyszyła brakujący guzik do kurtki."),
    ("ja", "電車の乗客は窓から遠くの山を眺めながら、次の駅を静かに待った。"),
    ("zh", "年轻的厨师把切好的水果放进碗里，准备给来访的客人做一道甜点。"),
    ("ar", "راقب الطفل طائرة ورقية ملوّنة ترتفع في السماء ثم ركض ليمسك بالخيط."),
    ("hi", "दोपहर की धूप में नाविक ने नदी के किनारे बैठकर अपने जूते ठीक किए।"),
]
CONDITIONING_RIDGES = (1e-4, 1e-2, 1e-1)


def _snapshot_path(cache_dir: Path) -> Path:
    """Only resolve the existing pinned local snapshot; never query the Hub."""
    snapshot = cache_dir / ("models--" + base.MODEL_ID.replace("/", "--")) / "snapshots" / base.PINNED_REVISION
    required = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")
    if any(not (snapshot / name).is_file() for name in required):
        raise FileNotFoundError("pinned local model snapshot is incomplete or absent")
    # Compare against the same hard size cap as the parent benchmark.
    size = sum(path.stat().st_size for path in snapshot.iterdir() if path.is_file())
    if size > base.MAX_DOWNLOAD_BYTES:
        raise ValueError(f"snapshot payload {size} exceeds benchmark cap")
    return snapshot


@dataclass
class ExpertReservoir:
    """Deterministic priority-sampled paired activation rows.

    The largest random priorities are retained across batches, up to cap. The
    same rows are kept for the two projection domains. Counts include discarded
    rows so the report exposes routing coverage and sample clipping.
    """

    cap: int
    seed: int

    def __post_init__(self):
        if self.cap <= 0:
            raise ValueError("cap must be positive")
        self.seen = 0
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.priority: torch.Tensor | None = None
        self.up: torch.Tensor | None = None
        self.down: torch.Tensor | None = None

    @property
    def kept(self) -> int:
        return 0 if self.priority is None else self.priority.numel()

    def add(self, up: torch.Tensor, down: torch.Tensor) -> None:
        if up.ndim != 2 or down.ndim != 2 or up.shape[0] != down.shape[0]:
            raise ValueError("calibration up/down rows must be paired")
        if up.shape[0] == 0:
            return

        up = up.detach().float().cpu()
        down = down.detach().float().cpu()
        count = up.shape[0]
        self.seen += count
        priority = torch.rand(count, generator=self.generator)
        if self.priority is not None:
            priority = torch.cat((self.priority, priority))
            up = torch.cat((self.up, up))
            down = torch.cat((self.down, down))

        selected = priority.topk(min(self.cap, len(priority))).indices
        self.priority = priority[selected]
        self.up = up[selected].contiguous()
        self.down = down[selected].contiguous()


class LayerCapture:
    def __init__(self, experts: int, cap: int, seed: int):
        self.reservoirs = [ExpertReservoir(cap, seed + idx) for idx in range(experts)]

    @torch.no_grad()
    def hook(self, module, args):
        # HF MixtralExperts.forward receives flattened hidden states and the
        # original router's expert indices and weights. Down inputs are the
        # output of SiLU(gate) * up using the original weights.
        hidden, indices, _router_weights = args
        if hidden.device.type != "cpu" or indices.device.type != "cpu":
            raise ValueError("calibration capture is CPU-only")
        if hidden.ndim != 2 or indices.ndim != 2 or hidden.shape[0] != indices.shape[0]:
            raise ValueError("unexpected Mixtral expert dispatch shapes")
        for expert in indices.unique(sorted=True).tolist():
            if not 0 <= expert < len(self.reservoirs):
                raise ValueError(f"unexpected expert index {expert}")
            rows, _slots = torch.where(indices == expert)
            inputs = hidden[rows]
            gate, up = F.linear(inputs, module.gate_up_proj[expert]).chunk(2, dim=-1)
            intermediate = module.act_fn(gate) * up
            self.reservoirs[expert].add(inputs, intermediate)

    def inputs(self) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
        return ([r.up for r in self.reservoirs], [r.down for r in self.reservoirs])

    def summary(self) -> dict:
        return {
            "routed_rows": [r.seen for r in self.reservoirs],
            "retained_rows": [r.kept for r in self.reservoirs],
            "missing_experts": [idx for idx, r in enumerate(self.reservoirs) if r.kept == 0],
            "bytes": sum(
                0 if r.up is None else (
                    r.up.numel() * r.up.element_size()
                    + r.down.numel() * r.down.element_size()
                    + r.priority.numel() * r.priority.element_size()
                ) for r in self.reservoirs
            ),
        }


@torch.no_grad()
def capture_model(model, experts, inputs, cap: int, seed: int = 1701) -> list[LayerCapture]:
    captures = [
        LayerCapture(module.gate_up_proj.shape[0], cap, seed + 1009 * layer)
        for layer, module in enumerate(experts)
    ]
    handles = [
        module.register_forward_pre_hook(capture.hook)
        for module, capture in zip(experts, captures)
    ]
    try:
        model.eval()
        for ids in inputs:
            model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return captures


def coverage_summary(captures: list[LayerCapture], cap: int) -> dict:
    layers = [capture.summary() for capture in captures]
    routed = [count for layer in layers for count in layer["routed_rows"]]
    kept = [count for layer in layers for count in layer["retained_rows"]]
    return {
        "sample_cap_per_expert": cap,
        "experts": len(kept),
        "covered_experts": sum(count > 0 for count in kept),
        "rare_lt8_samples": sum(0 < count < 8 for count in kept),
        "clipped_experts": sum(a > b for a, b in zip(routed, kept)),
        "routed_total": sum(routed),
        "retained_total": sum(kept),
        "samples_per_expert": {
            "min": min(kept), "median": statistics.median(kept), "max": max(kept),
        },
        "capture_payload_bytes": sum(layer["bytes"] for layer in layers),
        "layers": layers,
    }


def _build_activation(original, capture: LayerCapture, rank: int, group_size: int,
                      quant_group_size: int, ridge: float,
                      orthonormalize: bool = False) -> base.CompactExperts:
    up_samples, down_samples = capture.inputs()
    kwargs = dict(
        rank=rank, group_size=group_size, quantize=True,
        quant_group_size=quant_group_size, ridge=ridge, orthonormalize=orthonormalize,
    )
    up = activation_factorize_group(original.gate_up_proj.detach(), up_samples, **kwargs)
    down = activation_factorize_group(original.down_proj.detach(), down_samples, **kwargs)
    return base.CompactExperts(original.act_fn, "shared", basis_gate=up, basis_down=down)


def packed_matrix_bytes(rows: int, cols: int, qgroup: int) -> int:
    groups = math.ceil(cols / qgroup)
    return math.ceil(rows * groups * qgroup / 2) + 2 * rows * groups


def projected_factor_bytes(shapes, rank: int, group_size: int, qgroup: int) -> int:
    """Exact INT4 payload arithmetic for a candidate rank, not a quality estimate.

    Used solely to choose a budget-matched independent rank without fitting a
    full extra sweep. The reported byte count is still checked against the
    actual encoded objects after construction.
    """
    total = 0
    for experts, out, inp in shapes:
        for start in range(0, experts, group_size):
            members = min(group_size, experts - start)
            actual_rank = min(rank, inp, members * out)
            total += packed_matrix_bytes(actual_rank, inp, qgroup)
            total += members * packed_matrix_bytes(out, actual_rank, qgroup)
    return total


def matched_independent_rank(shapes, budget: int, qgroup: int) -> tuple[int, int]:
    upper = max(min(out, inp) for _, out, inp in shapes)
    fits = [
        (r, projected_factor_bytes(shapes, r, 1, qgroup))
        for r in range(1, upper + 1)
    ]
    fits = [(r, size) for r, size in fits if size <= budget]
    if not fits:
        raise ValueError("independent factorization cannot fit comparison budget")
    return fits[-1]


def measure_speed(model, prompt: torch.Tensor, warmup: int, repeats: int) -> dict:
    """Median CPU prefill and cache-decode timing with fixed identical tokens.

    The initial cached prefill is deliberately outside each decode timer.
    Four one-token forward passes reuse the cache and the same fixed input
    token for every model. No text generation/sampling or custom kernels.
    """
    def prefill():
        with torch.no_grad():
            model(input_ids=prompt, use_cache=False)

    med, times = base.median_time(prefill, warmup, repeats)
    result = {
        "forward_prefill": {
            "median_s": med, "times_s": times, "tokens": int(prompt.shape[1]),
            "tokens_per_s": int(prompt.shape[1]) / med,
        },
    }

    def decode_once():
        with torch.no_grad():
            past = model(input_ids=prompt, use_cache=True).past_key_values
            nxt = prompt[:, -1:]
            start = time.perf_counter()
            for _ in range(4):
                past = model(input_ids=nxt, past_key_values=past, use_cache=True).past_key_values
            return time.perf_counter() - start

    try:
        for _ in range(warmup):
            decode_once()
        times = [decode_once() for _ in range(repeats)]
        med = statistics.median(times)
        result["decode_4steps"] = {
            "median_s": med, "times_s": times, "tokens_per_s": 4 / med,
            "note": "initial cached prefill excluded; fixed identical next token",
        }
    except Exception as exc:
        result["decode_4steps"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def _hash_texts(rows) -> str:
    return hashlib.sha256("\n".join(text for _, text in rows).encode()).hexdigest()


def _tokenize(tokenizer, rows: list[tuple[str, str]]) -> list[torch.Tensor]:
    inputs = []
    for _, text in rows:
        ids = tokenizer(text, return_tensors="pt")["input_ids"][:, :64]
        if ids.shape[1] < 2:
            raise ValueError("benchmark text must produce two or more tokens")
        inputs.append(ids)
    return inputs


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true", help="explicit local model work approval")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--conditioning-sweep", action="store_true",
                        help="exploratory QR/ridge sweep on distinct validation texts")
    parser.add_argument("--ranks", default="128,192")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--quant-group-size", type=int, default=64)
    parser.add_argument("--cap", type=int, default=192)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare-independent", action="store_true")
    args = parser.parse_args(argv)
    ranks = sorted(set(int(x) for x in args.ranks.split(",") if x.strip()))
    if (not ranks or min(ranks) <= 0 or args.group_size <= 0 or args.quant_group_size <= 0
            or args.cap <= 0 or args.cap > 256 or args.warmup < 0 or args.repeats <= 0
            or not math.isfinite(args.ridge) or args.ridge <= 0):
        parser.error("invalid rank, group size, sample cap (1..256), ridge, or repeat count")
    original_report = Path("results/benchmark_activation_cpu.json")
    if args.conditioning_sweep:
        if args.out is not None and args.out.resolve() == original_report.resolve():
            parser.error("conditioning sweep must use a separate results file")
        if args.compare_independent:
            parser.error("run matched independent comparison separately")
        args.out = args.out or Path("results/benchmark_activation_conditioning_cpu.json")
    else:
        args.out = args.out or original_report
    if not args.approve_load:
        parser.error("offline benchmark requires --approve-load after resource check")
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    free = base.free_ram_bytes()
    if free is not None and free < 3 * 2**30:
        print("REFUSED: fewer than 3 GiB free RAM", file=sys.stderr)
        return 2
    snapshot = _snapshot_path(args.cache_dir)
    calibration_texts = {text for _, text in CALIBRATION_SENTENCES}
    holdout_texts = {text for _, text in base.SENTENCES}
    validation_texts = {text for _, text in VALIDATION_SENTENCES}
    if (calibration_texts & holdout_texts or calibration_texts & validation_texts
            or holdout_texts & validation_texts):
        raise ValueError("calibration, original holdout and validation sets must be disjoint")
    evaluation_rows = VALIDATION_SENTENCES if args.conditioning_sweep else base.SENTENCES

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=False, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32,
    ).to("cpu")
    model.eval()
    issues = base.validate_config(model.config)
    if issues:
        raise ValueError(f"pinned model config mismatch: {issues}")
    calibration = _tokenize(tokenizer, CALIBRATION_SENTENCES)
    inputs = _tokenize(tokenizer, evaluation_rows)
    prompt = inputs[0][:, :32]
    layers = list(model.model.layers)
    originals = [base.get_moe(layer).experts for layer in layers]
    shapes = [
        tuple(projection.shape) for original in originals
        for projection in (original.gate_up_proj, original.down_proj)
    ]
    accounting = base.model_byte_accounting(model, originals)
    report = {
        "schema": 1,
        "model": {
            "id": base.MODEL_ID, "revision": base.PINNED_REVISION,
            "evaluation_scope": "exploratory_validation" if args.conditioning_sweep else "original_holdout",
            "evaluation_sentences_sha256": _hash_texts(evaluation_rows),
            "evaluation_sentences": len(inputs),
            **({"holdout_sentences_sha256": _hash_texts(evaluation_rows),
                "holdout_sentences": len(inputs)} if not args.conditioning_sweep else
               {"validation_sentences_sha256": _hash_texts(evaluation_rows),
                "validation_sentences": len(inputs)}),
            "calibration_sentences_sha256": _hash_texts(CALIBRATION_SENTENCES),
            "calibration_sentences": len(calibration),
            "calibration_langs": sorted({key for key, _ in CALIBRATION_SENTENCES}),
            "calibration_input_tokens": sum(int(ids.numel()) for ids in calibration),
        },
        "environment": {
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__, "free_ram_bytes_at_start": free,
            "offline": True,
            "timing_kind": "PyTorch reference, explicit dequantized-factor compute; not fused kernels",
        },
        "settings": {
            "ranks": ranks, "group_size": args.group_size, "quant_group_size": args.quant_group_size,
            "ridge": args.ridge, "calibration_cap": args.cap, "reservoir_seed": 1701,
            "speed_repeats": args.repeats, "speed_warmup": args.warmup,
        },
        "model_byte_accounting": accounting,
        "configs": {},
        "failures": [],
        "limitations": [
            "Only the expert tensors are compressed; ordinary nonexpert parameters are identical FP32.",
            "One small, authored, multilingual holdout; its PPL and teacher fidelity are not general model quality.",
            "Calibration uses the original routing and intermediate activations. Approximate earlier layers may shift the inputs/routes of later layers.",
            "RSS observations include original checkpoint, teacher logits and all retained calibration activations. They are not isolated deployment memory measurements.",
            "Quantized and factorized paths use PyTorch reference dequantization, so timing does not measure optimized production kernels.",
        ],
    }

    if args.conditioning_sweep:
        report["settings"]["conditioning_ridges"] = CONDITIONING_RIDGES
        report["limitations"].append(
            "Exploratory conditioning hypotheses arose after observing the original holdout. "
            "These separate validation results can inform choices, but a further untouched "
            "test set is required to estimate the selected variant's generalization."
        )
    teacher = base.evaluate_all(model, inputs, "cpu")
    report["configs"]["fp32"] = {
        "quality_vs_fp32_teacher": base.compute_quality(teacher, teacher, inputs),
        "expert_payload_bytes": accounting["expert_param_bytes"],
        "full_model_param_bytes": accounting["full_param_bytes"],
        "timing": measure_speed(model, prompt, args.warmup, args.repeats),
        "rss_bytes": base.rss_bytes(),
    }

    begin = time.perf_counter()
    captures = capture_model(model, originals, calibration, args.cap)
    report["calibration"] = coverage_summary(captures, args.cap)
    report["calibration"]["capture_seconds"] = time.perf_counter() - begin
    _write_report(args.out, report)
    print("calibration", report["calibration"]["samples_per_expert"], flush=True)

    def restore():
        for layer, original in zip(layers, originals):
            base.get_moe(layer).experts = original

    def run(name, constructor, mode, *, budget_match=None):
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
        if budget_match is not None and encoded_bytes != budget_match["predicted_payload_bytes"]:
            raise RuntimeError("actual independent payload does not match chosen budget arithmetic")
        if budget_match is not None and encoded_bytes > budget_match["reference_payload_bytes"]:
            raise RuntimeError("independent payload exceeded comparison budget")
        try:
            for layer, compact in zip(layers, compacts):
                base.get_moe(layer).experts = compact
            student = base.evaluate_all(model, inputs, "cpu")
            quality = base.compute_quality(student, teacher, inputs)
            if quality["perplexity"] is None or any(
                not math.isfinite(quality[key]) for key in ("nll", "top1_teacher_agreement", "kl_teacher_mean")
            ):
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
                "timing": measure_speed(model, prompt, args.warmup, args.repeats),
                "rss_bytes": base.rss_bytes(),
            }
            if serialized is not None:
                entry["full_model_bytes_with_serialized_experts"] = accounting["nonexpert_param_bytes"] + serialized
            if budget_match is not None:
                entry["budget_match"] = budget_match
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
        _write_report(args.out, report)

    def attempt(name, constructor, mode, **kwargs):
        try:
            run(name, constructor, mode, **kwargs)
            return True
        except Exception as exc:
            report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
            restore()
            _write_report(args.out, report)
            print(report["failures"][-1], file=sys.stderr, flush=True)
            return False

    if not attempt("identity_custom", lambda i, original: base.build_compact(original, "identity", "cpu"), "identity"):
        return 1
    attempt(
        f"int4_group{args.quant_group_size}",
        lambda i, original: base.build_compact(
            original, "int4", "cpu", quant_group_size=args.quant_group_size
        ),
        "int4",
    )

    for rank in ranks:
        attempt(
            f"shared_rank{rank}_group{args.group_size}",
            lambda i, original, r=rank: base.build_compact(
                original, "shared", "cpu", rank=r, group_size=args.group_size,
                quant_group_size=args.quant_group_size,
            ),
            "shared",
        )
        attempt(
            f"activation_rank{rank}_group{args.group_size}",
            lambda i, original, r=rank: _build_activation(
                original, captures[i], r, args.group_size, args.quant_group_size, args.ridge,
            ),
            "activation",
        )

        if args.conditioning_sweep:
            for ridge in CONDITIONING_RIDGES:
                attempt(
                    f"activation_qr_rank{rank}_group{args.group_size}_ridge{ridge:g}",
                    lambda i, original, r=rank, lam=ridge: _build_activation(
                        original, captures[i], r, args.group_size, args.quant_group_size,
                        lam, orthonormalize=True,
                    ),
                    "activation",
                )

    if args.compare_independent:
        ref_rank = 128 if 128 in ranks else ranks[0]
        name = f"activation_rank{ref_rank}_group{args.group_size}"
        if name in report["configs"]:
            reference = report["configs"][name]["expert_payload_bytes"]
            independent_rank, estimate = matched_independent_rank(shapes, reference, args.quant_group_size)
            attempt(
                f"activation_rank{independent_rank}_group1_matched_to_rank{ref_rank}",
                lambda i, original: _build_activation(
                    original, captures[i], independent_rank, 1, args.quant_group_size, args.ridge,
                ),
                "activation",
                budget_match={
                    "reference": name,
                    "reference_payload_bytes": reference,
                    "predicted_payload_bytes": estimate,
                    "unused_bytes": reference - estimate,
                    "note": "nearest lower INT4-packed payload; padding may preclude exact equality",
                },
            )

    _write_report(args.out, report)
    print(json.dumps({"out": str(args.out), "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
