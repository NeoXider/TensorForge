"""Real-checkpoint benchmark for TensorForge compressed Mixtral experts.

Runs the pinned TinyMoE checkpoint (CPU by default, <=2 torch threads),
evaluates FP32 baseline, packed symmetric int4 experts, and shared-basis
(rank sweep) experts with identical non-expert weights/router, and writes a
JSON report. Compact modes are PyTorch *reference* implementations (explicit
dequantize / basis apply per routed expert) -- not an optimized runtime.

Safety gates: model work requires --approve-load (parent resource check),
free RAM >= 3 GiB (unless --allow-low-ram), pinned revision enforced,
repo-size download cap, trust_remote_code=False, no port binding.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL_ID = "FlameF0X/TinyMoE-100m-2x8-retrained"
PINNED_REVISION = "0c1d097c964b949bc0092fa8e99c88c325421167"
MAX_DOWNLOAD_BYTES = 450 * 1024 * 1024
REQUIRED_REPO_FILES = ("config.json",)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")

# Original held-out sentences authored for this harness (not training or
# calibration text, not copied from any corpus). Keep short and fixed.
SENTENCES: list[tuple[str, str]] = [
    ("en", "The lighthouse keeper climbed the spiral stairs before dawn and lit the lamp above the harbour."),
    ("de", "Die Bäckerin öffnete um sechs Uhr den Laden und stellte frisches Brot ins Fenster."),
    ("fr", "Le violoniste accorda son instrument, puis joua une mélodie douce pour les passants."),
    ("es", "La jardinera regó las flores del balcón mientras el tren cruzaba el valle al amanecer."),
    ("it", "Il pescatore riparò la rete sul molo e guardò le nuvole scure sopra il mare."),
    ("pt", "A professora escreveu um problema simples no quadro e pediu à turma que o resolvesse em silêncio."),
    ("nl", "De timmerman mat de plank zorgvuldig af voordat hij hem aan de tafel vastschroefde."),
    ("pl", "Bibliotekarka odłożyła książki na półkę i zamknęła drzwi czytelni na klucz."),
    ("ja", "庭師は朝露に濡れた石畳を掃き、植木鉢を玄関の脇に並べた。"),
    ("zh", "司机在出发前检查了轮胎，然后缓慢地驶出车库，穿过清晨的街道。"),
    ("ar", "خبزت الجدة رغيفا ساخنا ووضعته على الطاولة بجانب الزبدة."),
    ("hi", "माली ने सुबह के समय बगीचे के फूलों को पानी दिया।"),
]


def load_codec():
    try:
        from tensorforge.codec import factorize_group, pack_int4

        return pack_int4, factorize_group
    except ModuleNotFoundError:
        # Fallback if tensorforge/__init__.py imports a not-yet-landed sibling
        # module: load codec.py directly by path (same file, same symbols).
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "tensorforge" / "codec.py"
        spec = importlib.util.spec_from_file_location("tensorforge.codec", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("tensorforge.codec", mod)
        spec.loader.exec_module(mod)
        return mod.pack_int4, mod.factorize_group


def free_ram_bytes() -> int | None:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            s = MEMORYSTATUSEX()
            s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return int(s.ullAvailPhys)
            return None
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
    except Exception:
        return None


def rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        try:
            if os.name == "nt":
                class PMC(ctypes.Structure):
                    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

                p = PMC()
                p.cb = ctypes.sizeof(PMC)
                h = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb):
                    return int(p.WorkingSetSize)
            return None
        except Exception:
            return None


def median_time(fn, warmup: int, repeats: int) -> tuple[float, list[float]]:
    for _ in range(max(0, warmup)):
        fn()
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), times


# ---------------------------------------------------------------- expert swap
class CompactExperts(torch.nn.Module):
    """Drop-in replacement for HF MixtralExperts preserving router semantics.

    Modes: ``identity`` (original tensors, same per-expert select math),
    ``int4`` (per-expert PackedInt4 dequantized only for experts that
    actually receive tokens), ``shared`` (SharedBasis.apply per expert).
    """

    def __init__(self, act_fn, mode: str, *, gate_up=None, down=None,
                 packed_gate=None, packed_down=None, basis_gate=None, basis_down=None):
        super().__init__()
        self.act_fn = act_fn or F.silu
        self.mode = mode
        self.gate_up = gate_up
        self.down = down
        self.packed_gate = packed_gate or []
        self.packed_down = packed_down or []
        self.basis_gate = basis_gate
        self.basis_down = basis_down

    def _gate_up(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return F.linear(x, self.gate_up[idx])
        if self.mode == "int4":
            w = self.packed_gate[idx].dequantize(dtype=x.dtype)
            return F.linear(x, w.to(x.device))
        if self.mode == "shared":
            return self.basis_gate.apply(idx, x)
        raise ValueError(f"unknown mode {self.mode!r}")

    def _down(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return F.linear(x, self.down[idx])
        if self.mode == "int4":
            w = self.packed_down[idx].dequantize(dtype=x.dtype)
            return F.linear(x, w.to(x.device))
        if self.mode == "shared":
            return self.basis_down.apply(idx, x)
        raise ValueError(f"unknown mode {self.mode!r}")

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        if top_k_index.numel() == 0:
            return final
        hits = sorted(set(top_k_index.reshape(-1).tolist()))
        mask = F.one_hot(top_k_index, num_classes=max(hits) + 1).permute(2, 1, 0)
        for e in hits:
            top_k_pos, token_idx = torch.where(mask[e])
            cur = hidden_states[token_idx]
            gate, up = self._gate_up(e, cur).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = self._down(e, cur)
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, cur.to(final.dtype))
        return final


def _maybe_to(obj, device):
    return obj.to(device) if hasattr(obj, "to") else obj


def build_compact(original, mode: str, device, *, rank=128, group_size=4,
                  quant_group_size=64, pack_int4_fn=None, factorize_fn=None) -> CompactExperts:
    if mode == "int4" and pack_int4_fn is None:
        pack_int4_fn = load_codec()[0]
    if mode == "shared" and factorize_fn is None:
        factorize_fn = load_codec()[1]
    act = getattr(original, "act_fn", None) or getattr(original, "act", None) or F.silu
    gate_up = original.gate_up_proj.detach()
    down = original.down_proj.detach()
    if mode == "identity":
        return CompactExperts(act, mode, gate_up=gate_up.to(device), down=down.to(device))
    if mode == "int4":
        pg = [_maybe_to(pack_int4_fn(gate_up[e], group_size=quant_group_size), device) for e in range(gate_up.shape[0])]
        pd = [_maybe_to(pack_int4_fn(down[e], group_size=quant_group_size), device) for e in range(down.shape[0])]
        return CompactExperts(act, mode, packed_gate=pg, packed_down=pd)
    if mode == "shared":
        def _fact(w):
            try:
                return factorize_fn(w, rank=rank, group_size=group_size, quantize=True,
                                    quant_group_size=quant_group_size)
            except TypeError:
                return factorize_fn(w, rank=rank, group_size=group_size, quantize=True)

        bg = _maybe_to(_fact(gate_up), device)
        bd = _maybe_to(_fact(down), device)
        return CompactExperts(act, mode, basis_gate=bg, basis_down=bd)
    raise ValueError(mode)


def compact_bytes(compact: CompactExperts) -> int:
    total = 0
    for o in list(compact.packed_gate) + list(compact.packed_down):
        total += int(o.nbytes)
    for o in (compact.basis_gate, compact.basis_down):
        if o is not None:
            total += int(o.nbytes)
    return total


def serialized_bytes(objects) -> tuple[int | None, str]:
    """Actual on-disk size via codec ``.save(path)`` (safetensors) when available.

    Returns (bytes|None, method). Falls back to reporting None -- never
    estimates. Objects lacking .save yield (None, 'unavailable_no_save_method').
    """
    objs = list(objects)
    if not objs:
        return 0, "empty"
    if any(not callable(getattr(o, "save", None)) for o in objs):
        return None, "unavailable_no_save_method"
    try:
        total = 0
        with tempfile.TemporaryDirectory(prefix="tfbench-") as d:
            for i, o in enumerate(objs):
                p = Path(d) / f"obj{i}.safetensors"
                try:
                    o.save(str(p))
                except TypeError:
                    o.save(p)
                total += p.stat().st_size
        return total, "core_save_safetensors"
    except Exception as e:
        return None, f"save_failed:{type(e).__name__}:{e}"


def model_byte_accounting(model, originals) -> dict:
    """Full-model parameter bytes; tied weights counted once (named_parameters dedupes)."""
    expert_ids = set()
    for o in originals:
        for p in (o.gate_up_proj, o.down_proj):
            expert_ids.add(id(p))
    expert_bytes = nonexpert_bytes = 0
    for _name, p in model.named_parameters():
        b = int(p.numel()) * int(p.element_size())
        if id(p) in expert_ids:
            expert_bytes += b
        else:
            nonexpert_bytes += b
    return {"expert_param_bytes": expert_bytes, "nonexpert_param_bytes": nonexpert_bytes,
            "full_param_bytes": expert_bytes + nonexpert_bytes,
            "note": "named_parameters(remove_duplicate=True): tied embed/lm_head counted once; experts are the only replaced params"}


# ------------------------------------------------------------------- download
def repo_total_bytes(repo_id: str, revision: str) -> tuple[int | None, set[str]]:
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id, revision=revision, files_metadata=True)
    names = {s.rfilename for s in (info.siblings or [])}
    total = sum(int(s.size) for s in (info.siblings or []) if s.size)
    return (total if total else None), names


def check_repo(repo_id: str, revision: str, max_bytes: int = MAX_DOWNLOAD_BYTES,
               info_fn=repo_total_bytes) -> dict:
    if revision != PINNED_REVISION:
        raise ValueError(f"revision must be pinned {PINNED_REVISION}, got {revision!r}")
    total, names = info_fn(repo_id, revision)
    missing = [f for f in REQUIRED_REPO_FILES if f not in names]
    if missing:
        raise ValueError(f"repo missing expected files {missing}")
    if not any(f in names for f in TOKENIZER_FILES):
        raise ValueError("repo missing tokenizer files")
    if not any(f in names for f in WEIGHT_FILES):
        raise ValueError("repo missing weight files")
    if total is not None and total > max_bytes:
        raise ValueError(f"repo total {total} exceeds download cap {max_bytes}")
    return {"total_bytes": total, "files": sorted(names)}


def download_pinned(cache_dir: str, local_only: bool = False) -> str:
    from huggingface_hub import snapshot_download

    info = check_repo(MODEL_ID, PINNED_REVISION)
    if info["total_bytes"] is not None and info["total_bytes"] > MAX_DOWNLOAD_BYTES:
        raise ValueError("download cap exceeded")
    return snapshot_download(
        MODEL_ID, revision=PINNED_REVISION, cache_dir=cache_dir,
        local_files_only=local_only,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"],
    )


# -------------------------------------------------------------------- metrics
def compute_quality(student_logits, teacher_logits, inputs: list[torch.Tensor]) -> dict:
    """NLL/PPL against real next-token ids; top1 + KL against FP32 teacher."""
    nll_sum, ntok, agree, kl_sum = 0.0, 0, 0, 0.0
    for s_log, t_log, ids in zip(student_logits, teacher_logits, inputs):
        s = s_log[0, :-1].float()
        t = t_log[0, :-1].float()
        tgt = ids[0, 1:]
        lp_s = F.log_softmax(s, dim=-1)
        lp_t = F.log_softmax(t, dim=-1)
        nll_sum += float(-lp_s.gather(-1, tgt[:, None]).sum().item())
        kl_sum += float((lp_t.exp() * (lp_t - lp_s)).sum(-1).sum().item())
        agree += int((s.argmax(-1) == t.argmax(-1)).sum().item())
        ntok += int(tgt.numel())
    nll = nll_sum / ntok if ntok else None
    return {
        "n_tokens": ntok,
        "nll": nll,
        "perplexity": float(math.exp(nll)) if nll is not None and nll < 700 else None,
        "top1_teacher_agreement": agree / ntok if ntok else None,
        "kl_teacher_mean": kl_sum / ntok if ntok else None,
    }


def validate_config(cfg) -> list[str]:
    issues = []
    expect = {"num_hidden_layers": 10, "num_local_experts": 8, "hidden_size": 384,
              "intermediate_size": 768, "vocab_size": 32000}
    for k, v in expect.items():
        got = getattr(cfg, k, None)
        if got is not None and got != v:
            issues.append(f"{k}={got} expected {v}")
    return issues


def layer_experts(model):
    layers = model.model.layers
    out = []
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None) or getattr(layer, "mlp", None)
        out.append(moe.experts)
    return out


def get_moe(layer):
    return getattr(layer, "block_sparse_moe", None) or getattr(layer, "mlp", None)


def evaluate_all(model, inputs, device):
    model.eval()
    logits = []
    with torch.no_grad():
        for ids in inputs:
            out = model(input_ids=ids.to(device))
            logits.append(out.logits.detach().cpu())
    return logits


def time_forward_decode(model, prompt_ids, device, warmup, repeats) -> dict:
    result: dict = {}
    model.eval()

    def fwd():
        with torch.no_grad():
            model(input_ids=prompt_ids.to(device), use_cache=False)

    med, times = median_time(fwd, warmup, repeats)
    ntok = int(prompt_ids.shape[1])
    result["forward_prefill"] = {"median_s": med, "times_s": times, "tokens": ntok,
                                  "tokens_per_s": ntok / med if med else None}
    try:
        def decode_steps():
            with torch.no_grad():
                past = model(input_ids=prompt_ids.to(device), use_cache=True).past_key_values
                nxt = prompt_ids[:, -1:]
                t0 = time.perf_counter()
                for _ in range(4):
                    past = model(input_ids=nxt, past_key_values=past, use_cache=True).past_key_values
                return time.perf_counter() - t0

        med_d, times_d = median_time(decode_steps, warmup, repeats)
        result["decode_4steps"] = {"median_s": med_d, "times_s": times_d,
                                    "tokens_per_s": 4 / med_d if med_d else None}
    except Exception as e:  # transformers cache API varies; record, don't fake
        result["decode_4steps"] = {"error": f"{type(e).__name__}: {e}"}
    return result


def reset_peak(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_bytes(device) -> int | None:
    if str(device).startswith("cuda"):
        try:
            return int(torch.cuda.max_memory_allocated())
        except Exception:
            return None
    return rss_bytes()


def fresh_process_probe(ranks, args) -> dict:
    """Separate fresh process (benchmark_linear, synthetic Mixtral-shaped experts)
    reporting its own RSS -- expert-only proof, not a full-model deployment
    footprint. Only runs when explicitly requested (--fresh-process-memory)."""
    import subprocess

    ranks_csv = ",".join(str(r) for r in ranks)
    cmd = [sys.executable, "-m", "benchmarks.benchmark_linear",
           "--ranks", ranks_csv, "--threads", "1", "--repeats", "1", "--warmup", "0"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                              cwd=str(Path(__file__).resolve().parent.parent))
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}: {proc.stderr[-2000:]}"}
        payload = json.loads(proc.stdout[proc.stdout.index("{"):])
        return {"note": "fresh subprocess, synthetic expert tensors only; RSS is child-process "
                        "working set at end of run, excludes full non-expert model and teacher",
                "rss_bytes_at_end": payload.get("rss_bytes_at_end"),
                "configs_codec_nbytes": {k: v.get("codec_nbytes") for k, v in payload.get("configs", {}).items()}}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ----------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approve-load", action="store_true",
                   help="required: parent resource-check permission for download/load")
    p.add_argument("--allow-low-ram", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--cache-dir", default=".cache/huggingface")
    p.add_argument("--out", default="results/benchmark_real.json")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--include-fp16", action="store_true", help="only feasible on CUDA; skipped on CPU")
    p.add_argument("--ranks", default="128", help="comma list, e.g. 64,128,192")
    p.add_argument("--no-int4", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--max-sentences", type=int, default=len(SENTENCES))
    p.add_argument("--quant-group-size", type=int, default=64)
    p.add_argument("--fresh-process-memory", action="store_true",
                   help="optional: spawn fresh benchmark_linear subprocess for separate RSS probe")
    args = p.parse_args(argv)

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    free = free_ram_bytes()
    if not args.approve_load:
        print("REFUSED: pass --approve-load after parent resource check.", file=sys.stderr)
        return 2
    if free is not None and free < 3 * 1024**3 and not args.allow_low_ram:
        print(f"REFUSED: free RAM {free/2**30:.2f} GiB < 3 GiB", file=sys.stderr)
        return 2
    if str(args.device).startswith("cuda"):
        try:
            fbytes, _ = torch.cuda.mem_get_info()
            if fbytes < 4 * 1024**3:
                print(f"REFUSED: free VRAM {fbytes/2**30:.2f} GiB < 4 GiB", file=sys.stderr)
                return 2
        except Exception as e:
            print(f"REFUSED: CUDA check failed {e}", file=sys.stderr)
            return 2

    rank_list = [int(x) for x in str(args.ranks).split(",") if x.strip()]
    sentences = SENTENCES[: args.max_sentences]
    report: dict = {
        "schema": 1,
        "model": {"id": MODEL_ID, "revision": PINNED_REVISION,
                  "sentences_sha256": hashlib.sha256("\n".join(t for _, t in sentences).encode()).hexdigest(),
                  "sentences_n": len(sentences),
                  "langs": sorted({l for l, _ in sentences})},
        "environment": {"device": str(args.device), "torch_threads": torch.get_num_threads(),
                        "torch_version": torch.__version__, "free_ram_bytes_at_start": free,
                        "timing_kind": "pytorch_reference (per-selected-expert dequantize/apply); not optimized runtime/GGUF"},
        "configs": {},
    }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot = download_pinned(args.cache_dir, local_only=args.local_only)
    tok = AutoTokenizer.from_pretrained(snapshot, revision=PINNED_REVISION, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, revision=PINNED_REVISION, trust_remote_code=False,
        torch_dtype=torch.float32 if str(args.device) == "cpu" else torch.float32,
        local_files_only=True,
    ).to(args.device)
    model.eval()
    issues = validate_config(model.config)
    report["environment"]["config_issues"] = issues
    if issues:
        print(f"REFUSED: config mismatch {issues}", file=sys.stderr)
        return 2

    inputs = []
    for _, text in sentences:
        ids = tok(text, return_tensors="pt")["input_ids"][:, :64]
        if ids.shape[1] >= 2:
            inputs.append(ids)
    prompt = inputs[0][:, :32] if inputs else None

    layers = list(model.model.layers)
    originals = [get_moe(l).experts for l in layers]
    byte_acct = model_byte_accounting(model, originals)
    report["model_byte_accounting"] = byte_acct
    expert_fp32_bytes = byte_acct["expert_param_bytes"]
    nonexpert_bytes = byte_acct["nonexpert_param_bytes"]
    PEAK_NOTE = ("combined_evaluation_peak: originals + teacher logits + compact "
                 "variant all retained in this process; NOT a deployment footprint")

    def restore():
        for l, o in zip(layers, originals):
            get_moe(l).experts = o

    def run_config(name, compacts=None, objects_for_serialize=(), extra_bytes_fn=None):
        entry: dict = {"expert_fp32_bytes": expert_fp32_bytes,
                       "nonexpert_param_bytes": nonexpert_bytes,
                       "full_model_fp32_param_bytes": byte_acct["full_param_bytes"],
                       "full_model_param_bytes": byte_acct["full_param_bytes"]}
        try:
            if compacts is not None:
                restore()
                for l, c in zip(layers, compacts):
                    get_moe(l).experts = c
                cb = int(sum(compact_bytes(c) for c in compacts))
                entry["compact_bytes_codec_nbytes"] = cb
                sb, sm = serialized_bytes(list(objects_for_serialize))
                entry["serialized_bytes"] = sb
                entry["serialized_method"] = sm
                entry["compression_ratio_vs_fp32_experts"] = (
                    expert_fp32_bytes / cb if cb else None)
                # Full-model view: non-expert params unchanged (FP32, shared across configs).
                # identity_custom keeps the original FP32 expert tensors, so its
                # full-model bytes are the FP32 total (compact_bytes is 0 by design).
                entry["full_model_param_bytes"] = (byte_acct["full_param_bytes"]
                                                   if name == "identity_custom" else nonexpert_bytes + cb)
                entry["full_model_fp32_param_bytes"] = byte_acct["full_param_bytes"]
                entry["full_model_compression_ratio_vs_fp32"] = (
                    byte_acct["full_param_bytes"] / (nonexpert_bytes + cb)
                    if (nonexpert_bytes + cb) else None)
                if sb is not None:
                    entry["full_model_bytes_with_serialized_experts"] = nonexpert_bytes + sb
            reset_peak(args.device)
            student = evaluate_all(model, inputs, args.device)
            entry["peak_memory_bytes_combined_evaluation"] = peak_bytes(args.device)
            entry["peak_memory_note"] = PEAK_NOTE
            if name != "fp32":
                entry["quality_vs_fp32_teacher"] = compute_quality(student, teacher_logits, inputs)
            else:
                entry["quality_vs_fp32_teacher"] = compute_quality(student, student, inputs)
                entry["nll_own"] = entry["quality_vs_fp32_teacher"]["nll"]
            if prompt is not None:
                entry["timing"] = time_forward_decode(model, prompt, args.device, args.warmup, args.repeats)
            entry["peak_memory_bytes_combined_evaluation_after_timing"] = peak_bytes(args.device)
            return student, entry
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            return None, entry
        finally:
            restore()

    def write_report():
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    teacher_logits, report["configs"]["fp32"] = run_config("fp32")
    if teacher_logits is None:
        report["failures"] = [f"fp32: {report['configs']['fp32'].get('error')}"]
        write_report()
        print(f"FAILED: {report['failures']}", file=sys.stderr)
        return 1

    if args.include_fp16 and str(args.device).startswith("cuda"):
        try:
            model.to(torch.float16)
            _, entry = (None, {})
            entry = {"expert_fp32_bytes": expert_fp32_bytes,
                     "note": "all weights incl. non-expert cast to FP16 (separate baseline)"}
            student = evaluate_all(model, inputs, args.device)
            entry["quality_vs_fp32_teacher"] = compute_quality(student, teacher_logits, inputs)
            if prompt is not None:
                entry["timing"] = time_forward_decode(model, prompt, args.device, args.warmup, args.repeats)
            report["configs"]["fp16"] = entry
        except Exception as e:
            report["configs"]["fp16"] = {"error": f"{type(e).__name__}: {e}"}
        finally:
            model.to(torch.float32)

    # Custom-adapter equivalence (identity through same per-expert math).
    ident = [build_compact(o, "identity", args.device) for o in originals]
    ident_logits, ident_entry = run_config("identity_custom", compacts=ident)
    if ident_logits is not None:
        mx = max(float((a.float() - b.float()).abs().max().item())
                 for a, b in zip(ident_logits, teacher_logits))
        report["equivalence_identity_custom_vs_fp32_max_abs_logit_diff"] = mx
        report["equivalence_tolerance_max_abs"] = 1e-4
        if mx > 1e-4:
            report.setdefault("failures", []).append(
                f"identity_custom equivalence failed: max_abs_logit_diff={mx} > 1e-4")
    else:
        report.setdefault("failures", []).append("identity_custom failed to run")
    report["configs"]["identity_custom"] = ident_entry

    if not args.no_int4:
        compacts, objs = [], []
        for o in originals:
            c = build_compact(o, "int4", args.device, quant_group_size=args.quant_group_size)
            compacts.append(c)
            objs += list(c.packed_gate) + list(c.packed_down)
        _, report["configs"]["int4_group64"] = run_config("int4_group64", compacts, objs)

    for rank in rank_list:
        compacts, objs = [], []
        for o in originals:
            c = build_compact(o, "shared", args.device, rank=rank,
                              quant_group_size=args.quant_group_size)
            compacts.append(c)
            objs += [c.basis_gate, c.basis_down]
        _, report["configs"][f"shared_rank{rank}"] = run_config(f"shared_rank{rank}", compacts, objs)

    if args.fresh_process_memory:
        report["fresh_process_memory_probe"] = fresh_process_probe(rank_list, args)
    # Any errored variant (or recorded failure) => nonzero exit, no success claim.
    failures = list(report.get("failures", []))
    for cname, centry in report["configs"].items():
        if isinstance(centry, dict) and centry.get("error"):
            failures.append(f"{cname}: {centry['error']}")
    report["failures"] = failures
    out = write_report()
    print(json.dumps({"out": str(out), "configs": list(report["configs"]),
                      "equivalence_max_abs": report.get("equivalence_identity_custom_vs_fp32_max_abs_logit_diff"),
                      "failures": failures}))
    if failures:
        print(f"FAILED: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
