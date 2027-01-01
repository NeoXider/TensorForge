"""Linear/expert-level benchmark on Mixtral-shaped expert weights.

Measures, with fixed seeded inputs (no checkpoint needed):
- FP32 vs packed-int4 (per expert matrix) vs shared-basis (factorize_group)
  reconstruction error for gate_up [E,2*inter,hidden] and down [E,hidden,inter],
  and end-to-end expert-MLP output error on routed tokens;
- actual codec bytes (``.nbytes`` sum; pickle-to-file size when safe);
- PyTorch-reference timing (warmup + median): int4 dequantizes only experts
  that receive tokens, shared uses ``apply`` -- no full dense stack materialized.

With ``--weights-file`` a real [E,out,in] tensor saved via torch.save is used
instead of synthetic weights. Codec is imported lazily from tensorforge.codec.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def load_codec():
    try:
        from tensorforge.codec import factorize_group, pack_int4

        return pack_int4, factorize_group
    except ModuleNotFoundError:
        # Fallback if tensorforge/__init__.py imports a not-yet-landed sibling.
        import importlib.util
        import sys

        path = Path(__file__).resolve().parent.parent / "tensorforge" / "codec.py"
        spec = importlib.util.spec_from_file_location("tensorforge.codec", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("tensorforge.codec", mod)
        spec.loader.exec_module(mod)
        return mod.pack_int4, mod.factorize_group


def median_time(fn, warmup: int, repeats: int) -> tuple[float, list[float]]:
    for _ in range(max(0, warmup)):
        fn()
    times = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), times


def serialized_bytes(objects) -> tuple[int | None, str]:
    """Actual bytes via codec .save(path) (safetensors) when available; else None."""
    objs = list(objects)
    if not objs:
        return 0, "empty"
    if any(not callable(getattr(o, "save", None)) for o in objs):
        return None, "unavailable_no_save_method"
    try:
        total = 0
        with tempfile.TemporaryDirectory(prefix="tfbench-lin-") as d:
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


def rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def rel_err(ref: torch.Tensor, got: torch.Tensor) -> dict:
    d = (got.float() - ref.float())
    return {"mse": float(d.pow(2).mean().item()),
            "rmse": float(d.pow(2).mean().sqrt().item()),
            "max_abs": float(d.abs().max().item()) if d.numel() else 0.0,
            "rel_rmse_vs_ref_rms": float(d.pow(2).mean().sqrt().item() / ref.float().pow(2).mean().sqrt().item())
            if ref.numel() and ref.float().pow(2).mean() > 0 else None}


def expert_mlp(x, gate_up_w, down_w, act_fn):
    gate, up = F.linear(x, gate_up_w).chunk(2, dim=-1)
    return F.linear(act_fn(gate) * up, down_w)


def routed_tokens(n_tokens, hidden, n_experts, topk, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_tokens, hidden, generator=g)
    idx = torch.randint(0, n_experts, (n_tokens, topk), generator=g)
    w = torch.softmax(torch.randn(n_tokens, topk, generator=g), dim=-1)
    return x, idx, w


def evaluate_mode(kind, gate_up, down, act_fn, x, idx, w, *, rank=128,
                  quant_group_size=64, pack_fn=None, factorize_fn=None,
                  warmup=1, repeats=3) -> dict:
    E = gate_up.shape[0]
    entry: dict = {"fp32_bytes": int((gate_up.numel() + down.numel()) * 4)}
    objs = []
    if kind == "fp32":
        getter_gu = lambda e, t: F.linear(t, gate_up[e])
        getter_dn = lambda e, t: F.linear(t, down[e])
        weight_gu = lambda e: gate_up[e]
        weight_dn = lambda e: down[e]
        entry["codec_nbytes"] = entry["fp32_bytes"]
    elif kind == "int4":
        pack_fn = pack_fn or load_codec()[0]
        pg = [pack_fn(gate_up[e], group_size=quant_group_size) for e in range(E)]
        pd = [pack_fn(down[e], group_size=quant_group_size) for e in range(E)]
        objs = pg + pd
        entry["codec_nbytes"] = int(sum(o.nbytes for o in objs))
        getter_gu = lambda e, t: F.linear(t, pg[e].dequantize(dtype=t.dtype))
        getter_dn = lambda e, t: F.linear(t, pd[e].dequantize(dtype=t.dtype))
        weight_gu = lambda e: pg[e].dequantize(dtype=torch.float32)
        weight_dn = lambda e: pd[e].dequantize(dtype=torch.float32)
    elif kind == "shared":
        factorize_fn = factorize_fn or load_codec()[1]

        def _fact(w_):
            try:
                return factorize_fn(w_, rank=rank, group_size=4, quantize=True,
                                    quant_group_size=quant_group_size)
            except TypeError:
                return factorize_fn(w_, rank=rank, group_size=4, quantize=True)

        bg, bd = _fact(gate_up), _fact(down)
        objs = [bg, bd]
        entry["codec_nbytes"] = int(bg.nbytes + bd.nbytes)
        getter_gu = lambda e, t: bg.apply(e, t)
        getter_dn = lambda e, t: bd.apply(e, t)
        weight_gu = lambda e: bg.expert_weight(e, dtype=torch.float32)
        weight_dn = lambda e: bd.expert_weight(e, dtype=torch.float32)
    else:
        raise ValueError(kind)

    sb, sm = serialized_bytes(objs) if objs else (entry["fp32_bytes"], "fp32_baseline")
    entry["serialized_bytes"] = sb
    entry["serialized_method"] = sm
    entry["memory_note"] = ("source FP32 tensors retained alongside compact objects in this process; "
                             "any RSS here is a combined-evaluation figure, not deployment footprint")
    entry["compression_ratio_vs_fp32"] = entry["fp32_bytes"] / entry["codec_nbytes"] if entry["codec_nbytes"] else None
    entry["gate_up_recon"] = rel_err(gate_up, torch.stack([weight_gu(e) for e in range(E)]))
    entry["down_recon"] = rel_err(down, torch.stack([weight_dn(e) for e in range(E)]))

    def run_routed():
        out = torch.zeros_like(x)
        for e in sorted(set(idx.reshape(-1).tolist())):
            tok, pos = torch.where(idx == e)
            gu = getter_gu(e, x[tok])
            gate, up = gu.chunk(2, dim=-1)
            cur = getter_dn(e, act_fn(gate) * up) * w[tok, pos, None]
            out.index_add_(0, tok, cur)
        return out

    # Full FP32 routed reference:
    def run_ref():
        out = torch.zeros_like(x)
        for e in sorted(set(idx.reshape(-1).tolist())):
            tok, pos = torch.where(idx == e)
            out.index_add_(0, tok, expert_mlp(x[tok], gate_up[e], down[e], act_fn) * w[tok, pos, None])
        return out

    with torch.no_grad():
        entry["routed_mlp_vs_fp32"] = rel_err(run_ref(), run_routed())
        med, times = median_time(run_routed, warmup, repeats)
        med_ref, times_ref = median_time(run_ref, warmup, repeats)
    entry["timing_routed_tokens"] = {
        "mode": "pytorch_reference (per-hit-expert dequantize/apply only)",
        "n_tokens": int(x.shape[0]), "median_s": med, "times_s": times,
        "tokens_per_s": x.shape[0] / med if med else None,
        "fp32_reference_median_s": med_ref, "fp32_reference_times_s": times_ref,
    }
    return entry


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--intermediate", type=int, default=768)
    p.add_argument("--n-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--ranks", default="128")
    p.add_argument("--quant-group-size", type=int, default=64)
    p.add_argument("--weights-file", default=None,
                   help="torch.save file with gate_up/down tensors (real weights)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, min(2, args.threads)))

    if args.weights_file:
        blob = torch.load(args.weights_file, map_location="cpu", weights_only=True)
        gate_up, down = blob["gate_up"].float(), blob["down"].float()
        source = "file"
    else:
        g = torch.Generator().manual_seed(args.seed)
        gate_up = torch.randn(args.experts, 2 * args.intermediate, args.hidden, generator=g) * 0.05
        down = torch.randn(args.experts, args.hidden, args.intermediate, generator=g) * 0.05
        source = "synthetic_seeded"
    x, idx, w = routed_tokens(args.n_tokens, gate_up.shape[2], gate_up.shape[0], topk=2, seed=args.seed + 1)
    ranks = [int(v) for v in str(args.ranks).split(",") if v.strip()]
    modes = {"fp32": {}, "int4_group64": {"kind": "int4"}}
    for r in ranks:
        modes[f"shared_rank{r}"] = {"kind": "shared", "rank": r}
    report = {"source": source, "seed": args.seed,
              "shapes": {"gate_up": list(gate_up.shape), "down": list(down.shape)},
              "torch_threads": torch.get_num_threads(), "timing_kind": "pytorch_reference; not optimized runtime",
              "configs": {}}
    for name, kw in modes.items():
        kind = kw.pop("kind", name) if name == "fp32" else kw.pop("kind")
        try:
            report["configs"][name] = evaluate_mode(kind, gate_up, down, F.silu, x, idx, w,
                                                    quant_group_size=args.quant_group_size,
                                                    warmup=args.warmup, repeats=args.repeats, **kw)
        except Exception as e:
            report["configs"][name] = {"error": f"{type(e).__name__}: {e}"}
    report["rss_bytes_at_end"] = rss_bytes()
    failures = [f"{k}: {v.get('error')}" for k, v in report["configs"].items()
                if isinstance(v, dict) and v.get("error")]
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
