"""Offline TinyMoE runtime comparison using identical VQ/hybrid codec objects.

The native operator handles projections with up to eight selected input rows.
Larger projections use the ordinary reference operator in both fitted modes.
The pinned validation corpus is the existing activation-study corpus, used
here to compare execution paths rather than establish new model quality.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import math
from pathlib import Path
import shutil
import statistics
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
from tensorforge.native_lookup import NativeLookup
from tensorforge.codec import PackedInt4
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.vector_codebook import VectorCodebook


ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 8
PROMPT_LENGTH = 32
DECODE_STEPS = 4
VALIDATION_SHA256 = "b400cc36b99c6a7b08dc97f2235ad474c230e5cf1f0ec3c353c9869f54c66a31"
MODES = ("fp32", "identity_custom", "expert_int4", "vq1x4", "hybrid_base_first_vq1x4")


@dataclass
class DispatchCounter:
    native_calls: int = 0
    row_calls: int = 0
    native_input_rows: int = 0
    row_input_rows: int = 0
    native_factor_calls: int = 0
    native_factor_input_rows: int = 0

    def reset(self) -> None:
        self.native_calls = self.row_calls = self.native_input_rows = self.row_input_rows = 0
        self.native_factor_calls = self.native_factor_input_rows = 0

    def record(self, native: bool, input_rows: int) -> None:
        if native:
            self.native_calls += 1
            self.native_input_rows += input_rows
        else:
            self.row_calls += 1
            self.row_input_rows += input_rows

    def record_native_factor(self, input_rows: int) -> None:
        self.native_factor_calls += 1
        self.native_factor_input_rows += input_rows

    def snapshot(self) -> dict:
        return asdict(self)


class NativeExperts(base.CompactExperts):
    """Switch execution of the same stored codec objects, retaining routing."""

    def __init__(self, compact, native: NativeLookup, counter: DispatchCounter, *, native_int4=None):
        if compact.mode != "shared" or any(not isinstance(codec, (VectorCodebook, QuantizedCorrection))
                                           for codec in (compact.basis_gate, compact.basis_down)):
            raise ValueError("native runtime requires VQ or VQ-correction expert banks")
        super().__init__(compact.act_fn, "shared", basis_gate=compact.basis_gate, basis_down=compact.basis_down)
        self.native = native
        self.counter = counter
        self.native_enabled = False
        self.native_int4 = native_int4
        self.native_factors_enabled = False

    def _project(self, codec, idx: int, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[-1] != codec.shape[-1]:
            raise ValueError("runtime comparison requires matching CPU FP32 input")
        rows = x.numel() // x.shape[-1]
        use_native = self.native_enabled and rows <= THRESHOLD
        self.counter.record(use_native, rows)
        if not use_native:
            return codec.apply(idx, x)
        if isinstance(codec, QuantizedCorrection):
            base_output = self.native.apply(codec.base, idx, x, fallback=False)
            if not self.native_factors_enabled:
                return base_output + codec.correction.apply(idx, x)
            basis, coefficient = codec.correction._select(idx)
            if self.native_int4 is None or not all(isinstance(t, PackedInt4) for t in (basis, coefficient)):
                raise ValueError("native factor runtime requires native INT4 and packed correction factors")
            self.counter.record_native_factor(rows)
            projected = self.native_int4.apply(basis, x, fallback=False)
            self.counter.record_native_factor(rows)
            return base_output + self.native_int4.apply(coefficient, projected, fallback=False)
        return self.native.apply(codec, idx, x, fallback=False)

    def _gate_up(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._project(self.basis_gate, idx, x)

    def _down(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._project(self.basis_down, idx, x)


class NativeInt4Experts(base.CompactExperts):
    """Same packed expert INT4 buffers for row decode and native execution."""

    def __init__(self, compact, native, counter: DispatchCounter):
        if compact.mode != "int4" or not all(isinstance(codec, PackedInt4)
                                              for codec in (*compact.packed_gate, *compact.packed_down)):
            raise ValueError("native INT4 runtime requires packed expert banks")
        super().__init__(compact.act_fn, "int4", packed_gate=compact.packed_gate, packed_down=compact.packed_down)
        self.native = native
        self.counter = counter
        self.native_enabled = False

    def _project(self, codec: PackedInt4, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[-1] != codec.shape[-1]:
            raise ValueError("runtime comparison requires matching CPU FP32 input")
        rows = x.numel() // x.shape[-1]
        use_native = self.native_enabled and rows <= THRESHOLD
        self.counter.record(use_native, rows)
        if use_native:
            return self.native.apply(codec, x, fallback=False)
        return torch.nn.functional.linear(x, codec.dequantize(x.dtype))

    def _gate_up(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._project(self.packed_gate[idx], x)

    def _down(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._project(self.packed_down[idx], x)


def _reset_counter(counter: DispatchCounter | None):
    if counter is not None:
        counter.reset()


def _snapshot_counter(counter: DispatchCounter | None):
    return counter.snapshot() if counter is not None else None


@torch.inference_mode()
def measure_runtime(model, prompt: torch.Tensor, warmup: int, repeats: int,
                    counter: DispatchCounter | None = None) -> dict:
    """Measure prefill and cached decode separately with actual dispatch counts."""
    def prefill():
        _reset_counter(counter)
        started = time.perf_counter()
        model(input_ids=prompt, use_cache=False)
        elapsed = time.perf_counter() - started
        return elapsed, _snapshot_counter(counter)

    def decode():
        # Rebuild the KV cache outside the timed region for every sample.
        _reset_counter(counter)
        past = model(input_ids=prompt, use_cache=True).past_key_values
        if past is None:
            raise RuntimeError("model did not return a KV cache")
        _reset_counter(counter)
        token = prompt[:, -1:]
        started = time.perf_counter()
        for _ in range(DECODE_STEPS):
            past = model(input_ids=token, past_key_values=past, use_cache=True).past_key_values
            if past is None:
                raise RuntimeError("model did not preserve a KV cache")
        elapsed = time.perf_counter() - started
        return elapsed, _snapshot_counter(counter)

    def measure(fn, tokens):
        for _ in range(warmup):
            fn()
        measured = [fn() for _ in range(repeats)]
        times = [item[0] for item in measured]
        median = statistics.median(times)
        if median <= 0:
            raise RuntimeError("reference timer returned a nonpositive duration")
        return {"median_s": median, "times_s": times, "tokens": tokens,
                "tokens_per_s": tokens / median,
                "actual_dispatch_counts_per_sample": [item[1] for item in measured]}

    return {
        "forward_prefill": measure(prefill, prompt.numel()),
        "decode_4steps": {**measure(decode, DECODE_STEPS), "includes_prompt_prefill": False,
                          "token_policy": "repeat identical final prompt token"},
    }


@dataclass
class LogitComparison:
    squared_difference: float = 0.0
    reference_energy: float = 0.0
    maximum: float = 0.0
    top1_matches: int = 0
    positions: int = 0

    def add(self, actual: torch.Tensor, reference: torch.Tensor) -> None:
        if actual.shape != reference.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
            raise ValueError("mismatched or nonfinite row/native logits")
        delta = actual.double() - reference.double()
        self.squared_difference += float(delta.square().sum())
        self.reference_energy += float(reference.double().square().sum())
        self.maximum = max(self.maximum, float(delta.abs().max()))
        self.top1_matches += int((actual.argmax(-1) == reference.argmax(-1)).sum())
        self.positions += math.prod(actual.shape[:-1])

    def report(self) -> dict:
        if self.positions == 0:
            raise ValueError("empty direct logit comparison")
        return {"max_abs_logit_difference": self.maximum,
                "relative_squared_logit_error": (self.squared_difference / self.reference_energy
                                                 if self.reference_energy else None),
                "top1_agreement": self.top1_matches / self.positions,
                "logit_positions_including_final": self.positions}


@torch.inference_mode()
def measure_quality(model, teacher, validation, *, counter=None, retain_logits=False,
                    row_reference=None, identity=False):
    if len(teacher) != len(validation) or (row_reference is not None and len(row_reference) != len(validation)):
        raise ValueError("quality input lengths differ")
    _reset_counter(counter)
    logits = []
    comparison = LogitComparison()
    sums = dict(nll=0.0, top1_teacher_agreement=0.0, kl_teacher_mean=0.0)
    count = 0
    maximum = 0.0
    for index, (target, tokens) in enumerate(zip(teacher, validation, strict=True)):
        student = model(input_ids=tokens, use_cache=False).logits.detach().cpu()
        piece = base.compute_quality([student], [target], [tokens])
        for key in sums:
            sums[key] += piece[key] * piece["n_tokens"]
        count += piece["n_tokens"]
        if row_reference is not None:
            comparison.add(student, row_reference[index])
        if retain_logits:
            logits.append(student)
        if identity:
            maximum = max(maximum, float((student - target).abs().max()))
    if count == 0:
        raise ValueError("no quality prediction targets")
    quality = {key: value / count for key, value in sums.items()}
    quality.update(n_tokens=count, perplexity=math.exp(quality["nll"]))
    if identity:
        quality["max_abs_logit_difference"] = maximum
    return {"quality": quality, "dispatch": _snapshot_counter(counter), "retained_logits": logits,
            "direct_comparison": comparison.report() if row_reference is not None else None}


def _entry(expert, nonexperts, raw, fit_seconds, quality, timing, dispatch, rss_samples):
    payload = expert["expert_payload_bytes_independent"] + nonexperts["weight_storage_bytes"]
    dense_payload = raw["expert_payload_bytes_independent"] + nonexperts["weight_storage_bytes"]
    return {**expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "full_model_payload_bytes": payload,
            "full_model_weight_files_bytes": (expert["expert_serialized_bytes"]
                                               + nonexperts["serialized_weight_files_bytes"]),
            "compression_ratio_vs_fp32_full_model": dense_payload / payload,
            "expert_fit_seconds": fit_seconds, "quality_vs_fp32_teacher": quality,
            "quality_dispatch_counts": dispatch, "timing": timing,
            "max_sampled_combined_rss_bytes": max((v for v in rss_samples if v is not None), default=None)}


def _validate_measurement(quality, timing, repeats, *, identity=False, dispatch_expected=None,
                          native_factors=False, quality_dispatch=None):
    if quality["n_tokens"] != 1024 or not final._quality_finite(quality):
        raise RuntimeError("quality did not score all fixed validation targets")
    if identity and (quality["max_abs_logit_difference"] > 1e-4 or quality["kl_teacher_mean"] > 1e-4):
        raise RuntimeError("routing identity control failed")
    issues = vector.timing_issues(timing, repeats)
    if issues:
        raise RuntimeError("; ".join(issues))
    if dispatch_expected is not None:
        for sample in timing["decode_4steps"]["actual_dispatch_counts_per_sample"]:
            target = "native_calls" if dispatch_expected else "row_calls"
            other = "row_calls" if dispatch_expected else "native_calls"
            if not sample[target] or sample[other] != 0:
                raise RuntimeError("cached decode dispatch counters contradict configured runtime")
        samples = [quality_dispatch]
        for stage in ("forward_prefill", "decode_4steps"):
            samples.extend(timing[stage]["actual_dispatch_counts_per_sample"])
        for sample in samples:
            multiplier = 2 if native_factors else 0
            if (sample["native_factor_calls"] != multiplier * sample["native_calls"]
                    or sample["native_factor_input_rows"] != multiplier * sample["native_input_rows"]):
                raise RuntimeError("factor dispatch counters contradict configured runtime")


def _library_identity(native: NativeLookup) -> dict:
    with native.library.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"sha256": digest, "abi_version": native.abi_version, "native_threads": 1, "fallback": False}


def _require_resources(*, initial: bool):
    free = base.free_ram_bytes()
    if free is None or free < (5 if initial else 3) * 2**30:
        raise RuntimeError("insufficient observed host RAM for the CPU model experiment")
    if initial and shutil.disk_usage(tempfile.gettempdir()).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free temporary disk required")
    return free


@torch.inference_mode()
def run(args) -> int:
    free = _require_resources(initial=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    native = NativeLookup(args.native_library)
    native_int4 = None
    if args.native_int4:
        from tensorforge.native_int4 import NativeInt4

        native_int4 = NativeInt4(args.native_library)
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, validation, evaluation_meta = vector.load_corpus(tokenizer, args.cache_dir, activation_study=True)
    if calibration.token_sha256 != extended.CALIBRATION_SHA256:
        raise ValueError("pinned train calibration token hash changed")
    if evaluation_meta["window_ids_sha256"] != VALIDATION_SHA256:
        raise ValueError("pinned activation-study validation token hash changed")
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    ).to("cpu").eval()
    model.requires_grad_(False)
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    nonexperts = full.nonexpert_accounting(model, originals)
    nonexperts["serialized_weight_files_bytes"] = full.serialize_nonexperts(model, originals)
    raw = vector.raw_expert_accounting(originals)
    raw_entry = {key: value for key, value in raw.items() if key != "original_elements"}
    prompt = validation[0][:, :PROMPT_LENGTH]
    teacher = healing.teacher_logits(model, validation)
    report = {
        "schema": 1, "scope": "same packed expert weights, two CPU execution paths on the existing validation offsets",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "evaluation": evaluation_meta,
                 "validation_start_per_partition": vector.ACTIVATION_VALIDATION_START,
                 "position_definition": "partition index and token offset within its row stream"},
        "settings": {"modes": {mode: vector.mode_settings(mode) for mode in MODES},
                     "threads": args.threads, "warmup": args.warmup, "repeats": args.repeats,
                     "calibration_cap": wiki.CAP, "reservoir_seed": 1701, "native_row_threshold": THRESHOLD,
                     "timing_prompt_tokens": prompt.numel(), "cached_decode_steps": DECODE_STEPS,
                     "native_dispatch_rule": "selected projection with <=8 input rows; otherwise reference codec",
                     "native_int4_pair": args.native_int4, "native_factors": args.native_factors},
        "native_library": _library_identity(native),
        "environment": {"device": "CPU", "dtype": "float32", "torch": torch.__version__,
                        "free_ram_at_start_bytes": free},
        "nonexpert_accounting": nonexperts, "raw_expert_accounting": raw,
        "configs": {}, "matched_runtime_pairs": {}, "failures": [],
        "limitations": [
            "Existing exploratory English Wikipedia validation offsets; no test access or new quality selection.",
            "Native execution changes FP32 summation order and can change close router decisions.",
            "Single-thread native kernel, configured PyTorch thread count for all other operations.",
            "Dispatch instrumentation is included equally in both paired runtime paths; controls have no dispatch counters.",
            "Combined sampled RSS includes original experts, logits and calibration samples; transient peaks can be missed.",
            "Serialized sizes describe weights only; no full executable model archive or production kernel claim.",
        ],
    }

    if native_int4 is not None:
        report["native_library"]["int4_abi_version"] = native_int4.abi_version

    def restore():
        for slot, original in zip(slots, originals, strict=True):
            slot.experts = original

    def publish(name, entry):
        report["configs"][name] = entry
        activation._write_report(args.out, report)
        print(name, "PPL", entry["quality_vs_fp32_teacher"]["perplexity"], "decode tokens/s",
              entry["timing"]["decode_4steps"]["tokens_per_s"], flush=True)

    try:
        started = time.perf_counter()
        captures = activation.capture_model(model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
        report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
        report["calibration_coverage"]["capture_seconds"] = time.perf_counter() - started
        for mode in MODES:
            restore()
            gc.collect()
            _require_resources(initial=False)
            compacts = []
            wrappers = []
            row_logits = None
            quality_result = None
            expert = raw_entry
            rss = [base.rss_bytes()]
            try:
                started = time.perf_counter()
                if mode != "fp32":
                    compacts = [vector.build_variant(mode, source, samples)
                                for source, samples in zip(originals, captures, strict=True)]
                fit_seconds = time.perf_counter() - started if compacts else 0.0
                rss.append(base.rss_bytes())
                if mode not in ("fp32", "identity_custom"):
                    expert = vector.encoded_accounting(compacts, raw["original_elements"])
                int4_pair = mode == "expert_int4" and native_int4 is not None
                factor_runtime = args.native_factors and mode == "hybrid_base_first_vq1x4"
                paired = mode in MODES[-2:] or int4_pair
                counter = DispatchCounter() if paired else None
                if paired:
                    if int4_pair:
                        wrappers = [NativeInt4Experts(compact, native_int4, counter) for compact in compacts]
                    else:
                        wrappers = [NativeExperts(compact, native, counter,
                                                  native_int4=native_int4 if factor_runtime else None)
                                    for compact in compacts]
                    for compact, wrapper in zip(compacts, wrappers, strict=True):
                        if any(left is not right for left, right in zip(
                            vector.codec_objects(compact), vector.codec_objects(wrapper), strict=True,
                        )):
                            raise RuntimeError("runtime wrapper changed a fitted codec object")
                if compacts:
                    for slot, runtime in zip(slots, wrappers if paired else compacts, strict=True):
                        slot.experts = runtime
                runtime_modes = ["row", "native"] if paired else ["row"]
                if factor_runtime:
                    runtime_modes.append("native_factors")
                for runtime_mode in runtime_modes:
                    enabled = runtime_mode != "row"
                    factor_enabled = runtime_mode == "native_factors"
                    for wrapper in wrappers:
                        wrapper.native_enabled = enabled
                        if isinstance(wrapper, NativeExperts):
                            wrapper.native_factors_enabled = factor_enabled
                    quality_result = measure_quality(
                        model, teacher, validation, counter=counter, retain_logits=paired and not enabled,
                        row_reference=row_logits if enabled else None, identity=mode == "identity_custom",
                    )
                    if paired and not enabled:
                        row_logits = quality_result["retained_logits"]
                    rss.append(base.rss_bytes())
                    timing = measure_runtime(model, prompt, args.warmup, args.repeats, counter)
                    quality = quality_result["quality"]
                    _validate_measurement(quality, timing, args.repeats, identity=mode == "identity_custom",
                                          dispatch_expected=enabled if paired else None,
                                          native_factors=factor_enabled, quality_dispatch=quality_result["dispatch"])
                    rss.append(base.rss_bytes())
                    name = f"{mode}_{runtime_mode}" if paired else mode
                    entry = _entry(expert, nonexperts, raw, fit_seconds, quality, timing,
                                   quality_result["dispatch"], rss)
                    if enabled:
                        entry["direct_row_logit_comparison"] = quality_result["direct_comparison"]
                    publish(name, entry)
                if paired:
                    row = report["configs"][f"{mode}_row"]
                    accelerated = report["configs"][f"{mode}_native"]
                    report["matched_runtime_pairs"][mode] = {
                        "same_fitted_codec_objects": True, "fit_count": 1, "fit_seconds": fit_seconds,
                        "expert_payload_bytes": expert["expert_payload_bytes_independent"],
                        "expert_serialized_bytes": expert["expert_serialized_bytes"],
                        "full_model_payload_bytes": row["full_model_payload_bytes"],
                        "full_model_weight_files_bytes": row["full_model_weight_files_bytes"],
                        "direct_row_logit_comparison": accelerated["direct_row_logit_comparison"],
                        "speedup_native_vs_row": {
                            stage: row["timing"][stage]["median_s"] / accelerated["timing"][stage]["median_s"]
                            for stage in ("forward_prefill", "decode_4steps")
                        },
                    }
                    if factor_runtime:
                        fully_native = report["configs"][f"{mode}_native_factors"]
                        report["matched_runtime_pairs"][mode]["native_factors"] = {
                            "direct_row_logit_comparison": fully_native["direct_row_logit_comparison"],
                            "same_fitted_codec_objects": True,
                            "speedup_vs_row": {
                                stage: row["timing"][stage]["median_s"] / fully_native["timing"][stage]["median_s"]
                                for stage in ("forward_prefill", "decode_4steps")
                            },
                            "speedup_vs_native_base": {
                                stage: accelerated["timing"][stage]["median_s"] / fully_native["timing"][stage]["median_s"]
                                for stage in ("forward_prefill", "decode_4steps")
                            },
                        }
                    activation._write_report(args.out, report)
            except Exception as exc:
                report["failures"].append(f"{mode}: {type(exc).__name__}: {exc}")
                activation._write_report(args.out, report)
                print(report["failures"][-1], file=sys.stderr, flush=True)
                if mode in MODES[:3]:
                    break
            finally:
                restore()
                compacts.clear()
                wrappers.clear()
                row_logits = quality_result = compact = wrapper = runtime = None
                gc.collect()
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
        activation._write_report(args.out, report)
    finally:
        restore()
    expected = len(MODES) + 2 + int(args.native_int4) + int(args.native_factors)
    return int(bool(report["failures"]) or len(report["configs"]) != expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-load", action="store_true")
    parser.add_argument("--native-library", type=Path, required=True, help="explicit trusted native library path")
    parser.add_argument("--native-int4", action="store_true", help="include matched native INT4 execution pair")
    parser.add_argument("--native-factors", action="store_true", help="also execute hybrid packed INT4 factors natively")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_native_model_cpu.json")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, choices=(3,), default=3)
    args = parser.parse_args(argv)
    if not args.approve_load or args.warmup < 0:
        parser.error("--approve-load and nonnegative warmup required")
    if args.native_factors and not args.native_int4:
        parser.error("--native-factors requires --native-int4")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Native model benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
