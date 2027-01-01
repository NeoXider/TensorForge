"""Offline Nano MXFP4 routed-expert slice comparison on CPU.

The official packed source is decoded one projection bank at a time for
weight-only fitting and synthetic FP32 projection metrics. No model or router
is loaded, no actual activations are available, and no network is accessed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector_bench
from benchmarks import nano_mxfp4_source as source
from tensorforge.codec import PackedInt4, SharedBasis, pack_int4
from tensorforge.embedding import unique_storage_nbytes
from tensorforge.mxfp4 import MXFP4Bank
from tensorforge.native_int4 import NativeInt4, native_int4_workspace_bytes
from tensorforge.native_lookup import NativeLookup, native_workspace_bytes
from tensorforge.quantized_correction import QuantizedCorrection, _decoded_residual
from tensorforge.randomized_basis import factorize_group_randomized
from tensorforge.vector_codebook import pack_vector_codebook


ROOT = Path(__file__).resolve().parents[1]
LAYER = 5
EXPERT_IDS = tuple(range(16))
EXPECTED_SHAPES = {"w1": (16, 4096, 768), "w2": (16, 768, 4096)}
SOURCE_BYTES = 53_477_376
FIXED_TEXT_REMAINDER_BYTES = 5_466_821_280
MAIN_ROUTED_GROUPS = 28 * 32
RANK = 128
GROUP_SIZE = 16
QUANT_GROUP_SIZE = 64
RANDOMIZED_OPTIONS = dict(oversample=32, power_iterations=1, seed=0, row_chunk=512)
VQ_OPTIONS = dict(scale_group_size=64, codebook_size=256, stages=1, seed=0,
                  sample_size=4096, iterations=6, chunk_size=4096)
MODES = ("source_mxfp4", "int4_group64", "shared_random_rank128_g16", "hybrid_vq16_random_rank128_g16")
OPTIONAL_MODE = "hybrid_vq8_random_rank128_g16"
PROBE_SEED = 1701
PROBE_ROWS = 32


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(w1, w2, manifest):
    if (manifest.get("model_id") != source.MODEL_ID or manifest.get("revision") != source.REVISION
            or manifest.get("layer") != LAYER or tuple(manifest.get("expert_ids", ())) != EXPERT_IDS):
        raise ValueError("benchmark requires the pinned Nano layer5 experts 0..15")
    if (w1.shape != EXPECTED_SHAPES["w1"] or w2.shape != EXPECTED_SHAPES["w2"]
            or w1.nbytes + w2.nbytes != SOURCE_BYTES or manifest.get("packed_payload_bytes") != SOURCE_BYTES):
        raise ValueError("unexpected selected Nano projection geometry or packed bytes")


def check_resources(*, starting=False):
    free = base.free_ram_bytes()
    required = 5 if starting else 3
    if free is None or free < required * 2**30:
        raise RuntimeError(f"at least {required} GiB free host RAM required")
    if shutil.disk_usage(tempfile.gettempdir()).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free temporary disk required")
    return free


def decode_bank(bank: MXFP4Bank) -> torch.Tensor:
    """Materialize one isolated source projection, not the full model."""
    if not isinstance(bank, MXFP4Bank) or bank.packed.device.type != "cpu":
        raise ValueError("expected a CPU MXFP4 bank")
    weights = torch.empty(bank.shape, dtype=torch.float32)
    for idx in range(bank.shape[0]):
        weights[idx].copy_(bank.expert_weight(idx, torch.float32))
    return weights


def fit_variant(mode, source_bank, weights, *, rank=RANK, group_size=GROUP_SIZE):
    if mode == "source_mxfp4":
        return source_bank
    if mode == "int4_group64":
        return tuple(pack_int4(matrix, QUANT_GROUP_SIZE) for matrix in weights)

    def factor(source_weights):
        return factorize_group_randomized(source_weights, rank=rank, group_size=group_size, quantize=True,
                                          quant_group_size=QUANT_GROUP_SIZE, **RANDOMIZED_OPTIONS)

    if mode == "shared_random_rank128_g16":
        return factor(weights)
    if mode in ("hybrid_vq16_random_rank128_g16", OPTIONAL_MODE):
        block_size = 8 if mode == OPTIONAL_MODE else 16
        encoded = pack_vector_codebook(weights, block_size=block_size, **VQ_OPTIONS)
        corrected = factor(_decoded_residual(weights, encoded))
        return QuantizedCorrection(encoded, corrected, "base-first")
    raise ValueError("unknown Nano slice mode")


def _codec_shape(codec):
    return (len(codec), *codec[0].shape) if isinstance(codec, tuple) else codec.shape


def payload_bytes(codec):
    actual = unique_storage_nbytes(vector_bench._codec_tensors(codec))
    claimed = sum(item.nbytes for item in codec) if isinstance(codec, tuple) else codec.nbytes
    if actual != claimed or actual <= 0:
        raise RuntimeError("codec bytes disagree with independent backing storage count")
    return actual


def _roundtrip_equal(original, restored):
    before = list(vector_bench._codec_tensors(original))
    after = list(vector_bench._codec_tensors(restored))
    if len(before) != len(after) or _codec_shape(original) != _codec_shape(restored):
        raise RuntimeError("roundtrip changed codec tensor geometry")
    for left, right in zip(before, after, strict=True):
        if (left.shape != right.shape or left.dtype != right.dtype
                or not torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                   right.contiguous().reshape(-1).view(torch.uint8))):
            raise RuntimeError("roundtrip changed exact codec tensor bytes")


def serialize_roundtrip(codec, folder):
    """Measure the actual separate stored files, then use their loaded codec."""
    folder.mkdir()
    if isinstance(codec, MXFP4Bank):
        path = folder / "mxfp4.safetensors"
        save_file({"packed": codec.packed.contiguous(), "scales": codec.scales.contiguous()}, str(path))
        data = load_file(str(path), device="cpu")
        restored = MXFP4Bank(data["packed"], data["scales"])
    elif isinstance(codec, tuple):
        items = []
        for idx, item in enumerate(codec):
            path = folder / f"expert-{idx:03d}.safetensors"
            item.save(path)
            items.append(PackedInt4.load(path))
        restored = tuple(items)
    else:
        path = folder / "codec.safetensors"
        codec.save(path)
        restored = type(codec).load(path)
    sizes = {path.name: path.stat().st_size for path in sorted(folder.iterdir())}
    _roundtrip_equal(codec, restored)
    if payload_bytes(codec) != payload_bytes(restored) or sum(sizes.values()) < payload_bytes(codec):
        raise RuntimeError("roundtrip payload/serialized size accounting failed")
    return restored, sizes


def expert_weight(codec, idx):
    return codec[idx].dequantize(torch.float32) if isinstance(codec, tuple) else codec.expert_weight(idx, torch.float32)


def apply(codec, idx, inputs):
    return F.linear(inputs, expert_weight(codec, idx)) if isinstance(codec, tuple) else codec.apply(idx, inputs)


def _shared_factors(codec: SharedBasis, idx: int) -> tuple[PackedInt4, PackedInt4]:
    group, member = divmod(idx, codec.group_size)
    basis, coefficient = codec.groups[group].basis, codec.groups[group].coefficients[member]
    if not isinstance(basis, PackedInt4) or not isinstance(coefficient, PackedInt4):
        raise ValueError("native shared projection requires packed INT4 factors")
    return basis, coefficient


def native_apply(codec, idx, inputs, native):
    int4, lookup = native
    if isinstance(codec, tuple):
        return int4.apply(codec[idx], inputs, fallback=False)
    if isinstance(codec, SharedBasis):
        basis, coefficient = _shared_factors(codec, idx)
        return int4.apply(coefficient, int4.apply(basis, inputs, fallback=False), fallback=False)
    if isinstance(codec, QuantizedCorrection):
        vq = lookup.apply(codec.base, idx, inputs, fallback=False)
        return vq + native_apply(codec.correction, idx, inputs, native)
    raise ValueError("no native path for the original MXFP4 source")


def native_workspace(codec, idx, inputs):
    """Per-kernel numerical scratch (not peak process or allocator memory)."""
    if isinstance(codec, tuple):
        stats = native_int4_workspace_bytes(codec[idx], inputs)
        return {"max_explicit_kernel_scratch_bytes": stats["total_explicit_workspace_bytes"],
                "factor_intermediate_bytes": 0, "base_projection_output_bytes": 0,
                "returned_output_bytes": stats["returned_output_bytes"]}
    if isinstance(codec, SharedBasis):
        basis, coefficient = _shared_factors(codec, idx)
        intermediate = torch.empty((*inputs.shape[:-1], basis.shape[0]), dtype=torch.float32)
        first = native_int4_workspace_bytes(basis, inputs)
        second = native_int4_workspace_bytes(coefficient, intermediate)
        return {"max_explicit_kernel_scratch_bytes": max(first["total_explicit_workspace_bytes"], second["total_explicit_workspace_bytes"]),
                "factor_intermediate_bytes": intermediate.numel() * intermediate.element_size(),
                "base_projection_output_bytes": 0, "returned_output_bytes": second["returned_output_bytes"]}
    if isinstance(codec, QuantizedCorrection):
        stats = native_workspace_bytes(codec.base, idx, inputs)
        factor = native_workspace(codec.correction, idx, inputs)
        factor["max_explicit_kernel_scratch_bytes"] = max(factor["max_explicit_kernel_scratch_bytes"],
                                                          stats["total_explicit_workspace_bytes"])
        factor["base_projection_output_bytes"] = stats["returned_output_bytes"]
        return factor
    raise ValueError("native source MXFP4 workspace is unavailable")


def _sse(actual, expected):
    actual, expected = actual.double(), expected.double()
    return float((actual - expected).square().sum()), float(expected.square().sum())


def _relative_sse(results):
    numerator = math.fsum(item[0] for item in results)
    denominator = math.fsum(item[1] for item in results)
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise RuntimeError("nonfinite projection/weight SSE")
    return numerator / denominator if denominator else (0.0 if numerator == 0 else None)


def _time_sweep(project, inputs, expert_count, warmup, repeats):
    def sweep():
        for idx in range(expert_count):
            project(idx, inputs)

    for _ in range(warmup):
        sweep()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        sweep()
        timings.append(time.perf_counter() - start)
    median = statistics.median(timings)
    if not math.isfinite(median) or median <= 0:
        raise RuntimeError("invalid measured sweep duration")
    return {"expert_count": expert_count, "batch_per_expert": inputs.shape[0],
            "warmup": warmup, "repeats": repeats, "sweep_seconds": timings,
            "median_sweep_seconds": median, "expert_rows_per_second": expert_count * inputs.shape[0] / median}


def _metrics(codec, weights, probes, reference_outputs):
    weight_sse, projection_sse, direct_sse = [], [], []
    per_expert = []
    direct_max = 0.0
    for idx in range(weights.shape[0]):
        decoded = expert_weight(codec, idx)
        reconstructed = F.linear(probes, decoded)
        direct = apply(codec, idx, probes)
        weight_sse.append(_sse(decoded, weights[idx]))
        projection_sse.append(_sse(direct, reference_outputs[idx]))
        direct_sse.append(_sse(direct, reconstructed))
        maximum = float((direct - reconstructed).abs().max())
        if not math.isfinite(maximum):
            raise RuntimeError("nonfinite direct/reconstructed projection")
        direct_max = max(direct_max, maximum)
        per_expert.append({"expert_id": idx, "weight_relative_sse": _relative_sse(weight_sse[-1:]),
                           "projection_relative_sse": _relative_sse(projection_sse[-1:])})
    direct_rel = _relative_sse(direct_sse)
    if direct_rel is None or direct_rel > 1e-8:
        raise RuntimeError("direct projection differs from reconstructed stored weight")
    return {"weight_relative_sse": _relative_sse(weight_sse),
            "projection_relative_sse": _relative_sse(projection_sse),
            "direct_vs_reconstructed_max_abs_error": direct_max,
            "direct_vs_reconstructed_relative_sse": direct_rel, "per_expert": per_expert}


def _measure_native(codec, probes, batches, native, warmup, repeats):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        errors = []
        max_abs = 0.0
        for idx in range(_codec_shape(codec)[0]):
            reference = apply(codec, idx, probes)
            actual = native_apply(codec, idx, probes, native)
            errors.append(_sse(actual, reference))
            maximum = float((actual - reference).abs().max())
            if not math.isfinite(maximum):
                raise RuntimeError("nonfinite native/reference projection")
            max_abs = max(max_abs, maximum)
        relative = _relative_sse(errors)
        if relative is None or relative > 1e-6:
            raise RuntimeError("native reference relative SSE exceeded tolerance")
        times = {}
        for batch in batches:
            inputs = probes[:batch]
            entry = _time_sweep(lambda idx, x: native_apply(codec, idx, x, native), inputs,
                                _codec_shape(codec)[0], warmup, repeats)
            workspaces = [native_workspace(codec, idx, inputs) for idx in range(_codec_shape(codec)[0])]
            entry["workspace"] = {key: max(value[key] for value in workspaces) for key in workspaces[0]}
            times[str(batch)] = entry
        return {"threads": 1, "native_fallback": False, "native_vs_reference_relative_sse": relative,
                "native_vs_reference_max_abs_error": max_abs, "timing": times,
                "workspace_scope": "maximum explicit per-kernel numerical scratch and separate intermediate/output bytes; not peak RSS"}
    finally:
        torch.set_num_threads(previous_threads)


@torch.no_grad()
def benchmark_projection(bank, scratch, *, modes=MODES, batches=(1, 8), warmup=1, repeats=3,
                         rank=RANK, group_size=GROUP_SIZE, native=None, checkpoint=None):
    if not modes or any(mode not in (*MODES, OPTIONAL_MODE) for mode in modes):
        raise ValueError("invalid Nano benchmark modes")
    if not batches or any(type(batch) is not int or not 1 <= batch <= PROBE_ROWS for batch in batches):
        raise ValueError("invalid batch sizes")
    if warmup < 0 or repeats < 1:
        raise ValueError("invalid timing settings")
    scratch.mkdir()
    start = time.perf_counter()
    weights = decode_bank(bank)
    decode_seconds = time.perf_counter() - start
    probes = torch.randn(PROBE_ROWS, bank.shape[-1], generator=torch.Generator().manual_seed(PROBE_SEED))
    reference_outputs = [F.linear(probes, matrix) for matrix in weights]
    digest = hashlib.sha256(memoryview(probes.numpy()).cast("B")).hexdigest()
    report = {"shape": list(bank.shape), "source_payload_bytes": bank.nbytes, "logical_weight_count": weights.numel(),
              "reference_decode_seconds": decode_seconds, "probe_rows": PROBE_ROWS, "probe_seed": PROBE_SEED,
              "probe_sha256": digest, "configs": {}, "failures": []}
    for mode in modes:
        check_resources()
        start = time.perf_counter()
        rss_samples = [base.rss_bytes()]
        codec = None
        restored = None
        try:
            codec = fit_variant(mode, bank, weights, rank=rank, group_size=group_size)
            fit_seconds = time.perf_counter() - start
            rss_samples.append(base.rss_bytes())
            if _codec_shape(codec) != bank.shape:
                raise RuntimeError("codec changed logical projection shape")
            restored, files = serialize_roundtrip(codec, scratch / mode)
            payload = payload_bytes(restored)
            del codec
            codec = None
            gc.collect()
            result = {"payload_bytes": payload, "bits_per_weight": 8 * payload / weights.numel(),
                      "serialized_files_bytes": files, "serialized_bytes": sum(files.values()),
                      "fit_seconds": fit_seconds, "roundtrip_exact": True,
                      **_metrics(restored, weights, probes, reference_outputs)}
            if isinstance(restored, SharedBasis):
                result["actual_ranks"] = list(restored.ranks)
            elif isinstance(restored, QuantizedCorrection):
                result.update(actual_ranks=list(restored.correction.ranks), base_payload_bytes=restored.base.nbytes,
                              correction_payload_bytes=restored.correction.nbytes)
            result["reference_timing"] = {str(batch): _time_sweep(lambda idx, x, selected=restored: apply(selected, idx, x), probes[:batch],
                                                                   bank.shape[0], warmup, repeats) for batch in batches}
            if native is not None and mode != "source_mxfp4":
                try:
                    result["native"] = _measure_native(restored, probes, batches, native, warmup, repeats)
                except Exception as exc:
                    result["native_error"] = f"{type(exc).__name__}: {exc}"
                    report["failures"].append(f"{mode} native: {result['native_error']}")
            rss_samples.append(base.rss_bytes())
            result["max_sampled_combined_rss_bytes"] = max((value for value in rss_samples if value is not None), default=None)
            report["configs"][mode] = result
            print(mode, "shape", bank.shape, "bytes", payload, "weight SSE", result["weight_relative_sse"], flush=True)
        except Exception as exc:
            report["failures"].append(f"{mode}: {type(exc).__name__}: {exc}")
            print(report["failures"][-1], file=sys.stderr, flush=True)
        finally:
            del codec, restored
            gc.collect()
            if checkpoint is not None:
                checkpoint(report)
    return report


def extrapolate(projections):
    common = set(projections["w1"]["configs"]) & set(projections["w2"]["configs"])
    return {
        "scope": "arithmetic only: repeated per-16-expert dictionary and factor payload, plus fixed text GGUF remainder; excludes new container metadata",
        "groups": MAIN_ROUTED_GROUPS, "fixed_text_remainder_bytes": FIXED_TEXT_REMAINDER_BYTES,
        "estimates": {
            mode: {"paired_group_payload_bytes": group,
                   "estimated_text_weight_bytes": group * MAIN_ROUTED_GROUPS + FIXED_TEXT_REMAINDER_BYTES}
            for mode in (*MODES, OPTIONAL_MODE) if mode in common
            for group in [sum(projection["configs"][mode]["payload_bytes"] for projection in projections.values())]
        },
    }


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    free = check_resources(starting=True)
    w1, w2, manifest = source.load_nano_slice(args.cache_dir)
    validate_source(w1, w2, manifest)
    report = {
        "schema": 1, "scope": "official packed Nano layer5 expert group reference, weight-only synthetic projections",
        "source": manifest, "source_manifest_sha256": _file_sha256(args.cache_dir / source.MANIFEST_FILE),
        "settings": {"modes": list(MODES) + ([OPTIONAL_MODE] if args.include_vq8 else []), "batches": ([1, 8, 32] if args.batch32 else [1, 8]),
                     "rank": RANK, "group_size": GROUP_SIZE, "quant_group_size": QUANT_GROUP_SIZE,
                     "randomized": RANDOMIZED_OPTIONS, "vq": VQ_OPTIONS, "warmup": 1, "repeats": 3,
                     "reference_threads": 2, "dtype": "float32"},
        "environment": {"device": "cpu", "torch": torch.__version__, "free_ram_at_start_bytes": free},
        "projections": {}, "failures": [],
        "limitations": [
            "MXFP4 source weights are already quantized; error is measured against their decoded values, not unseen original BF16 weights.",
            "Synthetic FP32 projections and all selected expert IDs, no router/activation distribution or model-quality benchmark.",
            "Reference MXFP4 and ordinary INT4 decode a selected expert weight for each projection call; shared factors use direct apply and vector codebooks use selected output tiles.",
            "Timings cover a sweep over all selected experts at a fixed per-expert batch; no LLM token generation, prefill/decode, router or KV cache.",
            "RSS is sampled with source packed tensors, one decoded projection bank and fitting/serialization temporary storage; not peak compact deployment memory.",
            "The extrapolation is arithmetic only with per-group dictionaries; actual full-model quality and runtime remain unmeasured.",
        ],
    }
    native = None
    if args.native_library is not None:
        library = args.native_library.resolve(strict=True)
        native = (NativeInt4(library), NativeLookup(library))
        report["native_library"] = {"sha256": _file_sha256(library), "abi_version": native[0].abi_version,
                                    "threads": 1, "fallback": False}
    try:
        activation._write_report(args.out, report)
        with tempfile.TemporaryDirectory(prefix="tensorforge-nano-slice-") as temp:
            scratch = Path(temp)
            for name, bank in (("w1", w1), ("w2", w2)):
                def checkpoint(value):
                    report["projections"][name] = value
                    activation._write_report(args.out, report)

                check_resources()
                projection = benchmark_projection(bank, scratch / name, modes=tuple(report["settings"]["modes"]),
                                                  batches=tuple(report["settings"]["batches"]), native=native,
                                                  checkpoint=checkpoint)
                report["projections"][name] = projection
                report["failures"].extend(f"{name} {failure}" for failure in projection["failures"])
                activation._write_report(args.out, report)
                gc.collect()
        report["extrapolation"] = extrapolate(report["projections"])
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
        print(report["failures"][-1], file=sys.stderr, flush=True)
    finally:
        activation._write_report(args.out, report)
    print(json.dumps({"out": args.out.name, "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=source.DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_nano_slice_cpu.json")
    parser.add_argument("--native-library", type=Path, help="explicit trusted local native lookup/INT4 library")
    parser.add_argument("--include-vq8", action="store_true", help="add the higher-rate VQ8 hybrid")
    parser.add_argument("--batch32", action="store_true", help="also time batch 32 per expert")
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Nano slice benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
