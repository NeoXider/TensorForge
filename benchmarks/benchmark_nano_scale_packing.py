"""Lossless indexed-scale packing on two verified Nano MXFP4 expert slices.

Fit the same streamed oriented VQ8/rank128 pair on each pinned layer's packed
source. Change only the VQ scale representation, then prove exact selected
weight reconstruction, stored bytes and projection equivalence. No model or
network is used.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_nano_slice as bench
from benchmarks import nano_mxfp4_source as source
from tensorforge.native_int4 import NativeInt4
from tensorforge.native_lookup import NativeLookup, native_workspace_bytes

ROOT = Path(__file__).resolve().parents[1]
LAYER_EARLY = 5
LAYER_LATE = 66
DEFAULT_EARLY_CACHE = source.DEFAULT_CACHE
DEFAULT_LATE_CACHE = ROOT / ".cache/nano-mxfp4-l66-e0-15"
MODES = {"w1": bench.OUTPUT_D8, "w2": bench.OPTIONAL_MODE}
AUDIT_EXPECTED = {5: {"w1": (43, 6), "w2": (7, 3)}, 66: {"w1": (23, 5), "w2": (12, 4)}}
AUDIT_PAIR_SAVINGS = {5: 2_260_892, 66: 2_260_922}
BATCHES = (1, 8)
WARMUP = 1
REPEATS = 3
REFERENCE_TOLERANCE = 1e-10
NATIVE_REFERENCE_TOLERANCE = 1e-6


def _tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _tensor_sha256(tensor):
    digest = hashlib.sha256()
    header = json.dumps([str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode()
    digest.update(len(header).to_bytes(8, "little"))
    digest.update(header)
    digest.update(memoryview(_tensor_bytes(tensor).numpy()))
    return digest.hexdigest()


def _same_tensor_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_tensor_bytes(a), _tensor_bytes(b))


def _orientation(codec):
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection
    from tensorforge.output_basis import OutputQuantizedCorrection
    from tensorforge.quantized_correction import QuantizedCorrection

    if isinstance(codec, IndexedScaleCorrection):
        return codec.orientation
    if isinstance(codec, OutputQuantizedCorrection):
        return "output"
    if isinstance(codec, QuantizedCorrection):
        return "input"
    raise TypeError("expected a supported Nano hybrid codec")


def _selected_scales(codec, expert):
    from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook

    if isinstance(codec.base, IndexedScaleVectorCodebook):
        return codec.base.selected_scales(expert)
    return codec.base.scales[expert]


def _base_geometry(codec):
    base = codec.base
    return (base.shape, base.block_size, base.scale_group_size, base.codebook_size, base.stages,
            codec.shape, codec.order, _orientation(codec))


def verify_scale_encoding(original, packed, monitor, *, require_identity=False):
    """Prove equality of dictionary, indices, all selected scale bits and unchanged factors."""
    from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection

    if _base_geometry(original) != _base_geometry(packed):
        raise RuntimeError("indexed packing changed hybrid geometry or orientation")
    if not (_same_tensor_bits(original.base.codebooks, packed.base.codebooks)
            and _same_tensor_bits(original.base.codes, packed.base.codes)):
        raise RuntimeError("indexed packing changed vector dictionary or code indices")
    if require_identity and original.correction is not packed.correction:
        raise RuntimeError("scale packing replaced the existing correction object")
    bench._roundtrip_equal(original.correction, packed.correction)
    factor_hash = bench._vector_payload_sha256(original.correction)
    if factor_hash != bench._vector_payload_sha256(packed.correction):
        raise RuntimeError("scale packing changed correction metadata or tensor bytes")
    original_scales, packed_scales = hashlib.sha256(), hashlib.sha256()
    selected_scale_bytes = 0
    for expert in range(original.shape[0]):
        monitor.sample(force=True)
        left, right = original.base.scales[expert], _selected_scales(packed, expert)
        if left.dtype != torch.float16 or not _same_tensor_bits(left, right):
            raise RuntimeError("selected FP16 scale bits changed during packing")
        original_scales.update(bytes.fromhex(_tensor_sha256(left)))
        packed_scales.update(bytes.fromhex(_tensor_sha256(right)))
        selected_scale_bytes = max(selected_scale_bytes, right.numel() * right.element_size())
    original_payload, packed_payload = bench.payload_bytes(original), bench.payload_bytes(packed)
    indexed = isinstance(packed, IndexedScaleCorrection)
    if indexed:
        if not isinstance(packed.base, IndexedScaleVectorCodebook) or packed_payload >= original_payload:
            raise RuntimeError("indexed codec did not strictly reduce payload")
        actual_unique = packed.base.scale_table.numel()
        scale_bits = packed.base.scale_bits
        encoded_scale_bytes = packed.base.scale_table.numel() * packed.base.scale_table.element_size() + packed.base.scale_codes.numel()
    else:
        if (type(packed) is not type(original) or packed_payload != original_payload
                or (require_identity and packed is not original)):
            raise RuntimeError("non-saving scale fallback changed the original codec")
        actual_unique = torch.unique(original.base.scales.contiguous().view(torch.int16)).numel()
        scale_bits = None
        encoded_scale_bytes = original.base.scales.numel() * original.base.scales.element_size()
    original_scale_bytes = original.base.scales.numel() * original.base.scales.element_size()
    if original_payload - packed_payload != original_scale_bytes - encoded_scale_bytes:
        raise RuntimeError("hybrid payload savings differ from the actual scale encoding savings")
    return {"indexed_packing_applied": indexed, "same_codebook_bits": True, "same_code_index_bits": True,
            "codebook_sha256": _tensor_sha256(original.base.codebooks), "code_indices_sha256": _tensor_sha256(original.base.codes),
            "same_selected_fp16_scale_bits": True,
            "original_selected_scale_sha256": original_scales.hexdigest(), "packed_selected_scale_sha256": packed_scales.hexdigest(),
            "same_correction_bits_and_metadata": True, "correction_sha256": factor_hash,
            "actual_unique_scales": actual_unique, "indexed_scale_bits": scale_bits,
            "original_scale_payload_bytes": original_scale_bytes, "encoded_scale_payload_bytes": encoded_scale_bytes,
            "max_selected_fp16_scale_view_bytes": selected_scale_bytes,
            "original_payload_bytes": original_payload, "packed_payload_bytes": packed_payload,
            "saved_payload_bytes": original_payload - packed_payload}


def packed_native_apply(codec, idx, inputs, native):
    """Native VQ via selected exact scale view plus native factors in stored orientation."""
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection

    if not isinstance(codec, IndexedScaleCorrection):
        return bench.native_apply(codec, idx, inputs, native)
    _int4, lookup = native
    selected = codec.base.selected_vector_view(idx)
    vq = lookup.apply(selected, 0, inputs, fallback=False)
    return vq + bench.native_apply(codec.correction, idx, inputs, native)


def packed_native_workspace(codec, idx, inputs):
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection

    if not isinstance(codec, IndexedScaleCorrection):
        return {**bench.native_workspace(codec, idx, inputs), "additional_selected_fp16_scale_view_bytes": 0}
    selected = codec.base.selected_vector_view(idx)
    lookup = native_workspace_bytes(selected, 0, inputs)
    factors = bench.native_workspace(codec.correction, idx, inputs)
    return {**factors,
            "max_explicit_kernel_scratch_bytes": max(lookup["total_explicit_workspace_bytes"], factors["max_explicit_kernel_scratch_bytes"]),
            "base_projection_output_bytes": lookup["returned_output_bytes"],
            "additional_selected_fp16_scale_view_bytes": selected.scales.numel() * selected.scales.element_size()}


def require_indexed_native(native):
    if native is None or not getattr(native[1], "supports_indexed_scales", False):
        raise RuntimeError("direct indexed native comparison requires a library with the indexed-scale native export")


def indexed_native_apply(codec, idx, inputs, native):
    """Direct indexed kernel plus the same native factors; never build a selected FP16 view."""
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection

    require_indexed_native(native)
    if not isinstance(codec, IndexedScaleCorrection):
        raise ValueError("direct indexed native comparison requires an actually indexed scale codec")
    _int4, lookup = native
    vq = lookup.apply_indexed(codec.base, idx, inputs, fallback=False)
    return vq + bench.native_apply(codec.correction, idx, inputs, native)


def indexed_native_workspace(codec, idx, inputs):
    from tensorforge.indexed_scale_correction import IndexedScaleCorrection
    from tensorforge.native_lookup import native_indexed_workspace_bytes

    if not isinstance(codec, IndexedScaleCorrection):
        raise ValueError("direct indexed native workspace requires an indexed scale codec")
    lookup = native_indexed_workspace_bytes(codec.base, idx, inputs)
    factors = bench.native_workspace(codec.correction, idx, inputs)
    return {**factors,
            "max_explicit_kernel_scratch_bytes": max(lookup["total_explicit_workspace_bytes"], factors["max_explicit_kernel_scratch_bytes"]),
            "base_projection_output_bytes": lookup["returned_output_bytes"],
            "additional_selected_fp16_scale_view_bytes": 0,
            **{f"indexed_base_{key}": value for key, value in lookup.items()}}


def _reference_outputs(rows, probes, row_chunk, monitor):
    result = []
    duration = 0.0
    for expert in range(rows.shape[0]):
        monitor.sample(force=True)
        started = time.perf_counter()
        decoded = bench._read_one_expert(rows, expert, row_chunk)
        duration += time.perf_counter() - started
        result.append(F.linear(probes, decoded))
        del decoded
    return result, duration


def _verify_reference_projection(original, packed, rows, probes, reference_outputs, row_chunk, monitor):
    """Actual source SSE and exact reconstructed weight proof one expert at a time."""
    weight_sse, original_output_sse, packed_output_sse = [], [], []
    original_direct_sse, packed_direct_sse, parity_sse = [], [], []
    original_weight_hash, packed_weight_hash = hashlib.sha256(), hashlib.sha256()
    direct_exact = True
    maximum = 0.0
    per_expert = []
    for expert in range(rows.shape[0]):
        monitor.sample(force=True)
        decoded = original.expert_weight(expert, torch.float32)
        digest = _tensor_sha256(decoded)
        original_weight_hash.update(bytes.fromhex(digest))
        reconstructed = F.linear(probes, decoded)
        tiles = [bench._sse(decoded[start:stop], rows.read_rows(expert, start, stop))
                 for start in range(0, rows.shape[1], row_chunk) for stop in (min(start + row_chunk, rows.shape[1]),)]
        weight_sse.append((math.fsum(item[0] for item in tiles), math.fsum(item[1] for item in tiles)))
        del decoded
        decoded = packed.expert_weight(expert, torch.float32)
        packed_digest = _tensor_sha256(decoded)
        packed_weight_hash.update(bytes.fromhex(packed_digest))
        if digest != packed_digest:
            raise RuntimeError("scale packing changed reconstructed FP32 expert weight bits")
        packed_reconstructed = F.linear(probes, decoded)
        del decoded
        # All full decoded matrices have been released before direct apply.
        original_direct = original.apply(expert, probes)
        packed_direct = packed.apply(expert, probes)
        original_output_sse.append(bench._sse(original_direct, reference_outputs[expert]))
        packed_output_sse.append(bench._sse(packed_direct, reference_outputs[expert]))
        original_direct_sse.append(bench._sse(original_direct, reconstructed))
        packed_direct_sse.append(bench._sse(packed_direct, packed_reconstructed))
        parity_sse.append(bench._sse(packed_direct, original_direct))
        expert_exact = _same_tensor_bits(original_direct, packed_direct)
        direct_exact = direct_exact and expert_exact
        difference = float((packed_direct - original_direct).abs().max())
        if not math.isfinite(difference):
            raise RuntimeError("nonfinite reference projection parity")
        maximum = max(maximum, difference)
        per_expert.append({"expert_id": expert, "weight_relative_sse": bench._relative_sse(weight_sse[-1:]),
                           "original_projection_relative_sse": bench._relative_sse(original_output_sse[-1:]),
                           "packed_projection_relative_sse": bench._relative_sse(packed_output_sse[-1:]),
                           "reference_projection_bits_equal": expert_exact})
    parity = bench._relative_sse(parity_sse)
    original_direct = bench._relative_sse(original_direct_sse)
    packed_direct = bench._relative_sse(packed_direct_sse)
    if parity is None or parity > REFERENCE_TOLERANCE or original_direct is None or packed_direct is None or max(original_direct, packed_direct) > 1e-8:
        raise RuntimeError("reference projection parity or stored reconstruction tolerance exceeded")
    weights = bench._relative_sse(weight_sse)
    return {"same_reconstructed_fp32_weight_bits": True, "original_reconstructed_weights_sha256": original_weight_hash.hexdigest(),
            "packed_reconstructed_weights_sha256": packed_weight_hash.hexdigest(),
            "reference_projection_bits_equal": direct_exact, "reference_packed_vs_original_relative_sse": parity,
            "reference_packed_vs_original_max_abs_error": maximum, "reference_parity_relative_sse_tolerance": REFERENCE_TOLERANCE,
            "mx_fp4_oracle": {"original_weight_relative_sse": weights, "packed_weight_relative_sse": weights,
                               "weight_sse_basis": "actual original fit versus source rows; packed decoded weight bits proven identical",
                               "original_projection_relative_sse": bench._relative_sse(original_output_sse),
                               "packed_projection_relative_sse": bench._relative_sse(packed_output_sse),
                               "original_direct_vs_reconstructed_relative_sse": original_direct,
                               "packed_direct_vs_reconstructed_relative_sse": packed_direct},
            "per_expert": per_expert}


def _measure_timings(original, packed, probes, native, monitor, batches=BATCHES, warmup=WARMUP, repeats=REPEATS,
                     *, native_indexed=False):
    if native_indexed:
        require_indexed_native(native)
    result = {"reference_timing": {}}
    for batch in batches:
        inputs = probes[:batch]
        entries = {}
        for name, codec in (("original", original), ("packed", packed)):
            monitor.sample(force=True)
            entries[name] = bench._time_sweep(lambda idx, x, selected=codec: selected.apply(idx, x), inputs,
                                               original.shape[0], warmup, repeats)
            monitor.sample(force=True)
        entries["packed_over_original_median_ratio"] = entries["packed"]["median_sweep_seconds"] / entries["original"]["median_sweep_seconds"]
        result["reference_timing"][str(batch)] = entries
    if native is None:
        return result
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        original_errors, packed_errors, native_parity = [], [], []
        indexed_errors, indexed_vs_original, indexed_vs_view = [], [], []
        exact, indexed_original_exact, indexed_view_exact = True, True, True
        maximum = indexed_original_max = indexed_view_max = 0.0
        for expert in range(original.shape[0]):
            monitor.sample(force=True)
            original_ref = original.apply(expert, probes)
            packed_ref = packed.apply(expert, probes)
            first = bench.native_apply(original, expert, probes, native)
            second = packed_native_apply(packed, expert, probes, native)
            original_errors.append(bench._sse(first, original_ref))
            packed_errors.append(bench._sse(second, packed_ref))
            native_parity.append(bench._sse(second, first))
            exact = exact and _same_tensor_bits(first, second)
            maximum = max(maximum, float((first - second).abs().max()))
            if native_indexed:
                third = indexed_native_apply(packed, expert, probes, native)
                indexed_errors.append(bench._sse(third, packed_ref))
                indexed_vs_original.append(bench._sse(third, first))
                indexed_vs_view.append(bench._sse(third, second))
                indexed_original_exact = indexed_original_exact and _same_tensor_bits(third, first)
                indexed_view_exact = indexed_view_exact and _same_tensor_bits(third, second)
                indexed_original_max = max(indexed_original_max, float((third - first).abs().max()))
                indexed_view_max = max(indexed_view_max, float((third - second).abs().max()))
        original_relative, packed_relative = bench._relative_sse(original_errors), bench._relative_sse(packed_errors)
        parity = bench._relative_sse(native_parity)
        if (original_relative is None or packed_relative is None or max(original_relative, packed_relative) > NATIVE_REFERENCE_TOLERANCE
                or parity is None or parity > REFERENCE_TOLERANCE or not math.isfinite(maximum)):
            raise RuntimeError("strict native/reference or packed/original parity tolerance exceeded")
        indexed_parity = None
        if native_indexed:
            indexed_relative = bench._relative_sse(indexed_errors)
            original_parity = bench._relative_sse(indexed_vs_original)
            view_parity = bench._relative_sse(indexed_vs_view)
            if (indexed_relative is None or indexed_relative > NATIVE_REFERENCE_TOLERANCE
                    or original_parity is None or view_parity is None or max(original_parity, view_parity) > REFERENCE_TOLERANCE
                    or not math.isfinite(indexed_original_max) or not math.isfinite(indexed_view_max)):
                raise RuntimeError("strict direct indexed native parity tolerance exceeded")
            indexed_parity = {"vs_original_bits_equal": indexed_original_exact, "vs_selected_view_bits_equal": indexed_view_exact,
                              "vs_original_relative_sse": original_parity, "vs_selected_view_relative_sse": view_parity,
                              "vs_original_max_abs_error": indexed_original_max, "vs_selected_view_max_abs_error": indexed_view_max,
                              "vs_reference_relative_sse": indexed_relative,
                              "native_parity_relative_sse_tolerance": REFERENCE_TOLERANCE,
                              "native_reference_relative_sse_tolerance": NATIVE_REFERENCE_TOLERANCE,
                              "fallback": False}
        native_timing = {}
        for batch in batches:
            inputs = probes[:batch]
            monitor.sample(force=True)
            first = bench._time_sweep(lambda idx, x: bench.native_apply(original, idx, x, native), inputs,
                                      original.shape[0], warmup, repeats)
            monitor.sample(force=True)
            second = bench._time_sweep(lambda idx, x: packed_native_apply(packed, idx, x, native), inputs,
                                       packed.shape[0], warmup, repeats)
            monitor.sample(force=True)
            initial_work = [bench.native_workspace(original, idx, inputs) for idx in range(original.shape[0])]
            packed_work = [packed_native_workspace(packed, idx, inputs) for idx in range(packed.shape[0])]
            entry = {"original": first, "packed": second,
                     "packed_over_original_median_ratio": second["median_sweep_seconds"] / first["median_sweep_seconds"],
                     "original_workspace": {key: max(value[key] for value in initial_work) for key in initial_work[0]},
                     "packed_workspace": {key: max(value[key] for value in packed_work) for key in packed_work[0]}}
            if native_indexed:
                monitor.sample(force=True)
                direct = bench._time_sweep(lambda idx, x: indexed_native_apply(packed, idx, x, native), inputs,
                                           packed.shape[0], warmup, repeats)
                monitor.sample(force=True)
                workspaces = [indexed_native_workspace(packed, idx, inputs) for idx in range(packed.shape[0])]
                original_s, selected_view_s, indexed_s = (first["median_sweep_seconds"], second["median_sweep_seconds"],
                                                         direct["median_sweep_seconds"])
                entry.update(indexed_direct=direct,
                             indexed_direct_over_original_median_ratio=indexed_s / original_s,
                             indexed_direct_over_selected_view_median_ratio=indexed_s / selected_view_s,
                             indexed_direct_speedup_vs_original=original_s / indexed_s,
                             indexed_direct_speedup_vs_selected_view=selected_view_s / indexed_s,
                             indexed_direct_workspace={key: max(value[key] for value in workspaces) for key in workspaces[0]})
            native_timing[str(batch)] = entry
        result["native"] = {"threads": 1, "fallback": False, "packed_vs_original_bits_equal": exact,
                            "packed_vs_original_max_abs_error": maximum, "packed_vs_original_relative_sse": parity,
                            "original_vs_reference_relative_sse": original_relative, "packed_vs_reference_relative_sse": packed_relative,
                            "native_reference_relative_sse_tolerance": NATIVE_REFERENCE_TOLERANCE,
                            "timing": native_timing,
                            "workspace_scope": "explicit per-kernel numeric workspace and separate selected decoded FP16 scale view, intermediate and returned bytes; not allocation peak"}
        if native_indexed:
            result["native"]["indexed_direct_parity"] = indexed_parity
            result["native"]["indexed_direct_workspace_scope"] = (
                "explicit native indexed-base scratch/copies and separate factor intermediate/output bytes; no Python FP16 selected-scale view"
            )
    except bench.StreamedResourceError:
        raise
    except Exception as exc:
        result["native_error"] = type(exc).__name__
        print(f"native timing/equivalence: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        torch.set_num_threads(previous_threads)
    return result


@torch.no_grad()
def benchmark_bank(bank, mode, scratch, monitor, *, rank=bench.RANK, group_size=bench.GROUP_SIZE,
                   row_chunk=bench.STREAM_ROW_CHUNK, native=None, batches=BATCHES, warmup=WARMUP, repeats=REPEATS,
                   native_indexed=False):
    from tensorforge.indexed_scale_correction import pack_hybrid_scales

    if native_indexed:
        require_indexed_native(native)

    if mode not in MODES.values():
        raise ValueError("unsupported fixed Nano scale packing mode")
    if row_chunk <= 0 or warmup < 0 or repeats < 1 or not batches or any(not 1 <= batch <= bench.PROBE_ROWS for batch in batches):
        raise ValueError("invalid bounded row/timing parameters")
    scratch.mkdir()
    start_sample = len(monitor.observations)
    monitor.sample(force=True)
    rows = bench.guarded_row_source(bank, monitor)
    probes = torch.randn(bench.PROBE_ROWS, bank.shape[-1], generator=torch.Generator().manual_seed(bench.PROBE_SEED))
    reference_outputs, reference_decode_seconds = _reference_outputs(rows, probes, row_chunk, monitor)
    started = time.perf_counter()
    fitted = bench.fit_streamed_variant(mode, bank, rows, rank=rank, group_size=group_size, row_chunk=row_chunk, monitor=monitor)
    fit_seconds = time.perf_counter() - started
    monitor.sample(force=True)
    original, original_files = bench.serialize_roundtrip(fitted, scratch / "original")
    del fitted
    gc.collect()
    monitor.sample(force=True)
    started = time.perf_counter()
    packed = pack_hybrid_scales(original)
    packing_seconds = time.perf_counter() - started
    before_roundtrip = verify_scale_encoding(original, packed, monitor, require_identity=True)
    correction_alias_preserved = original.correction is packed.correction
    monitor.sample(force=True)
    restored, packed_files = bench.serialize_roundtrip(packed, scratch / "packed")
    del packed
    gc.collect()
    monitor.sample(force=True)
    encoding = verify_scale_encoding(original, restored, monitor)
    if encoding != before_roundtrip:
        raise RuntimeError("indexed scale codec proof changed after serialization roundtrip")
    quality = _verify_reference_projection(original, restored, rows, probes, reference_outputs, row_chunk, monitor)
    result = {"mode": mode, "shape": list(bank.shape), "source_payload_bytes": bank.nbytes,
              "fit_seconds": fit_seconds, "scale_packing_seconds": packing_seconds, "reference_decode_seconds": reference_decode_seconds,
              "probe_sha256": hashlib.sha256(memoryview(probes.numpy()).cast("B")).hexdigest(),
              "scale_encoding_proof": {**encoding, "original_correction_object_preserved": correction_alias_preserved,
                                       "both_serialization_roundtrips_exact": True},
              "serialized": {"original_files_bytes": original_files, "packed_files_bytes": packed_files,
                             "original_bytes": sum(original_files.values()), "packed_bytes": sum(packed_files.values()),
                             "saved_bytes": sum(original_files.values()) - sum(packed_files.values())},
              "quality_equivalence": quality,
              "memory_components": bench.streamed_memory_components(bank.shape, rank, group_size, row_chunk,
                                                                     include_output=mode == MODES["w1"])}
    try:
        result.update(_measure_timings(original, restored, probes, native, monitor, batches, warmup, repeats,
                                       native_indexed=native_indexed))
    except bench.StreamedResourceError:
        raise
    except Exception as exc:
        result["timing_error"] = type(exc).__name__
        print(f"timing: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    result["resource_samples"] = monitor.summary(start_sample)
    return result


def compare_audit(layer, projection, bank_report):
    expected_unique, expected_bits = AUDIT_EXPECTED[layer][projection]
    actual = bank_report["scale_encoding_proof"]
    return {"expected_unique_scale_values": expected_unique, "expected_scale_bits": expected_bits,
            "actual_unique_scale_values": actual["actual_unique_scales"], "actual_scale_bits": actual["indexed_scale_bits"],
            "matches_prior_scale_audit": (actual["actual_unique_scales"], actual["indexed_scale_bits"]) == (expected_unique, expected_bits)}


def extrapolate_layer(layer, projections):
    if set(projections) != set(MODES):
        raise ValueError("paired Nano layer needs both fixed projection banks")
    original = sum(block["scale_encoding_proof"]["original_payload_bytes"] for block in projections.values())
    packed = sum(block["scale_encoding_proof"]["packed_payload_bytes"] for block in projections.values())
    saved = original - packed
    expected = AUDIT_PAIR_SAVINGS[layer]
    return {"scope": "hypothetical uniform paired-group text-weight sizing, no actual full Nano model",
            "original_paired_group_payload_bytes": original, "packed_paired_group_payload_bytes": packed,
            "saved_paired_group_payload_bytes": saved, "expected_prior_audit_savings_bytes": expected,
            "matches_prior_audit_savings": saved == expected, "main_routed_groups": bench.MAIN_ROUTED_GROUPS,
            "fixed_text_remainder_bytes": bench.FIXED_TEXT_REMAINDER_BYTES,
            "estimated_original_text_weight_bytes": original * bench.MAIN_ROUTED_GROUPS + bench.FIXED_TEXT_REMAINDER_BYTES,
            "estimated_packed_text_weight_bytes": packed * bench.MAIN_ROUTED_GROUPS + bench.FIXED_TEXT_REMAINDER_BYTES}


def hash_only_receipt(manifest, cache_dir):
    return {"model_id": manifest["model_id"], "revision": manifest["revision"], "layer": manifest["layer"],
            "expert_ids": list(manifest["expert_ids"]), "packed_payload_bytes": manifest["packed_payload_bytes"],
            "source_manifest_sha256": bench._file_sha256(cache_dir / source.MANIFEST_FILE),
            "archive_sha256": manifest["archive"]["sha256"], "index_sha256": manifest["index"]["sha256"],
            "shard_header_sha256": {name: item["header_sha256_including_prefix"] for name, item in manifest["shards"].items()},
            "tensor_sha256": {item["key"]: item["sha256"] for item in manifest["tensors"]}}


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    monitor = bench.StreamedResourceMonitor()
    monitor.sample(force=True, starting=True)
    report = {"schema": 1, "scope": "lossless indexed scale packing of real Nano oriented VQ8 expert slices",
              "completed": False, "settings": {"layers": [LAYER_EARLY, LAYER_LATE], "expert_ids": list(bench.EXPERT_IDS),
                  "modes": MODES, "rank": bench.RANK, "group_size": bench.GROUP_SIZE, "quant_group_size": bench.QUANT_GROUP_SIZE,
                  "row_chunk": bench.STREAM_ROW_CHUNK, "randomized": {**bench.RANDOMIZED_OPTIONS, "row_chunk": bench.STREAM_ROW_CHUNK},
                  "vq": bench.VQ_OPTIONS, "probe_seed": bench.PROBE_SEED, "probe_rows": bench.PROBE_ROWS,
                  "warmup": WARMUP, "repeats": REPEATS, "batches": list(BATCHES), "reference_threads": 2},
              "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__},
              "layers": {}, "failures": [], "limitations": [
                  "Reference weights are decoded official MXFP4 selected slices, not original unseen BF16 weights.",
                  "Fits are streamed and only selected expert reconstruction and synthetic projection metrics are measured; no model, router or language tasks.",
                  "Indexed scale representation changes storage, not code assignments or shared correction factors.",
                  "Native optional timing is one-thread per-expert projection sweeps including selected scale unpacking, not model generation.",
                  "Sampled RSS/free RAM and explicit workspace components are not allocator or deployment peak memory.",
                  "Text sizing is a hypothetical paired-group extrapolation only; no full Nano model quality, memory or runtime claim.",
              ]}
    native = None
    if args.native_library is not None:
        library = args.native_library.resolve(strict=True)
        native = (NativeInt4(library), NativeLookup(library))
        report["native_library"] = {"sha256": bench._file_sha256(library), "abi_version": native[0].abi_version,
                                    "threads": 1, "fallback": False}
    if args.native_indexed:
        require_indexed_native(native)
        report["settings"]["native_indexed"] = True
        report["native_library"]["supports_indexed_scales"] = True
        report["limitations"][3] = (
            "Native timing compares ordinary, historical selected-view and direct indexed projection sweeps, one thread, no model generation."
        )

    def publish():
        report["resource_samples"] = monitor.summary()
        activation._write_report(args.out, report)

    try:
        publish()
        with tempfile.TemporaryDirectory(prefix="tensorforge-nano-scale-packing-") as temp:
            scratch = Path(temp)
            for layer, cache in ((LAYER_EARLY, args.early_cache), (LAYER_LATE, args.late_cache)):
                monitor.sample(force=True)
                w1, w2, manifest = source.load_nano_slice(cache)
                bench.validate_source(w1, w2, manifest, layer=layer)
                layer_report = {"source": hash_only_receipt(manifest, cache), "projections": {}}
                report["layers"][str(layer)] = layer_report
                publish()
                for name, bank in (("w1", w1), ("w2", w2)):
                    monitor.sample(force=True)
                    result = benchmark_bank(bank, MODES[name], scratch / f"layer{layer}-{name}", monitor, native=native,
                                            native_indexed=args.native_indexed)
                    result["audit_comparison"] = compare_audit(layer, name, result)
                    layer_report["projections"][name] = result
                    for key in ("timing_error", "native_error"):
                        if key in result:
                            report["failures"].append(f"layer{layer} {name} {key}: {result[key]}")
                    publish()
                    print("layer", layer, name, "packed savings", result["scale_encoding_proof"]["saved_payload_bytes"], flush=True)
                layer_report["extrapolation"] = extrapolate_layer(layer, layer_report["projections"])
                publish()
                del w1, w2, bank
                gc.collect()
        report["completed"] = (not report["failures"] and set(report["layers"]) == {str(LAYER_EARLY), str(LAYER_LATE)}
                               and all(set(item["projections"]) == set(MODES) and "extrapolation" in item
                                       for item in report["layers"].values()))
    except Exception as exc:
        description = str(exc) if isinstance(exc, bench.StreamedResourceError) else type(exc).__name__
        report["failures"].append(f"benchmark: {description}")
        print(f"benchmark: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        publish()
    print(json.dumps({"out": args.out.name, "completed": report["completed"], "failures": report["failures"]}), flush=True)
    return 0 if report["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-cache", type=Path, default=DEFAULT_EARLY_CACHE)
    parser.add_argument("--late-cache", type=Path, default=DEFAULT_LATE_CACHE)
    parser.add_argument("--native-library", type=Path, help="explicit trusted local native lookup/INT4 library")
    parser.add_argument("--native-indexed", action="store_true", help="also compare direct indexed native lookup with the selected-view and ordinary paths")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_nano_scale_packing_cpu.json")
    args = parser.parse_args(argv)
    if args.native_indexed and args.native_library is None:
        parser.error("--native-indexed requires an explicit --native-library")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Nano scale packing benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
