"""Bounded rank-128 local projection comparison on a complete Nano GGUF.

Read only selected GGUF expert rows; fit the existing streamed codecs against
those exact decoded values. No checkpoint download, model loading, whole-bank
decode, optimized IQ inference or language-model quality measurement occurs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_nano_scale_packing as scale
from benchmarks import benchmark_nano_slice as nano
from tensorforge.gguf_source import GGUFSource
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.native_int4 import NativeInt4
from tensorforge.native_lookup import NativeLookup
from tensorforge.row_source import RowSource

ROOT = Path(__file__).resolve().parents[1]
LAYERS = (3, 37)
EXPERT_IDS = tuple(range(16))
PROJECTIONS = {"up": ("ffn_up_exps", nano.OUTPUT_D8), "down": ("ffn_down_exps", nano.OPTIONAL_MODE)}
EXPECTED_FULL_SHAPES = {"up": (512, 4096, 768), "down": (512, 768, 4096)}
ROUTED_NAME = re.compile(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight")
RANK = 128
GROUP_SIZE = 16
ROW_CHUNK = 128
BATCHES = (1, 8)
WARMUP = 1
REPEATS = 3


def tensor_name(layer, projection):
    return f"blk.{layer}.{PROJECTIONS[projection][0]}.weight"


def source_inventory(source):
    """Only immutable header descriptor values, with no source file path."""
    routed = []
    types = {}
    layers = set()
    for info in source.tensor_infos():
        match = ROUTED_NAME.fullmatch(info.name)
        if not match:
            continue
        layer, projection = int(match[1]), match[2]
        if match[1] != str(layer):
            raise ValueError(f"noncanonical NemoChonk routed layer name: {info.name}")
        layers.add(layer)
        routed.append({"tensor_name": info.name, "layer": layer, "projection": projection,
                       "gguf_shape": list(info.gguf_shape), "bank_shape": list(info.bank_shape or ()),
                       "quant_type": info.quant_type, "raw_payload_bytes": info.payload_bytes,
                       "raw_row_bytes": info.row_bytes, "row_supported": info.row_supported})
        record = types.setdefault(info.quant_type, {"tensors": 0, "raw_payload_bytes": 0})
        record["tensors"] += 1
        record["raw_payload_bytes"] += info.payload_bytes
    routed_bytes = sum(item["raw_payload_bytes"] for item in routed)
    fixed = source.tensor_payload_bytes - routed_bytes
    header_padding = source.file_size_bytes - source.tensor_payload_bytes
    if fixed < 0 or header_padding < 0:
        raise ValueError("GGUF header payload inventory is inconsistent")
    return {"architecture": source.architecture, "actual_gguf_file_bytes": source.file_size_bytes,
            "actual_tensor_payload_bytes": source.tensor_payload_bytes, "tensor_data_offset": source.data_offset,
            "named_tensor_count": len(source.tensor_names()), "routed_bank_count": len(routed),
            "routed_layers": sorted(layers), "routed_banks": routed, "routed_quant_types": types,
            "actual_routed_payload_bytes": routed_bytes, "actual_nonrouted_tensor_payload_bytes": fixed,
            "header_alignment_padding_bytes": header_padding,
            "file_remainder_including_header_padding_bytes": source.file_size_bytes - routed_bytes}


def validate_nano_source(source, inventory):
    if source.architecture != "nemochonk" or inventory["routed_bank_count"] != 56 or len(inventory["routed_layers"]) != 28:
        raise ValueError("expected the 28-layer main routed NemoChonk Nano GGUF geometry")
    pairs = {}
    for item in inventory["routed_banks"]:
        layer, projection = item["layer"], item["projection"]
        if (type(layer) is not int or layer < 0 or projection not in PROJECTIONS
                or item["tensor_name"] != tensor_name(layer, projection)):
            raise ValueError("noncanonical NemoChonk routed layer name")
        if tuple(item["bank_shape"]) != EXPECTED_FULL_SHAPES[projection] or not item["row_supported"]:
            raise ValueError("unexpected or unsupported NemoChonk routed bank shape")
        observed = pairs.setdefault(layer, set())
        if projection in observed:
            raise ValueError("duplicate NemoChonk routed layer projection")
        observed.add(projection)
    if (set(pairs) != set(inventory["routed_layers"])
            or any(observed != set(PROJECTIONS) for observed in pairs.values())):
        raise ValueError("each NemoChonk routed layer must contain one up/down projection pair")
    for layer in LAYERS:
        for projection in PROJECTIONS:
            info = source.tensor_info(tensor_name(layer, projection))
            if info.bank_shape != EXPECTED_FULL_SHAPES[projection] or not info.row_supported:
                raise ValueError("required selected Nano GGUF bank absent or unsupported")
    if len(inventory["routed_layers"]) * EXPECTED_FULL_SHAPES["up"][0] // len(EXPERT_IDS) != nano.MAIN_ROUTED_GROUPS:
        raise ValueError("Nano routed group geometry differs from the arithmetic extrapolation")


def guarded_rows(raw: RowSource, monitor) -> RowSource:
    """Add periodic host-memory checks to untimed fitting and metric row reads."""
    def reader(expert, start, stop):
        monitor.sample()
        return raw.read_rows(expert, start, stop)
    return RowSource(raw.shape, raw.device, reader)


def source_projection(raw, idx, inputs, row_chunk):
    """Local Python decoded-GGUF matrix projection; no optimized IQ runtime."""
    return F.linear(inputs, nano._read_one_expert(raw, idx, row_chunk))


def _reference_timing(project, probes, count, monitor, batches, warmup, repeats):
    result = {}
    for batch in batches:
        monitor.sample(force=True)
        result[str(batch)] = nano._time_sweep(project, probes[:batch], count, warmup, repeats)
        monitor.sample(force=True)
    return result


def _native_error(record, error):
    record["native_error"] = type(error).__name__
    print(f"native comparison: {type(error).__name__}: {error}", file=sys.stderr, flush=True)


def _measure_int4(rows, probes, reference_outputs, scratch, monitor, *, row_chunk, native, batches, warmup, repeats):
    monitor.sample(force=True)
    started = time.perf_counter()
    fitted = nano.fit_streamed_variant("int4_group64", None, rows, group_size=GROUP_SIZE,
                                       row_chunk=row_chunk, monitor=monitor)
    fit_seconds = time.perf_counter() - started
    monitor.sample(force=True)
    codec, files = nano.serialize_roundtrip(fitted, scratch)
    del fitted
    gc.collect()
    monitor.sample(force=True)
    payload = nano.payload_bytes(codec)
    result = {"payload_bytes": payload, "serialized_files_bytes": files, "serialized_bytes": sum(files.values()),
              "roundtrip_exact": True, "fit_seconds": fit_seconds,
              **nano._streamed_metrics(codec, rows, probes, reference_outputs, row_chunk, monitor)}
    result["reference_timing"] = _reference_timing(lambda idx, x: nano.apply(codec, idx, x), probes, rows.shape[0],
                                                  monitor, batches, warmup, repeats)
    if native is not None:
        try:
            result["native"] = nano._measure_native(codec, probes, batches, native, warmup, repeats,
                                                     phase_guard=lambda: monitor.sample(force=True))
        except nano.StreamedResourceError:
            raise
        except Exception as error:
            _native_error(result, error)
    return result


def _measure_hybrid(rows, mode, probes, reference_outputs, scratch, monitor, *, rank, group_size, row_chunk,
                    native, batches, warmup, repeats):
    scratch.mkdir()
    monitor.sample(force=True)
    started = time.perf_counter()
    fitted = nano.fit_streamed_variant(mode, None, rows, rank=rank, group_size=group_size,
                                       row_chunk=row_chunk, monitor=monitor)
    fit_seconds = time.perf_counter() - started
    monitor.sample(force=True)
    original, original_files = nano.serialize_roundtrip(fitted, scratch / "ordinary")
    del fitted
    gc.collect()
    monitor.sample(force=True)
    started = time.perf_counter()
    packed = pack_hybrid_scales(original)
    packing_seconds = time.perf_counter() - started
    before = scale.verify_scale_encoding(original, packed, monitor, require_identity=True)
    correction_alias = original.correction is packed.correction
    restored, packed_files = nano.serialize_roundtrip(packed, scratch / "packed")
    del packed
    gc.collect()
    monitor.sample(force=True)
    proof = scale.verify_scale_encoding(original, restored, monitor)
    if proof != before:
        raise RuntimeError("indexed codec proof changed after serialization roundtrip")
    quality = scale._verify_reference_projection(original, restored, rows, probes, reference_outputs, row_chunk, monitor)
    quality["decoded_gguf_oracle"] = quality.pop("mx_fp4_oracle")
    indexed = isinstance(restored, IndexedScaleCorrection)
    result = {"mode": mode, "representation": "indexed_scale" if indexed else "ordinary_no_index_saving",
              "payload_bytes": nano.payload_bytes(restored), "ordinary_payload_bytes": nano.payload_bytes(original),
              "serialized_bytes": sum(packed_files.values()), "ordinary_serialized_bytes": sum(original_files.values()),
              "serialized_files_bytes": {"ordinary": original_files, "selected": packed_files},
              "fit_seconds": fit_seconds, "scale_packing_seconds": packing_seconds, "roundtrip_exact": True,
              "scale_encoding_proof": {**proof, "original_correction_object_preserved": correction_alias,
                                       "both_serialization_roundtrips_exact": True},
              "quality_equivalence": quality}
    timings = scale._measure_timings(original, restored, probes, native, monitor, batches, warmup, repeats,
                                      native_indexed=native is not None and indexed)
    result.update(timings)
    if native is not None:
        result["native_selected_path"] = "direct_indexed" if indexed else "ordinary_no_index_saving"
    return result


def speed_comparisons(source_result, int4, hybrid, batches):
    result = {"reference": {}}
    for batch in batches:
        key = str(batch)
        source_s = source_result["reference_timing"][key]["median_sweep_seconds"]
        int4_s = int4["reference_timing"][key]["median_sweep_seconds"]
        hybrid_s = hybrid["reference_timing"][key]["packed"]["median_sweep_seconds"]
        result["reference"][key] = {"source_over_int4_speedup": source_s / int4_s,
                                    "source_over_hybrid_speedup": source_s / hybrid_s,
                                    "int4_over_hybrid_speedup": int4_s / hybrid_s}
    if "native" in int4 and "native" in hybrid:
        result["native"] = {}
        selected_path = hybrid["native_selected_path"]
        entry_name = "indexed_direct" if selected_path == "direct_indexed" else "packed"
        for batch in batches:
            key = str(batch)
            int4_s = int4["native"]["timing"][key]["median_sweep_seconds"]
            hybrid_s = hybrid["native"]["timing"][key][entry_name]["median_sweep_seconds"]
            result["native"][key] = {"selected_hybrid_path": selected_path,
                                      "int4_median_sweep_seconds": int4_s, "hybrid_median_sweep_seconds": hybrid_s,
                                      "int4_over_hybrid_speedup": int4_s / hybrid_s,
                                      "hybrid_over_int4_median_ratio": hybrid_s / int4_s}
    return result


@torch.no_grad()
def benchmark_projection(source, name, expert_ids, mode, scratch, monitor, *, rank=RANK, group_size=GROUP_SIZE,
                         row_chunk=ROW_CHUNK, native=None, batches=BATCHES, warmup=WARMUP, repeats=REPEATS):
    if mode not in (nano.OUTPUT_D8, nano.OPTIONAL_MODE):
        raise ValueError("GGUF comparison requires one predeclared oriented VQ8 hybrid")
    if row_chunk <= 0 or warmup < 0 or repeats < 1 or not batches or any(not 1 <= batch <= nano.PROBE_ROWS for batch in batches):
        raise ValueError("invalid row or timing settings")
    if native is not None:
        scale.require_indexed_native(native)
    scratch.mkdir()
    sample_start = len(monitor.observations)
    monitor.sample(force=True)
    info = source.tensor_info(name)
    ids = tuple(expert_ids)
    raw = source.row_source(name, ids)
    rows = guarded_rows(raw, monitor)
    source_bytes = source.selected_payload_bytes(name, ids)
    source_hash = source.selected_raw_sha256(name, ids, rows_per_chunk=row_chunk)
    monitor.sample(force=True)
    probes = torch.randn(nano.PROBE_ROWS, rows.shape[-1], generator=torch.Generator().manual_seed(nano.PROBE_SEED))
    reference_outputs, decode_seconds = scale._reference_outputs(rows, probes, row_chunk, monitor)
    # No host-memory queries inside timed sweeps. This source projection uses
    # the unguarded RowSource (its own file-stability checks remain mandatory).
    source_result = {
        "payload_bytes": source_bytes, "serialized_scope": "selected original GGUF packed tensor bytes; source file not reserialized",
        "weight_relative_sse": 0.0, "projection_relative_sse": 0.0,
        "timing_scope": "local Python GGUF selected row decoding, source stability checks, matrix assembly and FP32 matvec; not optimized IQ runtime",
        "reference_timing": _reference_timing(lambda idx, x: source_projection(raw, idx, x, row_chunk), probes,
                                              rows.shape[0], monitor, batches, warmup, repeats),
    }
    int4 = _measure_int4(rows, probes, reference_outputs, scratch / "int4", monitor,
                         row_chunk=row_chunk, native=native, batches=batches, warmup=warmup, repeats=repeats)
    gc.collect()
    hybrid = _measure_hybrid(rows, mode, probes, reference_outputs, scratch / "hybrid", monitor,
                             rank=rank, group_size=group_size, row_chunk=row_chunk, native=native,
                             batches=batches, warmup=warmup, repeats=repeats)
    monitor.sample(force=True)
    return {"source_tensor": {"tensor_name": name, "quant_type": info.quant_type, "full_bank_shape": list(info.bank_shape),
                              "selected_bank_shape": list(rows.shape), "expert_ids": list(ids),
                              "full_tensor_raw_bytes": info.payload_bytes, "selected_raw_bytes": source_bytes,
                              "selected_raw_sha256": source_hash, "raw_row_bytes": info.row_bytes},
            "logical_weight_count": math.prod(rows.shape), "reference_decode_seconds": decode_seconds,
            "probe_seed": nano.PROBE_SEED, "probe_rows": nano.PROBE_ROWS,
            "probe_sha256": hashlib.sha256(memoryview(probes.numpy()).cast("B")).hexdigest(),
            "source_decoded": source_result, "int4_group64": int4, "hybrid": hybrid,
            "speed_comparisons": speed_comparisons(source_result, int4, hybrid, batches),
            "explicit_memory_components": nano.streamed_memory_components(rows.shape, rank, group_size, row_chunk,
                                                                           include_output=mode == nano.OUTPUT_D8),
            "resource_samples": monitor.summary(sample_start)}


def extrapolate_layer(projections, inventory):
    if set(projections) != set(PROJECTIONS):
        raise ValueError("GGUF paired-group arithmetic requires both up and down banks")
    fixed = inventory["actual_nonrouted_tensor_payload_bytes"]
    totals = {
        "selected_source_gguf": sum(item["source_decoded"]["payload_bytes"] for item in projections.values()),
        "conventional_int4": sum(item["int4_group64"]["payload_bytes"] for item in projections.values()),
        "ordinary_oriented_vq8_rank128": sum(item["hybrid"]["ordinary_payload_bytes"] for item in projections.values()),
        "selected_scale_packed_hybrid": sum(item["hybrid"]["payload_bytes"] for item in projections.values()),
    }
    return {"scope": "hypothetical selected-pair rate across Nano's routed groups, not an actual complete conversion",
            "main_routed_groups": nano.MAIN_ROUTED_GROUPS, "fixed_nonrouted_tensor_payload_bytes": fixed,
            "original_header_alignment_padding_bytes_separate": inventory["header_alignment_padding_bytes"],
            "estimates": {name: {"observed_pair_payload_bytes": pair, "estimated_text_weight_payload_bytes": pair * nano.MAIN_ROUTED_GROUPS + fixed}
                          for name, pair in totals.items()}}


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    monitor = nano.StreamedResourceMonitor()
    monitor.sample(force=True, starting=True)
    native = None
    if args.native_library is not None:
        library = args.native_library.resolve(strict=True)
        native = (NativeInt4(library), NativeLookup(library))
        scale.require_indexed_native(native)
    report = {"schema": 1, "completed": False, "scope": "bounded real GGUF selected Nano expert comparison",
              "settings": {"layers": list(LAYERS), "expert_ids": list(EXPERT_IDS), "rank": RANK, "group_size": GROUP_SIZE,
                           "quant_group_size": nano.QUANT_GROUP_SIZE, "row_chunk": ROW_CHUNK,
                           "randomized": {**nano.RANDOMIZED_OPTIONS, "row_chunk": ROW_CHUNK}, "vq": nano.VQ_OPTIONS,
                           "modes": {key: mode for key, (_, mode) in PROJECTIONS.items()}, "probe_seed": nano.PROBE_SEED,
                           "probe_rows": nano.PROBE_ROWS, "batches": list(BATCHES), "warmup": WARMUP, "repeats": REPEATS,
                           "reference_threads": 2},
              "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__},
              "layers": {}, "failures": [], "limitations": [
                  "Local teacher is the actual decoded quantized GGUF rows, not original unquantized weights or model logits.",
                  "One selected expert decoded at a time and streamed source/residual rows; no full model execution or conversion.",
                  "Source projection timings include Python GGUF decode, file stability checks and FP32 matrix multiply; not optimized IQ runtime.",
                  "Native optional matched kernels compare direct INT4 and hybrid lookup/factors on identical probes and all selected experts, not model generation.",
                  "Actual temporary codec file sizes are measured; source packed bytes exclude GGUF header/alignment, and text estimates are hypothetical.",
                  "Sampled resource observations and explicit scratch are not peak model deployment memory.",
              ]}
    if native is not None:
        report["native_library"] = {"sha256": nano._file_sha256(library), "abi_version": native[0].abi_version,
                                    "supports_indexed_scales": True, "threads": 1, "fallback": False}

    def publish():
        report["resource_samples"] = monitor.summary()
        activation._write_report(args.out, report)

    try:
        publish()
        with GGUFSource(args.gguf) as source:
            monitor.sample(force=True)
            inventory = source_inventory(source)
            validate_nano_source(source, inventory)
            report["source_inventory"] = inventory
            publish()
            with tempfile.TemporaryDirectory(prefix="tensorforge-nano-gguf-slice-") as temp:
                scratch = Path(temp)
                for layer in LAYERS:
                    layer_report = {"projections": {}}
                    report["layers"][str(layer)] = layer_report
                    for projection, (_, mode) in PROJECTIONS.items():
                        monitor.sample(force=True)
                        result = benchmark_projection(source, tensor_name(layer, projection), EXPERT_IDS, mode,
                                                      scratch / f"layer{layer}-{projection}", monitor, native=native)
                        layer_report["projections"][projection] = result
                        for label in ("int4_group64", "hybrid"):
                            if "native_error" in result[label]:
                                report["failures"].append(f"layer{layer} {projection} {label} native: {result[label]['native_error']}")
                        publish()
                        gc.collect()
                        print("layer", layer, projection, "source bytes", result["source_decoded"]["payload_bytes"],
                              "int4 bytes", result["int4_group64"]["payload_bytes"], "hybrid bytes", result["hybrid"]["payload_bytes"], flush=True)
                    layer_report["extrapolation"] = extrapolate_layer(layer_report["projections"], inventory)
                    publish()
        report["completed"] = (not report["failures"] and set(report["layers"]) == {str(layer) for layer in LAYERS}
                               and all(set(item["projections"]) == set(PROJECTIONS) and "extrapolation" in item
                                       for item in report["layers"].values()))
    except Exception as error:
        reason = str(error) if isinstance(error, nano.StreamedResourceError) else type(error).__name__
        report["failures"].append(f"benchmark: {reason}")
        print(f"benchmark: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    finally:
        publish()
    print(json.dumps({"out": args.out.name, "completed": report["completed"], "failures": report["failures"]}), flush=True)
    return 0 if report["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="explicit complete local Nano .gguf file (never partial)")
    parser.add_argument("--native-library", type=Path, help="explicit trusted indexed-capable native library")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_nano_gguf_slice_cpu.json")
    args = parser.parse_args(argv)
    if args.gguf.suffix.lower() != ".gguf":
        parser.error("--gguf must name a complete .gguf file; partial downloads are unsupported")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as error:
        print(f"Nano GGUF slice benchmark failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
