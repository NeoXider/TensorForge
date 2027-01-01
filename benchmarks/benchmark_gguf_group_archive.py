"""Compare prebuilt, matched Nano GGUF overlays without refitting their hybrids."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import math
from pathlib import Path
import re
import sys
import tempfile

import torch

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_nano_gguf_slice as gguf_slice
from benchmarks import benchmark_nano_scale_packing as scale
from benchmarks import benchmark_nano_slice as nano
from tensorforge import gguf_model_archive as model_archive
from tensorforge.gguf_source import GGUFSource
from tensorforge.indexed_scale_correction import IndexedScaleCorrection, pack_hybrid_scales
from tensorforge.native_int4 import NativeInt4
from tensorforge.native_lookup import NativeLookup

ROOT = Path(__file__).resolve().parents[1]
BATCHES = (1, 8)
WARMUP = 1
REPEATS = 3
ROW_CHUNK = 128
RESERVED = {"source", "int4_group64"}


def archive_arg(value):
    label, separator, path = value.partition("=")
    if not separator or not path or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,39}", label) or label in RESERVED:
        raise argparse.ArgumentTypeError("archive must be LABEL=PATH with a unique nonreserved label")
    return label, Path(path)


def pair_receipts(opened):
    """Exactly one matched up/down group from one routed layer."""
    if opened.plan.mode != "overlay" or len(opened.plan.groups) != 2:
        raise ValueError("comparison requires a complete two-projection overlay")
    result = {}
    layer = None
    for group, receipt in zip(opened.plan.groups, opened.manifest["groups"], strict=True):
        match = gguf_slice.ROUTED_NAME.fullmatch(group.tensor_name)
        if match is None:
            raise ValueError("expected a routed Nano up/down tensor pair")
        projection = match[2]
        expected_orientation = "output" if projection == "up" else "input"
        if projection in result or group.orientation != expected_orientation or (layer is not None and layer != int(match[1])):
            raise ValueError("expected one layer with output-oriented up and input-oriented down")
        if not group.index_scales:
            raise ValueError("comparison requires scale indexing enabled with strict no-saving fallback")
        layer = int(match[1])
        result[projection] = (group, receipt)
    up, down = (result[key][1] for key in ("up", "down"))
    if up["expert_ids"] != down["expert_ids"] or up["rank"] != down["rank"] or up["shape"] != [down["shape"][0], down["shape"][2], down["shape"][1]]:
        raise ValueError("paired groups must share expert IDs and rank, with transposed matrix geometry")
    return layer, result


def matched_overlays(overlays):
    """Bind each codec comparison to identical source, global expert IDs and rank."""
    if len(overlays) < 2:
        raise ValueError("provide at least two matched overlay variants")
    reference = None
    pairs = {}
    for label, opened in overlays.items():
        layer, pair = pair_receipts(opened)
        # Rate-dependent VQ block/scale widths and stage count may differ. All selected source geometry,
        # source hashes, correction rank and fitting conditions remain matched.
        receipt_keys = ("tensor_name", "expert_ids", "orientation", "shape", "rank", "actual_ranks",
                        "source_offset", "source_payload_bytes", "source_sha256")
        plan_keys = ("quant_group_size", "oversample", "power_iterations", "seed", "sample_size", "iterations",
                     "chunk_size", "row_chunk", "codebook_size", "index_scales")
        identity = (opened.manifest["source"], opened.manifest["catalog"], layer,
                    tuple(({key: pair[projection][1][key] for key in receipt_keys},
                           {key: getattr(pair[projection][0], key) for key in plan_keys}) for projection in ("up", "down")))
        if reference is not None and identity != reference:
            raise ValueError("overlay source, group geometry, rank or fitting settings differ")
        reference = identity
        pairs[label] = pair
    return layer, pairs


def extrapolate(projections, inventory, group_size):
    """Hypothetical total using the observed rate and actual nonrouted payload."""
    if set(projections) != {"up", "down"} or type(group_size) is not int or group_size <= 0:
        raise ValueError("extrapolation requires paired projections and positive expert group size")
    routed_experts = [record["bank_shape"][0] for record in inventory["routed_banks"] if record["projection"] == "up"]
    if not routed_experts or any(count % group_size for count in routed_experts):
        raise ValueError("observed group must divide every routed expert bank")
    group_count = sum(count // group_size for count in routed_experts)
    fixed = inventory["actual_nonrouted_tensor_payload_bytes"]
    labels = projections["up"].keys()
    if labels != projections["down"].keys():
        raise ValueError("paired report variants differ")
    estimates = {}
    for label in labels:
        pair = sum(projections[key][label]["payload_bytes"] for key in ("up", "down"))
        serialized = [projections[key][label].get("serialized_bytes") for key in ("up", "down")]
        estimates[label] = {"observed_pair_payload_bytes": pair,
                            "observed_pair_serialized_group_bytes": sum(serialized) if all(value is not None for value in serialized) else None,
                            "estimated_text_weight_payload_bytes": pair * group_count + fixed}
    return {"scope": "hypothetical routed payload rate; no complete model, runtime or quality claim",
            "experts_per_group": group_size, "paired_routed_group_count": group_count,
            "fixed_nonrouted_tensor_payload_bytes": fixed,
            "original_header_alignment_padding_bytes_separate": inventory["header_alignment_padding_bytes"],
            "estimates": estimates}


def native_metrics(codec, probes, native, monitor, batches, warmup, repeats):
    indexed = isinstance(codec, IndexedScaleCorrection)
    project = scale.indexed_native_apply if indexed else nano.native_apply
    workspace = scale.indexed_native_workspace if indexed else nano.native_workspace
    count = codec.shape[0]
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        errors, maximum = [], 0.0
        for idx in range(count):
            monitor.sample(force=True)
            reference = nano.apply(codec, idx, probes)
            actual = project(codec, idx, probes, native)
            errors.append(nano._sse(actual, reference))
            maximum = max(maximum, float((actual - reference).abs().max()))
        relative = nano._relative_sse(errors)
        if relative is None or relative > scale.NATIVE_REFERENCE_TOLERANCE or not math.isfinite(maximum):
            raise RuntimeError("native hybrid numerical parity failed")
        timing = gguf_slice._reference_timing(lambda idx, x: project(codec, idx, x, native), probes, count,
                                              monitor, batches, warmup, repeats)
        for batch in batches:
            entries = [workspace(codec, idx, probes[:batch]) for idx in range(count)]
            timing[str(batch)]["workspace"] = {key: max(entry[key] for entry in entries) for key in entries[0]}
        return {"native_path": "direct_indexed" if indexed else "ordinary_stored_codec",
                "fallback": False, "threads": 1, "native_vs_reference_relative_sse": relative,
                "native_vs_reference_max_abs_error": maximum, "timing": timing}
    finally:
        torch.set_num_threads(previous)


@torch.no_grad()
def measure_projection(source, projection, pairs, overlays, scratch, monitor, *, native=None,
                       row_chunk=ROW_CHUNK, batches=BATCHES, warmup=WARMUP, repeats=REPEATS):
    if row_chunk <= 0 or repeats < 1 or warmup < 0 or not batches or any(not 1 <= b <= nano.PROBE_ROWS for b in batches):
        raise ValueError("invalid measurement settings")
    if native is not None:
        scale.require_indexed_native(native)
    _, first = next(iter(pairs.values()))[projection]
    name, ids = first["tensor_name"], first["expert_ids"]
    raw = source.row_source(name, ids)
    rows = gguf_slice.guarded_rows(raw, monitor)
    probes = torch.randn(nano.PROBE_ROWS, rows.shape[-1], generator=torch.Generator().manual_seed(nano.PROBE_SEED))
    references, decode_seconds = scale._reference_outputs(rows, probes, row_chunk, monitor)
    selected_bytes = source.selected_payload_bytes(name, ids)
    selected_hash = source.selected_raw_sha256(name, ids, rows_per_chunk=row_chunk)
    if selected_bytes != first["source_payload_bytes"] or selected_hash != first["source_sha256"]:
        raise ValueError("selected source rows differ from archive receipt")
    results = {"source": {"payload_bytes": selected_bytes, "weight_relative_sse": 0.0,
                          "projection_relative_sse": 0.0,
                          "reference_timing": gguf_slice._reference_timing(
                              lambda idx, x: gguf_slice.source_projection(raw, idx, x, row_chunk), probes,
                              rows.shape[0], monitor, batches, warmup, repeats)}}
    int4 = gguf_slice._measure_int4(rows, probes, references, scratch / "int4", monitor, row_chunk=row_chunk,
                                   native=native, batches=batches, warmup=warmup, repeats=repeats)
    if native is not None and "native" not in int4:
        raise RuntimeError("strict native INT4 baseline did not complete")
    results["int4_group64"] = int4
    gc.collect()
    for label, pair in pairs.items():
        monitor.sample(force=True)
        group, receipt = pair[projection]
        opened = overlays[label]
        codec = model_archive._verify_group(opened.root, receipt, opened.plan, receipt["index"], opened._catalog, verify_hash=True)
        if nano.payload_bytes(codec) != receipt["payload_bytes"]:
            raise RuntimeError("actual codec tensor storage differs from archive receipt")
        if not isinstance(codec, IndexedScaleCorrection) and pack_hybrid_scales(codec) is not codec:
            raise RuntimeError("ordinary stored codec differs from strict no-saving scale fallback policy")
        for local, global_id in enumerate(ids):
            monitor.sample(force=True)
            if not scale._same_tensor_bits(opened.apply_linear(name, global_id, probes), codec.apply(local, probes)):
                raise RuntimeError("archive selected expert mapping differs from stored codec bits")
        result = {"payload_bytes": receipt["payload_bytes"], "serialized_bytes": receipt["serialized_bytes"],
                  "codec_sha256": receipt["sha256"], "codec_type": receipt["codec_type"],
                  "archive_vs_codec_bits_equal": True, "archive_parity_experts": len(ids),
                  "group_plan": group.record(), "fit_seconds_in_archive_receipt": receipt["fit_seconds"],
                  **nano._streamed_metrics(codec, rows, probes, references, row_chunk, monitor)}
        result["reference_timing"] = gguf_slice._reference_timing(lambda idx, x, stored=codec: nano.apply(stored, idx, x), probes,
                                   rows.shape[0], monitor, batches, warmup, repeats)
        if native is not None:
            result["native"] = native_metrics(codec, probes, native, monitor, batches, warmup, repeats)
            result["native_int4_over_hybrid_speedup"] = {
                str(batch): int4["native"]["timing"][str(batch)]["median_sweep_seconds"] /
                            result["native"]["timing"][str(batch)]["median_sweep_seconds"] for batch in batches}
        results[label] = result
        del codec
        gc.collect()
    return {"tensor_name": name, "expert_ids": ids, "selected_shape": list(rows.shape),
            "selected_source_sha256": selected_hash, "quant_type": source.tensor_info(name).quant_type,
            "probe_seed": nano.PROBE_SEED, "probe_rows": nano.PROBE_ROWS,
            "probe_sha256": hashlib.sha256(memoryview(probes.numpy()).cast("B")).hexdigest(),
            "source_reference_decode_seconds": decode_seconds, "variants": results}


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
    report = {"schema": 1, "completed": False, "scope": "matched stored GGUF overlay projection rates",
              "settings": {"row_chunk": ROW_CHUNK, "probe_rows": nano.PROBE_ROWS, "batches": list(BATCHES),
                           "warmup": WARMUP, "repeats": REPEATS, "reference_threads": 2},
              "archives": {}, "projections": {}, "failures": [],
              "limitations": ["Teacher is selected decoded GGUF rows; no language-model task evaluation.",
                              "Only INT4 is fitted during measurement; hybrid archives are opened read-only.",
                              "Native timings exclude archive load/hash and represent all selected expert matvecs; no optimized IQ or model runtime.",
                              "Hypothetical full text size extrapolates a selected paired payload rate; header/metadata/padding separate."]}
    if native is not None:
        report["native_library"] = {"sha256": nano._file_sha256(library), "abi_version": native[0].abi_version,
                                    "supports_indexed_scales": True, "fallback": False}

    def publish():
        report["resource_samples"] = monitor.summary()
        activation._write_report(args.out, report)

    try:
        publish()
        with ExitStack() as stack:
            source = stack.enter_context(GGUFSource(args.gguf))
            inventory = gguf_slice.source_inventory(source)
            gguf_slice.validate_nano_source(source, inventory)
            report["source_inventory"] = inventory
            overlays = {}
            for label, path in args.archive:
                monitor.sample(force=True)
                overlays[label] = stack.enter_context(model_archive.GGUFModelArchive(path, source_path=args.gguf))
                opened = overlays[label]
                report["archives"][label] = {"totals": opened.manifest["totals"],
                                              "plan_sha256": opened.manifest["plan_sha256"],
                                              "actual_serialized_bytes": sum(p.stat().st_size for p in opened.root.rglob("*") if p.is_file())}
                if report["archives"][label]["actual_serialized_bytes"] != opened.serialized_bytes:
                    raise RuntimeError("archive physical byte count differs from committed inventory")
            layer, pairs = matched_overlays(overlays)
            report["layer"] = layer
            publish()
            with tempfile.TemporaryDirectory(prefix="tf-gguf-group-rate-") as folder:
                for projection in ("up", "down"):
                    scratch = Path(folder) / projection
                    scratch.mkdir()
                    report["projections"][projection] = measure_projection(source, projection, pairs, overlays, scratch, monitor, native=native)
                    publish()
                    gc.collect()
            report["extrapolation"] = extrapolate({key: item["variants"] for key, item in report["projections"].items()}, inventory,
                                                   len(report["projections"]["up"]["expert_ids"]))
        report["completed"] = True
    except Exception as error:
        report["failures"].append(type(error).__name__)
        print(f"GGUF group comparison failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    finally:
        publish()
    return 0 if report["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path, help="explicit complete local GGUF")
    parser.add_argument("--archive", required=True, action="append", type=archive_arg, help="LABEL=PATH, repeat for matched overlays")
    parser.add_argument("--native-library", type=Path, help="explicit trusted indexed-capable local library")
    parser.add_argument("--out", required=True, type=Path, help="new JSON within project results")
    args = parser.parse_args(argv)
    if args.gguf.suffix.lower() != ".gguf" or not args.gguf.is_file():
        parser.error("--gguf must name a complete local .gguf file; partial downloads unsupported")
    if len(args.archive) < 2 or len({label for label, _ in args.archive}) != len(args.archive) or len({path.resolve() for _, path in args.archive}) != len(args.archive):
        parser.error("provide at least two distinct archive labels and paths")
    args.out = args.out.resolve()
    if args.out.suffix != ".json" or not args.out.is_relative_to(ROOT / "results") or args.out.exists() or args.out.with_suffix(".tmp").exists():
        parser.error("--out must be a fresh JSON path inside project results")
    pinned = ROOT / ".cache/llama-b13880/source/gguf-py"
    if pinned.is_dir():
        sys.path.insert(0, str(pinned))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
