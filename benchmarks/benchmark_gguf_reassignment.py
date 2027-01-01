"""Measure fixed-byte code reassignment on an existing paired Nano GGUF overlay."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch
from torch.nn import functional as F

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_gguf_group_archive as group_bench
from benchmarks import benchmark_nano_gguf_slice as gguf_slice
from benchmarks import benchmark_nano_scale_packing as scale
from benchmarks import benchmark_nano_slice as nano
from tensorforge import gguf_model_archive as archive
from tensorforge.code_reassignment import reassign_hybrid_codes
from tensorforge.correction_refit import refit_hybrid_correction
from tensorforge.gguf_source import GGUFSource

ROOT = Path(__file__).resolve().parents[1]


def _freeze_proof(original, updated, original_indices_sha256):
    before, before_meta = original.base.tensor_state()
    after, after_meta = updated.base.tensor_state()
    frozen = {name: before[name] is after[name] for name in before if name != "codes"}
    if (before_meta != after_meta or set(before) != set(after) or not all(frozen.values())
            or original.correction is not updated.correction or original.order != updated.order
            or type(original) is not type(updated) or original.shape != updated.shape
            or scale._tensor_sha256(original.base.codes) != original_indices_sha256
            or nano.payload_bytes(original) != nano.payload_bytes(updated)):
        raise RuntimeError("reassignment modified existing codec geometry, scales, dictionaries, correction or payload bytes")
    return {"frozen_base_objects": frozen, "correction_object_identical": True, "base_metadata_identical": True,
            "original_code_indices_sha256": original_indices_sha256,
            "updated_code_indices_sha256": scale._tensor_sha256(updated.base.codes)}


def _projection_proof(original, updated, restored, rows, probes, row_chunk, monitor):
    before, after, before_direct, after_direct = [], [], [], []
    for expert in range(rows.shape[0]):
        monitor.sample(force=True)
        weight = nano._read_one_expert(rows, expert, row_chunk)
        reference = F.linear(probes, weight)
        del weight
        old, new = original.apply(expert, probes), restored.apply(expert, probes)
        if not scale._same_tensor_bits(updated.apply(expert, probes), new):
            raise RuntimeError("updated codec projection changed after serialization")
        before.append(nano._sse(old, reference))
        after.append(nano._sse(new, reference))
        before_direct.append(nano._sse(old, F.linear(probes, original.expert_weight(expert))))
        after_direct.append(nano._sse(new, F.linear(probes, restored.expert_weight(expert))))
    original_direct = nano._relative_sse(before_direct)
    updated_direct = nano._relative_sse(after_direct)
    if any(value is None or value > 1e-8 for value in (original_direct, updated_direct)):
        raise RuntimeError("direct projection disagrees with stored reconstructed weight")
    return {"before_projection_relative_sse": nano._relative_sse(before),
            "after_projection_relative_sse": nano._relative_sse(after),
            "original_direct_vs_reconstructed_relative_sse": original_direct,
            "updated_direct_vs_reconstructed_relative_sse": updated_direct,
            "updated_vs_reloaded_projection_bits_equal": True, "experts": rows.shape[0],
            "probe_seed": nano.PROBE_SEED, "probe_rows": nano.PROBE_ROWS,
            "probe_sha256": scale._tensor_sha256(probes)}


def _phase_projection_sse(codec, probes, references, monitor):
    errors = []
    for local, reference in enumerate(references):
        monitor.sample(force=True)
        errors.append(nano._sse(codec.apply(local, probes), reference))
    return nano._relative_sse(errors)


def _phase_record(kind, round_index, codec, proof, seconds, probes, references, scratch, projection, receipt, monitor):
    path = scratch / f"{projection}-{round_index}-{kind}.safetensors"
    if path.exists():
        raise RuntimeError("temporary phase codec output already exists")
    codec.save(path)
    size = path.stat().st_size
    if size != receipt["serialized_bytes"] or nano.payload_bytes(codec) != receipt["payload_bytes"]:
        raise RuntimeError("intermediate phase changed the exact stored byte budget")
    return {"phase": kind, "round": round_index, "seconds": seconds, "proof": proof,
            "projection_relative_sse": _phase_projection_sse(codec, probes, references, monitor),
            "payload_bytes": codec.nbytes, "serialized_bytes": size}


@torch.no_grad()
def measure_projection(source, opened, group, receipt, projection, scratch, monitor, *, row_chunk=128,
                       assignment_chunk=4096, sweeps=1, refit_rounds=0, refined_dir=None):
    if type(refit_rounds) is not int or refit_rounds < 0:
        raise ValueError("refit rounds must be a nonnegative integer")
    monitor.sample(force=True)
    name, ids = group.tensor_name, group.expert_ids
    rows = gguf_slice.guarded_rows(source.row_source(name, ids), monitor)
    original_hash = source.selected_raw_sha256(name, ids, rows_per_chunk=row_chunk)
    original_bytes = source.selected_payload_bytes(name, ids)
    if original_hash != receipt["source_sha256"] or original_bytes != receipt["source_payload_bytes"]:
        raise RuntimeError("source group differs from archive receipt")
    original = archive._verify_group(opened.root, receipt, opened.plan, receipt["index"], opened._catalog,
                                     verify_hash=True)
    for local, expert_id in enumerate(ids):
        if opened._groups[name, expert_id] != (receipt, local):
            raise RuntimeError("archive expert mapping differs from group order")
    original_indices = scale._tensor_sha256(original.base.codes)
    monitor.sample(force=True)
    started = time.perf_counter()
    updated, proof = reassign_hybrid_codes(rows, original, row_chunk=row_chunk,
                                          assignment_chunk=assignment_chunk, sweeps=sweeps)
    elapsed = time.perf_counter() - started
    monitor.sample(force=True)
    frozen = _freeze_proof(original, updated, original_indices)
    if not proof["accepted"] and updated is not original:
        raise RuntimeError("a rejected reassignment did not preserve the original object")
    probes = torch.randn(nano.PROBE_ROWS, rows.shape[-1], generator=torch.Generator().manual_seed(nano.PROBE_SEED))
    phase_history = []
    final_weight_proof = proof
    if refit_rounds:
        references, _ = scale._reference_outputs(rows, probes, row_chunk, monitor)
        phase_history.append({"phase": "original", "round": 0, "weight_relative_sse": proof["before_relative_sse"],
                              "projection_relative_sse": _phase_projection_sse(original, probes, references, monitor),
                              "payload_bytes": original.nbytes, "serialized_bytes": receipt["serialized_bytes"]})
        phase_history.append(_phase_record("reassign", 1, updated, proof, elapsed, probes, references,
                                          scratch, projection, receipt, monitor))
        for round_index in range(1, refit_rounds + 1):
            monitor.sample(force=True)
            if round_index > 1:
                previous = updated
                indices = scale._tensor_sha256(previous.base.codes)
                started = time.perf_counter()
                updated, reassign_proof = reassign_hybrid_codes(rows, previous, row_chunk=row_chunk,
                                                               assignment_chunk=assignment_chunk, sweeps=sweeps)
                reassign_seconds = time.perf_counter() - started
                stage_frozen = _freeze_proof(previous, updated, indices)
                phase_history.append(_phase_record("reassign", round_index, updated,
                    {**reassign_proof, "frozen_proof": stage_frozen}, reassign_seconds, probes, references,
                    scratch, projection, receipt, monitor))
                del previous
            previous = updated
            started = time.perf_counter()
            updated, final_weight_proof = refit_hybrid_correction(rows, previous, row_chunk=row_chunk,
                oversample=group.oversample, power_iterations=group.power_iterations, seed=group.seed)
            refit_seconds = time.perf_counter() - started
            if updated.base is not previous.base or (not final_weight_proof["accepted"] and updated is not previous):
                raise RuntimeError("factor-refit phase changed the frozen base or rejected candidate")
            phase_history.append(_phase_record("refit", round_index, updated, final_weight_proof, refit_seconds,
                                              probes, references, scratch, projection, receipt, monitor))
            del previous
            gc.collect()
        del references
    path = scratch / f"{projection}.safetensors"
    if path.exists():
        raise RuntimeError("temporary codec output already exists")
    updated.save(path)
    restored = type(updated).load(path)
    nano._roundtrip_equal(updated, restored)
    if (path.stat().st_size != receipt["serialized_bytes"] or updated.nbytes != receipt["payload_bytes"]
            or nano.payload_bytes(restored) != receipt["payload_bytes"]):
        raise RuntimeError("actual serialized or resident codec byte budget changed")
    updated_hash = nano._file_sha256(path)
    original_hash_after = source.selected_raw_sha256(name, ids, rows_per_chunk=row_chunk)
    if original_hash_after != original_hash or nano._file_sha256(opened.root / receipt["path"]) != receipt["sha256"]:
        raise RuntimeError("original selected source or archive payload changed during measurement")
    projection_proof = _projection_proof(original, updated, restored, rows, probes, row_chunk, monitor)
    # Source was read again for metrics. Recheck its selected receipt before
    # promoting a standalone codec, which must target identical original rows.
    if source.selected_raw_sha256(name, ids, rows_per_chunk=row_chunk) != original_hash:
        raise RuntimeError("source group changed during projection measurements")
    record = {"tensor_name": name, "expert_ids": list(ids), "group_plan": group.record(),
              "source_selected_payload_bytes": original_bytes, "source_sha256": original_hash,
              "original_codec_sha256": receipt["sha256"], "updated_codec_sha256": updated_hash,
              "payload_bytes_before": original.nbytes, "payload_bytes_after": restored.nbytes,
              "serialized_bytes_before": receipt["serialized_bytes"], "serialized_bytes_after": path.stat().st_size,
              "roundtrip_tensor_bits_equal": True, "archive_expert_mapping_verified": True,
              "frozen_proof": frozen, "reassignment": proof, "reassignment_seconds": elapsed,
              "projection_proof": projection_proof}
    if phase_history:
        record["phases"] = phase_history
        record["final_weight_sse"] = final_weight_proof["after_sse"]
        record["final_weight_relative_sse"] = final_weight_proof["after_relative_sse"]
        record["final_code_indices_sha256"] = scale._tensor_sha256(restored.base.codes)
    if refined_dir is not None:
        destination = refined_dir / path.name
        with path.open("rb") as handle, destination.open("xb") as output:
            shutil.copyfileobj(handle, output)
        if nano._file_sha256(destination) != updated_hash:
            raise RuntimeError("standalone refined codec copy hash differs")
        record["standalone_refined_file"] = path.name
    return record


def validate_refined_dir(path, overlay, source):
    candidate = Path(path)
    archive._reject_reparse_chain(candidate, "refined codec directory")
    resolved = candidate.resolve()
    temp = ROOT / "temp"
    if (resolved == temp or not resolved.is_relative_to(temp) or resolved.exists()
            or resolved.is_relative_to(overlay.resolve()) or overlay.resolve().is_relative_to(resolved)
            or source.resolve().is_relative_to(resolved)):
        raise ValueError("refined directory must be a new, separate directory inside physical project temp")
    return resolved


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    monitor = nano.StreamedResourceMonitor()
    monitor.sample(force=True, starting=True)
    report = {"schema": 1, "completed": False,
              "scope": "fixed-byte alternating code/factor refinement on existing selected GGUF overlay" if args.refit_rounds
                       else "fixed-byte code reassignment on existing selected GGUF overlay",
              "settings": {"row_chunk": args.row_chunk, "assignment_chunk": args.assignment_chunk,
                           "sweeps": args.sweeps, "refit_rounds": args.refit_rounds, "probe_rows": nano.PROBE_ROWS, "threads": 2},
              "limitations": ["Local decoded-source weight SSE is the acceptance objective; synthetic projection SSE is diagnostic.",
                              "No model inference, task score, speed or complete-model conversion is measured.",
                              "Source and existing overlay remain read-only; optional refined files are standalone codecs."],
              "projections": {}, "failures": []}

    def publish():
        report["resource_samples"] = monitor.summary()
        activation._write_report(args.out, report)

    try:
        publish()
        with GGUFSource(args.gguf) as source, archive.GGUFModelArchive(args.archive, source_path=args.gguf) as opened:
            inventory = gguf_slice.source_inventory(source)
            gguf_slice.validate_nano_source(source, inventory)
            layer, pair = group_bench.pair_receipts(opened)
            report["layer"] = layer
            report["original_archive_totals"] = opened.manifest["totals"]
            report["source_inventory"] = inventory
            if args.refined_dir is not None:
                args.refined_dir.mkdir(parents=True)
            scratch_root = ROOT / "temp" / "scratch"
            archive._reject_reparse_chain(scratch_root, "reassignment scratch directory")
            scratch_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="tf-gguf-reassign-", dir=scratch_root) as directory:
                for projection in ("up", "down"):
                    monitor.sample(force=True)
                    group, receipt = pair[projection]
                    report["projections"][projection] = measure_projection(source, opened, group, receipt, projection,
                        Path(directory), monitor, row_chunk=args.row_chunk, assignment_chunk=args.assignment_chunk,
                        sweeps=args.sweeps, refit_rounds=args.refit_rounds, refined_dir=args.refined_dir)
                    publish()
                    gc.collect()
            variants = {key: {variant: {"payload_bytes": value[f"payload_bytes_{variant}"],
                                        "serialized_bytes": value[f"serialized_bytes_{variant}"]}
                              for variant in ("before", "after")} for key, value in report["projections"].items()}
            report["extrapolation"] = group_bench.extrapolate(variants, inventory, len(pair["up"][0].expert_ids))
            estimates = report["extrapolation"]["estimates"]
            if estimates["before"] != estimates["after"]:
                raise RuntimeError("hypothetical paired weight budget changed")
        report["completed"] = True
    except Exception as error:
        report["failures"].append(type(error).__name__)
        print(f"GGUF reassignment failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    finally:
        publish()
    return 0 if report["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--refit-rounds", type=int, default=0, help="explicit alternating code reassignment and factor refit rounds")
    parser.add_argument("--row-chunk", type=int, default=128)
    parser.add_argument("--assignment-chunk", type=int, default=4096)
    parser.add_argument("--refined-dir", type=Path, help="optional new project temp directory of standalone codec payloads")
    args = parser.parse_args(argv)
    if args.gguf.suffix.lower() != ".gguf" or not args.gguf.is_file():
        parser.error("--gguf must be a complete local GGUF file, not a partial download")
    if not args.archive.is_dir():
        parser.error("--archive must be an existing overlay directory")
    if args.sweeps < 1 or args.refit_rounds < 0 or not 1 <= args.row_chunk <= 128 or not 1 <= args.assignment_chunk <= 4096:
        parser.error("positive sweeps, nonnegative refit rounds and bounded row/assignment chunks required")
    args.out = args.out.resolve()
    if args.out.suffix != ".json" or not args.out.is_relative_to(ROOT / "results") or args.out.exists() or args.out.with_suffix(".tmp").exists():
        parser.error("--out must be a fresh JSON path inside project results")
    if args.refined_dir is not None:
        try:
            args.refined_dir = validate_refined_dir(args.refined_dir, args.archive, args.gguf)
        except ValueError as error:
            parser.error(str(error))
    pinned = ROOT / ".cache/llama-b13880/source/gguf-py"
    if pinned.is_dir():
        sys.path.insert(0, str(pinned))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
