"""Refit the existing grouped low-rank correction with a hybrid VQ base frozen."""
from __future__ import annotations

from dataclasses import replace
import math

import torch

from .codec import _positive_int
from .indexed_scale_correction import IndexedScaleCorrection
from .output_basis import OutputQuantizedCorrection, OutputSharedBasis, factorize_group_output_streamed
from .quantized_correction import QuantizedCorrection
from .row_source import RowSource
from .streamed_basis import factorize_group_randomized_streamed

Hybrid = QuantizedCorrection | OutputQuantizedCorrection | IndexedScaleCorrection


def _score(source, base, factors, row_chunk):
    errors, energies = [], []
    experts, out, _ = source.shape
    for expert in range(experts):
        correction = factors.expert_weight(expert, torch.float32)
        for start in range(0, out, row_chunk):
            stop = min(start + row_chunk, out)
            target = source.read_rows(expert, start, stop).double()
            weight = base._decode_rows(expert, start, stop, torch.float32) + correction[start:stop]
            errors.append(float((weight.double() - target).square().sum()))
            energies.append(float(target.square().sum()))
        del correction
    result = math.fsum(errors), math.fsum(energies)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("frozen-base reconstruction SSE is nonfinite")
    return result


def _check_factor_geometry(original, candidate):
    old_tensors, old_meta = original.tensor_state()
    new_tensors, new_meta = candidate.tensor_state()
    if (type(original) is not type(candidate) or original.ranks != candidate.ranks
            or original.nbytes != candidate.nbytes or old_meta != new_meta or set(old_tensors) != set(new_tensors)
            or any(old_tensors[key].shape != new_tensors[key].shape or old_tensors[key].dtype != new_tensors[key].dtype
                   for key in old_tensors)):
        raise RuntimeError("correction refit changed the existing factor rank, grouping or storage geometry")
    independent = sum(t.numel() * t.element_size() for t in new_tensors.values())
    if independent != candidate.nbytes:
        raise RuntimeError("correction refit payload bytes disagree with factor tensors")


@torch.no_grad()
def refit_hybrid_correction(source: RowSource, codec: Hybrid, *, row_chunk=128, oversample=32,
                            power_iterations=1, seed=0) -> tuple[Hybrid, dict]:
    """Keep the VQ state frozen and refit its decoded residual at identical factor rank and storage.

    The two orientation-specific streamed factorization routines preserve
    existing factor layout. A final weight-space FP64 SSE gate compares the
    actual FP32 reconstruction; a nonimproving candidate returns the original
    object. Source rows must remain immutable across repeated bounded passes.
    """
    if not isinstance(source, RowSource) or not isinstance(codec, (QuantizedCorrection, OutputQuantizedCorrection, IndexedScaleCorrection)):
        raise TypeError("expected RowSource and existing hybrid correction")
    _positive_int(row_chunk, "row_chunk")
    if any(type(value) is not int or value < 0 for value in (oversample, power_iterations)):
        raise ValueError("oversample and power_iterations must be nonnegative integers")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch Generator seed range")
    base, original = codec.base, codec.correction
    if source.shape != codec.shape or source.device.type != "cpu" or base.codes.device.type != "cpu":
        raise ValueError("source/codec CPU geometry and device must match")

    def residual_reader(expert, start, stop):
        return source.read_rows(expert, start, stop) - base._decode_rows(expert, start, stop, torch.float32)

    residual = RowSource(source.shape, source.device, residual_reader)
    fit = factorize_group_output_streamed if isinstance(original, OutputSharedBasis) else factorize_group_randomized_streamed
    before, energy = _score(source, base, original, row_chunk)
    candidate = fit(residual, rank=original.rank, group_size=original.group_size, quantize=original.quantize,
                    quant_group_size=original.quant_group_size, oversample=oversample, power_iterations=power_iterations,
                    seed=seed, row_chunk=row_chunk)
    _check_factor_geometry(original, candidate)
    candidate_sse, candidate_energy = _score(source, base, candidate, row_chunk)
    if candidate_energy != energy:
        raise ValueError("source energy changed between correction-refit passes")
    accepted = candidate_sse < before
    result = replace(codec, correction=candidate) if accepted else codec
    if result.base is not base or result.nbytes != codec.nbytes or result.order != codec.order or type(result) is not type(codec):
        raise RuntimeError("correction refit changed VQ base, hybrid storage or order")
    after = candidate_sse if accepted else before

    def relative(sse):
        return sse / energy if energy else (0.0 if sse == 0 else None)

    return result, {"accepted": accepted, "objective": "weight_space_decoded_fp32_reconstruction_sse",
                    "before_sse": before, "candidate_sse": candidate_sse, "after_sse": after,
                    "source_energy": energy, "before_relative_sse": relative(before),
                    "candidate_relative_sse": relative(candidate_sse), "after_relative_sse": relative(after),
                    "rank": original.rank, "ranks": list(original.ranks), "group_size": original.group_size,
                    "orientation": "output" if isinstance(original, OutputSharedBasis) else "input",
                    "factor_payload_bytes": original.nbytes, "frozen_base_payload_bytes": base.nbytes,
                    "frozen_base_object_identical": True, "payload_bytes_before": codec.nbytes,
                    "payload_bytes_after": result.nbytes, "payload_savings_bytes": 0,
                    "row_chunk": row_chunk, "oversample": oversample, "power_iterations": power_iterations, "seed": seed}
