"""Fixed-byte streamed reassignment of VQ labels against a frozen hybrid correction."""
from __future__ import annotations

from dataclasses import replace
import math

import torch
from torch.nn import functional as F

from .codec import _positive_int
from .indexed_scale_codebook import IndexedScaleVectorCodebook
from .indexed_scale_correction import IndexedScaleCorrection
from .output_basis import OutputQuantizedCorrection
from .quantized_correction import QuantizedCorrection
from .row_source import RowSource


Hybrid = QuantizedCorrection | OutputQuantizedCorrection | IndexedScaleCorrection


def _scale_rows(base, expert, start, stop):
    if isinstance(base, IndexedScaleVectorCodebook):
        return base.selected_scales(expert, start, stop)
    return base.scales[expert, start:stop]


def _nearest(target, centers, full_width, tail):
    """Distance without target squared norm; all padded coordinates are excluded."""
    scores = centers.square().sum(dim=1) - 2 * (target @ centers.T)
    if full_width < centers.shape[1] and tail.any().item():
        short_centers = centers[:, :full_width]
        scores[tail] = short_centers.square().sum(dim=1) - 2 * (target[tail, :full_width] @ short_centers.T)
    return scores.argmin(dim=1)


def _update_labels(target, frozen, scales, codes, codebooks, tail, tail_width, sweeps):
    """Coordinate descent on stored codewords, accepting actual FP32 decode improvements only."""
    stages, _, width = codebooks.shape
    fp64_books = codebooks.double()
    normalized = (target.double() - frozen.double()) / scales[:, None].double()
    valid = (~tail[:, None]) | (torch.arange(width)[None, :] < tail_width)
    for _ in range(sweeps):
        for stage in range(stages):
            centers = codebooks[stage]
            old = codes[stage].long()
            other = codebooks[1 - stage][codes[1 - stage].long()] if stages == 2 else torch.zeros_like(normalized, dtype=torch.float32)
            proposal = _nearest(normalized - other.double(), fp64_books[stage], tail_width, tail)
            # The actual hybrid stores FP16 codewords but sums and scales them
            # in FP32, then adds the frozen correction in FP32. Compare this
            # deployed reconstruction rather than trusting the distance proxy.
            old_recon = (centers[old] + other) * scales[:, None] + frozen
            new_recon = (centers[proposal] + other) * scales[:, None] + frozen
            old_error = torch.where(valid, old_recon.double() - target.double(), 0).square().sum(dim=1)
            new_error = torch.where(valid, new_recon.double() - target.double(), 0).square().sum(dim=1)
            better = new_error < old_error
            codes[stage].copy_(torch.where(better, proposal, old).to(torch.uint8))


def _update_tile(source_rows, frozen_rows, row_scales, codes, codebooks, block_size, scale_group_size,
                 assignment_chunk, sweeps):
    rows, inp = source_rows.shape
    blocks = codes.shape[-1]
    padded = blocks * block_size
    targets = F.pad(source_rows, (0, padded - inp)).reshape(-1, block_size)
    frozen = F.pad(frozen_rows, (0, padded - inp)).reshape(-1, block_size)
    scale_ids = torch.arange(blocks) * block_size // scale_group_size
    scales = row_scales[:, scale_ids].float().reshape(-1)
    labels = codes.reshape(codes.shape[0], rows * blocks)
    tail_width = inp % block_size or block_size
    for start in range(0, labels.shape[1], assignment_chunk):
        stop = min(start + assignment_chunk, labels.shape[1])
        tail = torch.arange(start, stop) % blocks == blocks - 1
        _update_labels(targets[start:stop], frozen[start:stop], scales[start:stop], labels[:, start:stop],
                       codebooks, tail, tail_width, sweeps)


def _actual_sse(source, frozen, base, expert, start, stop):
    reconstructed = base._decode_rows(expert, start, stop, torch.float32) + frozen
    return float((reconstructed.double() - source.double()).square().sum())


@torch.no_grad()
def reassign_hybrid_codes(source: RowSource, codec: Hybrid, *, row_chunk=128, assignment_chunk=4096,
                          sweeps=1) -> tuple[Hybrid, dict]:
    """Reassign one/two-stage labels with the existing scale and factor state frozen.

    CPU weight-space SSE is the objective. The source must expose the same
    ordered experts and canonical E/O/I geometry as the existing codec. Only
    the uint8 label tensor is cloned; the dictionaries, scales and correction
    are kept by object identity. At most one selected correction matrix and
    bounded source/distance tiles are materialized at a time.
    """
    if not isinstance(source, RowSource) or not isinstance(codec, (QuantizedCorrection, OutputQuantizedCorrection, IndexedScaleCorrection)):
        raise TypeError("expected a RowSource and an existing quantized hybrid correction")
    for value, name in ((row_chunk, "row_chunk"), (assignment_chunk, "assignment_chunk"), (sweeps, "sweeps")):
        _positive_int(value, name)
    base = codec.base
    if source.shape != codec.shape or source.device.type != "cpu" or base.codes.device.type != "cpu":
        raise ValueError("source/codec CPU geometry and device must match")
    if base.scale_group_size % base.block_size:
        raise ValueError("scale group size must be a multiple of the VQ block size")
    candidate_codes = base.codes.clone(memory_format=torch.contiguous_format)
    candidate_base = replace(base, codes=candidate_codes)
    codebooks = base.codebooks.float()
    before, candidate, denominator = [], [], []
    changed = 0
    experts, out, _ = source.shape
    for expert in range(experts):
        correction = codec.correction.expert_weight(expert, torch.float32)
        if not torch.isfinite(correction).all().item():
            raise ValueError("decoded frozen correction is nonfinite")
        for start in range(0, out, row_chunk):
            stop = min(start + row_chunk, out)
            target = source.read_rows(expert, start, stop)
            frozen = correction[start:stop]
            _update_tile(target, frozen, _scale_rows(base, expert, start, stop),
                         candidate_codes[:, expert, start:stop], codebooks, base.block_size,
                         base.scale_group_size, assignment_chunk, sweeps)
            before.append(_actual_sse(target, frozen, base, expert, start, stop))
            candidate.append(_actual_sse(target, frozen, candidate_base, expert, start, stop))
            denominator.append(float(target.double().square().sum()))
            changed += int((candidate_codes[:, expert, start:stop] != base.codes[:, expert, start:stop]).sum())
        del correction
    before_sse, candidate_sse, source_energy = map(math.fsum, (before, candidate, denominator))
    if not all(math.isfinite(value) for value in (before_sse, candidate_sse, source_energy)):
        raise ValueError("hybrid source reconstruction SSE is nonfinite")
    accepted = changed > 0 and candidate_sse < before_sse
    result = replace(codec, base=candidate_base) if accepted else codec
    if result.nbytes != codec.nbytes or type(result) is not type(codec) or result.correction is not codec.correction:
        raise RuntimeError("hybrid reassignment changed stored geometry, payload or frozen factors")
    after_sse = candidate_sse if accepted else before_sse

    def relative(sse):
        return sse / source_energy if source_energy else (0.0 if sse == 0 else None)

    return result, {"accepted": accepted, "objective": "weight_space_decoded_fp32_reconstruction_sse",
                    "before_sse": before_sse, "candidate_sse": candidate_sse, "after_sse": after_sse,
                    "source_energy": source_energy, "before_relative_sse": relative(before_sse),
                    "after_relative_sse": relative(after_sse), "candidate_relative_sse": relative(candidate_sse),
                    "changed_codes": changed if accepted else 0, "candidate_changed_codes": changed,
                    "total_codes": base.codes.numel(), "payload_bytes_before": codec.nbytes,
                    "payload_bytes_after": result.nbytes, "payload_savings_bytes": 0,
                    "row_chunk": row_chunk, "assignment_chunk": assignment_chunk, "sweeps": sweeps}
