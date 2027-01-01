"""Bounded multi-pass fitting of the existing vector-codebook format.

The first pass stores actual FP16 scales in row tiles. Sampling keeps the
same global block indices, order and random generator as the ordinary codec.
Assignment likewise preserves the ordinary global block chunk sizes, filling
one chunk from selected source row tiles at a time. Only compact outputs and
bounded row/block scratch are retained.
"""

from __future__ import annotations

import random

import torch

from .codec import _positive_int
from .row_source import RowSource
from .vector_codebook import (
    VectorCodebook,
    _ceildiv,
    _encode_stage,
    _fit_codebook,
    _group_scales,
    _read_blocks,
)


def _scales_for(source: RowSource, block_size: int, scale_group_size: int,
                chunk_size: int, row_chunk: int) -> torch.Tensor:
    experts, out, inp = source.shape
    scales = torch.empty((experts, out, _ceildiv(inp, scale_group_size)), dtype=torch.float16, device=source.device)
    for expert in range(experts):
        for start in range(0, out, row_chunk):
            stop = min(start + row_chunk, out)
            rows = source.read_rows(expert, start, stop)
            scales[expert, start:stop] = _group_scales(rows, scale_group_size, block_size, chunk_size)
            del rows
    return scales


def _tile_for_block(index: int, out: int, blocks_per_row: int, row_chunk: int) -> tuple[int, int, int]:
    expert, row = divmod(index // blocks_per_row, out)
    start = row // row_chunk * row_chunk
    return expert, start, min(start + row_chunk, out)


def _sample_blocks(source: RowSource, scales: torch.Tensor, indices: list[int],
                   block_size: int, scale_group_size: int, row_chunk: int,
                   blocks_per_row: int, chunk_size: int) -> torch.Tensor:
    _, out, _ = source.shape
    # Group requested blocks by their source tile, retaining original sample
    # positions. Reading each sampled tile once avoids one decode per block.
    tiles: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for position, global_index in enumerate(indices):
        expert, start, stop = _tile_for_block(global_index, out, blocks_per_row, row_chunk)
        local_index = global_index - (expert * out + start) * blocks_per_row
        tiles.setdefault((expert, start, stop), []).append((position, local_index))
    samples = torch.empty((len(indices), block_size), dtype=torch.float32, device="cpu")
    for (expert, start, stop), items in tiles.items():
        rows = source.read_rows(expert, start, stop)
        tile_scales = scales[expert, start:stop]
        for offset in range(0, len(items), chunk_size):
            batch = items[offset:offset + chunk_size]
            positions, local_indices = zip(*batch, strict=True)
            blocks = _read_blocks(rows, tile_scales, torch.tensor(local_indices, device=source.device),
                                  block_size, scale_group_size)
            samples[list(positions)] = blocks.cpu()
        del rows
    return samples


def _assign_codes(source: RowSource, scales: torch.Tensor, dictionaries: torch.Tensor,
                  block_size: int, scale_group_size: int, row_chunk: int,
                  blocks_per_row: int, chunk_size: int) -> torch.Tensor:
    experts, out, _ = source.shape
    count = experts * out * blocks_per_row
    stages = dictionaries.shape[0]
    codes = torch.empty((stages, count), dtype=torch.uint8, device=source.device)
    tile = None
    rows = None
    for start in range(0, count, chunk_size):
        stop = min(start + chunk_size, count)
        residual = torch.empty((stop - start, block_size), dtype=torch.float32, device=source.device)
        cursor = start
        # Preserve the ordinary codec's global assignment batch, even when
        # it straddles experts or row tiles. Retain at most one source tile.
        while cursor < stop:
            requested = _tile_for_block(cursor, out, blocks_per_row, row_chunk)
            expert, first_row, last_row = requested
            if tile != requested:
                rows = None
                rows = source.read_rows(expert, first_row, last_row)
                tile = requested
            first_block = (expert * out + first_row) * blocks_per_row
            end = min(stop, (expert * out + last_row) * blocks_per_row)
            local_indices = torch.arange(cursor - first_block, end - first_block, device=source.device)
            residual[cursor - start:end - start] = _read_blocks(
                rows, scales[expert, first_row:last_row], local_indices, block_size, scale_group_size,
            )
            cursor = end
        for stage in range(stages):
            labels, residual = _encode_stage(residual, dictionaries[stage], chunk_size)
            codes[stage, start:stop] = labels
    return codes.reshape(stages, experts, out, blocks_per_row)


@torch.no_grad()
def pack_vector_codebook_streamed(
    source: RowSource,
    block_size: int = 16,
    scale_group_size: int = 64,
    codebook_size: int = 256,
    stages: int = 1,
    *,
    seed: int = 0,
    sample_size: int = 4096,
    iterations: int = 6,
    chunk_size: int = 4096,
    row_chunk: int = 128,
) -> VectorCodebook:
    """Fit ordinary VQ payload using finite CPU FP32 row-source tiles.

    Supports partial final vector/scale groups and blocks crossing scale
    groups. The format, dictionary fitting, RNG, assignments and codeword
    zero semantics match the ordinary codec; no source rows are retained by
    the resulting codec. CUDA and other devices are explicitly unsupported in
    this streamed reference path.
    """
    if not isinstance(source, RowSource) or source.device.type != "cpu":
        raise ValueError("streamed vector codebook requires a CPU RowSource")
    for value, name in ((block_size, "block_size"), (scale_group_size, "scale_group_size"),
                        (codebook_size, "codebook_size"), (stages, "stages"), (sample_size, "sample_size"),
                        (iterations, "iterations"), (chunk_size, "chunk_size"), (row_chunk, "row_chunk")):
        _positive_int(value, name)
    if codebook_size > 256 or stages not in (1, 2):
        raise ValueError("uint8 codebooks support K <= 256 and one or two stages")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    experts, out, inp = source.shape
    blocks_per_row = _ceildiv(inp, block_size)
    count = experts * out * blocks_per_row
    scales = _scales_for(source, block_size, scale_group_size, chunk_size, row_chunk)
    rng = random.Random(seed)
    sample_indices = rng.sample(range(count), min(count, sample_size))
    residual_sample = _sample_blocks(source, scales, sample_indices, block_size, scale_group_size,
                                     row_chunk, blocks_per_row, chunk_size)
    dictionaries = []
    for _ in range(stages):
        stored = _fit_codebook(residual_sample, codebook_size, iterations, chunk_size, rng)
        _, residual_sample = _encode_stage(residual_sample, stored, chunk_size)
        dictionaries.append(stored.to(source.device))
    codebooks = torch.stack(dictionaries, dim=0)
    codes = _assign_codes(source, scales, codebooks, block_size, scale_group_size, row_chunk,
                          blocks_per_row, chunk_size)
    return VectorCodebook(source.shape, block_size, scale_group_size, codebooks, codes, scales)
