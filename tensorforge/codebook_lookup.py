"""Reference activation lookup evaluation for aligned vector codebooks.

For the supported CPU FP32 path, every input block is dotted with the
dictionary once per stage. Row-local weight scales can be applied after
summing the blocks that share a scale group. The result is algebraically the
same projection as decoded weights, subject to FP32 summation order.

Unsupported geometry, dtype or device can use the existing row-decoding
operator. No full expert weight (nor a batch x row x block x code dictionary
tensor) is materialized by the aligned lookup path.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .codec import _positive_int
from .vector_codebook import VectorCodebook, _ceildiv


def lookup_supported(codec: VectorCodebook, x: torch.Tensor) -> bool:
    """Whether aligned lookup can execute on this input without weight decoding."""
    return (
        codec.codes.device.type == "cpu"
        and x.device == codec.codes.device
        and x.dtype == torch.float32
        and not torch.is_autocast_enabled("cpu")
        and codec.scale_group_size % codec.block_size == 0
    )


def _validate_tiles(token_tile: int, row_tile: int, block_tile: int) -> None:
    for value, name in (
        (token_tile, "token_tile"), (row_tile, "row_tile"), (block_tile, "block_tile"),
    ):
        _positive_int(value, name)


def lookup_workspace_bound(
    codec: VectorCodebook,
    input_tokens: int,
    *,
    token_tile: int = 32,
    row_tile: int = 128,
    block_tile: int = 16,
) -> dict[str, int]:
    """Sizes of major explicit aligned-path temporaries, not measured RSS.

    Includes one lookup table, one gathered tile, one group accumulator,
    FP32 dictionary copy, activation padding, indices and one scaled row
    tile. Excludes resident packed weights, returned output, a potential
    input reshape copy, autograd-saved tensors and PyTorch kernel internals.
    The group accumulator is one token tile by output width, independent of
    block or dictionary count.
    """
    _validate_tiles(token_tile, row_tile, block_tile)
    if type(input_tokens) is not int or input_tokens < 0:
        raise ValueError("input_tokens must be a nonnegative integer")
    if codec.scale_group_size % codec.block_size != 0:
        raise ValueError("workspace bound requires aligned scale groups")
    n = min(token_tile, input_tokens)
    rows = min(row_tile, codec.shape[1])
    blocks = min(block_tile, codec.scale_group_size // codec.block_size,
                 _ceildiv(codec.shape[-1], codec.block_size))
    if n == 0:
        blocks = rows = 0
    return {
        "dictionary_fp32_copy_bytes": codec.codebooks.numel() * 4 if n else 0,
        "max_lookup_table_bytes": n * blocks * codec.codebook_size * 4,
        "max_gathered_tile_bytes": n * rows * blocks * 4,
        "group_accumulator_bytes": n * codec.shape[1] * 4,
        "max_padded_activation_tile_bytes": n * blocks * codec.block_size * 4,
        "max_index_tile_bytes": (rows * blocks + blocks) * 8,
        "max_reduction_and_scaling_tile_bytes": (n * rows + rows) * 4,
        "returned_output_bytes": input_tokens * codec.shape[1] * 4,
    }


def _max_abs(tensor: torch.Tensor) -> float:
    lo, hi = torch.aminmax(tensor.detach())
    minimum, maximum = float(lo), float(hi)
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        return math.inf
    return max(abs(minimum), abs(maximum))


def _numeric_range_safe(codec: VectorCodebook, idx: int, x: torch.Tensor) -> bool:
    # LUT sums precede scale multiplication, while the reference scales each
    # reconstructed weight. Conservatively bound both operation orderings
    # in Python double precision, with headroom for FP32 rounding. Only the
    # selected expert's scales and input are scanned, without decoded weights.
    center = _max_abs(codec.codebooks)
    scale = _max_abs(codec.scales[idx])
    activation = _max_abs(x)
    limit = torch.finfo(torch.float32).max / 2
    if not all(math.isfinite(value) for value in (center, scale, activation)):
        return False
    _, _, inp = codec.shape
    decoded_bound = center * codec.stages * scale
    unscaled_group_bound = activation * center * min(inp, codec.scale_group_size) * codec.stages
    output_bound = activation * decoded_bound * inp
    return max(decoded_bound, unscaled_group_bound, output_bound) <= limit


def apply_codebook_lookup(
    codec: VectorCodebook,
    idx: int,
    x: torch.Tensor,
    *,
    token_tile: int = 32,
    row_tile: int = 128,
    block_tile: int = 16,
    fallback: bool = True,
) -> torch.Tensor:
    """Apply one expert via CPU FP32 activation lookup, with bounded tiles.

    For aligned groups, the temporary lookup L[t,b,k] is built from input
    block x[t,b,:] and codeword k. Gather L at the selected row's code
    index, sum across stages and blocks, and multiply by the row's stored
    scale for that group. A final partial input block receives zero padding.

    With fallback=True, cross-group blocks, non-FP32 inputs, autocast,
    other devices or unsafe numeric ranges use codec.apply.
    Set fallback=False to require an actual aligned lookup evaluation.
    """
    if not isinstance(codec, VectorCodebook):
        raise TypeError("codec must be a VectorCodebook")
    codec._check_index(idx)
    _validate_tiles(token_tile, row_tile, block_tile)
    if type(fallback) is not bool:
        raise ValueError("fallback must be boolean")
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_floating_point()
        or x.ndim == 0
        or x.shape[-1] != codec.shape[-1]
    ):
        raise ValueError("input must be floating point with the encoded input dimension")
    if x.device != codec.codes.device:
        raise ValueError("input and codebook must be on the same device")
    if not lookup_supported(codec, x):
        if fallback:
            return codec.apply(idx, x)
        raise ValueError("lookup requires CPU FP32 input without autocast and scale_group_size divisible by block_size")
    _, out, inp = codec.shape
    leading = x.shape[:-1]
    flat = x.reshape(-1, inp)
    # Preserve the shape and input's gradient connectivity for empty batches.
    if flat.shape[0] == 0:
        return x.sum(dim=-1, keepdim=True).expand(*leading, out)

    if not _numeric_range_safe(codec, idx, x):
        if fallback:
            return codec.apply(idx, x)
        raise ValueError("lookup numeric range exceeds conservative FP32 safety bound")

    block_size = codec.block_size
    blocks_per_group = codec.scale_group_size // block_size
    blocks_per_row = _ceildiv(inp, block_size)
    # Stored FP16 codewords are exactly representable in FP32.
    centers = codec.codebooks.float()
    output = flat.new_zeros((flat.shape[0], out))

    for token_start in range(0, flat.shape[0], token_tile):
        token_stop = min(flat.shape[0], token_start + token_tile)
        inputs = flat[token_start:token_stop]
        result = output[token_start:token_stop]
        for group, group_start in enumerate(range(0, blocks_per_row, blocks_per_group)):
            group_stop = min(blocks_per_row, group_start + blocks_per_group)
            # One selected-expert output accumulator per group. It allows
            # every block-chunk table to be shared across all row tiles.
            group_sum = inputs.new_zeros((inputs.shape[0], out))
            for block_start in range(group_start, group_stop, block_tile):
                block_stop = min(group_stop, block_start + block_tile)
                block_count = block_stop - block_start
                begin_col = block_start * block_size
                end_col = block_stop * block_size
                values = inputs[:, begin_col:min(inp, end_col)]
                if end_col > inp:
                    values = F.pad(values, (0, end_col - inp))
                blocks = values.reshape(inputs.shape[0], block_count, block_size)
                block_indices = torch.arange(block_count, device=inputs.device)
                for stage in range(codec.stages):
                    table = blocks @ centers[stage].T
                    for row_start in range(0, out, row_tile):
                        row_stop = min(out, row_start + row_tile)
                        codes = codec.codes[stage, idx, row_start:row_stop, block_start:block_stop].long()
                        # With adjacent advanced indices, the gather is
                        # exactly [token, row, block], not [token,row,block,K].
                        gathered = table[:, block_indices[None, :], codes]
                        group_sum[:, row_start:row_stop].add_(gathered.sum(dim=-1))
            for row_start in range(0, out, row_tile):
                row_stop = min(out, row_start + row_tile)
                scales = codec.scales[idx, row_start:row_stop, group].float()
                result[:, row_start:row_stop].add_(
                    group_sum[:, row_start:row_stop] * scales
                )
    return output.reshape(*leading, out)
