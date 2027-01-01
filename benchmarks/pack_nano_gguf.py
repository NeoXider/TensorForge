"""Produce a resumable structural Nano GGUF overlay or full model archive.

This is a physical weight converter and portable reader format. It does not
create a stock GGUF or run a language model or Strata engine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import torch

from benchmarks.benchmark_nano_slice import StreamedResourceMonitor
from tensorforge.gguf_model_archive import GroupPlan, ModelPlan, pack_gguf_model
from tensorforge.gguf_source import GGUFSource


ROOT = Path(__file__).resolve().parents[1]
EXPERTS = 512
GROUP_SIZE = 16
LAYER_COUNT = 28
ROUTED = re.compile(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight")
SHAPES = {"up": (EXPERTS, 4096, 768), "down": (EXPERTS, 768, 4096)}
BLOCK_SIZES = (8, 16, 32, 64)
SCALE_GROUP_SIZES = (64, 128, 256)
STAGES = (1, 2)


def validate_geometry(*, rank, up_block_size, down_block_size, scale_group_size, up_stages, down_stages, row_chunk):
    """Validate the requested Nano rate before reading source metadata or fitting."""
    if type(rank) is not int or rank <= 0 or type(row_chunk) is not int or row_chunk <= 0:
        raise ValueError("rank and row chunk must be positive integers")
    if type(scale_group_size) is not int or scale_group_size not in SCALE_GROUP_SIZES:
        raise ValueError("Nano scale group size must be 64, 128 or 256")
    for name, block, stages in (("up", up_block_size, up_stages), ("down", down_block_size, down_stages)):
        if type(block) is not int or block not in BLOCK_SIZES:
            raise ValueError(f"Nano {name} VQ block size must be 8, 16, 32 or 64")
        if type(stages) is not int or stages not in STAGES:
            raise ValueError(f"Nano {name} VQ stages must be 1 or 2")
        if scale_group_size % block or SHAPES[name][-1] % scale_group_size:
            raise ValueError(f"Nano {name} block/scale groups must align to input width")


def nano_plan(source, *, full=False, layer=None, group=None, rank=128, up_block_size=8,
              down_block_size=8, scale_group_size=64, up_stages=1, down_stages=1,
              index_scales=True, row_chunk=128):
    validate_geometry(rank=rank, up_block_size=up_block_size, down_block_size=down_block_size,
                      scale_group_size=scale_group_size, up_stages=up_stages, down_stages=down_stages,
                      row_chunk=row_chunk)
    if source.architecture != "nemochonk":
        raise ValueError("expected completed local nemochonk GGUF")
    pairs = {}
    for item in source.tensor_infos():
        match = ROUTED.fullmatch(item.name)
        if match is None:
            continue
        block, projection = int(match[1]), match[2]
        if item.bank_shape != SHAPES[projection] or not item.row_supported:
            raise ValueError("unexpected or unsupported Nano routed expert geometry/quantization")
        if projection in pairs.setdefault(block, {}):
            raise ValueError("duplicate Nano routed projection")
        pairs[block][projection] = item.name
    if len(pairs) != LAYER_COUNT or any(set(pair) != {"up", "down"} for pair in pairs.values()):
        raise ValueError("expected exactly 28 paired main Nano routed layers")
    if full:
        if layer is not None or group is not None:
            raise ValueError("full conversion cannot also select a layer or group")
        selected_layers = sorted(pairs)
    else:
        if layer not in pairs:
            raise ValueError(f"overlay layer must be an actual GGUF routed block: {sorted(pairs)}")
        selected_layers = [layer]
    if group is not None and (type(group) is not int or not 0 <= group < EXPERTS // GROUP_SIZE):
        raise ValueError("group must be in [0,31]")
    group_indices = range(EXPERTS // GROUP_SIZE) if group is None else (group,)
    plans = []
    for block in selected_layers:
        for index in group_indices:
            ids = tuple(range(index * GROUP_SIZE, (index + 1) * GROUP_SIZE))
            for projection, orientation, block_size, stages in (("up", "output", up_block_size, up_stages),
                                                                ("down", "input", down_block_size, down_stages)):
                plans.append(GroupPlan(pairs[block][projection], ids, orientation, rank=rank,
                                       block_size=block_size, scale_group_size=scale_group_size, stages=stages,
                                       row_chunk=row_chunk, index_scales=index_scales))
    return ModelPlan("full" if full else "overlay", tuple(plans))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="completed local source GGUF")
    parser.add_argument("--out", type=Path, required=True, help="new archive directory (or explicit resume directory)")
    parser.add_argument("--full", action="store_true", help="cover all 28 main routed layers and preserve raw backbone")
    parser.add_argument("--layer", type=int, help="actual GGUF routed block ID for overlay")
    parser.add_argument("--group", type=int, help="one paired 16-expert group [0,31]; omit for full selected layer")
    parser.add_argument("--resume", action="store_true", help="verify and resume the same source/plan")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--up-block-size", type=int, choices=BLOCK_SIZES, default=8)
    parser.add_argument("--down-block-size", type=int, choices=BLOCK_SIZES, default=8)
    parser.add_argument("--scale-group-size", type=int, choices=SCALE_GROUP_SIZES, default=64)
    parser.add_argument("--up-stages", type=int, choices=STAGES, default=1)
    parser.add_argument("--down-stages", type=int, choices=STAGES, default=1)
    parser.add_argument("--row-chunk", type=int, default=128)
    parser.add_argument("--no-index-scales", action="store_true")
    args = parser.parse_args(argv)
    try:
        validate_geometry(rank=args.rank, up_block_size=args.up_block_size, down_block_size=args.down_block_size,
                          scale_group_size=args.scale_group_size, up_stages=args.up_stages, down_stages=args.down_stages,
                          row_chunk=args.row_chunk)
    except ValueError as error:
        parser.error(str(error))
    if (args.full and (args.layer is not None or args.group is not None)) or (not args.full and args.layer is None):
        parser.error("specify --full or --layer BLOCK [--group INDEX]")
    if args.out.exists() and not args.resume:
        parser.error("output exists; explicit --resume required")
    if args.resume and not args.out.is_dir():
        parser.error("--resume requires an existing archive directory")
    if args.gguf.suffix.lower() != ".gguf" or not args.gguf.is_file():
        parser.error("--gguf must name a completed local .gguf file")
    pinned = ROOT / ".cache/llama-b13880/source/gguf-py"
    if pinned.is_dir():
        # Per-process access only; no install and no network operation.
        sys.path.insert(0, str(pinned))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    monitor = StreamedResourceMonitor()

    def progress(event):
        monitor.sample(force=True)
        print(json.dumps(event, sort_keys=True), flush=True)

    try:
        monitor.sample(force=True, starting=True)
        with GGUFSource(args.gguf) as source:
            plan = nano_plan(source, full=args.full, layer=args.layer, group=args.group, rank=args.rank,
                             up_block_size=args.up_block_size, down_block_size=args.down_block_size,
                             scale_group_size=args.scale_group_size, up_stages=args.up_stages, down_stages=args.down_stages,
                             index_scales=not args.no_index_scales, row_chunk=args.row_chunk)
            manifest = pack_gguf_model(source, args.out, plan, resume=args.resume,
                                       phase_guard=monitor.sample, progress=progress)
        print(json.dumps({"status": manifest["status"], "mode": plan.mode, "groups": len(manifest["groups"]),
                          "bytes": manifest["totals"], "resource_samples": monitor.summary()}, sort_keys=True), flush=True)
        return 0
    except Exception as error:
        print(f"Nano GGUF structural conversion failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
