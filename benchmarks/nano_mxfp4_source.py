"""Bounded pinned HTTP-range source for selected Nano MXFP4 routed experts.

Only metadata and exact selected tensor byte intervals are requested. An
unexpected full-shard response is rejected before its body is read. Cache
artifacts contain only the selected packed expert tensors and a hash receipt.
No external model implementation is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import struct
import urllib.error
import urllib.request

import torch
from safetensors.torch import load_file, save_file

from tensorforge.mxfp4 import MXFP4Bank


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / ".cache/nano-mxfp4"
MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
INDEX_FILE = "consolidated.safetensors.index.json"
INDEX_BYTES = 5_169_469
INDEX_LIMIT = 6 * 2**20
HEADER_LIMIT = 32 * 2**20
DEFAULT_MAX_SELECTED_BYTES = 64 * 2**20
SHARDS = {f"consolidated-{idx:05d}-of-00004.safetensors": size
          for idx, size in enumerate((19_998_636_842, 19_978_548_978, 19_998_712_196, 3_314_684_526), 1)}
LAYERS = (5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43,
          45, 48, 50, 52, 54, 57, 59, 61, 64, 66)
DEFAULT_EXPERTS = tuple(range(16))
TENSOR_LAYOUT = {("w1", "weight"): (4096, 384), ("w1", "weight_scale"): (4096, 24),
                 ("w2", "weight"): (768, 2048), ("w2", "weight_scale"): (768, 128)}
DTYPE_WIDTHS = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
                "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
                "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
ARCHIVE_FILE = "packed.safetensors"
MANIFEST_FILE = "manifest.json"
MANIFEST_LIMIT = 8 * 2**20


def _digest(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key in source metadata")
        result[key] = value
    return result


def _json_object(raw: bytes) -> dict:
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid source JSON metadata") from exc
    if not isinstance(parsed, dict):
        raise ValueError("source metadata must be a JSON object")
    return parsed


def _keys(layer: int, expert_ids: tuple[int, ...]):
    for expert in expert_ids:
        for (matrix, kind), shape in TENSOR_LAYOUT.items():
            yield expert, matrix, kind, shape, f"layers.{layer}.experts.{expert}.{matrix}.{kind}"


def _validate_selection(layer: int, expert_ids, max_selected_bytes: int) -> tuple[tuple[int, ...], int]:
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("layer must be a pinned main routed layer")
    if not isinstance(expert_ids, (list, tuple)) or not expert_ids:
        raise ValueError("select a nonempty sequence of unique expert IDs")
    ids = tuple(expert_ids)
    if any(type(idx) is not int or not 0 <= idx < 512 for idx in ids) or len(set(ids)) != len(ids):
        raise ValueError("expert IDs must be unique integers in [0,511]")
    if type(max_selected_bytes) is not int or max_selected_bytes <= 0:
        raise ValueError("max_selected_bytes must be a positive integer")
    needed = len(ids) * sum(math.prod(shape) for shape in TENSOR_LAYOUT.values())
    if needed > max_selected_bytes:
        raise ValueError("selected packed expert payload exceeds max_selected_bytes")
    return ids, needed


def _url(filename: str) -> str:
    if filename != INDEX_FILE and filename not in SHARDS:
        raise ValueError("unexpected pinned artifact name")
    return f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}"


def _read_exact(response, expected: int) -> bytes:
    content_length = response.headers.get("Content-Length")
    if content_length is not None and content_length != str(expected):
        raise ValueError("HTTP response Content-Length differs from exact requested length")
    encoding = response.headers.get("Content-Encoding", "identity").lower()
    if encoding != "identity":
        raise ValueError("HTTP artifact response must be identity encoded")
    body = response.read(expected + 1)
    if len(body) != expected:
        raise ValueError("HTTP response body differs from exact requested length")
    return body


def _http_read(filename: str, expected: int, *, interval: tuple[int, int, int] | None = None) -> bytes:
    headers = {"Accept-Encoding": "identity", "User-Agent": "TensorForge-metadata/1.0"}
    if interval is not None:
        start, end, total = interval
        if not 0 <= start <= end < total or expected != end - start + 1:
            raise ValueError("invalid requested HTTP byte range")
        headers["Range"] = f"bytes={start}-{end}"
    request = urllib.request.Request(_url(filename), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.getcode()
            if interval is None:
                if status != 200 or response.headers.get("Content-Range") is not None:
                    raise ValueError("expected a complete bounded index response")
            else:
                # Reject servers that ignore Range before reading their body.
                if status != 206:
                    raise ValueError("HTTP server did not honor the selected tensor range")
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise ValueError("HTTP Content-Range differs from the exact pinned shard interval")
            return _read_exact(response, expected)
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        # Do not log redirect URLs, which may contain signed credentials.
        if isinstance(exc, urllib.error.HTTPError):
            exc.close()
        raise RuntimeError(f"HTTP read failed for pinned artifact {filename}") from None


def _read_index() -> tuple[dict, str]:
    if not 0 < INDEX_BYTES <= INDEX_LIMIT:
        raise ValueError("pinned index length exceeds metadata cap")
    raw = _http_read(INDEX_FILE, INDEX_BYTES)
    weight_map = _json_object(raw).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("invalid pinned safetensors weight_map")
    return weight_map, _digest(raw)


def _validate_header(header: dict, data_bytes: int) -> None:
    """Verify tensor intervals including nonselected entries to rule out overlap."""
    ranges = []
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(value, str) for value in entry.values()):
                raise ValueError("invalid safetensors metadata field")
            continue
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("invalid safetensors tensor entry")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if (not isinstance(dtype, str) or dtype not in DTYPE_WIDTHS or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(value) is not int for value in offsets)):
            raise ValueError("invalid safetensors tensor geometry")
        begin, end = offsets
        if (not 0 <= begin <= end <= data_bytes
                or end - begin != math.prod(shape) * DTYPE_WIDTHS[dtype]):
            raise ValueError("invalid safetensors tensor data offsets or length")
        if begin != end:
            ranges.append((begin, end))
    # The safetensors data buffer has no gaps or overlapping entries. This
    # ensures a selected interval cannot also cover an unselected tensor.
    cursor = 0
    for begin, end in sorted(ranges):
        if begin != cursor:
            raise ValueError("safetensors data intervals overlap or have gaps")
        cursor = end
    if cursor != data_bytes:
        raise ValueError("safetensors data intervals do not cover the pinned file")


def _read_header(shard: str) -> tuple[dict, int, dict]:
    total = SHARDS[shard]
    prefix = _http_read(shard, 8, interval=(0, 7, total))
    (header_size,) = struct.unpack("<Q", prefix)
    if not 0 < header_size <= HEADER_LIMIT or 8 + header_size > total:
        raise ValueError("safetensors header length exceeds pinned file or metadata cap")
    raw = _http_read(shard, header_size, interval=(8, 7 + header_size, total))
    header = _json_object(raw)
    data_start = 8 + header_size
    _validate_header(header, total - data_start)
    receipt = {"file_bytes": total, "header_bytes_including_prefix": data_start,
               "header_sha256_including_prefix": _digest(prefix + raw)}
    return header, data_start, receipt


def _selected_interval(header: dict, key: str, shape: tuple[int, ...], start: int, total: int) -> tuple[int, int]:
    entry = header.get(key)
    if entry is None or entry["dtype"] != "U8" or tuple(entry["shape"]) != shape:
        raise ValueError(f"pinned tensor {key} has unexpected dtype or shape")
    begin, end = entry["data_offsets"]
    begin += start
    end += start
    if not start <= begin < end <= total or end - begin != math.prod(shape):
        raise ValueError(f"pinned tensor {key} has invalid selected data interval")
    return begin, end


def _archive_key(matrix: str, kind: str) -> str:
    return f"{matrix}.{'packed' if kind == 'weight' else 'scales'}"


def _fetch_to_directory(cache_dir: Path, layer: int, ids: tuple[int, ...], needed: int) -> dict:
    weight_map, index_digest = _read_index()
    planned = list(_keys(layer, ids))
    required_shards = set()
    for _, _, _, _, key in planned:
        shard = weight_map.get(key)
        if not isinstance(shard, str) or shard not in SHARDS:
            raise ValueError(f"pinned index lacks expected tensor {key}")
        required_shards.add(shard)
    # Validate all selected geometry and metadata before requesting weights.
    headers = {shard: _read_header(shard) for shard in sorted(required_shards)}
    intervals = []
    for expert, matrix, kind, shape, key in planned:
        shard = weight_map[key]
        header, data_start, _ = headers[shard]
        begin, end = _selected_interval(header, key, shape, data_start, SHARDS[shard])
        intervals.append((expert, matrix, kind, shape, key, shard, begin, end))
    if sum(end - begin for *_, begin, end in intervals) != needed:
        raise ValueError("selected tensor ranges disagree with bounded payload size")
    tensors = {_archive_key(matrix, kind): torch.empty((len(ids), *shape), dtype=torch.uint8)
               for (matrix, kind), shape in TENSOR_LAYOUT.items()}
    positions = {expert: pos for pos, expert in enumerate(ids)}
    receipts = []
    for expert, matrix, kind, shape, key, shard, begin, end in intervals:
        raw = _http_read(shard, end - begin, interval=(begin, end - 1, SHARDS[shard]))
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape)
        tensors[_archive_key(matrix, kind)][positions[expert]].copy_(tensor)
        receipts.append({"key": key, "expert_id": expert, "matrix": matrix, "kind": kind,
                         "shape": list(shape), "shard": shard, "range_start": begin,
                         "range_end_exclusive": end, "bytes": end - begin, "sha256": _digest(raw)})
    # Reject corrupt reserved scales before publishing the local receipt.
    w1 = MXFP4Bank(tensors["w1.packed"], tensors["w1.scales"])
    w2 = MXFP4Bank(tensors["w2.packed"], tensors["w2.scales"])
    if w1.nbytes + w2.nbytes != needed:
        raise ValueError("decoded bank metadata disagrees with packed payload size")
    archive_path = cache_dir / ARCHIVE_FILE
    save_file(tensors, str(archive_path))
    manifest = {
        "schema": 1, "model_id": MODEL_ID, "revision": REVISION, "layer": layer, "expert_ids": list(ids),
        "packed_payload_bytes": needed,
        "index": {"file": INDEX_FILE, "bytes": INDEX_BYTES, "sha256": index_digest},
        "shards": {shard: headers[shard][2] for shard in sorted(required_shards)},
        "tensors": receipts,
        "archive": {"file": ARCHIVE_FILE, "bytes": archive_path.stat().st_size, "sha256": _file_digest(archive_path)},
    }
    # The manifest is written last. A directory without it is never accepted
    # as a valid cached slice, even if a process stopped after saving tensors.
    (cache_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def fetch_nano_slice(cache_dir: str | Path = DEFAULT_CACHE, layer: int = 5,
                     expert_ids: tuple[int, ...] = DEFAULT_EXPERTS, *,
                     max_selected_bytes: int = DEFAULT_MAX_SELECTED_BYTES) -> dict:
    """Fetch only the bounded selected expert payload into a new local directory."""
    ids, needed = _validate_selection(layer, expert_ids, max_selected_bytes)
    target = Path(cache_dir)
    target.mkdir(parents=True, exist_ok=False)
    try:
        return _fetch_to_directory(target, layer, ids, needed)
    except BaseException:
        # The directory was exclusively created above. Remove only the two
        # known artifacts owned by this invocation, never recurse elsewhere.
        for name in (ARCHIVE_FILE, MANIFEST_FILE):
            (target / name).unlink(missing_ok=True)
        try:
            target.rmdir()
        except OSError:
            pass
        raise


def _validate_manifest(manifest: dict, max_selected_bytes: int) -> tuple[tuple[int, ...], int, dict]:
    fields = {"schema", "model_id", "revision", "layer", "expert_ids", "packed_payload_bytes",
              "index", "shards", "tensors", "archive"}
    if (set(manifest) != fields or type(manifest["schema"]) is not int or manifest["schema"] != 1
            or manifest["model_id"] != MODEL_ID or manifest["revision"] != REVISION):
        raise ValueError("invalid or unpinned Nano slice manifest")
    ids, needed = _validate_selection(manifest["layer"], manifest["expert_ids"], max_selected_bytes)
    if manifest["packed_payload_bytes"] != needed:
        raise ValueError("manifest payload bytes mismatch")
    index = manifest["index"]
    if (not isinstance(index, dict) or index.get("file") != INDEX_FILE or index.get("bytes") != INDEX_BYTES
            or not _is_digest(index.get("sha256"))):
        raise ValueError("invalid pinned index receipt")
    shards = manifest["shards"]
    if not isinstance(shards, dict) or not shards or not set(shards) <= set(SHARDS):
        raise ValueError("invalid pinned shard receipt")
    for name, receipt in shards.items():
        if (not isinstance(receipt, dict) or receipt.get("file_bytes") != SHARDS[name]
                or type(receipt.get("header_bytes_including_prefix")) is not int
                or not 8 < receipt["header_bytes_including_prefix"] <= min(8 + HEADER_LIMIT, SHARDS[name])
                or not _is_digest(receipt.get("header_sha256_including_prefix"))):
            raise ValueError("invalid pinned shard header receipt")
    expected_keys = {key: (expert, matrix, kind, shape) for expert, matrix, kind, shape, key
                     in _keys(manifest["layer"], ids)}
    records = manifest["tensors"]
    if not isinstance(records, list) or len(records) != len(expected_keys):
        raise ValueError("invalid selected tensor receipt count")
    seen = {}
    all_ranges = {shard: [] for shard in shards}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("key"), str):
            raise ValueError("invalid selected tensor receipt")
        key = record["key"]
        if key not in expected_keys or key in seen:
            raise ValueError("unexpected or duplicate selected tensor receipt")
        expert, matrix, kind, shape = expected_keys[key]
        shard, begin, end = record.get("shard"), record.get("range_start"), record.get("range_end_exclusive")
        if (record.get("expert_id") != expert or record.get("matrix") != matrix or record.get("kind") != kind
                or record.get("shape") != list(shape) or record.get("bytes") != math.prod(shape)
                or not isinstance(shard, str) or shard not in shards or type(begin) is not int or type(end) is not int
                or not shards[shard]["header_bytes_including_prefix"] <= begin < end <= SHARDS[shard]
                or end - begin != math.prod(shape) or not _is_digest(record.get("sha256"))):
            raise ValueError("invalid selected tensor geometry or range receipt")
        all_ranges[shard].append((begin, end))
        seen[key] = record
    for ranges in all_ranges.values():
        if not ranges:
            raise ValueError("unused shard in selected slice manifest")
        pairs = sorted(ranges)
        if any(left[1] > right[0] for left, right in zip(pairs, pairs[1:])):
            raise ValueError("overlapping selected tensor range receipts")
    archive = manifest["archive"]
    if (not isinstance(archive, dict) or archive.get("file") != ARCHIVE_FILE
            or type(archive.get("bytes")) is not int or not needed < archive["bytes"] <= needed + 2**20
            or not _is_digest(archive.get("sha256"))):
        raise ValueError("invalid local archive receipt")
    return ids, needed, seen


def load_nano_slice(cache_dir: str | Path = DEFAULT_CACHE, *,
                    max_selected_bytes: int = DEFAULT_MAX_SELECTED_BYTES) -> tuple[MXFP4Bank, MXFP4Bank, dict]:
    """Load a validated local slice entirely offline, including per-tensor hashes."""
    folder = Path(cache_dir)
    manifest_path = folder / MANIFEST_FILE
    with manifest_path.open("rb") as handle:
        raw_manifest = handle.read(MANIFEST_LIMIT + 1)
    if len(raw_manifest) > MANIFEST_LIMIT:
        raise ValueError("slice manifest exceeds metadata cap")
    manifest = _json_object(raw_manifest)
    ids, needed, records = _validate_manifest(manifest, max_selected_bytes)
    archive = folder / ARCHIVE_FILE
    if archive.stat().st_size != manifest["archive"]["bytes"] or _file_digest(archive) != manifest["archive"]["sha256"]:
        raise ValueError("local archive length or SHA256 mismatch")
    tensors = load_file(str(archive), device="cpu")
    expected = {_archive_key(matrix, kind): (len(ids), *shape) for (matrix, kind), shape in TENSOR_LAYOUT.items()}
    if set(tensors) != set(expected) or any(tensors[key].dtype != torch.uint8
                                            or tuple(tensors[key].shape) != shape for key, shape in expected.items()):
        raise ValueError("invalid local packed tensor geometry")
    positions = {expert: idx for idx, expert in enumerate(ids)}
    for record in records.values():
        tensor = tensors[_archive_key(record["matrix"], record["kind"])][positions[record["expert_id"]]]
        if _digest(memoryview(tensor.numpy()).cast("B")) != record["sha256"]:
            raise ValueError("local packed tensor SHA256 mismatch")
    w1 = MXFP4Bank(tensors["w1.packed"], tensors["w1.scales"])
    w2 = MXFP4Bank(tensors["w2.packed"], tensors["w2.scales"])
    if w1.nbytes + w2.nbytes != needed:
        raise ValueError("local packed tensor sizes disagree with receipt")
    return w1, w2, manifest


def _parse_ids(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expert IDs must be comma-separated integers") from exc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fetch", action="store_true", help="explicit bounded HTTP range fetch")
    action.add_argument("--inspect", action="store_true", help="validate local packed cache offline")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--expert-ids", type=_parse_ids, default=DEFAULT_EXPERTS)
    parser.add_argument("--max-selected-bytes", type=int, default=DEFAULT_MAX_SELECTED_BYTES)
    args = parser.parse_args(argv)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if args.fetch:
        manifest = fetch_nano_slice(args.cache_dir, args.layer, args.expert_ids,
                                    max_selected_bytes=args.max_selected_bytes)
    else:
        _, _, manifest = load_nano_slice(args.cache_dir, max_selected_bytes=args.max_selected_bytes)
    print(json.dumps({key: manifest[key] for key in ("model_id", "revision", "layer", "expert_ids", "packed_payload_bytes",
                                                    "archive")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
