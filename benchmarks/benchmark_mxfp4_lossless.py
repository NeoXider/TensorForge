"""Standard-library-only lossless storage audit of cached Nano MXFP4 slices.

Reads bounded byte chunks of already verified local packed safetensors. No
model, tensor runtime, activation data or decoded expert bank is loaded.
Reports zero-order symbol entropy, exact derived FP16 VQ scale cardinality,
and actual zlib6 compressed file bytes with byte-for-byte hash verification.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zlib


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHES = (ROOT / ".cache/nano-mxfp4", ROOT / ".cache/nano-mxfp4-l66-e0-15")
MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "001e8a39c5a0559a4da5683056bcc5547f0a2a18"
LAYERS = (5, 66)
EXPERT_IDS = tuple(range(16))
INDEX_FILE = "consolidated.safetensors.index.json"
INDEX_BYTES = 5_169_469
SHARDS = {f"consolidated-{i:05d}-of-00004.safetensors": size
          for i, size in enumerate((19_998_636_842, 19_978_548_978, 19_998_712_196, 3_314_684_526), 1)}
LAYOUT = {"w1.packed": ("w1", "weight", (4096, 384)), "w1.scales": ("w1", "weight_scale", (4096, 24)),
          "w2.packed": ("w2", "weight", (768, 2048)), "w2.scales": ("w2", "weight_scale", (768, 128))}
CHUNK_BYTES = 2**20
HEADER_LIMIT = 2**20
SOURCE_HEADER_LIMIT = 32 * 2**20
MANIFEST_LIMIT = 2**20
ARCHIVE_NAME = "packed.safetensors"
MANIFEST_NAME = "manifest.json"
FP32_MAX = (2.0 - 2**-23) * 2**127
MAGNITUDES = (0., .5, 1., 1.5, 2., 3., 4., 6.)
MAX_MAGNITUDE_CODE = bytes(max(byte & 7, (byte >> 4) & 7) for byte in range(256))
AMPLITUDES = tuple(tuple(math.ldexp(value, exponent - 127) for value in MAGNITUDES)
                   for exponent in range(255))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key in cache metadata")
        result[key] = value
    return result


def _json_object(raw: bytes) -> dict:
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid packed-cache JSON metadata") from exc
    if not isinstance(result, dict):
        raise ValueError("packed-cache metadata must be a JSON object")
    return result


def _is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exact(handle, length: int) -> bytes:
    if type(length) is not int or not 0 <= length <= CHUNK_BYTES:
        raise ValueError("requested byte chunk exceeds bounded read limit")
    raw = handle.read(length)
    if len(raw) != length:
        raise ValueError("packed archive ended before exact expected interval")
    return raw


def _validate_manifest(manifest: dict) -> tuple[dict, dict, int]:
    expected = {"schema", "model_id", "revision", "layer", "expert_ids", "packed_payload_bytes",
                "index", "shards", "tensors", "archive"}
    if (set(manifest) != expected or type(manifest.get("schema")) is not int or manifest["schema"] != 1
            or manifest["model_id"] != MODEL_ID or manifest["revision"] != REVISION
            or type(manifest["layer"]) is not int or manifest["layer"] not in LAYERS
            or not isinstance(manifest["expert_ids"], list)
            or any(type(expert) is not int for expert in manifest["expert_ids"])
            or manifest["expert_ids"] != list(EXPERT_IDS)):
        raise ValueError("unexpected pinned Nano slice identity, layer or expert IDs")
    payload = len(EXPERT_IDS) * sum(math.prod(shape) for _, _, shape in LAYOUT.values())
    if type(manifest["packed_payload_bytes"]) is not int or manifest["packed_payload_bytes"] != payload:
        raise ValueError("pinned selected payload length mismatch")
    index = manifest["index"]
    if (not isinstance(index, dict) or set(index) != {"file", "bytes", "sha256"}
            or index["file"] != INDEX_FILE or type(index["bytes"]) is not int or index["bytes"] != INDEX_BYTES
            or not _is_digest(index["sha256"])):
        raise ValueError("invalid pinned index receipt")
    archive = manifest["archive"]
    if (not isinstance(archive, dict) or set(archive) != {"file", "bytes", "sha256"}
            or archive["file"] != ARCHIVE_NAME or type(archive["bytes"]) is not int
            or not payload + 8 < archive["bytes"] <= payload + 8 + HEADER_LIMIT
            or not _is_digest(archive["sha256"])):
        raise ValueError("invalid packed archive receipt")
    shards = manifest["shards"]
    if not isinstance(shards, dict) or not shards or not set(shards) <= set(SHARDS):
        raise ValueError("invalid source shard receipt")
    for key, receipt in shards.items():
        if (not isinstance(receipt, dict) or set(receipt) != {"file_bytes", "header_bytes_including_prefix",
                                                            "header_sha256_including_prefix"}
                or type(receipt["file_bytes"]) is not int or receipt["file_bytes"] != SHARDS[key]
                or type(receipt["header_bytes_including_prefix"]) is not int
                or not 8 < receipt["header_bytes_including_prefix"] <= min(8 + SOURCE_HEADER_LIMIT, SHARDS[key])
                or not _is_digest(receipt["header_sha256_including_prefix"])):
            raise ValueError("invalid source header receipt")
    expected_keys = {f"layers.{manifest['layer']}.experts.{expert}.{matrix}.{kind}": (expert, archive_key, matrix, kind, shape)
                     for expert in EXPERT_IDS for archive_key, (matrix, kind, shape) in LAYOUT.items()}
    receipts = manifest["tensors"]
    if not isinstance(receipts, list) or len(receipts) != len(expected_keys):
        raise ValueError("invalid selected tensor receipt count")
    seen = {}
    ranges = {shard: [] for shard in shards}
    for entry in receipts:
        fields = {"key", "expert_id", "matrix", "kind", "shape", "shard", "range_start", "range_end_exclusive", "bytes", "sha256"}
        if not isinstance(entry, dict) or set(entry) != fields or not isinstance(entry["key"], str) or entry["key"] not in expected_keys:
            raise ValueError("invalid selected tensor receipt")
        expert, archive_key, matrix, kind, shape = expected_keys[entry["key"]]
        lookup = (archive_key, expert)
        shard, begin, end = entry["shard"], entry["range_start"], entry["range_end_exclusive"]
        if (lookup in seen or type(entry["expert_id"]) is not int or entry["expert_id"] != expert
                or entry["matrix"] != matrix or entry["kind"] != kind or not isinstance(entry["shape"], list)
                or any(type(dim) is not int for dim in entry["shape"]) or entry["shape"] != list(shape)
                or type(entry["bytes"]) is not int or entry["bytes"] != math.prod(shape) or not _is_digest(entry["sha256"])
                or not isinstance(shard, str) or shard not in shards or type(begin) is not int or type(end) is not int
                or not shards[shard]["header_bytes_including_prefix"] <= begin < end <= SHARDS[shard]
                or end - begin != math.prod(shape)):
            raise ValueError("invalid selected tensor geometry, digest or source range")
        seen[lookup] = entry["sha256"]
        ranges[shard].append((begin, end))
    for intervals in ranges.values():
        intervals.sort()
        if not intervals or any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("unused shard or overlapping selected tensor ranges")
    return archive, seen, payload


def _header(handle, archive_size: int, expected_shapes: dict[str, tuple[int, ...]]) -> tuple[dict, str, int]:
    prefix = _read_exact(handle, 8)
    (length,) = struct.unpack("<Q", prefix)
    if not 0 < length <= HEADER_LIMIT or 8 + length > archive_size:
        raise ValueError("safetensors header exceeds bounded metadata length")
    raw = _read_exact(handle, length)
    parsed = _json_object(raw)
    if "__metadata__" in parsed:
        metadata = parsed.pop("__metadata__")
        if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
            raise ValueError("invalid safetensors metadata field")
    if set(parsed) != set(expected_shapes):
        raise ValueError("packed safetensors tensor keys differ from pinned layout")
    data_start = 8 + length
    intervals = []
    absolute = {}
    for key, shape in expected_shapes.items():
        value = parsed[key]
        if (not isinstance(value, dict) or set(value) != {"dtype", "shape", "data_offsets"}
                or value["dtype"] != "U8" or not isinstance(value["shape"], list)
                or any(type(dim) is not int for dim in value["shape"]) or value["shape"] != list(shape)
                or not isinstance(value["data_offsets"], list) or len(value["data_offsets"]) != 2
                or any(type(offset) is not int for offset in value["data_offsets"])):
            raise ValueError("packed safetensors dtype or shape mismatch")
        begin, end = value["data_offsets"]
        if not 0 <= begin < end <= archive_size - data_start or end - begin != math.prod(shape):
            raise ValueError("packed safetensors data offsets or length mismatch")
        intervals.append((begin, end))
        absolute[key] = (data_start + begin, data_start + end)
    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor:
            raise ValueError("packed safetensors data offsets overlap or contain gaps")
        cursor = end
    if data_start + cursor != archive_size:
        raise ValueError("packed safetensors data length does not cover archive")
    return absolute, hashlib.sha256(prefix + raw).hexdigest(), data_start


def entropy_bits(counts) -> float:
    """Shannon zero-order symbol entropy, with empty/constant data yielding 0."""
    values = tuple(counts)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("histogram counts must be nonnegative integers")
    total = sum(values)
    return -math.fsum((value / total) * math.log2(value / total) for value in values if value) if total else 0.0


def _nibble_histogram(byte_hist: list[int]) -> list[int]:
    counts = [0] * 16
    for byte, count in enumerate(byte_hist):
        counts[byte & 15] += count
        counts[byte >> 4] += count
    return counts


def _scan_tensor(handle, interval: tuple[int, int], archive_key: str, expected_hashes: dict) -> dict:
    _, _, shape = LAYOUT[archive_key]
    per_expert = math.prod(shape)
    begin, end = interval
    if end - begin != per_expert * len(EXPERT_IDS):
        raise ValueError("selected tensor interval length mismatch")
    handle.seek(begin)
    histogram = Counter()
    for expert in EXPERT_IDS:
        remaining = per_expert
        digest = hashlib.sha256()
        while remaining:
            chunk = _read_exact(handle, min(remaining, CHUNK_BYTES))
            histogram.update(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        if digest.hexdigest() != expected_hashes[(archive_key, expert)]:
            raise ValueError("selected raw tensor SHA256 differs from source receipt")
    byte_hist = [histogram[i] for i in range(256)]
    byte_entropy = entropy_bits(byte_hist)
    result = {"bytes": end - begin, "byte_histogram": byte_hist, "entropy_bits_per_byte": byte_entropy}
    if archive_key.endswith(".packed"):
        nibble_hist = _nibble_histogram(byte_hist)
        entropy = entropy_bits(nibble_hist)
        result.update(nibble_histogram=nibble_hist, entropy_bits_per_nibble=entropy,
                      zero_order_estimated_bits=sum(nibble_hist) * entropy)
    else:
        if byte_hist[255]:
            raise ValueError("reserved E8M0 scale byte 255 in cached slice")
        result["zero_order_estimated_bits"] = sum(byte_hist) * byte_entropy
    return result


def _scale_bits(amplitude: float) -> int:
    if amplitude > FP32_MAX or not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("MXFP4 amplitude cannot decode to finite FP32")
    value = 1.0 if amplitude == 0 else float(max(amplitude, 2**-24))
    try:
        encoded = struct.pack("<e", value)
    except (OverflowError, struct.error) as exc:
        raise ValueError("derived VQ group64 scale exceeds finite FP16") from exc
    (bits,) = struct.unpack("<H", encoded)
    if bits & 0x7C00 == 0x7C00:
        raise ValueError("derived VQ group64 scale exceeds finite FP16")
    return bits


def _group64_scale_histogram(packed_handle, scale_handle, packed_interval, scale_interval,
                              packed_shape: tuple[int, int], scale_shape: tuple[int, int]) -> Counter:
    """Exact ordinary VQ FP16 maxabs scales from pairs of official MX blocks."""
    rows, packed_width = packed_shape
    scale_rows, scale_width = scale_shape
    if (rows != scale_rows or packed_width != 16 * scale_width or scale_width % 2
            or packed_width <= 0 or packed_width > CHUNK_BYTES):
        raise ValueError("group64 scale audit requires aligned MXFP4 row pairs")
    packed_begin, packed_end = packed_interval
    scale_begin, scale_end = scale_interval
    total_rows = rows * len(EXPERT_IDS)
    if packed_end - packed_begin != total_rows * packed_width or scale_end - scale_begin != total_rows * scale_width:
        raise ValueError("MXFP4 weight/scale interval lengths disagree")
    packed_handle.seek(packed_begin)
    scale_handle.seek(scale_begin)
    tile_rows = max(1, CHUNK_BYTES // packed_width)
    hist = Counter()
    cache = {}
    for start in range(0, total_rows, tile_rows):
        count = min(tile_rows, total_rows - start)
        packed = _read_exact(packed_handle, count * packed_width).translate(MAX_MAGNITUDE_CODE)
        scales = _read_exact(scale_handle, count * scale_width)
        # Every two adjacent E8M0 bytes correspond to one VQ group64. Taking
        # the magnitude max in packed nibble space is exact for E2M1.
        for pair in range(0, len(scales), 2):
            first, second = scales[pair], scales[pair + 1]
            if first == 255 or second == 255:
                raise ValueError("reserved E8M0 scale byte 255")
            start_byte = pair * 16
            left = AMPLITUDES[first][max(packed[start_byte:start_byte + 16])]
            right = AMPLITUDES[second][max(packed[start_byte + 16:start_byte + 32])]
            amplitude = max(left, right)
            if amplitude not in cache:
                cache[amplitude] = _scale_bits(amplitude)
            hist[cache[amplitude]] += 1
    return hist


def _dictionary_scale_report(histogram: Counter) -> dict:
    count, unique = sum(histogram.values()), len(histogram)
    if not count:
        raise ValueError("derived VQ scale histogram must contain at least one group")
    bits = (unique - 1).bit_length()
    index_bytes = (count * bits + 7) // 8
    dictionary_bytes = 2 * unique
    fp16_bytes = 2 * count
    total = dictionary_bytes + index_bytes
    return {"group64_count": count, "unique_fp16_bit_patterns": unique,
            "fp16_bit_pattern_histogram": {f"{key:04x}": value for key, value in sorted(histogram.items())},
            "entropy_bits_per_scale": entropy_bits(histogram.values()), "ordinary_fp16_scale_bytes": fp16_bytes,
            "fixed_index_bits_per_scale": bits, "dictionary_bytes": dictionary_bytes, "packed_index_bytes": index_bytes,
            "dictionary_plus_packed_index_bytes": total, "scale_byte_savings_excluding_metadata": fp16_bytes - total}


def _verify_zlib(path: Path, expected_bytes: int, expected_sha256: str) -> dict:
    """Bound every decompression output and reject truncation or trailing bytes."""
    decoder = zlib.decompressobj()
    digest = hashlib.sha256()
    count = 0

    def record(data: bytes):
        nonlocal count
        count += len(data)
        if count > expected_bytes:
            raise ValueError("zlib decoded more bytes than original archive")
        digest.update(data)

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            pending = chunk
            while pending:
                if decoder.eof:
                    raise ValueError("trailing bytes after zlib stream")
                data = decoder.decompress(pending, CHUNK_BYTES)
                record(data)
                if decoder.unused_data:
                    raise ValueError("trailing bytes after zlib stream")
                next_pending = decoder.unconsumed_tail
                if next_pending == pending and not data:
                    raise ValueError("zlib decompression made no progress")
                pending = next_pending
        while not decoder.eof:
            data = decoder.decompress(b"", CHUNK_BYTES)
            if not data and not decoder.eof:
                raise ValueError("truncated zlib stream")
            record(data)
    actual = digest.hexdigest()
    if count != expected_bytes or actual != expected_sha256:
        raise ValueError("zlib decoded archive size or SHA256 mismatch")
    return {"verified_exact": True, "decoded_bytes": count, "decoded_sha256": actual}


def _measure_zlib(source: Path, expected_bytes: int, expected_sha256: str) -> dict:
    if shutil.disk_usage(tempfile.gettempdir()).free < expected_bytes + 2 * CHUNK_BYTES:
        raise RuntimeError("insufficient temporary disk for bounded lossless compression experiment")
    with tempfile.TemporaryDirectory(prefix="tensorforge-mxfp4-lossless-") as temp:
        compressed = Path(temp) / "packed.zlib"
        compressor = zlib.compressobj(level=6)
        digest = hashlib.sha256()
        count = 0
        started = time.perf_counter()
        with source.open("rb") as input_handle, compressed.open("xb") as output_handle:
            for chunk in iter(lambda: input_handle.read(CHUNK_BYTES), b""):
                count += len(chunk)
                if count > expected_bytes:
                    raise ValueError("source archive grew during compression")
                digest.update(chunk)
                output_handle.write(compressor.compress(chunk))
            output_handle.write(compressor.flush())
        compression_seconds = time.perf_counter() - started
        if count != expected_bytes or digest.hexdigest() != expected_sha256:
            raise ValueError("source archive changed during compression")
        compressed_bytes = compressed.stat().st_size
        started = time.perf_counter()
        verified = _verify_zlib(compressed, expected_bytes, expected_sha256)
        return {"level": 6, "original_archive_bytes": expected_bytes, "compressed_file_bytes": compressed_bytes,
                "compression_ratio": expected_bytes / compressed_bytes,
                "saving_fraction": 1 - compressed_bytes / expected_bytes,
                "compression_seconds": compression_seconds, "decompression_seconds": time.perf_counter() - started,
                **verified}


def measure_cache(folder: Path) -> dict:
    """Audit one exact cached selected group using only bounded byte reads."""
    manifest_path = folder / MANIFEST_NAME
    archive_path = folder / ARCHIVE_NAME
    if any(path.is_symlink() or not path.is_file() for path in (manifest_path, archive_path)):
        raise ValueError("cached slice requires local manifest and packed safetensors files")
    with manifest_path.open("rb") as handle:
        raw_manifest = handle.read(MANIFEST_LIMIT)
        too_large = bool(handle.read(1))
    if too_large:
        raise ValueError("cached slice manifest exceeds bounded metadata size")
    manifest = _json_object(raw_manifest)
    receipt, selected_hashes, payload_bytes = _validate_manifest(manifest)
    if archive_path.stat().st_size != receipt["bytes"] or _file_digest(archive_path) != receipt["sha256"]:
        raise ValueError("cached packed archive length or SHA256 differs from receipt")
    expected_shapes = {key: (len(EXPERT_IDS), *shape) for key, (_, _, shape) in LAYOUT.items()}
    with archive_path.open("rb") as handle:
        intervals, header_digest, header_bytes = _header(handle, receipt["bytes"], expected_shapes)
        tensors = {key: _scan_tensor(handle, interval, key, selected_hashes) for key, interval in intervals.items()}
    if sum(tensor["bytes"] for tensor in tensors.values()) != payload_bytes:
        raise ValueError("scanned payload byte count differs from selected receipt")
    derived = {}
    with archive_path.open("rb") as packed_handle, archive_path.open("rb") as scale_handle:
        for matrix in ("w1", "w2"):
            packed_key, scale_key = f"{matrix}.packed", f"{matrix}.scales"
            hist = _group64_scale_histogram(packed_handle, scale_handle, intervals[packed_key], intervals[scale_key],
                                            LAYOUT[packed_key][2], LAYOUT[scale_key][2])
            derived[matrix] = _dictionary_scale_report(hist)
    estimated_bits = math.fsum(tensor["zero_order_estimated_bits"] for tensor in tensors.values())
    return {"model_id": MODEL_ID, "revision": REVISION, "layer": manifest["layer"], "expert_ids": list(EXPERT_IDS),
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(), "source_archive_sha256": receipt["sha256"],
            "archive_header_sha256_including_prefix": header_digest, "archive_header_bytes_including_prefix": header_bytes,
            "original_archive_bytes": receipt["bytes"], "packed_payload_bytes": payload_bytes,
            "source_index": manifest["index"], "source_shard_headers": manifest["shards"],
            "selected_tensor_sha256_verified": True, "tensors": tensors,
            "zero_order_estimated_payload_bytes": estimated_bits / 8,
            "zero_order_estimated_payload_ratio": None if estimated_bits == 0 else 8 * payload_bytes / estimated_bits,
            "derived_vq_group64_fp16_scales": derived,
            "zlib": _measure_zlib(archive_path, receipt["bytes"], receipt["sha256"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, action="append", help="repeat to select verified cached slices")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_nano_mxfp4_lossless_cpu.json")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "results") or out.suffix != ".json" or out.exists():
        parser.error("--out must be a new JSON path inside project results")
    paths = args.cache_dir if args.cache_dir is not None else DEFAULT_CACHES
    slices = [measure_cache(path) for path in paths]
    if len({item["layer"] for item in slices}) != len(slices):
        raise ValueError("selected cached layer IDs must be distinct")
    original = sum(item["original_archive_bytes"] for item in slices)
    compressed = sum(item["zlib"]["compressed_file_bytes"] for item in slices)
    report = {"schema": 1, "scope": "exact lossless disk audit of selected cached MXFP4 slices, no model quality or runtime measurement",
              "chunk_limit_bytes": CHUNK_BYTES, "zlib_version": zlib.ZLIB_RUNTIME_VERSION, "slices": slices,
              "selected_archive_totals": {"original_bytes": original, "zlib_compressed_bytes": compressed,
                                           "compression_ratio": original / compressed,
                                           "saving_fraction": 1 - compressed / original},
              "limitations": ["Zero-order entropy is an independent per-tensor symbol model estimate without coding overhead; "
                              "other lossless encoders can exploit dependencies.",
                              "Derived scale dictionary/index bytes preserve exact group64 FP16 scale bits in arithmetic; "
                              "they exclude metadata and do not make VQ weights lossless.",
                              "Measured zlib archives include their safetensors headers and exact hash verification. "
                              "No random-access inference, whole-model extrapolation or quality claim."]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Wrote {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
