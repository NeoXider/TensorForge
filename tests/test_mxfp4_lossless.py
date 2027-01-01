"""Pure-standard-library synthetic fixtures for the lossless MXFP4 audit."""

import hashlib
import io
import json
from pathlib import Path
import struct
import zlib

import pytest

from benchmarks import benchmark_mxfp4_lossless as bench


def test_entropy_constant_uniform_and_nibble_order():
    assert bench.entropy_bits([0, 0]) == 0
    assert bench.entropy_bits([15, 0]) == 0
    assert bench.entropy_bits([1] * 16) == pytest.approx(4.)
    byte_hist = [0] * 256
    byte_hist[0x1E] = 2
    byte_hist[0x00] = 1
    nibble_hist = bench._nibble_histogram(byte_hist)
    assert nibble_hist[1] == nibble_hist[14] == nibble_hist[0] == 2
    assert sum(nibble_hist) == 6
    with pytest.raises(ValueError, match="nonnegative"):
        bench.entropy_bits([1, -1])


def _fixture(monkeypatch, folder: Path, layer=5):
    # Two equal-sized projections, two experts, two logical K64 rows per expert.
    layout = {"w1.packed": ("w1", "weight", (2, 32)), "w1.scales": ("w1", "weight_scale", (2, 2)),
              "w2.packed": ("w2", "weight", (2, 32)), "w2.scales": ("w2", "weight_scale", (2, 2))}
    monkeypatch.setattr(bench, "LAYOUT", layout)
    monkeypatch.setattr(bench, "EXPERT_IDS", (0, 1))
    first = bytes([0x12] * 16 + [0xE0] * 16)  # block abs maxima 1 and 4
    zero = bytes(32)
    second = bytes([0x19] * 32)  # magnitude .5, scale subnormal in source group
    data = {"w1.packed": (first + zero) * 2, "w1.scales": bytes([127, 126, 127, 127]) * 2,
            "w2.packed": (second + zero) * 2, "w2.scales": bytes([0, 0, 127, 127]) * 2}
    header, offset = {}, 0
    for key, raw in data.items():
        _, _, shape = layout[key]
        header[key] = {"dtype": "U8", "shape": [2, *shape], "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    archive = struct.pack("<Q", len(raw_header)) + raw_header + b"".join(data.values())
    shard = next(iter(bench.SHARDS))
    selected_receipts = []
    cursor = 64
    for key, (matrix, kind, shape) in layout.items():
        count = shape[0] * shape[1]
        for expert in range(2):
            value = data[key][expert * count:(expert + 1) * count]
            selected_receipts.append({"key": f"layers.{layer}.experts.{expert}.{matrix}.{kind}", "expert_id": expert,
                                      "matrix": matrix, "kind": kind, "shape": list(shape), "shard": shard,
                                      "range_start": cursor, "range_end_exclusive": cursor + count,
                                      "bytes": count, "sha256": hashlib.sha256(value).hexdigest()})
            cursor += count
    manifest = {"schema": 1, "model_id": bench.MODEL_ID, "revision": bench.REVISION, "layer": layer,
                "expert_ids": [0, 1], "packed_payload_bytes": offset,
                "index": {"file": bench.INDEX_FILE, "bytes": bench.INDEX_BYTES, "sha256": "a" * 64},
                "shards": {shard: {"file_bytes": bench.SHARDS[shard], "header_bytes_including_prefix": 64,
                                   "header_sha256_including_prefix": "b" * 64}},
                "tensors": selected_receipts,
                "archive": {"file": bench.ARCHIVE_NAME, "bytes": len(archive), "sha256": hashlib.sha256(archive).hexdigest()}}
    folder.mkdir()
    (folder / bench.ARCHIVE_NAME).write_bytes(archive)
    (folder / bench.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest, archive, data


def test_exact_scale_bits_dictionary_arithmetic_and_fixture_roundtrip(tmp_path, monkeypatch):
    folder = tmp_path / "fixture"
    manifest, raw, data = _fixture(monkeypatch, folder)
    result = bench.measure_cache(folder)
    assert result["layer"] == 5 and result["expert_ids"] == [0, 1]
    assert result["packed_payload_bytes"] == manifest["packed_payload_bytes"]
    assert sum(value["bytes"] for value in result["tensors"].values()) == manifest["packed_payload_bytes"]
    assert result["tensors"]["w1.packed"]["byte_histogram"][0x12] == 32
    assert result["tensors"]["w1.scales"]["byte_histogram"][127] == 6
    w1 = result["derived_vq_group64_fp16_scales"]["w1"]
    w2 = result["derived_vq_group64_fp16_scales"]["w2"]
    assert w1["fp16_bit_pattern_histogram"] == {"3c00": 2, "4000": 2}
    assert w2["fp16_bit_pattern_histogram"] == {"0001": 2, "3c00": 2}
    assert w1["group64_count"] == w2["group64_count"] == 4
    assert w1["dictionary_bytes"] == 4 and w1["packed_index_bytes"] == 1
    assert w1["fixed_index_bits_per_scale"] == 1 and w1["ordinary_fp16_scale_bytes"] == 8
    constant = bench._dictionary_scale_report({0x3c00: 12})
    assert constant["fixed_index_bits_per_scale"] == 0 and constant["packed_index_bytes"] == 0
    assert constant["dictionary_bytes"] == 2
    assert bench._scale_bits(0.) == 0x3c00 and bench._scale_bits(2**-128) == 1
    with pytest.raises(ValueError, match="FP16"):
        bench._scale_bits(2**16)
    with pytest.raises(ValueError, match="FP32"):
        bench._scale_bits(2**128)
    assert result["zlib"]["verified_exact"] and result["zlib"]["decoded_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["zlib"]["decoded_bytes"] == len(raw)


def test_strict_header_shape_offsets_and_bounded_reads():
    def make(meta, actual=b"abcdef"):
        raw = json.dumps(meta).encode()
        return io.BytesIO(struct.pack("<Q", len(raw)) + raw + actual), 8 + len(raw) + len(actual)

    valid = {"t": {"dtype": "U8", "shape": [2, 3], "data_offsets": [0, 6]}}
    handle, size = make(valid)
    intervals, digest, start = bench._header(handle, size, {"t": (2, 3)})
    assert intervals["t"] == (start, start + 6) and len(digest) == 64
    for changes, match in (({"shape": [3, 2]}, "shape"), ({"shape": [2.0, 3]}, "shape"), ({"data_offsets": [1, 7]}, "offsets"),
                           ({"dtype": "I8"}, "dtype")):
        handle, size = make({"t": {**valid["t"], **changes}})
        with pytest.raises(ValueError, match=match):
            bench._header(handle, size, {"t": (2, 3)})
    handle, size = make({"t": valid["t"], "__metadata__": None})
    with pytest.raises(ValueError, match="metadata"):
        bench._header(handle, size, {"t": (2, 3)})
    with pytest.raises(ValueError, match="bounded metadata"):
        bench._header(io.BytesIO(struct.pack("<Q", bench.HEADER_LIMIT + 1)), bench.HEADER_LIMIT + 100, {})
    with pytest.raises(ValueError, match="bounded read"):
        bench._read_exact(io.BytesIO(b""), bench.CHUNK_BYTES + 1)


def test_wrong_raw_receipt_archive_hash_and_source_range(tmp_path, monkeypatch):
    folder = tmp_path / "fixture"
    manifest, original, _ = _fixture(monkeypatch, folder)
    path = folder / bench.ARCHIVE_NAME
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="archive length or SHA256"):
        bench.measure_cache(folder)
    path.write_bytes(original)
    receipt_path = folder / bench.MANIFEST_NAME
    manifest["tensors"][0]["sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="raw tensor SHA256"):
        bench.measure_cache(folder)
    manifest["tensors"][0]["range_end_exclusive"] += 1
    receipt_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source range"):
        bench.measure_cache(folder)


def test_zlib_bounded_stream_roundtrip_corruption_and_trailing(tmp_path):
    data = b"z" * (3 * bench.CHUNK_BYTES + 19)
    original = tmp_path / "original"
    original.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    result = bench._measure_zlib(original, len(data), digest)
    assert result["verified_exact"] and result["compressed_file_bytes"] < 10_000
    compressed = tmp_path / "zlib"
    valid = zlib.compress(data)
    compressed.write_bytes(valid)
    assert bench._verify_zlib(compressed, len(data), digest)["verified_exact"]
    for payload in (valid[:-2], valid + b"extra", valid[:10] + b"wrong" + valid[15:]):
        compressed.write_bytes(payload)
        with pytest.raises((ValueError, zlib.error)):
            bench._verify_zlib(compressed, len(data), digest)
    compressed.write_bytes(valid)
    with pytest.raises(ValueError, match="more bytes"):
        bench._verify_zlib(compressed, 1, digest)
    with pytest.raises(ValueError, match="SHA256"):
        bench._verify_zlib(compressed, len(data), "0" * 64)


def test_cli_two_cached_slices_no_overwrite_and_no_paths(tmp_path, monkeypatch):
    first, second = tmp_path / "cache-a", tmp_path / "cache-b"
    _fixture(monkeypatch, first, 5)
    _fixture(monkeypatch, second, 66)
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    out = tmp_path / "results" / "new.json"
    args = ["--cache-dir", str(first), "--cache-dir", str(second), "--out", str(out)]
    assert bench.main(args) == 0
    text = out.read_text(encoding="utf-8")
    report = json.loads(text)
    assert [item["layer"] for item in report["slices"]] == [5, 66]
    assert str(tmp_path) not in text and "cache-a" not in text
    assert report["selected_archive_totals"]["original_bytes"] == sum(item["original_archive_bytes"] for item in report["slices"])
    with pytest.raises(SystemExit) as exc:
        bench.main(args)
    assert exc.value.code == 2
    assert out.read_text(encoding="utf-8") == text
