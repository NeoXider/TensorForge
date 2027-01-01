"""No-network fixtures for bounded pinned shard range reads and cache receipts."""

import hashlib
import json
from pathlib import Path
import struct
from urllib.parse import urlparse

import pytest

from benchmarks import nano_mxfp4_source as source


class FakeResponse:
    def __init__(self, status, headers, body):
        self.status = status
        self.headers = headers
        self.body = body
        self.read_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getcode(self):
        return self.status

    def read(self, size):
        self.read_calls.append(size)
        return self.body[:size]


def _fake_artifacts(monkeypatch, *, expert_ids=(3, 1), mutate_header=None):
    # Genuine selected tensor shapes, small source fixture containing a
    # deliberately unselected 16-byte U8 tensor between selected entries.
    shard = next(iter(source.SHARDS))
    header = {}
    values = {}
    cursor = 0
    for expert, matrix, kind, shape, key in source._keys(5, expert_ids):
        size = shape[0] * shape[1]
        byte = 127 + expert if kind == "weight_scale" else 0x12 + expert
        value = bytes([byte]) * size
        values[key] = value
        header[key] = {"dtype": "U8", "shape": list(shape), "data_offsets": [cursor, cursor + size]}
        cursor += size
        if len(values) == 1:
            outside = "layers.5.experts.500.unselected.weight"
            values[outside] = b"z" * 16
            header[outside] = {"dtype": "U8", "shape": [16], "data_offsets": [cursor, cursor + 16]}
            cursor += 16
    if mutate_header:
        mutate_header(header)
    header_raw = json.dumps(header, separators=(",", ":")).encode()
    shard_bytes = struct.pack("<Q", len(header_raw)) + header_raw + b"".join(values.values())
    index_raw = json.dumps({"weight_map": {key: shard for key in values}}, separators=(",", ":")).encode()
    monkeypatch.setattr(source, "SHARDS", {shard: len(shard_bytes)})
    monkeypatch.setattr(source, "INDEX_BYTES", len(index_raw))
    return shard, shard_bytes, index_raw, values, len(header_raw)


def _install_responses(monkeypatch, artifact, *, fail=None):
    shard, shard_bytes, index_raw, _, _ = artifact
    calls = []

    def opener(request, timeout):
        name = Path(urlparse(request.full_url).path).name
        assert f"/resolve/{source.REVISION}/" in request.full_url
        assert timeout == 60
        interval = request.get_header("Range")
        if interval is None:
            assert name == source.INDEX_FILE
            response = FakeResponse(200, {"Content-Length": str(len(index_raw))}, index_raw)
            begin, end = None, None
        else:
            assert name == shard
            begin, end = (int(value) for value in interval.removeprefix("bytes=").split("-"))
            body = shard_bytes[begin:end + 1]
            response = FakeResponse(206, {"Content-Length": str(len(body)),
                                          "Content-Range": f"bytes {begin}-{end}/{len(shard_bytes)}"}, body)
        if fail is not None:
            fail(name, begin, end, response)
        calls.append((name, begin, end, response))
        return response

    monkeypatch.setattr(source.urllib.request, "urlopen", opener)
    return calls


def test_fetch_exact_selected_ranges_hashes_offline_order_and_no_overwrite(tmp_path, monkeypatch):
    artifact = _fake_artifacts(monkeypatch)
    shard, raw, index_raw, values, header_len = artifact
    calls = _install_responses(monkeypatch, artifact)
    folder = tmp_path / "slice"
    manifest = source.fetch_nano_slice(folder, 5, (3, 1))
    assert manifest["expert_ids"] == [3, 1]
    assert manifest["packed_payload_bytes"] == 2 * 3_342_336
    assert manifest["index"]["sha256"] == hashlib.sha256(index_raw).hexdigest()
    assert manifest["shards"][shard]["header_sha256_including_prefix"] == hashlib.sha256(raw[:8 + header_len]).hexdigest()
    assert [(entry[1], entry[2]) for entry in calls[:3]] == [(None, None), (0, 7), (8, 7 + header_len)]
    selected = [(record["range_start"], record["range_end_exclusive"] - 1) for record in manifest["tensors"]]
    assert [(entry[1], entry[2]) for entry in calls[3:]] == selected
    assert all(record["sha256"] == hashlib.sha256(values[record["key"]]).hexdigest() for record in manifest["tensors"])
    assert sum(entry[2] - entry[1] + 1 for entry in calls[3:]) == manifest["packed_payload_bytes"]
    calls.clear()
    w1, w2, reloaded = source.load_nano_slice(folder)
    assert not calls and reloaded == manifest
    assert w1.shape == (2, 4096, 768) and w2.shape == (2, 768, 4096)
    assert w1.nbytes + w2.nbytes == manifest["packed_payload_bytes"]
    assert int(w1.packed[0, 0, 0]) == 0x12 + 3 and int(w1.packed[1, 0, 0]) == 0x12 + 1
    assert int(w2.scales[0, 0, 0]) == 130
    with pytest.raises(FileExistsError):
        source.fetch_nano_slice(folder, 5, (3, 1))
    assert not calls


def test_selection_budget_and_invalid_ids_fail_before_network(tmp_path, monkeypatch):
    monkeypatch.setattr(source.urllib.request, "urlopen", lambda *a, **k: pytest.fail("no network allowed"))
    with pytest.raises(ValueError, match="exceeds"):
        source.fetch_nano_slice(tmp_path / "cap", 5, (1,), max_selected_bytes=100)
    for ids in ((1, 1), (512,), (True,), ()):
        with pytest.raises(ValueError, match="expert"):
            source.fetch_nano_slice(tmp_path / "invalid", 5, ids)
    with pytest.raises(ValueError, match="layer"):
        source.fetch_nano_slice(tmp_path / "invalid-layer", 4, (0,))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["status", "range", "length", "body"])
def test_range_fails_closed_before_body_when_header_invalid(tmp_path, monkeypatch, problem):
    artifact = _fake_artifacts(monkeypatch, expert_ids=(1,))

    def fail(name, begin, end, response):
        if begin != 0:
            return
        if problem == "status":
            response.status = 200
        elif problem == "range":
            response.headers["Content-Range"] = f"bytes 0-7/{len(artifact[1]) + 1}"
        elif problem == "length":
            response.headers["Content-Length"] = "9"
        else:
            response.body = response.body[:-1]

    calls = _install_responses(monkeypatch, artifact, fail=fail)
    with pytest.raises(ValueError, match="range|Content-Range|Content-Length|body"):
        source.fetch_nano_slice(tmp_path / "failed", 5, (1,))
    assert len(calls) == 2
    assert (not calls[-1][-1].read_calls) == (problem != "body")
    assert not (tmp_path / "failed").exists()


@pytest.mark.parametrize("problem", ["shape", "offset", "header_cap"])
def test_bad_header_refuses_selected_tensor_data(tmp_path, monkeypatch, problem):
    def mutate(header):
        key = next(iter(header))
        if problem == "shape":
            # Keep tensor size and interval coverage the same; selected exact
            # geometry must be checked independently of byte length.
            header[key]["shape"].reverse()
        elif problem == "offset":
            header[key]["data_offsets"][0] += 1

    artifact = _fake_artifacts(monkeypatch, expert_ids=(1,), mutate_header=mutate)
    if problem == "header_cap":
        monkeypatch.setattr(source, "HEADER_LIMIT", 32)
    calls = _install_responses(monkeypatch, artifact)
    with pytest.raises(ValueError, match="shape|offset|header length"):
        source.fetch_nano_slice(tmp_path / "badmeta", 5, (1,))
    assert len(calls) == (2 if problem == "header_cap" else 3)
    assert not (tmp_path / "badmeta").exists()


def test_corrupt_archive_and_per_tensor_receipt_detected_offline(tmp_path, monkeypatch):
    artifact = _fake_artifacts(monkeypatch, expert_ids=(1,))
    calls = _install_responses(monkeypatch, artifact)
    folder = tmp_path / "corruption"
    manifest = source.fetch_nano_slice(folder, 5, (1,))
    calls.clear()
    archive = folder / source.ARCHIVE_FILE
    data = archive.read_bytes()
    archive.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="archive length or SHA256"):
        source.load_nano_slice(folder)
    archive.write_bytes(data)
    manifest["tensors"][0]["sha256"] = "0" * 64
    (folder / source.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="packed tensor SHA256"):
        source.load_nano_slice(folder)
    assert not calls


def test_pinned_default_payload_size_without_network():
    ids, size = source._validate_selection(5, source.DEFAULT_EXPERTS, source.DEFAULT_MAX_SELECTED_BYTES)
    assert ids == tuple(range(16)) and size == 53_477_376

def test_data_range_ignored_after_valid_headers_aborts_without_full_body(tmp_path, monkeypatch):
    artifact = _fake_artifacts(monkeypatch, expert_ids=(1,))
    first_data_offset = 8 + artifact[-1]

    def fail(name, begin, end, response):
        if begin == first_data_offset:
            response.status = 200
            response.body = artifact[1]
            response.headers = {"Content-Length": str(len(artifact[1]))}

    calls = _install_responses(monkeypatch, artifact, fail=fail)
    with pytest.raises(ValueError, match="did not honor"):
        source.fetch_nano_slice(tmp_path / "ignored", 5, (1,))
    assert len(calls) == 4 and calls[-1][1] == first_data_offset
    assert not calls[-1][-1].read_calls
    assert not (tmp_path / "ignored").exists()


def test_http_errors_do_not_surface_signed_redirect_url(monkeypatch):
    import urllib.error

    def fail(*args, **kwargs):
        raise urllib.error.URLError("https://example.invalid/signed?secret=private-token")

    monkeypatch.setattr(source.urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match="pinned artifact") as exc:
        source._read_index()
    assert "private-token" not in str(exc.value)
    assert exc.value.__suppress_context__
