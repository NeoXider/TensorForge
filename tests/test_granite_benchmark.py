"""Metadata, local file verification and CLI gates; no weights or GPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import benchmark_granite as gr


def fake_info():
    return SimpleNamespace(
        sha=gr.PINNED_REVISION,
        siblings=[
            SimpleNamespace(
                rfilename=name, size=size,
                blob_id=digest if algorithm == "git-blob" else None,
                lfs=SimpleNamespace(sha256=digest) if algorithm == "sha256" else None,
            )
            for name, (size, algorithm, digest) in gr.PINNED_FILES.items()
        ],
    )


def test_pinned_manifest_and_remote_constraints(monkeypatch):
    assert len(gr.PINNED_REVISION) == 40
    assert sum(v[0] for v in gr.PINNED_FILES.values()) == 2673985163
    info = fake_info()
    gr.verify_remote(info)
    with pytest.raises(ValueError, match="pinned Granite revision"):
        gr.verify_remote(SimpleNamespace(sha="main"))
    altered = fake_info()
    altered.siblings[0].size += 1
    with pytest.raises(ValueError, match="size/digest"):
        gr.verify_remote(altered)
    altered = fake_info()
    altered.siblings.pop()
    with pytest.raises(ValueError, match="missing"):
        gr.verify_remote(altered)
    monkeypatch.setattr(gr, "MAX_DOWNLOAD_BYTES", 1)
    with pytest.raises(ValueError, match="size cap"):
        gr.verify_remote(info)


def fixture_snapshot(tmp_path, monkeypatch):
    repo = tmp_path / f"models--{gr.MODEL_ID.replace('/', '--')}"
    snap = repo / "snapshots" / gr.PINNED_REVISION
    snap.mkdir(parents=True)
    config = b"{}"
    weights = b"fake test tensor bytes"
    manifest = {
        "config.json": (len(config), "git-blob", hashlib.sha1(b"blob 2\0" + config).hexdigest()),
        "model.safetensors": (len(weights), "sha256", hashlib.sha256(weights).hexdigest()),
    }
    monkeypatch.setattr(gr, "PINNED_FILES", manifest)
    (snap / "config.json").write_bytes(config)
    (snap / "model.safetensors").write_bytes(weights)
    return repo, snap, sum(v[0] for v in manifest.values())


def test_cache_exact_file_verification_and_tamper(tmp_path, monkeypatch):
    _, snap, total = fixture_snapshot(tmp_path, monkeypatch)
    assert gr.verify_snapshot(snap, tmp_path) == total
    (snap / "README.md").write_text("unused metadata", encoding="utf-8")
    assert gr.verify_snapshot(snap, tmp_path) == total
    unexpected = snap / "unsafe.py"
    unexpected.write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected files"):
        gr.verify_snapshot(snap, tmp_path)
    unexpected.unlink()
    (snap / "config.json").write_bytes(b"[]")  # same size, different Git hash
    with pytest.raises(ValueError, match="digest mismatch"):
        gr.verify_snapshot(snap, tmp_path)
    with pytest.raises(ValueError, match="outside"):
        gr.verify_snapshot(tmp_path, tmp_path)


def test_cache_dir_legacy_path(tmp_path, monkeypatch):
    project = tmp_path.resolve()
    monkeypatch.setattr(gr, "PROJECT_ROOT", project)
    expected = project / ".cache" / "huggingface"
    expected.mkdir(parents=True)
    assert gr.get_cache_dir() == expected


@pytest.mark.parametrize("destination, allowed", [
    ("temp/cache/huggingface", True),
    ("temp/other/huggingface", False),
    ("../external/huggingface", False),
])
def test_cache_dir_resolved_alias(tmp_path, monkeypatch, destination, allowed):
    # Simulate directory aliases even on Windows runners without symlink privileges.
    project = tmp_path.resolve() / "project"
    cache = project / ".cache" / "huggingface"
    target = (project / destination).resolve()
    target.mkdir(parents=True)
    original_resolve = type(cache).resolve

    def resolve(path, *args, **kwargs):
        return target if path == cache else original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(gr, "PROJECT_ROOT", project)
    monkeypatch.setattr(type(cache), "resolve", resolve)
    if allowed:
        assert gr.get_cache_dir() == target
    else:
        with pytest.raises(ValueError, match="ignored cache directories"):
            gr.get_cache_dir()


def test_cache_links_cannot_escape_repository(tmp_path, monkeypatch):
    repo, snap, total = fixture_snapshot(tmp_path, monkeypatch)
    target = snap / "model.safetensors"
    blob = repo / "blobs" / "test-blob"
    blob.parent.mkdir()
    blob.write_bytes(target.read_bytes())
    target.unlink()
    try:
        target.symlink_to(blob)
    except OSError:
        pytest.skip("symlink creation unavailable")
    assert gr.verify_snapshot(snap, tmp_path) == total
    other = tmp_path / "outside.safetensors"
    other.write_bytes(blob.read_bytes())
    target.unlink()
    target.symlink_to(other)
    with pytest.raises(ValueError, match="outside cache"):
        gr.verify_snapshot(snap, tmp_path)


def test_pinned_config_and_rank_validation():
    cfg = SimpleNamespace(**gr.EXPECTED_CONFIG)
    gr.validate_granite_config(cfg)
    cfg.num_local_experts += 1
    with pytest.raises(ValueError, match="configuration"):
        gr.validate_granite_config(cfg)
    assert gr.parse_ranks("64,128") == [64, 128]
    with pytest.raises(argparse.ArgumentTypeError, match="ranks"):
        gr.parse_ranks("128,128")


@pytest.mark.parametrize("argv", [
    ["--download", "--approve-load"],
    ["--local-only"],
    ["--local-only", "--approve-load", "--ranks", "0"],
    ["--local-only", "--approve-load", "--ranks", "128,128"],
    ["--download", "--repeats", "0"],
])
def test_cli_refuses_before_download(argv, monkeypatch):
    monkeypatch.setattr(
        gr, "download_or_get_snapshot",
        lambda *_: pytest.fail("invalid options should never attempt to obtain a checkpoint"),
    )
    with pytest.raises(SystemExit) as exc:
        gr.main(argv)
    assert exc.value.code == 2


def test_download_mode_does_not_load_model(monkeypatch, capsys):
    monkeypatch.setattr(gr, "download_or_get_snapshot", lambda flag: ("fake", 3) if flag else pytest.fail())
    monkeypatch.setattr(gr, "run_evaluation", lambda *_: pytest.fail("download must not load weights"))
    assert gr.main(["--download"]) == 0
    assert '"download_only": true' in capsys.readouterr().out


def test_download_gate_refuses_low_ram_before_network(monkeypatch):
    monkeypatch.setattr(gr, "available_ram_bytes", lambda: 1)
    with pytest.raises(RuntimeError, match="5 GiB"):
        gr.download_or_get_snapshot(True)


@pytest.mark.parametrize("decode, reason", [
    ({"tokens_per_s": 10.0}, None),
    ({"error": "RuntimeError: cache unavailable"}, "RuntimeError: cache unavailable"),
    ({"tokens_per_s": None}, "missing or invalid throughput"),
])
def test_timing_failure_affects_report_and_cli(monkeypatch, tmp_path, decode, reason):
    from benchmarks import benchmark_real as common

    timing = {"forward_prefill": {"tokens_per_s": 15.0}, "decode_4steps": decode}
    monkeypatch.setattr(common, "time_forward_decode", lambda *_: timing)
    report = {"configs": {}, "failures": []}
    report["configs"]["original"] = {
        "timing": gr._measure_timing(report, "original", None, None, "cpu", SimpleNamespace(warmup=1, repeats=2)),
    }
    assert report["configs"]["original"]["timing"] == timing
    assert report["failures"] == ([] if reason is None else [f"original decode_4steps: {reason}"])
    monkeypatch.setattr(gr, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(gr, "download_or_get_snapshot", lambda *_: ("fake", 3))
    monkeypatch.setattr(gr, "run_evaluation", lambda *_: report)
    out = tmp_path / "results" / "test.json"
    assert gr.main(["--local-only", "--approve-load", "--out", str(out)]) == int(reason is not None)
    assert json.loads(out.read_text(encoding="utf-8")) == report
