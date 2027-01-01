"""Tests for pinned dataset verification, deterministic windows and test locking."""

import hashlib
import io
import json

import pytest

from benchmarks import benchmark_wikitext as bench


def test_pinned_artifact_sizes_and_exact_digests():
    assert sum(a.size for a in bench.ARTIFACTS.values()) == 7747362
    assert bench.ARTIFACTS["train"].sha256 == "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
    assert bench.ARTIFACTS["validation"].sha256 == "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
    assert bench.ARTIFACTS["test"].sha256 == "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def test_fetch_checks_size_hash_atomic_cache_and_offline(tmp_path, monkeypatch):
    payload = b"parquet-payload"
    artifact = bench.Artifact("train.parquet", len(payload), hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(bench.ARTIFACTS, "train", artifact)
    calls = []

    def opener(url, timeout):
        calls.append(url)
        assert bench.DATASET_REVISION in url
        assert timeout == 30
        return io.BytesIO(payload)

    with pytest.raises(FileNotFoundError):
        bench.fetch_split("train", tmp_path, offline=True, opener=opener)
    assert not calls
    path = bench.fetch_split("train", tmp_path, opener=opener)
    assert path.read_bytes() == payload
    assert len(calls) == 1
    assert bench.fetch_split("train", tmp_path, offline=True) == path
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="pinned dataset"):
        bench.fetch_split("train", tmp_path, opener=opener)
    assert path.read_bytes() == b"bad"
    assert len(calls) == 1


def test_bad_download_never_publishes_invalid_file(tmp_path, monkeypatch):
    data = b"good"
    artifact = bench.Artifact("validation.parquet", 4, hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(bench.ARTIFACTS, "validation", artifact)
    for payload in (b"too long", b"evil"):
        with pytest.raises(ValueError):
            bench.fetch_split("validation", tmp_path, opener=lambda url, timeout: io.BytesIO(payload))
        assert not list(tmp_path.rglob("*.parquet"))
        assert not list(tmp_path.rglob("*.partial"))


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(char) for char in text]


def test_deterministic_train_and_evaluation_windows_have_exact_counts():
    rows = [f"row {i} " * 256 for i in range(80)]
    token = ToyTokenizer()
    train = bench.windows_from_rows(rows, token, "train")
    validation = bench.windows_from_rows(rows, token, "validation")
    repeat = bench.windows_from_rows(rows, token, "validation")
    assert train.input_tokens == 8192
    assert len(train.windows) == 64
    assert train.prediction_targets == 0
    assert validation.prediction_targets == 2048
    assert validation.input_tokens == 2064
    assert len(validation.windows) == 16
    assert all(window.shape == (1, 129) for window in validation.windows)
    assert validation.windows[0][0, -1].item() == validation.windows[1][0, 0].item()
    assert validation.token_sha256 == repeat.token_sha256
    assert train.token_sha256 != validation.token_sha256
    assert "text" not in validation.metadata()
    assert len(train.partitions) == 8 and len(validation.partitions) == 4


def _fake_validation(path, **updates):
    report = {
        "schema": 1, "phase": "validation", "model": bench._model_identity(),
        "dataset": bench._dataset_identity(), "settings": bench._settings(),
        "evaluation_split": "validation", "failures": [],
        "calibration_windows": {"input_tokens": 8192, "window_token_ids_sha256": "a" * 64},
        "evaluation_windows": {"prediction_targets": 2048},
        "configs": {
            name: {
                "quality_vs_fp32_teacher": {
                    "n_tokens": 2048, "nll": 5., "perplexity": 148.4,
                    "top1_teacher_agreement": 0.5, "kl_teacher_mean": 0.2,
                },
                "timing": {
                    stage: {"median_s": 1.0, "tokens_per_s": 10.0, "times_s": [0.9, 1.0, 1.1]}
                    for stage in ("forward_prefill", "decode_4steps")
                },
            }
            for name in bench.VARIANTS
        },
    }
    report.update(updates)
    path.write_text(json.dumps(report), encoding="utf-8")


def test_test_lock_requires_complete_validation_and_anchors(tmp_path):
    validation, lock = tmp_path / "validation.json", tmp_path / "lock.json"
    _fake_validation(validation, failures=["failed"])
    with pytest.raises(ValueError, match="completed matching"):
        bench.create_lock(validation, lock, ["qr_rank128"])
    _fake_validation(validation)
    with pytest.raises(ValueError, match="unknown"):
        bench.create_lock(validation, lock, ["unknown"])
    plan = bench.create_lock(validation, lock, ["calibrated_ternary_rank128"])
    assert plan["selected_variants"] == [
        "fp32", "int4_group64", "qr_rank128", "calibrated_ternary_rank128",
    ]
    assert bench.read_lock(validation, lock) == plan
    with pytest.raises(FileExistsError):
        bench.create_lock(validation, lock, ["qr_rank192"])


def test_tampering_with_validation_or_lock_refused(tmp_path):
    validation, lock = tmp_path / "validation.json", tmp_path / "lock.json"
    _fake_validation(validation)
    plan = bench.create_lock(validation, lock, ["qr_rank192"])
    with validation.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        bench.read_lock(validation, lock)
    _fake_validation(validation)
    plan["selected_variants"] = ["qr_rank128"]
    lock.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        bench.read_lock(validation, lock)


def test_test_cli_refuses_before_loading_data_without_lock(tmp_path, monkeypatch):
    def no_download(*args, **kwargs):
        pytest.fail("locked test phase must not download or read data")
    monkeypatch.setattr(bench, "fetch_split", no_download)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--phase", "test", "--approve-load", "--validation-report",
                    str(tmp_path / "missing.json"), "--lock-file", str(tmp_path / "missing.lock"),
                    "--out", str(tmp_path / "test.json")])
    assert exc.value.code == 2



def test_nested_timing_error_blocks_lock_even_if_old_report_has_no_failure(tmp_path):
    validation, lock = tmp_path / "validation.json", tmp_path / "lock.json"
    _fake_validation(validation)
    report = json.loads(validation.read_text(encoding="utf-8"))
    report["configs"]["int4_group64"]["timing"]["decode_4steps"] = {"error": "cache failed"}
    validation.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="validated timing"):
        bench.create_lock(validation, lock, ["qr_rank128"])


def test_timing_validation_preserves_quality_and_surfaces_nested_errors():
    result = {
        "quality_vs_fp32_teacher": {"perplexity": 80.0},
        "timing": {
            "forward_prefill": {"tokens_per_s": 12.0, "median_s": 1.0, "times_s": [1., 1., 1.]},
            "decode_4steps": {"error": "unsupported cache"},
        },
    }
    report = {"failures": []}
    bench._note_timing(report, "example", result)
    assert result["quality_vs_fp32_teacher"]["perplexity"] == 80.0
    assert result["timing_errors"] == ["decode_4steps: unsupported cache"]
    assert report["failures"] == ["example: decode_4steps: unsupported cache"]
    result["timing"]["decode_4steps"] = {
        "tokens_per_s": float("nan"), "median_s": True, "times_s": [1.]
    }
    assert len(bench.timing_issues(result["timing"])) == 3
