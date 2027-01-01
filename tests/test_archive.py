"""Tests for the architecture-independent structural tensor archive."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from tensorforge import archive
from tensorforge.archive import (
    ArchiveError,
    int4,
    inspect_archive,
    open_archive,
    pack,
    quantized_correction,
    rank128,
    unpack,
    vector_codebook,
)

torch.set_num_threads(min(2, torch.get_num_threads()))


def _write_source(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


def _edit_manifest(root: Path, mutate, *, fix_sizes: bool = True,
                   fix_serialized: bool = True) -> Path:
    manifest_path = root / archive.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))
    mutate(manifest)
    if fix_sizes:
        # Recompute the manifest's fixed point; allow deliberately broken
        # serialized_bytes to isolate its validator independently.
        for _ in range(8):
            text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
            size = len(text.encode("utf-8"))
            total = manifest["payload_bytes"] + size
            if manifest["manifest_bytes"] == size and (
                not fix_serialized or manifest["serialized_bytes"] == total
            ):
                break
            manifest["manifest_bytes"] = size
            if fix_serialized:
                manifest["serialized_bytes"] = total
        else:
            raise AssertionError("test manifest sizes did not converge")
    manifest_path.write_bytes((json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return root


@pytest.fixture
def small_source(tmp_path: Path) -> Path:
    torch.manual_seed(7)
    tied = (torch.randn(6, 10) * 0.5).float()
    return _write_source(tmp_path / "model.safetensors", {
        "w2": (torch.randn(8, 16) * 0.5).float(),
        "experts": (torch.randn(3, 8, 16) * 0.5).float(),
        "bias": torch.arange(10, dtype=torch.int64),
        "tied_a": tied,
        "tied_b": tied.clone(),
        "flags": torch.tensor([True, False, True]),
        "norm4d": (torch.randn(2, 3, 4, 5) * 0.5).half(),
        "scores": torch.arange(12, dtype=torch.int32).reshape(3, 4),
        "vec": torch.linspace(-1, 1, 9, dtype=torch.float32),
    })


def test_default_raw_preserves_exact_dtypes_shapes_and_tied_names(tmp_path, small_source):
    out = tmp_path / "raw_archive"
    manifest = pack(small_source, out)
    assert all(t["representation"] == "raw" for t in manifest["tensors"])

    with open_archive(out) as arc:
        assert arc.version == archive.LEGACY_FORMAT_VERSION == 1
        assert set(arc.names()) == set(load_file(str(small_source)).keys())
        src = load_file(str(small_source))
        for name, expected in src.items():
            got = arc.read_tensor(name)
            assert got.dtype == expected.dtype
            assert got.shape == expected.shape
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        # Tied weights are distinct logical tensors with separate payloads.
        info_a, info_b = arc.tensor_info("tied_a"), arc.tensor_info("tied_b")
        assert info_a.payload != info_b.payload
        assert arc._payloads[info_a.payload]["path"] != arc._payloads[info_b.payload]["path"]
        assert len(arc.names()) == len(manifest["payloads"])

        x = torch.randn(2, 10)
        torch.testing.assert_close(
            arc.apply_linear("tied_a", x), F.linear(x, src["tied_a"]), rtol=0, atol=0
        )

        actual_payload = sum(
            (out / p["path"]).stat().st_size for p in manifest["payloads"]
        )
        assert arc.payload_bytes == actual_payload == manifest["payload_bytes"]
        assert arc.serialized_bytes == actual_payload + (out / archive.MANIFEST_NAME).stat().st_size
        assert arc.serialized_bytes == manifest["serialized_bytes"]


def test_explicit_rules_rank_cap_reconstruction_and_linear_equivalence(tmp_path, small_source):
    out = tmp_path / "compressed"
    manifest = pack(
        small_source,
        out,
        rules=[
            int4("w2", quant_group_size=8),
            rank128("experts", dims=3, group_size=2, quant_group_size=16),
            rank128("bias"),  # nonfloating -> raw
            int4("vec"),      # 1D -> raw
        ],
    )
    reps = {t["name"]: t["representation"] for t in manifest["tensors"]}
    assert reps["w2"] == "packed_int4"
    assert reps["experts"] == "shared_basis"
    assert reps["bias"] == "raw" and reps["vec"] == "raw"
    expert_details = next(t["details"] for t in manifest["tensors"] if t["name"] == "experts")
    # Rank cap: min(128, in=16, group=2 * out=8) == 16.
    assert expert_details["rank"] == 128
    assert expert_details["actual_ranks"] == [16, 8]  # last group has 1 expert

    src = load_file(str(small_source))
    with open_archive(out) as arc:
        assert arc.read_tensor("bias").dtype == torch.int64
        torch.testing.assert_close(arc.read_tensor("bias"), src["bias"], rtol=0, atol=0)
        torch.testing.assert_close(arc.read_tensor("vec"), src["vec"], rtol=0, atol=0)

        w2 = arc.read_tensor("w2")
        assert w2.shape == src["w2"].shape and w2.is_floating_point()
        assert not torch.equal(w2, src["w2"])
        torch.testing.assert_close(w2, src["w2"], rtol=0, atol=0.25)
        x2 = torch.randn(2, 16)
        torch.testing.assert_close(
            arc.apply_linear("w2", x2), F.linear(x2, w2), rtol=0, atol=1e-5
        )

        bank = arc.read_tensor("experts")
        assert bank.shape == src["experts"].shape and bank.is_floating_point()
        torch.testing.assert_close(bank, src["experts"], rtol=0.3, atol=0.25)
        for idx in range(3):
            x = torch.randn(2, 16)
            torch.testing.assert_close(
                arc.apply_linear("experts", x, expert_idx=idx),
                F.linear(x, bank[idx]),
                rtol=0.05,
                atol=0.05,
            )
        with pytest.raises(IndexError):
            arc.apply_linear("experts", torch.randn(1, 16), expert_idx=3)
        with pytest.raises(ValueError, match="input"):
            arc.apply_linear("experts", torch.randn(1, 15))

    assert arc.payload_bytes == sum((out / p["path"]).stat().st_size for p in manifest["payloads"])


def test_fp16_factors_are_tighter_and_3d_needs_explicit_dims3(tmp_path, small_source):
    out = tmp_path / "fp16"
    manifest = pack(
        small_source,
        out,
        rules=[rank128("experts", quantize=False, dims=3), rank128("w2")],
    )
    reps = {t["name"]: t["representation"] for t in manifest["tensors"]}
    assert reps["experts"] == "shared_basis"
    # w2 is 2D but no explicit dims=3; rule.dims is None so 2D is eligible.
    assert reps["w2"] == "shared_basis"

    out_implicit = tmp_path / "implicit3d"
    pack(small_source, out_implicit, rules=[rank128("experts")])
    with open_archive(out_implicit) as arc:
        info = arc.tensor_info("experts")
        assert info.representation == "raw"
        assert info.details["raw_reason"] == "requires_explicit_dims3"

    src = load_file(str(small_source))
    with open_archive(out) as arc:
        torch.testing.assert_close(
            arc.read_tensor("experts"), src["experts"], rtol=0.1, atol=0.1
        )
        x = torch.randn(2, 16)
        torch.testing.assert_close(
            arc.apply_linear("experts", x, expert_idx=1),
            F.linear(x, src["experts"][1]),
            rtol=0.1,
            atol=0.1,
        )


def test_rank128_default_and_nonfloat_rule_is_raw(tmp_path):
    src = _write_source(tmp_path / "s.safetensors", {
        "int_weight": torch.arange(24, dtype=torch.int32).reshape(4, 6),
        "dense": (torch.randn(5, 9) * 0.4).float(),
        "three": torch.randn(2, 4, 6),
    })
    out = tmp_path / "out"
    manifest = pack(src, out, rules=[rank128("int_weight|dense|three", dims=3)])
    reps = {t["name"]: t["representation"] for t in manifest["tensors"]}
    assert reps["int_weight"] == "raw"
    assert reps["three"] == "shared_basis"
    assert reps["dense"] == "raw"  # dims=3 declared, but dense is 2D
    details = next(t["details"] for t in manifest["tensors"] if t["name"] == "int_weight")
    assert details["raw_reason"] == "nonfloating"


def test_safe_explicit_reshape_for_rank2_plus(tmp_path):
    src = _write_source(tmp_path / "s.safetensors", {
        "conv": (torch.randn(2, 3, 4, 5) * 0.4).float(),
        "bad": (torch.randn(2, 3, 4) * 0.4).float(),
    })
    out = tmp_path / "out"
    manifest = pack(
        src,
        out,
        rules=[rank128("conv|bad", dims=3, quantize=False)],
        reshape={"conv": (6, 4, 5), "bad": (6, 4, 5)},
    )
    reps = {t["name"]: t["representation"] for t in manifest["tensors"]}
    assert reps["conv"] == "shared_basis"
    assert reps["bad"] == "raw"
    original = load_file(str(src))
    with open_archive(out) as arc:
        torch.testing.assert_close(
            arc.read_tensor("conv"), original["conv"], rtol=0.1, atol=0.1
        )
        x = torch.randn(1, 5)
        torch.testing.assert_close(
            arc.apply_linear("conv", x, expert_idx=4),
            F.linear(x, original["conv"].reshape(6, 4, 5)[4]),
            rtol=0.1,
            atol=0.1,
        )
        torch.testing.assert_close(arc.read_tensor("bad"), original["bad"], rtol=0, atol=0)


def test_indexed_safetensors_directory_source(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    tensors_a = {"a.weight": torch.randn(4, 6), "a.bias": torch.arange(4)}
    tensors_b = {"b.weight": torch.randn(3, 6)}
    save_file(tensors_a, str(src_dir / "shard-00001.safetensors"))
    save_file(tensors_b, str(src_dir / "shard-00002.safetensors"))
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {
            "a.weight": "shard-00001.safetensors",
            "a.bias": "shard-00001.safetensors",
            "b.weight": "shard-00002.safetensors",
        }}),
        encoding="utf-8",
    )
    out = tmp_path / "indexed_archive"
    pack(src_dir, out, rules=[int4(".*\\.weight")])
    with open_archive(out) as arc:
        assert set(arc.names()) == {"a.weight", "a.bias", "b.weight"}
        assert arc.tensor_info("a.weight").representation == "packed_int4"
        torch.testing.assert_close(
            arc.read_tensor("a.bias"), tensors_a["a.bias"], rtol=0, atol=0
        )
    no_index = tmp_path / "no_index"
    no_index.mkdir()
    with pytest.raises(ArchiveError, match="index"):
        pack(no_index, tmp_path / "unused")


def test_no_overwrite_and_input_output_separation(tmp_path, small_source):
    out = tmp_path / "archive"
    before = hashlib.sha256(small_source.read_bytes()).hexdigest()
    pack(small_source, out)
    assert hashlib.sha256(small_source.read_bytes()).hexdigest() == before
    with pytest.raises(FileExistsError):
        pack(small_source, out)
    with pytest.raises(ArchiveError, match="separate"):
        pack(small_source, small_source)
    with pytest.raises(ArchiveError, match="separate"):
        pack(small_source, small_source.parent)
    src_dir = tmp_path / "sharded_src"
    src_dir.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(src_dir / "s.safetensors"))
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "s.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ArchiveError, match="separate"):
        pack(src_dir, src_dir / "inside_archive")


def test_interrupted_write_cleans_temp_siblings(tmp_path, small_source, monkeypatch):
    real = archive.factorize_group
    calls = {"n": 0}

    def fail_on_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated interruption")
        return real(*args, **kwargs)

    monkeypatch.setattr(archive, "factorize_group", fail_on_second)
    out = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="interruption"):
        pack(small_source, out, rules=[rank128("experts", dims=3), rank128("w2")])
    assert not out.exists()
    assert not list(tmp_path.glob(".tensorforge-pack-*"))
    assert small_source.is_file()


def test_manifest_path_and_metadata_validation(tmp_path, small_source):
    out = tmp_path / "archive"
    pack(small_source, out, rules=[int4("w2")])

    def copy(name: str, mutate) -> Path:
        dest = tmp_path / name
        shutil.copytree(out, dest)
        return _edit_manifest(dest, mutate)

    bad_version = copy("unsupported_version", lambda m: m.update(version=3))
    with pytest.raises(ArchiveError, match="version"):
        open_archive(bad_version)

    traversal = copy("traversal", lambda m: m["payloads"][0].update(path="payloads/../evil.safetensors"))
    with pytest.raises(ArchiveError, match="payload path"):
        open_archive(traversal)

    absolute = copy("absolute", lambda m: m["payloads"][0].update(
        path=str(out / m["payloads"][0]["path"])))
    with pytest.raises(ArchiveError, match="payload path"):
        open_archive(absolute)

    def duplicate_name(m):
        m["tensors"].append(dict(m["tensors"][0]))
    with pytest.raises(ArchiveError, match="duplicate logical tensor"):
        open_archive(copy("dup_name", duplicate_name))

    with pytest.raises(ArchiveError, match="duplicate JSON key"):
        open_archive(_corrupt_json(tmp_path, out))

    with pytest.raises(ArchiveError, match="dtype"):
        open_archive(copy("bad_dtype", lambda m: m["tensors"][0].update(dtype="pickle")))

    with pytest.raises(ArchiveError, match="representation"):
        open_archive(copy("bad_rep", lambda m: m["tensors"][0].update(representation=" gguf ")))

    with pytest.raises(ArchiveError, match="sha256"):
        open_archive(copy("bad_sha", lambda m: m["payloads"][0].update(sha256="0" * 64)))

    with pytest.raises(ArchiveError, match="payload_bytes"):
        open_archive(_edit_manifest(
            shutil.copytree(out, tmp_path / "bad_size"),
            lambda m: m.update(payload_bytes=m["payload_bytes"] + 1),
        ))

    with pytest.raises(ArchiveError, match="serialized_bytes"):
        open_archive(_edit_manifest(
            shutil.copytree(out, tmp_path / "bad_serialized"),
            lambda m: m.update(serialized_bytes=1),
            fix_serialized=False,
        ))

    missing = copy("missing", lambda m: None)
    (missing / _m_first_payload(missing)).unlink()
    with pytest.raises(ArchiveError, match="missing"):
        open_archive(missing)

    ownership = copy("ownership", lambda m: m["payloads"][0].update(tensors=["wrong.name"]))
    with pytest.raises(ArchiveError, match="ownership"):
        open_archive(ownership)


def _corrupt_json(tmp_path: Path, out: Path) -> Path:
    dest = tmp_path / "dup_json"
    shutil.copytree(out, dest)
    text = (dest / archive.MANIFEST_NAME).read_text(encoding="utf-8")
    (dest / archive.MANIFEST_NAME).write_text(text.replace('"format":', '"format": "x", "format":', 1),
                                             encoding="utf-8")
    return dest


def _m_first_payload(root: Path) -> str:
    return json.loads((root / archive.MANIFEST_NAME).read_text(encoding="utf-8"))["payloads"][0]["path"]


def test_sha256_optional_and_tamper_detection(tmp_path, small_source):
    with_hash = tmp_path / "with_hash"
    no_hash = tmp_path / "no_hash"
    pack(small_source, with_hash, rules=[int4("w2")])
    pack(small_source, no_hash, rules=[int4("w2")], compute_sha256=False)
    assert all(p["sha256"] is None for p in json.loads(
        (no_hash / archive.MANIFEST_NAME).read_text(encoding="utf-8"))["payloads"])

    for root in (with_hash, no_hash):
        payload = root / _m_first_payload(root)
        data = bytearray(payload.read_bytes())
        data[-1] ^= 0x01  # flip a data byte, keep file size
        payload.write_bytes(bytes(data))
    with pytest.raises(ArchiveError, match="sha256"):
        open_archive(with_hash)
    # Without checksums, tampering is not detected by the manifest validator.
    with open_archive(no_hash) as arc:
        assert len(arc.names()) == len(load_file(str(small_source)))


def test_missing_sha256_field_rejected_at_open(tmp_path, small_source):
    out = tmp_path / "out"
    pack(small_source, out, compute_sha256=False)
    with open_archive(out) as arc:
        assert arc.names()
    _edit_manifest(out, lambda m: m["payloads"][0].pop("sha256"))
    with pytest.raises(ArchiveError, match="missing sha256 field"):
        open_archive(out)


@pytest.mark.parametrize("extra", [
    "unlisted.txt",
    "unexpected-directory",
    "payloads/orphan.safetensors",
    "payloads/orphan-directory",
])
def test_unlisted_archive_files_and_directories_rejected(tmp_path, small_source, extra):
    out = tmp_path / "out"
    manifest = pack(small_source, out)
    independent = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    assert independent == manifest["serialized_bytes"]
    orphan = out / extra
    if extra.endswith("directory"):
        orphan.mkdir()
    else:
        orphan.write_bytes(b"unexpected unaccounted bytes")
    with pytest.raises(ArchiveError, match="unexpected root|unlisted/orphan"):
        open_archive(out)


def test_lazy_payload_loading(tmp_path, small_source, monkeypatch):
    out = tmp_path / "lazy"
    pack(small_source, out, rules=[int4("w2")])
    calls = {"n": 0}
    real_load = archive.PackedInt4.load

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(archive.PackedInt4, "load", counted)
    with open_archive(out) as arc:
        assert calls["n"] == 0
        arc.read_tensor("w2")
        assert calls["n"] == 1
        arc.apply_linear("w2", torch.randn(1, 16))
        assert calls["n"] == 2


def test_cli_pack_inspect_unpack_and_memory_limit(tmp_path, small_source):
    out = tmp_path / "cli_archive"
    result = subprocess.run(
        [sys.executable, "-m", "tensorforge.archive", "pack", str(small_source), str(out),
         "--int4", "w2", "--rank128", "experts", "--quant-group-size", "8"],
        capture_output=True, text=True, check=True,
    )
    assert "payload_bytes" in json.loads(result.stdout)
    inspected = subprocess.run(
        [sys.executable, "-m", "tensorforge.archive", "inspect", str(out)],
        capture_output=True, text=True, check=True,
    )
    summary = json.loads(inspected.stdout)
    assert summary["version"] == 1 and summary["serialized_bytes"] == (
        summary["payload_bytes"] + summary["manifest_bytes"]
    )

    restored = tmp_path / "unpacked.safetensors"
    archive.main(["unpack", str(out), str(restored), "--max-unpack-bytes", "10000000"])
    got = load_file(str(restored))
    with open_archive(out) as arc:
        assert set(got) == set(arc.names())
        torch.testing.assert_close(got["bias"], arc.read_tensor("bias"), rtol=0, atol=0)
        torch.testing.assert_close(got["experts"], arc.read_tensor("experts"), rtol=0, atol=0)
    with pytest.raises(ArchiveError, match="small fixtures"):
        unpack(out, tmp_path / "too_big.safetensors", max_unpack_bytes=10)
    with pytest.raises(ArchiveError, match="new .safetensors"):
        unpack(out, restored)


def _vector_rule(mode, pattern, *, dims=None):
    options = dict(block_size=3, scale_group_size=5, codebook_size=8, stages=2,
                   seed=11, sample_size=64, iterations=2, chunk_size=16, dims=dims)
    if mode == "vector_codebook":
        return vector_codebook(pattern, **options)
    return quantized_correction(pattern, rank=2, group_size=2, quant_group_size=3, order=mode, **options)


@pytest.mark.parametrize("mode", ["vector_codebook", "base-first", "factor-first"])
def test_v2_codecs_preserve_layout_dtype_and_selected_projection(tmp_path, mode):
    generator = torch.Generator().manual_seed(7)
    weights = {
        "dense": torch.randn(4, 7, generator=generator).half(),
        "bank": torch.randn(3, 4, 7, generator=generator).bfloat16(),
        "renamed": torch.randn(2, 3, 4, 5, generator=generator),
        "unacknowledged": torch.randn(3, 4, 7, generator=generator),
        "integer": torch.arange(20).reshape(4, 5),
        "bias": torch.arange(4).float(),
    }
    source = _write_source(tmp_path / "source.safetensors", weights)
    out = tmp_path / "v2"
    manifest = pack(source, out, rules=[_vector_rule(mode, "dense|unacknowledged|integer|bias"),
                                       _vector_rule(mode, "bank|renamed", dims=3)],
                    reshape={"renamed": (6, 4, 5)})
    rep = "vector_codebook" if mode == "vector_codebook" else "quantized_correction"
    codec_type = archive.VectorCodebook if mode == "vector_codebook" else archive.QuantizedCorrection
    entries = {item["name"]: item for item in manifest["tensors"]}
    payloads = {item["id"]: item for item in manifest["payloads"]}
    assert manifest["version"] == archive.FORMAT_VERSION == 2
    assert manifest["payload_bytes"] == sum((out / item["path"]).stat().st_size for item in payloads.values())
    assert manifest["serialized_bytes"] == manifest["payload_bytes"] + (out / archive.MANIFEST_NAME).stat().st_size
    assert entries["unacknowledged"]["details"]["raw_reason"] == "requires_explicit_dims3"
    assert entries["integer"]["details"]["raw_reason"] == "nonfloating"
    assert entries["bias"]["details"]["raw_reason"] == "unsupported_dims"
    assert inspect_archive(out)["version"] == 2
    with open_archive(out) as arc:
        for name in ("unacknowledged", "integer", "bias"):
            assert arc.tensor_info(name).representation == "raw"
            torch.testing.assert_close(arc.read_tensor(name), weights[name], rtol=0, atol=0)
        for name in ("dense", "bank", "renamed"):
            entry = entries[name]
            assert entry["representation"] == rep
            details = entry["details"]
            assert details["block_size"] == 3 and details["scale_group_size"] == 5
            assert details["codebook_size"] == 8 and details["stages"] == 2
            view = tuple(details["view_shape"])
            decoded = arc.read_tensor(name)
            stored = codec_type.load(out / payloads[entry["payload"]]["path"])
            assert decoded.shape == weights[name].shape and decoded.dtype == weights[name].dtype
            if rep == "quantized_correction":
                assert details["order"] == mode and details["rank"] == 2 and details["quantize"] is True
                assert tuple(details["actual_ranks"]) == stored.correction.ranks
            count = 1 if len(view) == 2 else view[0]
            reconstructed = torch.stack([stored.expert_weight(idx, decoded.dtype) for idx in range(count)])
            torch.testing.assert_close(decoded, reconstructed.reshape(decoded.shape), rtol=0, atol=0)
            for idx in range(count):
                x = torch.randn(2, 3, view[-1], generator=generator)
                direct = arc.apply_linear(name, x, expert_idx=idx)
                torch.testing.assert_close(direct, stored.apply(idx, x), rtol=0, atol=0)
                torch.testing.assert_close(direct, F.linear(x, stored.expert_weight(idx)), rtol=2e-5, atol=2e-6)
            with pytest.raises(IndexError):
                arc.apply_linear(name, torch.ones(view[-1]), expert_idx=count)
    restored_path = tmp_path / "unpacked.safetensors"
    unpack(out, restored_path)
    reconstructed = load_file(str(restored_path))
    with open_archive(out) as arc:
        assert set(reconstructed) == set(weights)
        for name in weights:
            torch.testing.assert_close(reconstructed[name], arc.read_tensor(name), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["vector_codebook", "base-first"])
def test_new_codecs_lazy_selected_apply_and_version_guard(tmp_path, small_source, monkeypatch, mode):
    out = tmp_path / "new"
    pack(small_source, out, rules=[_vector_rule(mode, "experts", dims=3)])
    codec_type = archive.VectorCodebook if mode == "vector_codebook" else archive.QuantizedCorrection
    calls = {"loads": 0, "experts": []}
    real_load = codec_type.load
    real_apply = codec_type.apply

    def counted_load(*args, **kwargs):
        calls["loads"] += 1
        return real_load(*args, **kwargs)

    def counted_apply(self, idx, x):
        calls["experts"].append(idx)
        return real_apply(self, idx, x)

    monkeypatch.setattr(codec_type, "load", counted_load)
    monkeypatch.setattr(codec_type, "apply", counted_apply)
    monkeypatch.setattr(codec_type, "expert_weight", lambda *_: pytest.fail("must use selected-expert apply"))
    with open_archive(out) as arc:
        assert calls == {"loads": 0, "experts": []}
        arc.apply_linear("experts", torch.ones(16), expert_idx=2)
        assert calls == {"loads": 1, "experts": [2]}
    wrong_version = tmp_path / "wrong_version"
    shutil.copytree(out, wrong_version)
    _edit_manifest(wrong_version, lambda m: m.update(version=1))
    with pytest.raises(ArchiveError, match="representation"):
        open_archive(wrong_version)


@pytest.mark.parametrize("mode", ["vector_codebook", "factor-first"])
def test_v2_manifest_geometry_and_payload_metadata_checks(tmp_path, small_source, mode):
    out = tmp_path / "new"
    pack(small_source, out, rules=[_vector_rule(mode, "w2")])

    def change(root, **values):
        return _edit_manifest(root, lambda m: next(t for t in m["tensors"] if t["name"] == "w2")["details"].update(**values))

    invalid = change(shutil.copytree(out, tmp_path / "invalid"), codebook_size=257)
    with pytest.raises(ArchiveError, match="codebook"):
        open_archive(invalid)
    unknown = change(shutil.copytree(out, tmp_path / "unknown"), extra=True)
    with pytest.raises(ArchiveError, match="details"):
        open_archive(unknown)
    mislabeled = change(shutil.copytree(out, tmp_path / "mislabeled"), codebook_size=9)
    with open_archive(mislabeled) as arc:
        with pytest.raises(ArchiveError, match="payload does not match manifest"):
            arc.read_tensor("w2")
        with pytest.raises(ArchiveError, match="payload does not match manifest"):
            arc.apply_linear("w2", torch.ones(16))
    if mode != "vector_codebook":
        wrong_order = change(shutil.copytree(out, tmp_path / "wrong_order"), order="base-first")
        with open_archive(wrong_order) as arc:
            with pytest.raises(ArchiveError, match="order does not match manifest"):
                arc.read_tensor("w2")


def test_v2_cli_rules_dims3_and_legacy_options(tmp_path, small_source, capsys):
    out = tmp_path / "v2_cli"
    assert archive.main([
        "pack", str(small_source), str(out), "--vector-codebook", "w2", "--quantized-correction", "experts",
        "--dims3", "experts", "--rank", "2", "--group-size", "2", "--quant-group-size", "3",
        "--block-size", "3", "--scale-group-size", "5", "--codebook-size", "8", "--stages", "1",
        "--vq-seed", "11", "--vq-sample-size", "32", "--vq-iterations", "2", "--vq-chunk-size", "16",
        "--correction-order", "factor-first", "--fp16-factors",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["serialized_bytes"] == inspect_archive(out)["serialized_bytes"]
    with open_archive(out) as arc:
        assert arc.version == 2
        assert arc.tensor_info("w2").representation == "vector_codebook"
        bank = arc.tensor_info("experts")
        assert bank.representation == "quantized_correction"
        assert bank.details["order"] == "factor-first" and bank.details["quantize"] is True
        assert bank.details["rank"] == 2
    # Version 2 also records a new rule that falls back to raw; old-rule-only
    # archives remain v1 and do not acquire VQ-specific options.
    fallback = pack(small_source, tmp_path / "new_fallback", rules=[vector_codebook("experts")])
    assert fallback["version"] == 2
    assert next(t for t in fallback["tensors"] if t["name"] == "experts")["representation"] == "raw"
    legacy = pack(small_source, tmp_path / "legacy", rules=[int4("w2"), rank128("experts", dims=3)])
    assert legacy["version"] == 1 and "block_size" not in legacy["options"]["rules"][0]
    with open_archive(tmp_path / "legacy") as arc:
        assert arc.tensor_info("experts").representation == "shared_basis"


def test_v2_rule_validation_and_explicit_reshape_guards():
    with pytest.raises(ArchiveError, match="codebook"):
        vector_codebook("w2", codebook_size=257)
    with pytest.raises(ArchiveError, match="stages"):
        vector_codebook("w2", stages=3)
    with pytest.raises(ArchiveError, match="dims"):
        vector_codebook("w2", dims=3.0)
    with pytest.raises(ArchiveError, match="order"):
        quantized_correction("w2", order="unknown")
    with pytest.raises(ArchiveError, match="INT4 factors"):
        archive.Rule("w2", "quantized_correction", quantize=False)
    with pytest.raises(ArchiveError, match="3D"):
        vector_codebook("w2", reshape=(16, 8))


def test_legacy_global_reshape_accepts_2d_and_raw_falls_back_unsupported_rank(tmp_path):
    weights = {
        "dense": torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(7)),
        "fallback": torch.randn(4, 6, generator=torch.Generator().manual_seed(8)),
    }
    source = _write_source(tmp_path / "source.safetensors", weights)
    out = tmp_path / "legacy"
    manifest = pack(source, out, rules=[rank128("dense|fallback", quantize=False)],
                    reshape={"dense": (6, 4), "fallback": (2, 2, 2, 3)})
    assert manifest["version"] == 1
    with open_archive(out) as arc:
        dense = arc.tensor_info("dense")
        assert dense.representation == "shared_basis" and dense.details["view_shape"] == [6, 4]
        decoded = arc.read_tensor("dense")
        assert decoded.shape == weights["dense"].shape and decoded.dtype == weights["dense"].dtype
        x = torch.randn(2, 4)
        torch.testing.assert_close(arc.apply_linear("dense", x), F.linear(x, decoded.reshape(6, 4)),
                                   rtol=2e-5, atol=2e-6)
        fallback = arc.tensor_info("fallback")
        assert fallback.representation == "raw" and fallback.details["raw_reason"] == "unsupported_dims"
        torch.testing.assert_close(arc.read_tensor("fallback"), weights["fallback"], rtol=0, atol=0)
    invalid_cli = tmp_path / "invalid_cli"
    with pytest.raises(ArchiveError, match="invalid reshape"):
        archive.main(["pack", str(source), str(invalid_cli), "--rank128", "dense", "--reshape", "dense"])
    assert not invalid_cli.exists()


def _make_link(link: Path, target: Path) -> None:
    """Create a directory symlink or Windows junction; skip if unsupported."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            pytest.skip(f"symlinks/junctions unavailable: {proc.stderr.strip()}")


def test_payload_symlink_and_junction_traversal_rejected(tmp_path, small_source):
    out = tmp_path / "archive"
    pack(small_source, out, rules=[int4("w2")])
    outside = tmp_path / "outside"
    outside.mkdir()
    p0 = out / _m_first_payload(out)

    dir_linked = tmp_path / "dir_linked_archive"
    shutil.copytree(out, dir_linked)
    saved_payloads = tmp_path / "saved_payloads"
    shutil.move(str(dir_linked / archive.PAYLOADS_DIR), str(saved_payloads))
    _make_link(dir_linked / archive.PAYLOADS_DIR, saved_payloads)
    with pytest.raises(ArchiveError, match="symlink or junction"):
        open_archive(dir_linked)

    linked = tmp_path / "linked_archive"
    shutil.copytree(out, linked)
    (linked / _m_first_payload(out)).unlink()
    external_file = outside / "evil.safetensors"
    external_file.write_bytes(p0.read_bytes())
    try:
        (linked / _m_first_payload(out)).symlink_to(external_file)
    except OSError:
        pytest.skip("file symlinks unavailable; directory junction check ran")
    with pytest.raises(ArchiveError, match="escapes archive"):
        open_archive(linked)


def test_indexed_shard_symlink_must_stay_in_source_dir(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(outside_dir / "real.safetensors"))
    _make_link(src_dir / "blobs", outside_dir)
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "blobs/real.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ArchiveError, match="escapes"):
        pack(src_dir, tmp_path / "out")


def test_rename_failure_cleans_only_owned_temp_dir(tmp_path, small_source, monkeypatch):
    sibling = tmp_path / ".tensorforge-pack-user-owned"
    sibling.mkdir()
    (sibling / "keep.txt").write_text("do not delete", encoding="utf-8")
    out = tmp_path / "target"

    def fail_rename(src, dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(archive.os, "rename", fail_rename)
    with pytest.raises(OSError, match="rename failure"):
        pack(small_source, out)
    assert not out.exists()
    assert (sibling / "keep.txt").read_text(encoding="utf-8") == "do not delete"
    assert list(tmp_path.glob(".tensorforge-pack-*")) == [sibling]

    # os.rename on Windows does not replace an existing destination.
    monkeypatch.undo()
    out.mkdir()
    marker = out / "existing.txt"
    marker.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pack(small_source, out)
    assert marker.read_text(encoding="utf-8") == "original"


def test_reject_payload_alias_and_representation_mismatch(tmp_path, small_source):
    out = tmp_path / "out"
    pack(small_source, out)
    alias = tmp_path / "alias"
    shutil.copytree(out, alias)
    _edit_manifest(alias, lambda m: m["payloads"][0].update(
        path=m["payloads"][0]["path"].replace("payloads/", "payloads/./")
    ))
    with pytest.raises(ArchiveError, match="payload path"):
        open_archive(alias)
    mismatch = tmp_path / "mismatch"
    shutil.copytree(out, mismatch)
    _edit_manifest(mismatch, lambda m: m["payloads"][0].update(representation="shared_basis"))
    with pytest.raises(ArchiveError, match="representation mismatch"):
        open_archive(mismatch)


def test_manifest_cannot_relabel_payload_shape_or_unpack_cap(tmp_path, small_source):
    out = tmp_path / "out"
    pack(small_source, out, rules=[int4("w2")])

    def relabel(m):
        record = next(t for t in m["tensors"] if t["name"] == "w2")
        # Same element count but wrong matrix orientation, not a byte mismatch.
        record["shape"] = [16, 8]
        record["details"]["view_shape"] = [16, 8]

    _edit_manifest(out, relabel)
    with open_archive(out) as arc:
        with pytest.raises(ArchiveError, match="packed_int4 payload"):
            arc.read_tensor("w2")
        with pytest.raises(ArchiveError, match="packed_int4 payload"):
            arc.apply_linear("w2", torch.ones(8))

    raw = tmp_path / "raw"
    pack(small_source, raw)
    _edit_manifest(raw, lambda m: next(t for t in m["tensors"] if t["name"] == "w2").update(
        shape=[1, 1],
    ))
    with pytest.raises(ArchiveError, match="raw payload"):
        unpack(raw, tmp_path / "malicious.safetensors", max_unpack_bytes=100000)
    assert not (tmp_path / "malicious.safetensors").exists()


def test_tampered_lazy_payload_detected_after_open(tmp_path, small_source):
    out = tmp_path / "out"
    pack(small_source, out)
    with open_archive(out) as arc:
        name = arc.names()[0]
        payload = out / arc._payloads[arc.tensor_info(name).payload]["path"]
        data = bytearray(payload.read_bytes())
        data[-1] ^= 1
        payload.write_bytes(data)
        with pytest.raises(ArchiveError, match="sha256"):
            arc.read_tensor(name)


def test_raw_scalar_and_empty_tensors_preserved(tmp_path):
    source = _write_source(tmp_path / "original.safetensors", {
        "scalar": torch.tensor(3.0),
        "empty": torch.empty(0, 3),
    })
    out = tmp_path / "out"
    pack(source, out, rules=[int4(".*")])
    with open_archive(out) as arc:
        assert all(arc.tensor_info(n).representation == "raw" for n in arc.names())
        for name, value in load_file(str(source)).items():
            torch.testing.assert_close(arc.read_tensor(name), value, rtol=0, atol=0)


def test_archive_and_source_root_junctions_rejected(tmp_path, small_source):
    out = tmp_path / "out"
    pack(small_source, out)
    linked = tmp_path / "linked"
    _make_link(linked, out)
    with pytest.raises(ArchiveError, match="symlink or junction"):
        open_archive(linked)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    save_file({"w": torch.ones(2, 2)}, str(src_dir / "s.safetensors"))
    src_alias = tmp_path / "src_alias"
    _make_link(src_alias, src_dir)
    with pytest.raises(ArchiveError, match="symlink or junction"):
        pack(src_alias / "s.safetensors", tmp_path / "archive")
    with pytest.raises(ArchiveError, match="symlink or junction"):
        pack(small_source, src_alias / "new")
    assert not (src_dir / "new").exists()


def test_unpack_exclusive_publication_and_separate_paths(tmp_path, small_source, monkeypatch):
    out = tmp_path / "out"
    pack(small_source, out)
    with pytest.raises(ArchiveError, match="separate"):
        unpack(out, out / "inside.safetensors")
    path = tmp_path / "racing.safetensors"
    real_link = archive.os.link

    def race(src, dst):
        Path(dst).write_bytes(b"already present")
        real_link(src, dst)

    monkeypatch.setattr(archive.os, "link", race)
    with pytest.raises(FileExistsError):
        unpack(out, path)
    assert path.read_bytes() == b"already present"
    assert not list(tmp_path.glob(".tensorforge-unpack-*"))


def _output_rule(mode, pattern, *, dims=None, reshape=None):
    options = dict(rank=6, group_size=2, quant_group_size=3, oversample=2,
                   power_iterations=1, seed=13, row_chunk=2, dims=dims, reshape=reshape)
    if mode in ("shared", "shared-int4"):
        return archive.output_rank128(pattern, quantize=mode == "shared-int4", **options)
    return archive.output_quantized_correction(pattern, block_size=3, scale_group_size=5, codebook_size=7,
                                                stages=2, sample_size=40, iterations=2, chunk_size=7, **options)


@pytest.mark.parametrize("mode", ["shared", "shared-int4", "hybrid"])
def test_v3_output_codecs_actual_orientation_bytes_and_reshape(tmp_path, mode):
    rng = torch.Generator().manual_seed(7)
    weights = {
        "dense": torch.randn(9, 4, generator=rng).half(),
        "bank": torch.randn(3, 9, 2, generator=rng).bfloat16(),
        "reshape3": torch.randn(2, 3, 4, 5, generator=rng),
        "reshape2": torch.randn(2, 3, 4, generator=rng),
        "unacknowledged": torch.randn(3, 9, 2, generator=rng),
        "integer": torch.ones(3, 4, dtype=torch.int64),
        "bias": torch.zeros(4),
    }
    source = _write_source(tmp_path / "source.safetensors", weights)
    out = tmp_path / "output_archive"
    manifest = pack(source, out, rules=[_output_rule(mode, "dense|reshape2|unacknowledged|integer|bias"),
                                       _output_rule(mode, "bank", dims=3),
                                       _output_rule(mode, "reshape3", dims=3, reshape=(6, 4, 5))],
                    reshape={"reshape2": (6, 4)})
    assert manifest["version"] == archive.OUTPUT_FORMAT_VERSION == 3
    assert manifest["serialized_bytes"] == manifest["payload_bytes"] + (out / archive.MANIFEST_NAME).stat().st_size
    assert manifest["payload_bytes"] == sum((out / item["path"]).stat().st_size for item in manifest["payloads"])
    assert all(record["oversample"] == 2 and record["power_iterations"] == 1 and record["row_chunk"] == 2
               and record["seed"] == 13 for record in manifest["options"]["rules"])
    entries = {item["name"]: item for item in manifest["tensors"]}
    payloads = {item["id"]: item for item in manifest["payloads"]}
    rep = "output_shared_basis" if mode != "hybrid" else "output_quantized_correction"
    codec_type = archive.OutputSharedBasis if mode != "hybrid" else archive.OutputQuantizedCorrection
    with open_archive(out) as opened:
        assert opened.version == 3
        assert opened.tensor_info("bank").details["actual_ranks"] == [4, 2]
        for name, reason in (("unacknowledged", "requires_explicit_dims3"), ("integer", "nonfloating"), ("bias", "unsupported_dims")):
            assert entries[name]["details"]["raw_reason"] == reason
            torch.testing.assert_close(opened.read_tensor(name), weights[name], rtol=0, atol=0)
        for name in ("dense", "bank", "reshape2", "reshape3"):
            entry = entries[name]
            assert entry["representation"] == rep
            details = entry["details"]
            stored = codec_type.load(out / payloads[entry["payload"]]["path"])
            view = tuple(details["view_shape"])
            factors = stored if mode != "hybrid" else stored.correction
            assert details["orientation"] == "output" and details["stored_nbytes"] == stored.nbytes
            assert tuple(details["actual_ranks"]) == factors.ranks
            assert details["quantize"] == (mode != "shared")
            if mode == "hybrid":
                assert details["base_nbytes"] == stored.base.nbytes
                assert details["correction_nbytes"] == stored.correction.nbytes
                assert details["order"] == "base-first"
            for group, rank in zip(factors.groups, factors.ranks, strict=True):
                assert group.basis.shape == (view[-2], rank)
                assert all(c.shape == (rank, view[-1]) for c in group.coefficients)
            actual = opened.read_tensor(name)
            assert actual.shape == weights[name].shape and actual.dtype == weights[name].dtype
            count = 1 if len(view) == 2 else view[0]
            decoded = torch.stack([stored.expert_weight(idx, actual.dtype) for idx in range(count)])
            torch.testing.assert_close(actual, decoded.reshape(actual.shape), rtol=0, atol=0)
            for idx in range(count):
                x = torch.randn(2, 3, view[-1], generator=rng)
                direct = opened.apply_linear(name, x, expert_idx=idx)
                torch.testing.assert_close(direct, stored.apply(idx, x), rtol=0, atol=0)
                torch.testing.assert_close(direct, F.linear(x, stored.expert_weight(idx)), rtol=2e-5, atol=2e-5)
    restored = tmp_path / "output_reconstructed.safetensors"
    unpack(out, restored)
    with open_archive(out) as opened:
        for name, tensor in load_file(str(restored)).items():
            torch.testing.assert_close(tensor, opened.read_tensor(name), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["shared", "hybrid"])
def test_v3_lazy_selected_apply_and_downgrade_rejected(tmp_path, small_source, monkeypatch, mode):
    out = tmp_path / "archive"
    pack(small_source, out, rules=[_output_rule(mode, "experts", dims=3)])
    codec_type = archive.OutputSharedBasis if mode != "hybrid" else archive.OutputQuantizedCorrection
    calls = []
    actual_load = codec_type.load
    actual_apply = codec_type.apply

    def load(*args, **kwargs):
        calls.append("load")
        return actual_load(*args, **kwargs)

    def apply(self, idx, x):
        calls.append(idx)
        return actual_apply(self, idx, x)

    monkeypatch.setattr(codec_type, "load", load)
    monkeypatch.setattr(codec_type, "apply", apply)
    monkeypatch.setattr(codec_type, "expert_weight", lambda *_: pytest.fail("must use selected expert apply"))
    with open_archive(out) as opened:
        assert not calls
        opened.apply_linear("experts", torch.ones(16), expert_idx=2)
        assert calls == ["load", 2]
    for version in (1, 2):
        bad = shutil.copytree(out, tmp_path / f"downgrade{version}")
        _edit_manifest(bad, lambda manifest: manifest.update(version=version))
        with pytest.raises(ArchiveError, match="representation"):
            open_archive(bad)
    fallback = tmp_path / "fallback"
    result = pack(small_source, fallback, rules=[_output_rule(mode, "experts")])
    assert result["version"] == 3 and all(item["representation"] == "raw" for item in result["tensors"])
    with open_archive(fallback) as opened:
        assert opened.version == 3
    _edit_manifest(fallback, lambda manifest: manifest.update(version=2))
    with pytest.raises(ArchiveError, match="rule representation"):
        open_archive(fallback)


def test_v3_manifest_output_fields_rules_and_lazy_payload_format(tmp_path, small_source):
    out = tmp_path / "v3"
    manifest = pack(small_source, out, rules=[_output_rule("hybrid", "w2")])
    for key, value, match in (("orientation", "input", "orientation"), ("stored_nbytes", 1, "stored bytes"),
                              ("base_nbytes", 1, "component bytes"), ("actual_ranks", [1], "actual_ranks"),
                              ("order", "factor-first", "base-first"), ("unexpected", 1, "details")):
        bad = shutil.copytree(out, tmp_path / f"bad_{key}")
        _edit_manifest(bad, lambda m: next(t for t in m["tensors"] if t["name"] == "w2")["details"].update({key: value}))
        with pytest.raises(ArchiveError, match=match):
            open_archive(bad)
    bad = shutil.copytree(out, tmp_path / "bad_rule")
    _edit_manifest(bad, lambda m: m["options"]["rules"][0].pop("row_chunk"))
    with pytest.raises(ArchiveError, match="rule fields"):
        open_archive(bad)
    bad = shutil.copytree(out, tmp_path / "rule_mismatch")
    _edit_manifest(bad, lambda m: m["options"]["rules"][0].update(group_size=3))
    with pytest.raises(ArchiveError, match="factor settings"):
        open_archive(bad)
    # Replace the actual payload with an input-oriented hybrid. Byte and hash
    # receipts are updated, but the distinct v3 metadata must still fail lazily.
    bad = shutil.copytree(out, tmp_path / "wrong_payload_type")
    logical = next(t for t in manifest["tensors"] if t["name"] == "w2")
    pid = logical["payload"]
    payload = next(p for p in manifest["payloads"] if p["id"] == pid)
    path = bad / payload["path"]
    replacement = archive.fit_quantized_correction(load_file(str(small_source))["w2"], rank=6, group_size=2,
                                                    quant_group_size=3, block_size=3, scale_group_size=5,
                                                    codebook_size=7, stages=2, sample_size=40, iterations=2, chunk_size=7)
    replacement.save(path)

    def repair_receipt(m):
        entry = next(p for p in m["payloads"] if p["id"] == pid)
        m["payload_bytes"] += path.stat().st_size - entry["bytes"]
        entry["bytes"] = path.stat().st_size
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    _edit_manifest(bad, repair_receipt)
    with open_archive(bad) as opened:
        with pytest.raises(ArchiveError, match="invalid output_quantized_correction payload"):
            opened.read_tensor("w2")


def test_v3_cli_and_mixed_legacy_order(tmp_path, small_source, capsys):
    out = tmp_path / "cli"
    assert archive.main([
        "pack", str(small_source), str(out), "--int4", "tied_a", "--output-rank128", "w2",
        "--output-quantized-correction", "experts", "--dims3", "experts", "--rank", "2",
        "--group-size", "2", "--quant-group-size", "3", "--fp16-factors", "--block-size", "3",
        "--scale-group-size", "5", "--codebook-size", "7", "--vq-sample-size", "30", "--vq-iterations", "2",
        "--vq-chunk-size", "7", "--vq-seed", "13", "--output-oversample", "2", "--output-power-iterations", "0",
        "--output-row-chunk", "2",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["serialized_bytes"] == inspect_archive(out)["serialized_bytes"]
    with open_archive(out) as opened:
        assert opened.version == 3
        assert opened.tensor_info("w2").representation == "output_shared_basis"
        assert opened.tensor_info("w2").details["quantize"] is False
        assert opened.tensor_info("experts").representation == "output_quantized_correction"
        assert opened.tensor_info("experts").details["quantize"] is True
        assert opened.tensor_info("tied_a").representation == "packed_int4"
    mixed = pack(small_source, tmp_path / "first_rule", rules=[int4("w2"), archive.output_rank128("w2"),
                                                              vector_codebook("tied_a", codebook_size=4)])
    assert mixed["version"] == 3
    assert next(t["representation"] for t in mixed["tensors"] if t["name"] == "w2") == "packed_int4"


def test_v3_rule_validation_and_fp16_policy():
    for kwargs in ({"oversample": -1}, {"power_iterations": True}, {"row_chunk": 0}, {"seed": 2**64}):
        with pytest.raises(ArchiveError):
            archive.output_rank128("w2", **kwargs)
    with pytest.raises(ArchiveError, match="base-first"):
        archive.Rule("w2", "output_quantized_correction", order="factor-first")
    with pytest.raises(ArchiveError, match="INT4 factors"):
        archive.Rule("w2", "output_quantized_correction", quantize=False)

def test_v3_hash_policy_and_malformed_safetensors_lazy_validation(tmp_path, small_source):
    out = tmp_path / "v3_hash"
    manifest = pack(small_source, out, rules=[_output_rule("shared-int4", "w2")])
    target = next(item for item in manifest["tensors"] if item["name"] == "w2")["payload"]
    modified = shutil.copytree(out, tmp_path / "null_digest")
    _edit_manifest(modified, lambda m: next(p for p in m["payloads"] if p["id"] == target).update(sha256=None))
    with pytest.raises(ArchiveError, match="sha256 field does not match"):
        open_archive(modified)
    metadata = next(p for p in manifest["payloads"] if p["id"] == target)
    path = out / metadata["path"]
    original = path.read_bytes()
    path.write_bytes(b"\xff" * 8 + original[8:])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _edit_manifest(out, lambda m: next(p for p in m["payloads"] if p["id"] == target).update(sha256=digest))
    with open_archive(out) as opened:
        with pytest.raises(ArchiveError, match="invalid output_shared_basis payload"):
            opened.read_tensor("w2")
