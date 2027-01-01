"""Synthetic portable model archives, integrity, resume and selected projections."""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from benchmarks import pack_nano_gguf
from tensorforge import gguf_model_archive as archive
from tensorforge.gguf_source import GGUFTensorInfo, GGUFSource
from tensorforge.indexed_scale_correction import IndexedScaleCorrection
from tensorforge.row_source import tensor_row_source


UP = "blk.3.ffn_up_exps.weight"
DOWN = "blk.3.ffn_down_exps.weight"


def repeat_weights(shape):
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0])
    groups = torch.arange(torch.tensor(shape[:-1]).prod().item() * (shape[-1] // 4)).reshape(*shape[:-1], shape[-1] // 4)
    return (scales[groups % 4].unsqueeze(-1) * torch.tensor([1., -1., 1., 1.])).reshape(shape)


class FixtureSource:
    """Small deterministic raw source with real row/codecs; no optional reader required."""

    def __init__(self, path, values=None):
        self.path = path
        self.architecture = "fixture"
        self.values = values if values is not None else {
            UP: repeat_weights((4, 8, 16)), DOWN: repeat_weights((4, 4, 16)),
            "router.weight": torch.arange(12, dtype=torch.float16).reshape(3, 4),
            "token": torch.arange(7, dtype=torch.int32),
        }
        self.data_offset = 64
        self.infos = []
        with self.path.open("wb") as output:
            output.write(b"fixture-header".ljust(self.data_offset, b"\0"))
            for name, value in self.values.items():
                offset = (output.tell() + 31) // 32 * 32
                output.write(b"\0" * (offset - output.tell()))
                raw = value.numpy().tobytes()
                output.write(raw)
                shape = tuple(value.shape)
                qtype = {torch.float32: "F32", torch.float16: "F16", torch.int32: "I32", torch.int64: "I64"}[value.dtype]
                self.infos.append(GGUFTensorInfo(name, qtype, tuple(reversed(shape)), shape, value.numel(), len(raw),
                                                 offset, shape[-1] * value.element_size(), value.is_floating_point() and value.ndim >= 2))
        self.file_size_bytes = self.path.stat().st_size

    def tensor_infos(self):
        return tuple(self.infos)

    def row_source(self, name, ids):
        return tensor_row_source(self.values[name][list(ids)])

    def selected_payload_bytes(self, name, ids):
        return sum(self.values[name][idx].numel() * self.values[name].element_size() for idx in ids)

    def selected_raw_sha256(self, name, ids, **_):
        digest = hashlib.sha256()
        info = next(info for info in self.infos if info.name == name)
        size = info.row_bytes * info.bank_shape[1]
        with self.path.open("rb") as handle:
            for idx in ids:
                handle.seek(info.data_offset + idx * size)
                digest.update(handle.read(size))
        return digest.hexdigest()


def group(name, ids, orientation):
    return archive.GroupPlan(name, ids, orientation, rank=2, block_size=4, scale_group_size=4,
                             codebook_size=8, quant_group_size=4, oversample=2, power_iterations=0,
                             sample_size=32, iterations=2, chunk_size=8, row_chunk=2)


def plan(mode="full"):
    groups = [group(UP, (0, 1), "output"), group(DOWN, (0, 1), "input")]
    if mode == "full":
        groups += [group(UP, (2, 3), "output"), group(DOWN, (2, 3), "input")]
    return archive.ModelPlan(mode, groups)


def test_full_archive_preserves_exact_header_backbone_and_group_projection(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "model"
    manifest = archive.pack_gguf_model(source, output, plan())
    assert manifest["status"] == "complete" and len(manifest["groups"]) == 4
    assert manifest["source"]["full_sha256"] == hashlib.sha256(source.path.read_bytes()).hexdigest()
    assert (output / archive.HEADER).read_bytes() == source.path.read_bytes()[:source.data_offset]
    raw = (output / archive.BACKBONE).read_bytes()
    end = 0
    with archive.GGUFModelArchive(output) as opened:
        for item in manifest["backbone"]["tensors"]:
            expected = source.values[item["name"]].numpy().tobytes()
            offset = item["offset"]
            assert offset % archive.ALIGNMENT == 0 and raw[end:offset] == bytes(offset - end)
            assert raw[offset:offset + item["bytes"]] == expected
            assert opened.read_raw_tensor(item["name"]) == expected
            assert b"".join(opened.iter_raw_tensor(item["name"], chunk_size=3)) == expected
            assert opened.raw_tensor_sha256(item["name"]) == hashlib.sha256(expected).hexdigest()
            end = offset + item["bytes"]
        assert end == len(raw)
        assert opened.serialized_bytes == sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        with pytest.raises(archive.ArchiveError, match="replaced expert"):
            opened.read_raw_tensor(UP)
        for receipt in manifest["groups"]:
            assert receipt["codec_type"] in ("output_indexed_scale_correction", "indexed_scale_correction")
            codec = IndexedScaleCorrection.load(output / receipt["path"])
            assert codec.nbytes == receipt["payload_bytes"]
            assert receipt["serialized_bytes"] == (output / receipt["path"]).stat().st_size
            x = torch.randn(2, 3, receipt["shape"][-1], generator=torch.Generator().manual_seed(9))
            for local, expert in enumerate(receipt["expert_ids"]):
                torch.testing.assert_close(opened.apply_linear(receipt["tensor_name"], expert, x), codec.apply(local, x), rtol=0, atol=0)
    assert archive.pack_gguf_model(source, output, plan(), resume=True) == manifest


def test_overlay_selected_groups_and_missing_source(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "overlay"
    manifest = archive.pack_gguf_model(source, output, plan("overlay"))
    assert manifest["plan"]["mode"] == "overlay"
    assert manifest["backbone"] is None and manifest["source"]["full_sha256"] is None
    assert not (output / archive.BACKBONE).exists()
    with archive.GGUFModelArchive(output) as opened:
        assert opened.apply_linear(UP, 0, torch.ones(16)).shape == (8,)
        with pytest.raises(archive.ArchiveError, match="matching original"):
            opened.apply_linear(UP, 3, torch.ones(16))
        with pytest.raises(archive.ArchiveError, match="matching original"):
            opened.read_raw_tensor("token")
    with pytest.raises(archive.ArchiveError, match="complete coverage"):
        archive.pack_gguf_model(source, tmp_path / "bad-full", archive.ModelPlan("full", plan("overlay").groups))


def test_interruption_resume_only_fits_uncommitted_groups(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "interrupted"
    calls = []

    def interrupted(rows, group):
        calls.append((group.tensor_name, group.expert_ids))
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption")
        return archive.fit_group(rows, group)

    with pytest.raises(RuntimeError, match="interruption"):
        archive.pack_gguf_model(source, output, plan("overlay"), fitter=interrupted)
    checkpoint = json.loads((output / archive.MANIFEST).read_text())
    assert checkpoint["status"] == "building" and len(checkpoint["groups"]) == 1
    first_hash = checkpoint["groups"][0]["sha256"]
    with pytest.raises(archive.ArchiveError, match="incomplete"):
        archive.GGUFModelArchive(output)
    victim = tmp_path / "outside-group"
    victim.write_bytes(b"external group bytes")
    os.link(victim, output / "groups/g000001.safetensors.part")
    refit = []

    def remaining(rows, group):
        refit.append(group.tensor_name)
        return archive.fit_group(rows, group)

    result = archive.pack_gguf_model(source, output, plan("overlay"), resume=True, fitter=remaining)
    assert refit == [DOWN] and result["groups"][0]["sha256"] == first_hash
    assert victim.read_bytes() == b"external group bytes"
    assert result["status"] == "complete"
    with pytest.raises(archive.ArchiveError, match="new directory"):
        archive.pack_gguf_model(source, output, plan("overlay"))


def test_pending_receipt_recovers_after_rename_before_manifest(tmp_path, monkeypatch):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "pending"
    original = archive._save_manifest
    failed = False

    def interrupted(root, manifest):
        nonlocal failed
        if manifest["groups"] and not failed:
            failed = True
            raise RuntimeError("after rename before manifest")
        original(root, manifest)

    monkeypatch.setattr(archive, "_save_manifest", interrupted)
    with pytest.raises(RuntimeError, match="after rename"):
        archive.pack_gguf_model(source, output, plan("overlay"))
    pending = json.loads((output / archive.PENDING).read_text())
    assert pending["kind"] == "group" and (output / pending["record"]["path"]).is_file()
    victim = tmp_path / "outside-manifest"
    victim.write_bytes(b"external manifest bytes")
    os.link(victim, output / "manifest.json.part")
    monkeypatch.setattr(archive, "_save_manifest", original)
    calls = []

    def fitter(rows, group):
        calls.append(group.tensor_name)
        return archive.fit_group(rows, group)

    result = archive.pack_gguf_model(source, output, plan("overlay"), resume=True, fitter=fitter)
    assert result["groups"][0] == pending["record"] and calls == [DOWN]
    assert victim.read_bytes() == b"external manifest bytes"
    assert not (output / archive.PENDING).exists()


def test_pending_receipt_recovers_verified_temporary_before_rename(tmp_path, monkeypatch):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "pending-temp"
    original = archive.os.rename

    def interrupted(old, new):
        if str(new).endswith("g000000.safetensors"):
            raise RuntimeError("before group rename")
        return original(old, new)

    monkeypatch.setattr(archive.os, "rename", interrupted)
    with pytest.raises(RuntimeError, match="before group rename"):
        archive.pack_gguf_model(source, output, plan("overlay"))
    pending = json.loads((output / archive.PENDING).read_text())
    assert pending["kind"] == "group"
    assert (output / (pending["record"]["path"] + ".part")).is_file()
    assert not (output / pending["record"]["path"]).exists()
    victim = tmp_path / "outside-before-rename"
    victim.write_bytes(b"external before rename bytes")
    os.link(victim, output / "manifest.json.part")
    monkeypatch.setattr(archive.os, "rename", original)
    result = archive.pack_gguf_model(source, output, plan("overlay"), resume=True)
    assert result["groups"][0] == pending["record"]
    assert victim.read_bytes() == b"external before rename bytes"
    assert not (output / archive.PENDING).exists()


def test_empty_initial_staging_resume_only_known_layout(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "empty"
    (output / "groups").mkdir(parents=True)
    victim = tmp_path / "outside-start"
    victim.write_bytes(b"external initial bytes")
    os.link(victim, output / "manifest.json.part")
    result = archive.pack_gguf_model(source, output, plan("overlay"), resume=True)
    assert result["status"] == "complete" and victim.read_bytes() == b"external initial bytes"
    other = tmp_path / "unknown-start"
    (other / "groups").mkdir(parents=True)
    unrelated = other / "keep.txt"
    unrelated.write_bytes(b"user bytes")
    with pytest.raises(archive.ArchiveError, match="initial model archive staging"):
        archive.pack_gguf_model(source, other, plan("overlay"), resume=True)
    assert unrelated.read_bytes() == b"user bytes"


def test_resume_rejects_plan_source_corruption_and_path_tampering(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "archive"
    result = archive.pack_gguf_model(source, output, plan())
    changed = archive.ModelPlan("overlay", plan("overlay").groups)
    with pytest.raises(archive.ArchiveError, match="resume source fingerprint"):
        archive.pack_gguf_model(source, output, changed, resume=True)
    group_path = output / result["groups"][0]["path"]
    actual = group_path.read_bytes()
    changed_byte = bytes((actual[0] ^ 1,)) + actual[1:]
    group_path.write_bytes(changed_byte)
    with archive.GGUFModelArchive(output) as opened:
        with pytest.raises(archive.ArchiveError, match="SHA256"):
            opened.apply_linear(UP, 0, torch.ones(16))
    with pytest.raises(archive.ArchiveError, match="SHA256"):
        archive.pack_gguf_model(source, output, plan(), resume=True)
    group_path.write_bytes(actual)
    manifest = json.loads((output / archive.MANIFEST).read_text())
    manifest["groups"][0]["path"] = "../escape.safetensors"
    archive._save_manifest(output, manifest)
    with pytest.raises(archive.ArchiveError, match="source/plan geometry"):
        archive.GGUFModelArchive(output)
    archive._save_manifest(output, result)
    tensor_offset = source.infos[0].data_offset
    with source.path.open("r+b") as handle:
        handle.seek(tensor_offset)
        value = handle.read(1)
        handle.seek(tensor_offset)
        handle.write(bytes((value[0] ^ 1,)))
    with pytest.raises(archive.ArchiveError, match="resume source fingerprint"):
        archive.pack_gguf_model(source, output, plan(), resume=True)


def test_raw_corruption_overlap_lock_and_fallback(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf", {"matrix": torch.ones(1, 4), "raw": torch.arange(3)})
    groups = archive.ModelPlan("full", (group("matrix", (0,), "input"),))
    output = tmp_path / "fallback"
    result = archive.pack_gguf_model(source, output, groups)
    assert result["groups"][0]["codec_type"] == "quantized_correction"
    with archive._writer_lock(output):
        with pytest.raises(archive.ArchiveError, match="writer is active"):
            with archive._writer_lock(output):
                pytest.fail("second writer acquired lock")
    path = output / archive.BACKBONE
    original = path.read_bytes()
    path.write_bytes(bytes((original[0] ^ 1,)) + original[1:])
    with archive.GGUFModelArchive(output) as opened:
        with pytest.raises(archive.ArchiveError, match="raw backbone tensor SHA256"):
            opened.read_raw_tensor("raw")
    bad = archive.ModelPlan("overlay", (group("matrix", (0,), "input"), group("matrix", (0,), "input")))
    with pytest.raises(archive.ArchiveError, match="overlaps"):
        archive.pack_gguf_model(source, tmp_path / "bad-overlap", bad)


def test_header_and_extra_group_inventory_fail_closed(tmp_path):
    source = FixtureSource(tmp_path / "source.gguf")
    output = tmp_path / "archive"
    archive.pack_gguf_model(source, output, plan("overlay"))
    unknown = output / archive.GROUPS / "untracked.safetensors"
    unknown.write_bytes(b"untracked")
    with pytest.raises(archive.ArchiveError, match="untracked"):
        archive.GGUFModelArchive(output)
    with pytest.raises(archive.ArchiveError, match="untracked"):
        archive.pack_gguf_model(source, output, plan("overlay"), resume=True)
    assert unknown.read_bytes() == b"untracked"
    unknown.unlink()
    path = output / archive.HEADER
    original = path.read_bytes()
    path.write_bytes(bytes((original[0] ^ 1,)) + original[1:])
    with pytest.raises(archive.ArchiveError, match="SHA256"):
        archive.GGUFModelArchive(output)


def test_real_synthetic_gguf_overlay_missing_projection_and_raw_source(tmp_path):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "real.gguf"
    weights = repeat_weights((3, 4, 16)).numpy()
    token = np.arange(7, dtype=np.int16)
    writer = gguf.GGUFWriter(path, "fixture")
    try:
        writer.add_tensor(UP, weights)
        writer.add_tensor("token", token)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    output = tmp_path / "overlay-real"
    with GGUFSource(path) as source:
        result = archive.pack_gguf_model(source, output, archive.ModelPlan("overlay", (group(UP, (0, 1), "output"),)))
        assert result["header"]["bytes"] == source.data_offset
    x = torch.randn(3, 16)
    with archive.GGUFModelArchive(output, source_path=path) as opened:
        torch.testing.assert_close(opened.apply_linear(UP, 2, x), F.linear(x, torch.from_numpy(weights[2])), rtol=0, atol=0)
        assert opened.read_raw_tensor("token") == token.tobytes()
    other = tmp_path / "other.gguf"
    other.write_bytes(path.read_bytes())
    with pytest.raises(archive.ArchiveError, match="overlay source"):
        archive.GGUFModelArchive(output, source_path=other)


def test_real_synthetic_full_gguf_keeps_quantized_nonrouted_packed_bytes(tmp_path):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "real-full.gguf"
    weights = repeat_weights((3, 4, 16)).numpy()
    qtype = gguf.GGMLQuantizationType.IQ3_S
    _, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    raw = np.arange(2 * block_bytes, dtype=np.uint8).reshape(2, block_bytes)
    raw[:, :2] = np.array([1.0], dtype=np.float16).view(np.uint8)
    writer = gguf.GGUFWriter(path, "fixture")
    try:
        writer.add_tensor(UP, weights)
        writer.add_tensor("unrouted.quant", raw, raw_dtype=qtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    output = tmp_path / "full-real"
    with GGUFSource(path) as source:
        archive.pack_gguf_model(source, output, archive.ModelPlan("full", (group(UP, (0, 1), "output"), group(UP, (2,), "output"))))
    with archive.GGUFModelArchive(output, verify_payloads=True) as opened:
        record = opened.manifest["backbone"]["tensors"][0]
        assert record["name"] == "unrouted.quant" and record["quant_type"] == "IQ3_S"
        assert opened.read_raw_tensor("unrouted.quant") == raw.tobytes()


def test_nano_plan_uses_actual_gguf_blocks_and_complete_group_coverage():
    blocks = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]
    infos = [SimpleNamespace(name=f"blk.{layer}.ffn_{projection}_exps.weight", bank_shape=shape, row_supported=True)
             for layer in blocks for projection, shape in pack_nano_gguf.SHAPES.items()]
    source = SimpleNamespace(architecture="nemochonk", tensor_infos=lambda: infos)
    overlay = pack_nano_gguf.nano_plan(source, layer=3, group=1)
    assert overlay.mode == "overlay" and len(overlay.groups) == 2
    assert all(group.expert_ids == tuple(range(16, 32)) for group in overlay.groups)
    assert [group.orientation for group in overlay.groups] == ["output", "input"]
    full = pack_nano_gguf.nano_plan(source, full=True)
    assert full.mode == "full" and len(full.groups) == 28 * 32 * 2
    assert full.groups[-1].expert_ids == tuple(range(496, 512))
    with pytest.raises(ValueError, match="actual GGUF routed block"):
        pack_nano_gguf.nano_plan(source, layer=66, group=0)


def test_nano_plan_extreme_rate_geometry_and_digest():
    blocks = list(range(28))
    infos = [SimpleNamespace(name=f"blk.{layer}.ffn_{projection}_exps.weight", bank_shape=shape, row_supported=True)
             for layer in blocks for projection, shape in pack_nano_gguf.SHAPES.items()]
    source = SimpleNamespace(architecture="nemochonk", tensor_infos=lambda: infos)
    default = pack_nano_gguf.nano_plan(source, layer=3, group=0)
    explicit = pack_nano_gguf.nano_plan(source, layer=3, group=0, rank=128, up_block_size=8, down_block_size=8,
                                         scale_group_size=64, up_stages=1, down_stages=1)
    extreme = pack_nano_gguf.nano_plan(source, layer=3, group=0, rank=128, up_block_size=32, down_block_size=32,
                                        scale_group_size=256)
    assert default.record() == explicit.record() and archive._json_digest(default.record()) == archive._json_digest(explicit.record())
    assert all((item.block_size, item.scale_group_size, item.stages, item.rank) == (32, 256, 1, 128) for item in extreme.groups)
    assert [item.orientation for item in extreme.groups] == ["output", "input"]
    assert archive._json_digest(extreme.record()) != archive._json_digest(default.record())
    mixed = pack_nano_gguf.nano_plan(source, layer=3, group=0, up_block_size=64, down_block_size=32,
                                      scale_group_size=256, up_stages=2, down_stages=1)
    assert [(item.block_size, item.stages) for item in mixed.groups] == [(64, 2), (32, 1)]
    assert archive._json_digest(mixed.record()) != archive._json_digest(extreme.record())
    with pytest.raises(ValueError, match="scale group"):
        pack_nano_gguf.nano_plan(object(), layer=3, group=0, scale_group_size=96)
    with pytest.raises(ValueError, match="VQ stages"):
        pack_nano_gguf.nano_plan(object(), layer=3, group=0, up_stages=3)


def test_nano_cli_rate_options_pass_group_plan_without_model_read(tmp_path, monkeypatch):
    source_path = tmp_path / "fake.gguf"
    source_path.write_bytes(b"not a real model; use stub")
    calls = []
    infos = [SimpleNamespace(name=f"blk.{layer}.ffn_{projection}_exps.weight", bank_shape=shape, row_supported=True)
             for layer in range(28) for projection, shape in pack_nano_gguf.SHAPES.items()]
    source = SimpleNamespace(architecture="nemochonk", tensor_infos=lambda: infos)

    class Context:
        def __enter__(self):
            return source

        def __exit__(self, *_):
            return None

    monkeypatch.setattr(pack_nano_gguf, "GGUFSource", lambda *_: Context())
    monkeypatch.setattr(pack_nano_gguf, "StreamedResourceMonitor", lambda: SimpleNamespace(sample=lambda **_: None, summary=lambda: {}))
    monkeypatch.setattr(pack_nano_gguf.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(pack_nano_gguf.torch, "set_num_interop_threads", lambda *_: None)

    def fake_pack(_source, out, plan, **kwargs):
        calls.append((out, plan, kwargs))
        return {"status": "complete", "groups": [], "totals": {}}

    monkeypatch.setattr(pack_nano_gguf, "pack_gguf_model", fake_pack)
    args = ["--gguf", str(source_path), "--out", str(tmp_path / "out"), "--layer", "3", "--group", "0"]
    assert pack_nano_gguf.main([*args, "--up-block-size", "32", "--down-block-size", "64",
                               "--scale-group-size", "256", "--up-stages", "2", "--down-stages", "1"]) == 0
    _, plan, options = calls[-1]
    assert [(item.block_size, item.scale_group_size, item.stages) for item in plan.groups] == [(32, 256, 2), (64, 256, 1)]
    assert not options["resume"]
    monkeypatch.setattr(pack_nano_gguf, "GGUFSource", lambda *_: pytest.fail("invalid geometry must not open source"))
    with pytest.raises(SystemExit):
        pack_nano_gguf.main([*args, "--scale-group-size", "96"])
    with pytest.raises(SystemExit):
        pack_nano_gguf.main([*args, "--rank", "0"])
