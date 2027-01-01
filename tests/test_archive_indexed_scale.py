"""V4 exact indexed-scale archives, lazy execution and compatibility checks."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil

import pytest
import torch
from safetensors.torch import save_file

from tensorforge import archive
from tensorforge.codec import _load_safetensors, _save_safetensors
from tensorforge.indexed_scale_codebook import IndexedScaleVectorCodebook
from tensorforge.indexed_scale_correction import IndexedScaleCorrection


OPTIONS = dict(block_size=4, scale_group_size=8, codebook_size=8, stages=1,
               seed=11, sample_size=64, iterations=2, chunk_size=16)


def repeated_weights(dense=False):
    # The original VQ fit encounters repeated exact FP16 group magnitudes.
    shape = (32, 64) if dense else (3, 16, 64)
    groups = torch.arange(torch.tensor(shape[:-1]).prod().item() * 8).reshape(*shape[:-1], 8)
    scales = torch.tensor([.25, .5, 1.0, 2.0])[groups % 4]
    signs = torch.tensor([1., -1., 1., 1., -1., 1., -1., -1.])
    return (scales.unsqueeze(-1) * signs).reshape(shape)


def rule(mode, pattern="weight", *, dense=False, index_scales=True):
    dims = None if dense else 3
    if mode == "vector":
        return archive.vector_codebook(pattern, dims=dims, index_scales=index_scales, **OPTIONS)
    if mode == "input":
        return archive.quantized_correction(pattern, rank=3, group_size=2, quant_group_size=4,
                                            dims=dims, index_scales=index_scales, **OPTIONS)
    return archive.output_quantized_correction(pattern, rank=3, group_size=2, quant_group_size=4,
                                               oversample=2, power_iterations=0, row_chunk=4,
                                               dims=dims, index_scales=index_scales, **OPTIONS)


def edit_manifest(root, mutate):
    path = root / archive.MANIFEST_NAME
    data = json.loads(path.read_bytes())
    mutate(data)
    for _ in range(8):
        content = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")
        size = len(content)
        total = data["payload_bytes"] + size
        if data["manifest_bytes"] == size and data["serialized_bytes"] == total:
            path.write_bytes(content)
            return
        data["manifest_bytes"], data["serialized_bytes"] = size, total
    pytest.fail("manifest size did not converge")


@pytest.mark.parametrize("mode,dense", [("vector", True), ("vector", False), ("input", False), ("output", False)])
def test_v4_exact_fitted_codec_and_lazy_projection(tmp_path, monkeypatch, mode, dense):
    weights = repeated_weights(dense)
    if dense:
        weights = weights.half()
    src = tmp_path / "source.safetensors"
    save_file({"weight": weights}, str(src))
    out = tmp_path / "indexed"
    observed = []
    factory = "pack_indexed_scales" if mode == "vector" else "pack_hybrid_scales"
    real = getattr(archive, factory)

    def record(initial):
        indexed = real(initial)
        observed.append((initial, indexed))
        return indexed

    monkeypatch.setattr(archive, factory, record)
    manifest = archive.pack(src, out, rules=[rule(mode, dense=dense)])
    assert manifest["version"] == archive.INDEXED_SCALE_FORMAT_VERSION == 4
    assert archive.FORMAT_VERSION == 2
    assert manifest["options"]["rules"][0]["index_scales"] is True
    assert len(observed) == 1
    initial, packed = observed[0]
    expected_rep = {"vector": "indexed_scale_vector_codebook", "input": "indexed_scale_correction",
                    "output": "output_indexed_scale_correction"}[mode]
    entry = manifest["tensors"][0]
    assert entry["representation"] == expected_rep
    assert packed.nbytes < initial.nbytes
    base = packed if mode == "vector" else packed.base
    initial_base = initial if mode == "vector" else initial.base
    torch.testing.assert_close(base.codebooks.view(torch.int16), initial_base.codebooks.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(base.codes, initial_base.codes, rtol=0, atol=0)
    for idx in range(initial.shape[0]):
        torch.testing.assert_close(base.selected_scales(idx).view(torch.int16), initial_base.scales[idx].view(torch.int16), rtol=0, atol=0)
    details = entry["details"]
    assert details["stored_nbytes"] == packed.nbytes
    assert details["scale_bits"] == base.scale_bits
    assert details["scale_table_count"] == base.scale_table.numel()
    assert details["scale_table_nbytes"] == base.scale_table.numel() * 2
    assert details["scale_index_nbytes"] == base.scale_codes.numel()
    count = initial_base.scales.numel()
    assert details["scale_index_nbytes"] == (count * base.scale_bits + 7) // 8
    assert details["scale_table_nbytes"] + details["scale_index_nbytes"] < count * 2
    assert manifest["payload_bytes"] == (out / manifest["payloads"][0]["path"]).stat().st_size
    assert manifest["serialized_bytes"] == manifest["payload_bytes"] + (out / archive.MANIFEST_NAME).stat().st_size
    ordinary_file = tmp_path / "ordinary-fitted.safetensors"
    initial.save(ordinary_file)
    assert manifest["payload_bytes"] < ordinary_file.stat().st_size
    if mode != "vector":
        assert details["orientation"] == mode
        assert details["base_nbytes"] + details["correction_nbytes"] == packed.nbytes
        assert packed.correction is initial.correction
        assert details["actual_ranks"] == list(initial.correction.ranks)

    codec_type = IndexedScaleVectorCodebook if mode == "vector" else IndexedScaleCorrection
    loads = []
    real_load = codec_type.load

    def counted_load(*args, **kwargs):
        loads.append(1)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(codec_type, "load", counted_load)
    with archive.open_archive(out) as arc:
        assert not loads
        count = initial.shape[0]
        decoded = torch.stack([initial.expert_weight(idx, weights.dtype) for idx in range(count)]).reshape(weights.shape)
        torch.testing.assert_close(arc.read_tensor("weight"), decoded, rtol=0, atol=0)
        assert len(loads) == 1
        x = torch.randn(2, 3, weights.shape[-1], generator=torch.Generator().manual_seed(10))
        for idx in range(count):
            expected = initial.apply(idx, x)
            with monkeypatch.context() as patched:
                patched.setattr(codec_type, "expert_weight", lambda *_args: pytest.fail("must use selected codec apply"))
                torch.testing.assert_close(arc.apply_linear("weight", x, expert_idx=idx), expected, rtol=0, atol=0)
        assert len(loads) == 1 + count
    assert archive.inspect_archive(out)["serialized_bytes"] == manifest["serialized_bytes"]


@pytest.mark.parametrize("mode", ["vector", "input", "output"])
def test_v4_no_saving_retains_ordinary_representation(tmp_path, mode):
    src = tmp_path / "tiny.safetensors"
    save_file({"weight": torch.ones(1, 4)}, str(src))
    out = tmp_path / "fallback"
    manifest = archive.pack(src, out, rules=[rule(mode, dense=True)])
    expected = {"vector": "vector_codebook", "input": "quantized_correction", "output": "output_quantized_correction"}[mode]
    assert manifest["version"] == 4 and manifest["options"]["rules"][0]["index_scales"] is True
    item = manifest["tensors"][0]
    assert item["representation"] == expected and "scale_bits" not in item["details"]
    with archive.open_archive(out) as arc:
        assert arc.read_tensor("weight").shape == (1, 4)


def test_v4_raw_only_rule_and_rule_validation(tmp_path):
    src = tmp_path / "raw.safetensors"
    save_file({"weight": torch.arange(8)}, str(src))
    out = tmp_path / "raw-indexed"
    manifest = archive.pack(src, out, rules=[rule("vector", dense=True)])
    assert manifest["version"] == 4 and manifest["tensors"][0]["representation"] == "raw"
    assert manifest["tensors"][0]["details"]["raw_reason"] == "nonfloating"
    with archive.open_archive(out) as arc:
        torch.testing.assert_close(arc.read_tensor("weight"), torch.arange(8), rtol=0, atol=0)
    edit_manifest(out, lambda m: m.update(version=2))
    with pytest.raises(archive.ArchiveError, match="version"):
        archive.open_archive(out)
    for representation in ("packed_int4", "shared_basis", "output_shared_basis"):
        with pytest.raises(archive.ArchiveError, match="index_scales"):
            archive.Rule("weight", representation, index_scales=True)
    for representation in archive.INDEXED_SCALE_REPRESENTATIONS:
        with pytest.raises(archive.ArchiveError, match="rule representation"):
            archive.Rule("weight", representation)
    with pytest.raises(archive.ArchiveError, match="boolean"):
        archive.vector_codebook("weight", index_scales=1)


@pytest.fixture
def vector_archive(tmp_path):
    source = tmp_path / "source.safetensors"
    save_file({"weight": repeated_weights(True)}, str(source))
    dest = tmp_path / "good"
    archive.pack(source, dest, rules=[rule("vector", dense=True)])
    return dest


@pytest.mark.parametrize("change", [
    {"scale_bits": 0}, {"scale_table_count": 0}, {"scale_table_nbytes": 1},
    {"scale_index_nbytes": -1}, {"stored_nbytes": 1}, {"block_size": 5}, {"extra": 0},
])
def test_v4_rejects_malformed_indexed_geometry(vector_archive, tmp_path, change):
    bad = tmp_path / "bad"
    shutil.copytree(vector_archive, bad)
    edit_manifest(bad, lambda m: m["tensors"][0]["details"].update(**change))
    with pytest.raises(archive.ArchiveError):
        archive.open_archive(bad)


def test_v4_requires_saving_first_opt_in_and_actual_loaded_geometry(vector_archive, tmp_path):
    no_saving = tmp_path / "no-saving"
    shutil.copytree(vector_archive, no_saving)

    def no_strict_saving(manifest):
        details = manifest["tensors"][0]["details"]
        groups = 32 * ((64 + details["scale_group_size"] - 1) // details["scale_group_size"])
        bits = (groups - 1).bit_length()
        details.update(scale_table_count=groups, scale_bits=bits, scale_table_nbytes=2 * groups,
                       scale_index_nbytes=(groups * bits + 7) // 8)

    edit_manifest(no_saving, no_strict_saving)
    with pytest.raises(archive.ArchiveError, match="strict scale storage saving"):
        archive.open_archive(no_saving)
    wrong_rule = tmp_path / "wrong-rule"
    shutil.copytree(vector_archive, wrong_rule)

    def first_match(manifest):
        records = manifest["options"]["rules"]
        records.insert(0, {**records[0], "index_scales": False})

    edit_manifest(wrong_rule, first_match)
    with pytest.raises(archive.ArchiveError, match="first matching opt-in"):
        archive.open_archive(wrong_rule)
    mismatch = tmp_path / "mismatch"
    shutil.copytree(vector_archive, mismatch)
    edit_manifest(mismatch, lambda m: m["tensors"][0]["details"].update(view_shape=[64, 32]))
    with archive.open_archive(mismatch) as arc:
        with pytest.raises(archive.ArchiveError, match="vector payload does not match manifest"):
            arc.read_tensor("weight")
        with pytest.raises(archive.ArchiveError, match="vector payload does not match manifest"):
            arc.apply_linear("weight", torch.ones(32))
    invalid_rank = tmp_path / "invalid-rank"
    shutil.copytree(vector_archive, invalid_rank)
    edit_manifest(invalid_rank, lambda m: m["tensors"][0].update(shape=[2048]))
    with pytest.raises(archive.ArchiveError, match="original rank"):
        archive.open_archive(invalid_rank)


def test_v4_indexed_hybrid_manifest_orientation_and_nested_payload_rejected(tmp_path):
    src = tmp_path / "source.safetensors"
    save_file({"weight": repeated_weights()}, str(src))
    out = tmp_path / "output"
    archive.pack(src, out, rules=[rule("output")])
    wrong_orientation = tmp_path / "orientation"
    shutil.copytree(out, wrong_orientation)
    edit_manifest(wrong_orientation, lambda m: m["tensors"][0]["details"].update(orientation="input"))
    with pytest.raises(archive.ArchiveError, match="orientation"):
        archive.open_archive(wrong_orientation)
    downgraded = tmp_path / "downgraded"
    shutil.copytree(out, downgraded)
    edit_manifest(downgraded, lambda m: m.update(version=3))
    with pytest.raises(archive.ArchiveError, match="version"):
        archive.open_archive(downgraded)
    manifest = json.loads((out / archive.MANIFEST_NAME).read_bytes())
    payload = out / manifest["payloads"][0]["path"]
    tensors, metadata = _load_safetensors(payload)
    metadata["orientation"] = "input"  # nested factors remain output class.
    bad_payload = tmp_path / "malformed.safetensors"
    _save_safetensors(bad_payload, tensors, metadata)
    del tensors
    gc.collect()
    bad_payload.replace(payload)

    def rehash(data):
        size = payload.stat().st_size
        data["payloads"][0].update(bytes=size, sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
        data["payload_bytes"] = size

    edit_manifest(out, rehash)
    with archive.open_archive(out) as arc:
        with pytest.raises(archive.ArchiveError, match="invalid output_indexed_scale_correction payload"):
            arc.read_tensor("weight")


def test_index_scales_cli_mixed_and_original_default_versions(tmp_path, capsys):
    src = tmp_path / "source.safetensors"
    save_file({"dense": repeated_weights(True), "bank": repeated_weights(), "raw": torch.zeros(2)}, str(src))
    out = tmp_path / "cli"
    assert archive.main(["pack", str(src), str(out), "--vector-codebook", "dense", "--output-quantized-correction", "bank",
                         "--dims3", "bank", "--index-scales", "--block-size", "4", "--scale-group-size", "8", "--codebook-size", "8",
                         "--rank", "3", "--group-size", "2", "--quant-group-size", "4", "--vq-sample-size", "64",
                         "--vq-iterations", "2", "--vq-chunk-size", "16", "--output-row-chunk", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["serialized_bytes"] == archive.inspect_archive(out)["serialized_bytes"]
    with archive.open_archive(out) as arc:
        assert arc.version == 4
        assert arc.tensor_info("dense").representation == "indexed_scale_vector_codebook"
        assert arc.tensor_info("bank").representation == "output_indexed_scale_correction"
        assert arc.tensor_info("raw").representation == "raw"
    old = archive.pack(src, tmp_path / "legacy", rules=[rule("vector", "dense", dense=True, index_scales=False)])
    assert old["version"] == 2 and "index_scales" not in old["options"]["rules"][0]
    with pytest.raises(SystemExit):
        archive.main(["pack", str(src), str(tmp_path / "invalid"), "--int4", "dense", "--index-scales"])


@pytest.mark.parametrize("mode", ["vector", "input"])
def test_v4_ordinary_no_saving_payload_requires_first_matching_rule(tmp_path, mode):
    source = tmp_path / "tiny.safetensors"
    save_file({"weight": torch.ones(1, 4)}, str(source))
    original = tmp_path / "fallback"
    manifest = archive.pack(source, original, rules=[rule(mode, dense=True)])
    expected = "vector_codebook" if mode == "vector" else "quantized_correction"
    assert manifest["version"] == 4 and manifest["tensors"][0]["representation"] == expected
    with archive.open_archive(original) as opened:
        restored = opened.read_tensor("weight")
        assert restored.shape == (1, 4) and torch.isfinite(restored).all()

    wrong = tmp_path / "wrong-first-representation"
    shutil.copytree(original, wrong)

    def wrong_first(data):
        records = data["options"]["rules"]
        candidate = dict(records[0])
        if mode == "vector":
            candidate.update(representation="quantized_correction", order="base-first")
        else:
            candidate["representation"] = "vector_codebook"
            candidate.pop("order")
        records.insert(0, candidate)

    edit_manifest(wrong, wrong_first)
    with pytest.raises(archive.ArchiveError, match="first archive rule"):
        archive.open_archive(wrong)

    wrong_settings = tmp_path / "wrong-first-settings"
    shutil.copytree(original, wrong_settings)
    edit_manifest(wrong_settings, lambda data: data["options"]["rules"].insert(
        0, {**data["options"]["rules"][0], "block_size": 8, "index_scales": False},
    ))
    with pytest.raises(archive.ArchiveError, match="vector settings"):
        archive.open_archive(wrong_settings)


@pytest.mark.parametrize("change,error", [
    ({"scale_group_size": 16}, "vector settings"),
    ({"codebook_size": 16}, "vector settings"),
    ({"stages": 2}, "vector settings"),
    ({"dims": 3}, "view dimensions"),
    ({"reshape": [1, 1, 4]}, "view reshape"),
    ({"rank": 4}, "factor settings"),
    ({"group_size": 3}, "factor settings"),
    ({"quant_group_size": 8}, "factor settings"),
    ({"order": "factor-first"}, "factor settings"),
])
def test_v4_ordinary_hybrid_fallback_rule_geometry_must_match(tmp_path, change, error):
    source = tmp_path / "tiny.safetensors"
    save_file({"weight": torch.ones(1, 4)}, str(source))
    out = tmp_path / "fallback"
    manifest = archive.pack(source, out, rules=[rule("input", dense=True)])
    assert manifest["tensors"][0]["representation"] == "quantized_correction"
    edit_manifest(out, lambda data: data["options"]["rules"][0].update(change))
    with pytest.raises(archive.ArchiveError, match=error):
        archive.open_archive(out)


@pytest.mark.parametrize("ordinary_mode", ["vector", "input"])
def test_v4_mixed_ordinary_rule_valid_without_index_opt_in_and_rule_binding(tmp_path, ordinary_mode):
    source = tmp_path / "mixed.safetensors"
    save_file({"plain": torch.ones(1, 4), "opt": torch.ones(1, 4), "raw": torch.arange(4)}, str(source))
    out = tmp_path / "mixed"
    manifest = archive.pack(source, out, rules=[rule(ordinary_mode, pattern="plain", dense=True, index_scales=False),
                                              rule("vector", pattern="opt", dense=True, index_scales=True)])
    assert manifest["version"] == 4
    assert manifest["options"]["rules"][0]["index_scales"] is False
    expected = "vector_codebook" if ordinary_mode == "vector" else "quantized_correction"
    with archive.open_archive(out) as opened:
        assert opened.tensor_info("plain").representation == expected
        assert opened.tensor_info("opt").representation == "vector_codebook"
        assert opened.tensor_info("raw").representation == "raw"
        assert opened.read_tensor("plain").shape == (1, 4)
    edit_manifest(out, lambda data: data["options"]["rules"][0].update(pattern="unmatched"))
    with pytest.raises(archive.ArchiveError, match="first archive rule"):
        archive.open_archive(out)
