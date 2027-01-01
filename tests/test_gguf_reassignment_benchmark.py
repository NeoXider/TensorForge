"""Synthetic saved GGUF overlay reassignment; no real model access."""
from dataclasses import replace

import pytest
import torch

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
from benchmarks import benchmark_gguf_reassignment as bench  # noqa: E402
from tensorforge import gguf_model_archive as archive  # noqa: E402
from tensorforge.gguf_source import GGUFSource  # noqa: E402

UP = "blk.3.ffn_up_exps.weight"
DOWN = "blk.3.ffn_down_exps.weight"


class Monitor:
    def sample(self, **kwargs):
        pass


@pytest.fixture
def source_file(tmp_path):
    path = tmp_path / "fixture.gguf"
    rng = np.random.default_rng(17)
    writer = gguf.GGUFWriter(path, "nemochonk")
    try:
        writer.add_tensor(UP, rng.normal(size=(3, 8, 16)).astype(np.float32))
        writer.add_tensor(DOWN, rng.normal(size=(3, 16, 8)).astype(np.float32))
        writer.add_tensor("router.weight", np.ones((3, 4), dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return path


@pytest.fixture
def overlay(source_file, tmp_path):
    plan = archive.ModelPlan("overlay", tuple(
        archive.GroupPlan(name, (0, 1), orientation, rank=2, block_size=4, scale_group_size=8,
                          codebook_size=8, stages=2, quant_group_size=4, oversample=2, power_iterations=0,
                          sample_size=32, iterations=2, chunk_size=8, row_chunk=2)
        for name, orientation in ((UP, "output"), (DOWN, "input"))))

    def fitter(rows, group):
        codec = archive.fit_group(rows, group)
        # Preserve the genuine fitted state and intentionally choose poor labels.
        return replace(codec, base=replace(codec.base, codes=torch.zeros_like(codec.base.codes)))

    output = tmp_path / "overlay"
    with GGUFSource(source_file) as source:
        archive.pack_gguf_model(source, output, plan, fitter=fitter)
    return output


@pytest.mark.parametrize("projection,refit_rounds", [("up", 0), ("down", 0), ("up", 2), ("down", 1)])
def test_actual_saved_codec_reassignment_at_identical_file_size(source_file, overlay, projection, refit_rounds,
                                                               tmp_path, monkeypatch):
    source_hash = bench.nano._file_sha256(source_file)
    archive_hashes = {path.relative_to(overlay).as_posix(): bench.nano._file_sha256(path) for path in overlay.rglob("*") if path.is_file()}
    scratch, refined = tmp_path / "scratch", tmp_path / "refined"
    scratch.mkdir()
    refined.mkdir()
    with GGUFSource(source_file) as source, archive.GGUFModelArchive(overlay, source_path=source_file) as opened:
        layer, pair = bench.group_bench.pair_receipts(opened)
        assert layer == 3
        group, receipt = pair[projection]
        original_read = source._raw_rows

        def bounded(info, expert, start, stop):
            assert stop - start <= 2
            return original_read(info, expert, start, stop)

        monkeypatch.setattr(source, "_raw_rows", bounded)
        result = bench.measure_projection(source, opened, group, receipt, projection, scratch, Monitor(), row_chunk=2,
                                          assignment_chunk=3, sweeps=2, refit_rounds=refit_rounds, refined_dir=refined)
        assert result["source_sha256"] == receipt["source_sha256"]
        assert result["archive_expert_mapping_verified"] and result["roundtrip_tensor_bits_equal"]
        assert result["payload_bytes_before"] == result["payload_bytes_after"] == receipt["payload_bytes"]
        assert result["serialized_bytes_before"] == result["serialized_bytes_after"] == receipt["serialized_bytes"]
        assert result["reassignment"]["accepted"]
        assert result["reassignment"]["after_sse"] < result["reassignment"]["before_sse"]
        assert result["projection_proof"]["updated_vs_reloaded_projection_bits_equal"]
        assert result["projection_proof"]["after_projection_relative_sse"] >= 0
        assert result["projection_proof"]["experts"] == 2
        assert all(result["frozen_proof"]["frozen_base_objects"].values())
        assert result["frozen_proof"]["correction_object_identical"]
        assert result["frozen_proof"]["updated_code_indices_sha256"] != result["frozen_proof"]["original_code_indices_sha256"]
        if refit_rounds:
            phases = result["phases"]
            assert [phase["phase"] for phase in phases] == ["original", *["reassign", "refit"] * refit_rounds]
            previous_sse = result["reassignment"]["before_sse"]
            for phase in phases:
                assert phase["payload_bytes"] == receipt["payload_bytes"]
                assert phase["serialized_bytes"] == receipt["serialized_bytes"]
                assert phase["projection_relative_sse"] >= 0
                if "proof" in phase:
                    assert phase["proof"]["before_sse"] == pytest.approx(previous_sse)
                    assert phase["proof"]["after_sse"] <= phase["proof"]["before_sse"]
                    previous_sse = phase["proof"]["after_sse"]
            assert result["final_weight_sse"] == previous_sse
            assert result["final_weight_relative_sse"] == phases[-1]["proof"]["after_relative_sse"]
            assert result["final_weight_sse"] <= result["reassignment"]["after_sse"]
        else:
            assert "phases" not in result
    assert bench.nano._file_sha256(source_file) == source_hash
    assert {path.relative_to(overlay).as_posix(): bench.nano._file_sha256(path) for path in overlay.rglob("*") if path.is_file()} == archive_hashes
    assert bench.nano._file_sha256(refined / result["standalone_refined_file"]) == result["updated_codec_sha256"]


def test_refined_directory_must_be_new_and_outside_existing_overlay(tmp_path, monkeypatch):
    project = tmp_path / "project"
    temp = project / "temp"
    overlay = temp / "overlay"
    overlay.mkdir(parents=True)
    source = tmp_path / "source.gguf"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(bench, "ROOT", project.resolve())
    assert bench.validate_refined_dir(temp / "refined", overlay, source) == (temp / "refined").resolve()
    for path in (overlay, overlay / "untracked", temp, tmp_path / "external"):
        with pytest.raises(ValueError, match="new, separate directory"):
            bench.validate_refined_dir(path, overlay, source)


def test_cli_rejects_partial_and_unbounded_chunks(source_file, overlay, tmp_path):
    partial = tmp_path / "source.gguf.part"
    partial.write_bytes(b"partial")
    for source, options in ((partial, []), (source_file, ["--row-chunk", "129"]),
                            (source_file, ["--assignment-chunk", "4097"]), (source_file, ["--sweeps", "0"]),
                            (source_file, ["--refit-rounds", "-1"])):
        with pytest.raises(SystemExit) as exc:
            bench.main(["--gguf", str(source), "--archive", str(overlay), "--out", "unused.json", *options])
        assert exc.value.code == 2
