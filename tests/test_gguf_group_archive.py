"""Synthetic GGUF overlays for matched-rate comparison; no production weights."""
from contextlib import ExitStack
import pytest

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
from benchmarks import benchmark_gguf_group_archive as bench  # noqa: E402
from tensorforge import gguf_model_archive as archive  # noqa: E402
from tensorforge.gguf_source import GGUFSource  # noqa: E402

UP = "blk.3.ffn_up_exps.weight"
DOWN = "blk.3.ffn_down_exps.weight"


def plan(ids=(0, 1), rank=2, block=4, scale=4, stages=1, seed=0):
    return archive.ModelPlan("overlay", tuple(
        archive.GroupPlan(name, ids, orientation, rank=rank, block_size=block, scale_group_size=scale,
                          codebook_size=8, stages=stages, quant_group_size=4, oversample=2, power_iterations=0, seed=seed,
                          sample_size=32, iterations=2, chunk_size=8, row_chunk=2)
        for name, orientation in ((UP, "output"), (DOWN, "input"))))


@pytest.fixture
def source_file(tmp_path):
    path = tmp_path / "fixture.gguf"
    rng = np.random.default_rng(7)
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
def matched(source_file, tmp_path):
    variant_plans = {"baseline": plan(), "small": plan(block=8, scale=8, stages=2)}
    with ExitStack() as stack:
        source = stack.enter_context(GGUFSource(source_file))
        overlays = {}
        for label, variant in variant_plans.items():
            path = tmp_path / label
            archive.pack_gguf_model(source, path, variant)
            overlays[label] = stack.enter_context(archive.GGUFModelArchive(path, source_path=source_file))
        yield source, overlays


class NullMonitor:
    def sample(self, **kwargs):
        pass


def test_actual_stored_pair_metrics_and_exact_sizes(matched, tmp_path, monkeypatch):
    source, overlays = matched
    layer, pairs = bench.matched_overlays(overlays)
    assert layer == 3
    assert pairs["baseline"]["up"][0].stages == 1
    assert pairs["small"]["up"][0].stages == 2
    monkeypatch.setattr(bench.nano, "decode_bank", lambda *_: pytest.fail("full decoded bank forbidden"))
    original_reader = source._raw_rows

    def bounded(info, expert, start, stop):
        assert stop - start <= 2
        return original_reader(info, expert, start, stop)

    monkeypatch.setattr(source, "_raw_rows", bounded)
    # Sampling one projection still verifies all selected experts via archive.apply_linear.
    scratch = tmp_path / "measure"
    scratch.mkdir()
    result = bench.measure_projection(source, "up", pairs, overlays, scratch, NullMonitor(),
                                      row_chunk=2, batches=(1,), warmup=0, repeats=1)
    assert result["expert_ids"] == [0, 1] and result["selected_shape"] == [2, 8, 16]
    variants = result["variants"]
    assert variants["source"]["payload_bytes"] == 2 * 8 * 16 * 4
    assert variants["source"]["weight_relative_sse"] == 0
    assert variants["int4_group64"]["roundtrip_exact"]
    assert variants["int4_group64"]["serialized_bytes"] >= variants["int4_group64"]["payload_bytes"]
    for label in overlays:
        _, receipt = pairs[label]["up"]
        variant = variants[label]
        assert variant["archive_vs_codec_bits_equal"] and variant["archive_parity_experts"] == 2
        assert variant["payload_bytes"] == receipt["payload_bytes"]
        assert variant["serialized_bytes"] == (overlays[label].root / receipt["path"]).stat().st_size
        assert variant["group_plan"]["stages"] == pairs[label]["up"][0].stages
        codec = archive._verify_group(overlays[label].root, receipt, overlays[label].plan, receipt["index"],
                                      overlays[label]._catalog, verify_hash=True)
        rows = source.row_source(UP, (0, 1))
        original = [rows.read_rows(idx, 0, 2) for idx in range(2)]
        assert all(t.shape == (2, 16) for t in original)
        errors = [bench.nano._sse(codec.expert_weight(idx), bench.nano._read_one_expert(rows, idx, 2)) for idx in range(2)]
        assert variant["weight_relative_sse"] == pytest.approx(bench.nano._relative_sse(errors))
        assert variant["projection_relative_sse"] >= 0


@pytest.mark.parametrize("changed", ["rank", "ids", "seed", "source"])
def test_mismatch_rejected(matched, changed, tmp_path):
    source, overlays = matched
    if changed == "source":
        other = tmp_path / "other.gguf"
        other.write_bytes(source.path.read_bytes())
        with pytest.raises(archive.ArchiveError, match="overlay source"):
            archive.GGUFModelArchive(overlays["baseline"].root, source_path=other)
        return
    override = {"rank": plan(rank=3), "ids": plan(ids=(1, 2)), "seed": plan(seed=42)}[changed]
    path = tmp_path / "mismatched"
    archive.pack_gguf_model(source, path, override)
    with archive.GGUFModelArchive(path, source_path=source.path) as wrong:
        with pytest.raises(ValueError, match="overlay source, group geometry, rank"):
            bench.matched_overlays({"baseline": overlays["baseline"], "wrong": wrong})


def test_extrapolation_uses_actual_group_count_and_separate_overhead():
    inventory = {"routed_banks": [{"bank_shape": [512, 4, 8], "projection": "up"}] * 28,
                 "actual_nonrouted_tensor_payload_bytes": 4451637820, "header_alignment_padding_bytes": 19}
    pair = {"source": {"payload_bytes": 100}, "baseline": {"payload_bytes": 50, "serialized_bytes": 60}}
    result = bench.extrapolate({"up": pair, "down": pair}, inventory, 16)
    assert result["paired_routed_group_count"] == 896
    assert result["estimates"]["baseline"] == {"observed_pair_payload_bytes": 100,
                                               "observed_pair_serialized_group_bytes": 120,
                                               "estimated_text_weight_payload_bytes": 4451637820 + 89600}
    assert result["estimates"]["source"]["observed_pair_serialized_group_bytes"] is None
    assert result["original_header_alignment_padding_bytes_separate"] == 19


def test_cli_rejects_partial_and_duplicate_labels(tmp_path, source_file):
    partial = tmp_path / "download.gguf.part"
    partial.write_bytes(b"partial")
    with pytest.raises(SystemExit) as exc:
        bench.main(["--gguf", str(partial), "--archive", "a=first", "--archive", "b=second", "--out", "unused.json"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        bench.main(["--gguf", str(source_file), "--archive", "a=first", "--archive", "a=second", "--out", "unused.json"])
    assert exc.value.code == 2
