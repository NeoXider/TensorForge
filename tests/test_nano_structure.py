"""Synthetic exact Gram controls for the offline selected-expert benchmark."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks import benchmark_nano_structure as structure
from tensorforge.mxfp4 import MXFP4Bank, decode_mxfp4


def _bank(values):
    nibbles = torch.tensor(values, dtype=torch.uint8)
    packed = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    scales = torch.full((*nibbles.shape[:-1], nibbles.shape[-1] // 32), 127, dtype=torch.uint8)
    return MXFP4Bank(packed, scales)


def test_streamed_gram_matches_dense_reference_and_bounded_row_chunks(monkeypatch):
    generator = torch.Generator().manual_seed(7)
    packed = torch.randint(0, 256, (3, 5, 32), dtype=torch.uint8, generator=generator)
    scales = torch.randint(120, 132, (3, 5, 2), dtype=torch.uint8, generator=generator)
    bank = MXFP4Bank(packed, scales)
    dense = decode_mxfp4(packed, scales).reshape(3, -1).double()
    target = dense @ dense.T
    invocations = []
    original = structure.decode_mxfp4

    def spy(packed, scales, **kwargs):
        invocations.append(packed.shape)
        return original(packed, scales, **kwargs)

    monkeypatch.setattr(structure, "decode_mxfp4", spy)
    result = structure.expert_axis_structure(bank, row_chunk=2)
    actual = torch.tensor(result["expert_axis_gram_fp64"], dtype=torch.float64)
    torch.testing.assert_close(actual, target, rtol=1e-14, atol=1e-14)
    assert invocations == [(3, 2, 32), (3, 2, 32), (3, 1, 32)]
    assert result["trace_weight_energy"] == pytest.approx(float(dense.square().sum()), rel=1e-14)
    assert result["max_explicit_tile_elements"] == 3 * 2 * 64
    assert result["explicit_workspace_components_bytes"]["flattened_fp64_tile"] == 3 * 2 * 64 * 8
    oracle_mean = dense.mean(dim=0)
    residual = float((dense - oracle_mean).square().sum() / dense.square().sum())
    assert result["shared_mean_anchor_relative_sse"] == pytest.approx(residual, rel=1e-14)
    distances = (dense[:, None] - dense[None, :]).square().sum(-1).sum(-1)
    assert result["best_medoid"]["local_expert_index"] == int(distances.argmin())
    assert result["best_medoid"]["relative_sse"] == pytest.approx(float(distances.min() / dense.square().sum()), rel=1e-14)


def test_identical_experts_have_rank_one_and_zero_anchor_error():
    values = torch.randint(0, 16, (1, 3, 32), generator=torch.Generator().manual_seed(11), dtype=torch.uint8)
    bank = _bank(values.expand(4, -1, -1).tolist())
    report = structure.expert_axis_structure(bank, row_chunk=1)
    assert report["top_r_energy_fraction"] == {"1": pytest.approx(1.), "2": pytest.approx(1.), "4": pytest.approx(1.)}
    assert report["pairwise_cosine"]["defined_pairs"] == 6
    assert report["pairwise_cosine"]["min"] == pytest.approx(1.)
    assert report["shared_mean_anchor_energy_fraction"] == pytest.approx(1.)
    assert report["shared_mean_anchor_relative_sse"] == pytest.approx(0.)
    assert report["best_medoid"]["relative_sse"] == 0.
    assert report["best_medoid"]["local_expert_index"] == 0


def test_orthogonal_expert_energy_cosine_mean_and_medoid():
    values = torch.zeros(4, 1, 32, dtype=torch.uint8)
    for i in range(4):
        values[i, 0, i] = 2  # code 2 = exactly +1 at scale byte 127
    bank = _bank(values.tolist())
    report = structure.expert_axis_structure(bank)
    assert report["trace_weight_energy"] == 4.
    assert report["top_r_energy_fraction"] == {"1": .25, "2": .5, "4": 1.}
    assert report["pairwise_cosine"] == {"total_pairs": 6, "defined_pairs": 6,
                                         "min": 0., "mean": 0., "median": 0., "max": 0.}
    assert report["shared_mean_anchor_energy_fraction"] == .25
    assert report["shared_mean_anchor_relative_sse"] == .75
    assert report["best_medoid"] == {"local_expert_index": 0, "summed_squared_distance": 6., "relative_sse": 1.5}


def test_zero_norm_nullable_metrics_and_single_expert():
    zero = _bank(torch.zeros(3, 2, 32, dtype=torch.uint8).tolist())
    result = structure.expert_axis_structure(zero)
    assert result["trace_weight_energy"] == 0
    assert all(value is None for value in result["top_r_energy_fraction"].values())
    assert result["pairwise_cosine"]["defined_pairs"] == 0 and result["pairwise_cosine"]["mean"] is None
    assert result["shared_mean_anchor_energy_fraction"] is None
    assert result["best_medoid"]["relative_sse"] is None
    mixed = torch.zeros(3, 1, 32, dtype=torch.uint8)
    mixed[0, 0, 0] = 2
    mixed[1, 0, 0] = 10  # negative one; available cosine is -1
    result = structure.expert_axis_structure(_bank(mixed.tolist()))
    assert result["pairwise_cosine"]["defined_pairs"] == 1
    assert result["pairwise_cosine"]["mean"] == -1.
    assert result["shared_mean_anchor_relative_sse"] == 1.
    single = structure.expert_axis_structure(_bank(mixed[:1].tolist()))
    assert single["pairwise_cosine"]["total_pairs"] == 0 and single["pairwise_cosine"]["max"] is None


def test_tile_cap_and_invalid_chunk(monkeypatch):
    bank = _bank(torch.zeros(2, 5, 32, dtype=torch.uint8).tolist())
    monkeypatch.setattr(structure, "MAX_DECODED_TILE_ELEMENTS", 128)
    report = structure.expert_axis_structure(bank, row_chunk=100)
    assert report["effective_row_chunk"] == 2
    assert report["max_explicit_tile_elements"] == 128
    monkeypatch.setattr(structure, "MAX_DECODED_TILE_ELEMENTS", 63)
    with pytest.raises(ValueError, match="one decoded row"):
        structure.expert_axis_structure(bank, 1)
    for value in (0, -1, True):
        with pytest.raises(ValueError, match="row_chunk"):
            structure.expert_axis_structure(bank, value)


def test_cli_offline_loader_context_and_no_overwrite(tmp_path, monkeypatch):
    bank = _bank(torch.ones(2, 3, 32, dtype=torch.uint8).tolist())
    calls = []
    source_manifest = {"model_id": "fixture", "revision": "fixture", "layer": 5, "expert_ids": [8, 2],
                       "packed_payload_bytes": bank.nbytes * 2, "archive": {}, "index": {}, "shards": {}, "tensors": []}

    def local_load(path):
        calls.append(Path(path))
        return bank, bank, source_manifest

    monkeypatch.setattr(structure.source, "load_nano_slice", local_load)
    monkeypatch.setattr(structure.source.urllib.request, "urlopen", lambda *a, **k: pytest.fail("offline only"))
    monkeypatch.setattr(structure.baseline, "free_ram_bytes", lambda: 3 * 2**30)
    monkeypatch.setattr(torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda *_: None)
    monkeypatch.setattr(structure, "ROOT", tmp_path)
    out = tmp_path / "results" / "new.json"
    args = ["--cache-dir", str(tmp_path / "fixture"), "--out", str(out), "--row-chunk", "1"]
    assert structure.main(args) == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert calls == [tmp_path / "fixture"]
    assert manifest["source"]["expert_ids"] == [8, 2]
    assert manifest["banks"]["w1"]["best_medoid"]["original_expert_id"] == 8
    with pytest.raises(SystemExit) as exc:
        structure.main(args)
    assert exc.value.code == 2 and len(calls) == 1
    monkeypatch.setattr(structure.baseline, "free_ram_bytes", lambda: 1 * 2**30)
    with pytest.raises(RuntimeError, match="2 GiB"):
        structure.run(tmp_path / "fixture", 1)
    assert len(calls) == 1
