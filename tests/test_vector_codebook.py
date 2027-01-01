"""CPU checks for deterministic, full-rank residual vector coding."""


import pytest
import torch
import torch.nn.functional as F

from tensorforge import vector_codebook as vc
from tensorforge.codec import _save_safetensors


def _example(stages=1, **kwargs):
    defaults = dict(
        block_size=4, scale_group_size=16, codebook_size=8,
        seed=17, sample_size=1000, iterations=4, chunk_size=19,
    )
    defaults.update(kwargs)
    weights = torch.randn(4, 8, 16, generator=torch.Generator().manual_seed(7))
    return weights, vc.pack_vector_codebook(weights, stages=stages, **defaults)


def test_nonmultiple_geometry_actual_bytes_and_manual_decoder():
    weights = torch.arange(42, dtype=torch.float32).reshape(2, 3, 7) - 20
    weights[1, 0].zero_()
    codec = vc.pack_vector_codebook(
        weights, block_size=4, scale_group_size=3, codebook_size=8,
        stages=2, seed=4, sample_size=12, iterations=3, chunk_size=3,
    )
    assert codec.shape == (2, 3, 7)
    assert codec.codebooks.shape == (2, 8, 4)
    assert codec.codes.shape == (2, 2, 3, 2)
    assert codec.scales.shape == (2, 3, 3)
    assert codec.nbytes == 2 * 8 * 4 * 2 + 2 * 2 * 3 * 2 + 2 * 3 * 3 * 2
    assert codec.scales[0, 0].tolist() == [20., 17., 14.]
    assert codec.scales[1, 0].tolist() == [1., 1., 1.]
    for idx in range(2):
        decoded = torch.zeros(3, 2, 4)
        for stage in range(codec.stages):
            decoded += codec.codebooks[stage][codec.codes[stage, idx].long()].float()
        scale = codec.scales[idx][:, torch.arange(7) // 3].float()
        expected = decoded.reshape(3, 8)[:, :7] * scale
        torch.testing.assert_close(codec.expert_weight(idx), expected, rtol=0, atol=0)
    assert codec.expert_weight(1)[0].count_nonzero().item() == 0


def test_deterministic_sampled_lloyd_and_stored_center_assignment():
    weights, a = _example(stages=2, sample_size=35)
    b = vc.pack_vector_codebook(
        weights, block_size=4, scale_group_size=16, codebook_size=8, stages=2,
        seed=17, sample_size=35, iterations=4, chunk_size=19,
    )
    for name in ("codebooks", "codes", "scales"):
        assert torch.equal(getattr(a, name), getattr(b, name))

    # Explicitly compute the nearest stored FP16 codeword for every stage.
    scales = a.scales.repeat_interleave(16, dim=-1)[..., :weights.shape[-1]]
    residual = (weights / scales.float()).reshape(-1, 4)
    for stage in range(2):
        centers = a.codebooks[stage].float()
        error = (residual[:, None] - centers[None, :]).square().sum(dim=-1)
        chosen = a.codes[stage].flatten().long()
        selected_error = error.gather(-1, chosen[:, None]).squeeze(-1)
        torch.testing.assert_close(selected_error, error.amin(dim=-1), rtol=1e-5, atol=1e-6)
        residual -= centers[chosen]


def test_two_stages_improve_approximation_at_accounted_cost():
    weights, first = _example(stages=1)
    _, second = _example(stages=2)
    assert torch.equal(first.codebooks, second.codebooks[:1])
    assert torch.equal(first.codes, second.codes[:1])
    assert torch.equal(first.scales, second.scales)
    def mse(codec):
        recon = torch.stack([codec.expert_weight(i) for i in range(len(weights))])
        return (weights - recon).square().mean().item()
    assert mse(second) < 0.9 * mse(first)
    assert second.nbytes - first.nbytes == first.codes.numel() + first.codebooks.numel() * 2


def test_apply_tiles_selected_expert_and_matches_varied_shapes(monkeypatch):
    weights, codec = _example(stages=2)
    expected_weight = codec.expert_weight(2)
    monkeypatch.setattr(vc, "_APPLY_TILE_ELEMENTS", 32)  # two output rows per tile
    original = vc.VectorCodebook._decode_rows
    calls = []

    def spy(self, idx, start, stop, dtype):
        calls.append((idx, stop - start))
        return original(self, idx, start, stop, dtype)

    monkeypatch.setattr(vc.VectorCodebook, "_decode_rows", spy)
    monkeypatch.setattr(
        vc.VectorCodebook, "expert_weight",
        lambda *_args, **_kwargs: pytest.fail("apply must not materialize full expert weights"),
    )
    for shape in ((16,), (4, 16), (2, 3, 16), (0, 16)):
        inputs = torch.randn(shape)
        torch.testing.assert_close(codec.apply(2, inputs), F.linear(inputs, expected_weight))
    assert calls and all(idx == 2 and rows <= 2 for idx, rows in calls)
    assert codec.shape == tuple(weights.shape)


def test_single_matrix_and_dtypes_device():
    weights = torch.tensor([[2.0, -3.0, 0.25, 0.2, 1.0], [1.0, 1.0, -1.0, -1.0, 2.0]])
    codec = vc.pack_vector_codebook(weights, block_size=3, scale_group_size=4,
                                    codebook_size=4, sample_size=4, iterations=2)
    assert codec.shape == (1, 2, 5)
    assert codec.to("cpu").nbytes == codec.nbytes
    x = torch.randn(3, 5, dtype=torch.float64)
    assert codec.apply(0, x).dtype == torch.float64
    torch.testing.assert_close(codec.apply(0, x), F.linear(x, codec.expert_weight(0, x.dtype)))
    for idx in (-1, 1, True):
        with pytest.raises(IndexError):
            codec.apply(idx, x)
        with pytest.raises(IndexError):
            codec.expert_weight(idx)
    with pytest.raises(ValueError, match="input"):
        codec.apply(0, torch.ones((3, 4)))
    with pytest.raises(ValueError, match="input"):
        codec.apply(0, torch.ones((3, 5), dtype=torch.int64))
    with pytest.raises(TypeError, match="floating"):
        codec.expert_weight(0, torch.int32)


def test_zero_weights_and_tiny_sample_relative_to_dictionary():
    weights = torch.zeros(1, 1, 3)
    codec = vc.pack_vector_codebook(
        weights, block_size=8, codebook_size=256, scale_group_size=128,
        stages=2, sample_size=1, iterations=1, chunk_size=1,
    )
    assert codec.codebooks.shape == (2, 256, 8)
    assert torch.count_nonzero(codec.codes).item() == 0
    assert torch.count_nonzero(codec.codebooks).item() == 0
    assert codec.scales.item() == 1
    torch.testing.assert_close(codec.expert_weight(0), weights[0], rtol=0, atol=0)
    tiny = vc.pack_vector_codebook(torch.full((2, 3), 1e-9), codebook_size=4, sample_size=2)
    assert torch.isfinite(tiny.expert_weight(0)).all()
    assert (tiny.scales > 0).all()


def test_single_codeword_is_valid_zero_fallback():
    codec = vc.pack_vector_codebook(torch.ones(3, 5), codebook_size=1, stages=2,
                                    sample_size=3, iterations=1)
    assert (codec.codes == 0).all()
    assert torch.count_nonzero(codec.expert_weight(0)).item() == 0


def test_save_load_and_composable_state(tmp_path):
    _, codec = _example(stages=2, block_size=7, scale_group_size=5)
    tensors, metadata = codec.tensor_state()
    assert set(tensors) == {"codebooks", "codes", "scales"}
    assert codec.nbytes == sum(t.numel() * t.element_size() for t in tensors.values())
    composed = vc.VectorCodebook.from_tensor_state(tensors, metadata)
    path = tmp_path / "vector.safetensors"
    codec.save(path)
    loaded = vc.VectorCodebook.load(path)
    assert path.stat().st_size >= codec.nbytes
    assert composed.nbytes == loaded.nbytes == codec.nbytes
    for name in tensors:
        assert torch.equal(tensors[name], loaded.tensor_state()[0][name])
    inputs = torch.randn(4, 16)
    torch.testing.assert_close(composed.apply(2, inputs), loaded.apply(2, inputs), rtol=0, atol=0)


def test_malformed_tensor_state_and_safe_load_are_rejected(tmp_path):
    _, codec = _example()
    data, metadata = codec.tensor_state()

    def modified(name, tensor):
        return {**data, name: tensor}

    bad_codes = data["codes"].clone()
    bad_codes[0, 0, 0, 0] = codec.codebook_size
    with pytest.raises(ValueError, match="outside"):
        vc.VectorCodebook.from_tensor_state(modified("codes", bad_codes), metadata)
    with pytest.raises(ValueError, match="indices"):
        vc.VectorCodebook.from_tensor_state(modified("codes", data["codes"].short()), metadata)
    bad_scales = data["scales"].clone()
    bad_scales[0, 0, 0] = 0
    with pytest.raises(ValueError, match="scales"):
        vc.VectorCodebook.from_tensor_state(modified("scales", bad_scales), metadata)
    bad_scales[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="scales"):
        vc.VectorCodebook.from_tensor_state(modified("scales", bad_scales), metadata)
    centers = data["codebooks"].clone()
    centers[0, 1, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        vc.VectorCodebook.from_tensor_state(modified("codebooks", centers), metadata)
    centers = data["codebooks"].clone()
    centers[0, 0, 0] = 1
    with pytest.raises(ValueError, match="zero"):
        vc.VectorCodebook.from_tensor_state(modified("codebooks", centers), metadata)
    for patch in ({"format": "unknown"}, {"scale_method": "rms"}, {"block_size": 0},
                  {"shape": (4, 1, 9)}, {"unexpected": True}):
        with pytest.raises(ValueError):
            vc.VectorCodebook.from_tensor_state(data, {**metadata, **patch})
    path = tmp_path / "malformed.safetensors"
    _save_safetensors(path, modified("codes", bad_codes), metadata)
    with pytest.raises(ValueError, match="outside"):
        vc.VectorCodebook.load(path)
    with pytest.raises(ValueError, match="state"):
        vc.VectorCodebook.from_tensor_state({"codes": data["codes"]}, metadata)


@pytest.mark.parametrize("kwargs", [
    {"block_size": 0}, {"scale_group_size": -1}, {"codebook_size": 257},
    {"stages": 3}, {"sample_size": 0}, {"iterations": 0}, {"chunk_size": True},
    {"seed": "seed"},
])
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        vc.pack_vector_codebook(torch.ones(3, 6), **kwargs)


def test_bad_weights_and_nonfinite_data_rejected():
    with pytest.raises(ValueError, match="floating 2D"):
        vc.pack_vector_codebook([[1.0, 2.0]])
    with pytest.raises(ValueError, match="floating 2D"):
        vc.pack_vector_codebook(torch.ones(2, 3, 4, 5))
    with pytest.raises(ValueError, match="floating 2D"):
        vc.pack_vector_codebook(torch.ones(2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="positive"):
        vc.pack_vector_codebook(torch.empty(0, 1))
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="nonfinite"):
            vc.pack_vector_codebook(torch.full((3, 4), value))
    with pytest.raises(ValueError, match="scales"):
        vc.pack_vector_codebook(torch.full((2, 4), 1e10))
