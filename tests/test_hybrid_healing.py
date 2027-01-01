from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from tensorforge import hybrid_healing as healing
from tensorforge import vector_codebook as vector
from tensorforge.codec import PackedInt4, factorize_group
from tensorforge.healing import heal_projection
from tensorforge.quantized_correction import QuantizedCorrection, fit_quantized_correction


VECTOR_OPTIONS = dict(block_size=3, scale_group_size=5, codebook_size=8, seed=7,
                      sample_size=64, iterations=2, chunk_size=16)
HYBRID_OPTIONS = dict(VECTOR_OPTIONS, rank=2, group_size=2, quant_group_size=3)


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("dense", [False, True])
def test_initial_vector_exact_bytes_indices_and_selected_row_tiles(monkeypatch, dense, stages):
    # Force multiple reference output-row tiles even in a tiny fixture.
    monkeypatch.setattr(healing, "_APPLY_TILE_ELEMENTS", 12)
    monkeypatch.setattr(vector, "_APPLY_TILE_ELEMENTS", 12)
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn((4, 7) if dense else (3, 4, 7), generator=generator)
    initial = vector.pack_vector_codebook(weights, stages=stages, **VECTOR_OPTIONS)
    model = healing.TrainableVectorCodebook(initial).to("cpu")
    assert model.shape == initial.shape and model.nbytes == initial.nbytes
    assert model.codebook_master.shape == (stages, 7, 3) and model.codebook_master.dtype == torch.float32
    assert model.log_scale_delta.dtype == torch.float32
    exported = model.export()
    assert exported.nbytes == initial.nbytes
    torch.testing.assert_close(exported.codebooks.view(torch.int16), initial.codebooks.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(exported.codes, initial.codes, rtol=0, atol=0)
    torch.testing.assert_close(exported.scales.view(torch.int16), initial.scales.view(torch.int16), rtol=0, atol=0)
    assert torch.count_nonzero(exported.codebooks[:, 0]) == 0
    modules = []
    assert model.apply(lambda module: modules.append(module)) is model and model in modules
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        x = torch.randn(2, 3, 7, generator=generator).to(dtype)
        for idx in range(initial.shape[0]):
            output = model.apply(idx, x)
            assert output.shape == (2, 3, 4) and output.dtype == dtype
            torch.testing.assert_close(output, initial.apply(idx, x), rtol=0, atol=0)
            torch.testing.assert_close(output, exported.apply(idx, x), rtol=0, atol=0)


@pytest.mark.parametrize("order", ["base-first", "factor-first"])
def test_hybrid_gradients_fixed_indices_and_actual_export(tmp_path, order):
    generator = torch.Generator().manual_seed(18)
    weights = torch.randn(3, 4, 7, generator=generator)
    initial = fit_quantized_correction(weights, stages=2, order=order, **HYBRID_OPTIONS)
    model = healing.TrainableQuantizedCorrection(initial)
    assert model.shape == initial.shape and model.order == order and model.nbytes == initial.nbytes
    seen = []
    assert model.apply(lambda m: seen.append(m)) is model
    assert model.base in seen and model.correction in seen
    x = torch.randn(32, 7, generator=generator, requires_grad=True)
    torch.testing.assert_close(model(0, x), initial.apply(0, x), rtol=1e-5, atol=1e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    target = torch.randn(32, 4, generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(0, x), target)
    loss.backward()
    assert model.base.codebook_master.grad.abs().sum() > 0
    assert model.base.log_scale_delta.grad[0].abs().sum() > 0
    assert torch.count_nonzero(model.base.log_scale_delta.grad[1:]) == 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.correction.parameters())
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert model.base.codes.grad is None and not model.base.codes.requires_grad
    assert all(not b.requires_grad and b.grad is None for b in model.base.buffers())
    optimizer.step()
    exported = model.export()
    assert exported.nbytes == initial.nbytes
    torch.testing.assert_close(exported.base.codes, initial.base.codes, rtol=0, atol=0)
    assert torch.count_nonzero(exported.base.codebooks[:, 0]) == 0
    path = tmp_path / "healed.safetensors"
    exported.save(path)
    recovered = QuantizedCorrection.load(path)
    assert recovered.nbytes == initial.nbytes and recovered.order == order
    for dtype in (torch.float32, torch.bfloat16):
        inputs = x.detach().to(dtype)
        for idx in range(3):
            torch.testing.assert_close(model(idx, inputs), recovered.apply(idx, inputs), rtol=0, atol=0)


def test_train_scales_and_factors_flags_freeze_only_requested_components():
    generator = torch.Generator().manual_seed(3)
    weights = torch.randn(2, 4, 7, generator=generator)
    initial = fit_quantized_correction(weights, stages=1, **HYBRID_OPTIONS)
    model = healing.TrainableQuantizedCorrection(initial, train_scales=False, train_factors=False)
    assert model.base.log_scale_delta is None
    assert model.base.codebook_master.requires_grad
    assert all(not p.requires_grad for p in model.correction.parameters())
    before_factors = [p.detach().clone() for p in model.correction.parameters()]
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
    x = torch.randn(16, 7, generator=generator)
    model(0, x).square().mean().backward()
    assert model.base.codebook_master.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.correction.parameters())
    optimizer.step()
    for old, p in zip(before_factors, model.correction.parameters(), strict=True):
        torch.testing.assert_close(p, old, rtol=0, atol=0)
    exported = model.export()
    torch.testing.assert_close(exported.base.scales.view(torch.int16), initial.base.scales.view(torch.int16), rtol=0, atol=0)
    assert exported.nbytes == initial.nbytes


def test_synthetic_teacher_projection_recovery_at_same_payload():
    generator = torch.Generator().manual_seed(36)
    weights = torch.randn(2, 5, 7, generator=generator)
    initial = fit_quantized_correction(weights, rank=1, group_size=2, quant_group_size=3,
                                       block_size=3, scale_group_size=6, codebook_size=4,
                                       sample_size=64, iterations=2, chunk_size=16)
    model = healing.TrainableQuantizedCorrection(initial)
    train = torch.randn(96, 7, generator=generator)
    holdout = torch.randn(96, 7, generator=generator)
    examples = [(idx, train, F.linear(train, w)) for idx, w in enumerate(weights)]

    def heldout_error():
        with torch.no_grad():
            return sum(F.mse_loss(model(idx, holdout), F.linear(holdout, w)).item() for idx, w in enumerate(weights))

    before = heldout_error()
    history = heal_projection(model, examples, steps=50, learning_rate=0.01)
    assert history[-1] < history[0] * 0.9
    assert heldout_error() < before * 0.9
    exported = model.export()
    assert exported.nbytes == initial.nbytes
    torch.testing.assert_close(exported.base.codes, initial.base.codes, rtol=0, atol=0)
    for idx in range(2):
        torch.testing.assert_close(model(idx, holdout), exported.apply(idx, holdout), rtol=0, atol=0)


def test_scale_range_zero_dictionary_and_finite_validation():
    initial = vector.pack_vector_codebook(torch.ones(2, 7), **VECTOR_OPTIONS)
    model = healing.TrainableVectorCodebook(initial)
    with torch.no_grad():
        model.log_scale_delta[..., 0] = 100.0
        model.log_scale_delta[..., 1] = -100.0
        model.codebook_master.fill_(1e9)
    exported = model.export()
    assert torch.isfinite(exported.scales).all() and (exported.scales > 0).all()
    assert exported.scales[..., 0].max() == torch.finfo(torch.float16).max
    assert exported.scales[..., 1].min() == 2 ** -24
    assert exported.codebooks.abs().max() == torch.finfo(torch.float16).max
    zero = vector.pack_vector_codebook(torch.zeros(2, 7), **dict(VECTOR_OPTIONS, codebook_size=1))
    zero_model = healing.TrainableVectorCodebook(zero, train_scales=False)
    assert zero_model.codebook_master.numel() == 0 and not zero_model.codebook_master.requires_grad
    assert zero_model.export().nbytes == zero.nbytes
    torch.testing.assert_close(zero_model(0, torch.ones(3, 7)), torch.zeros(3, 2), rtol=0, atol=0)
    with torch.no_grad():
        model.log_scale_delta[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="log-scale"):
        model.export()
    with torch.no_grad():
        model.log_scale_delta.zero_()
        model.codebook_master[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="dictionary"):
        model(0, torch.ones(7))


def test_invalid_inputs_devices_and_hybrid_factor_format():
    weights = torch.ones(2, 7)
    initial = vector.pack_vector_codebook(weights, **VECTOR_OPTIONS)
    model = healing.TrainableVectorCodebook(initial)
    with pytest.raises(TypeError, match="VectorCodebook"):
        healing.TrainableVectorCodebook(object())
    with pytest.raises(ValueError, match="boolean"):
        healing.TrainableVectorCodebook(initial, train_scales=1)
    with pytest.raises(IndexError, match="expert index"):
        model(1, torch.ones(7))
    for invalid in (torch.ones(7, dtype=torch.int64), torch.ones(6), torch.empty(0, 7), torch.full((7,), float("nan"))):
        with pytest.raises(ValueError, match="input"):
            model(0, invalid)
    with pytest.raises(ValueError, match="device"):
        model(0, torch.empty(7, device="meta"))
    fp16 = factorize_group(weights, rank=2, quantize=False)
    hybrid = QuantizedCorrection(initial, fp16)
    with pytest.raises(ValueError, match="INT4 correction"):
        healing.TrainableQuantizedCorrection(hybrid)


def test_noncanonical_initial_packed_correction_is_rejected():
    weights = torch.ones(2, 2)
    base = vector.pack_vector_codebook(weights, block_size=2, scale_group_size=2, codebook_size=2)
    packed = factorize_group(weights, rank=1, group_size=1, quant_group_size=2)
    # Valid stored INT4 q=[1,2] with scale1; repacking these decoded values
    # would change the first decoded factor element to approximately 1.14.
    noncanonical = PackedInt4(torch.tensor([0xA9], dtype=torch.uint8), torch.ones(1, 1, dtype=torch.float16), (1, 2), 2)
    group = replace(packed.groups[0], basis=noncanonical)
    correction = replace(packed, groups=(group,))
    hybrid = QuantizedCorrection(base, correction)
    with pytest.raises(ValueError, match="not canonical"):
        healing.TrainableQuantizedCorrection(hybrid)
    torch.testing.assert_close(noncanonical.dequantize(), torch.tensor([[1.0, 2.0]]), rtol=0, atol=0)
