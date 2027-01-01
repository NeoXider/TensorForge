import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tensorforge.codec import SharedBasis, factorize_group, pack_int4
from tensorforge.healing import TrainableSharedBasis, fake_int4, heal_projection


def test_fake_int4_matches_real_codec_and_uses_identity_gradient():
    raw = torch.tensor([[0.0, 0.0, 0.0, 0.33, -0.02], [1.01, -0.03, -0.9, 0.0, 1e-8]], requires_grad=True)
    fake = fake_int4(raw, 3)
    actual = pack_int4(raw, 3).dequantize()
    torch.testing.assert_close(fake, actual, rtol=0, atol=1e-7)
    gradient = torch.arange(raw.numel(), dtype=raw.dtype).reshape_as(raw)
    (fake * gradient).sum().backward()
    torch.testing.assert_close(raw.grad, gradient, rtol=0, atol=0)


@pytest.mark.parametrize("quantized", [True, False])
def test_export_preserves_experts_grouping_bytes_and_projection(tmp_path, quantized):
    weights = torch.randn(5, 2, 7, generator=torch.Generator().manual_seed(7))
    initial = factorize_group(weights, rank=4, group_size=2, quantize=quantized, quant_group_size=3)
    model = TrainableSharedBasis(initial).to("cpu")
    assert model.shape == (5, 2, 7)
    assert all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters())
    visited = []
    assert model.apply(lambda module: visited.append(module)) is model
    assert model in visited
    exported = model.export()
    assert exported.shape == initial.shape
    assert exported.ranks == (4, 4, 2)
    assert exported.rank == initial.rank and exported.group_size == initial.group_size
    assert exported.quantize and exported.nbytes > 0
    expected = sum(
        factor.codes.numel() + factor.scales.numel() * factor.scales.element_size()
        for group in exported.groups for factor in (group.basis, *group.coefficients)
    )
    assert exported.nbytes == expected
    if quantized:
        assert exported.nbytes == initial.nbytes
    path = tmp_path / "healed.safetensors"
    exported.save(path)
    loaded = SharedBasis.load(path)
    x = torch.randn(2, 3, 7, generator=torch.Generator().manual_seed(8))
    for idx in range(5):
        torch.testing.assert_close(model(idx, x), model.apply(idx, x), rtol=0, atol=0)
        torch.testing.assert_close(model(idx, x), loaded.apply(idx, x), rtol=1e-5, atol=1e-6)
    assert isinstance(model, nn.Module)
    assert not torch.equal(exported.expert_weight(0), exported.expert_weight(1))


def test_training_decreases_independent_synthetic_projection_error():
    generator = torch.Generator().manual_seed(22)
    weights = torch.randn(3, 4, 6, generator=generator)
    initial = factorize_group(weights, rank=2, group_size=3, quant_group_size=3)
    model = TrainableSharedBasis(initial)
    train = torch.randn(128, 6, generator=generator) * torch.tensor([3.0, 0.15, 2.0, 0.15, 1.0, 0.15])
    holdout = torch.randn(128, 6, generator=generator) * torch.tensor([3.0, 0.15, 2.0, 0.15, 1.0, 0.15])
    examples = [(idx, train, F.linear(train, w)) for idx, w in enumerate(weights)]

    def heldout_error():
        with torch.no_grad():
            return sum(F.mse_loss(model(idx, holdout), F.linear(holdout, w)).item() for idx, w in enumerate(weights))

    before = heldout_error()
    history = heal_projection(model, examples, steps=80, learning_rate=0.02)
    assert history[-1] < history[0]
    assert heldout_error() < before * 0.9
    exported = model.export()
    assert exported.nbytes == initial.nbytes
    for idx in range(weights.shape[0]):
        torch.testing.assert_close(model(idx, holdout), exported.apply(idx, holdout), rtol=1e-5, atol=1e-6)


def test_finite_empty_and_shape_guards():
    initial = factorize_group(torch.ones(2, 3), rank=1, quant_group_size=3)
    model = TrainableSharedBasis(initial)
    with pytest.raises(ValueError, match="positive"):
        heal_projection(model, [(0, torch.ones(3), torch.ones(2))], steps=0)
    with pytest.raises(ValueError, match="at least one"):
        heal_projection(model, [])
    for x in (torch.empty(0, 3), torch.ones(4), torch.tensor([float("nan"), 1.0, 0.0])):
        with pytest.raises(ValueError, match="input"):
            model(0, x)
    with pytest.raises(IndexError, match="expert index"):
        model(1, torch.ones(3))
    with pytest.raises(ValueError, match="teacher outputs"):
        heal_projection(model, [(0, torch.ones(3), torch.ones(3))])
    with pytest.raises(ValueError, match="teacher outputs"):
        heal_projection(model, [(0, torch.ones(3), torch.tensor([float("inf"), 1.0]))])
    with torch.no_grad():
        model.groups[0].basis[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        model(0, torch.ones(3))
    with pytest.raises(ValueError, match="nonfinite"):
        model.export()
