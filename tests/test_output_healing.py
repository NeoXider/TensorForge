"""Output-oriented fixed-rate hybrid QAT and ordinary packed export."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensorforge import hybrid_healing as healing
from tensorforge.codec import PackedInt4
from tensorforge.healing import heal_projection
from tensorforge.output_basis import OutputQuantizedCorrection, factorize_group_output_streamed, fit_output_correction_streamed
from tensorforge.row_source import tensor_row_source


SETTINGS = dict(rank=2, group_size=2, block_size=3, scale_group_size=5, quant_group_size=3,
                codebook_size=8, stages=2, sample_size=40, iterations=3, chunk_size=7,
                row_chunk=2, oversample=2, seed=7)


def _hybrid():
    weights = torch.randn(3, 5, 7, generator=torch.Generator().manual_seed(11))
    return fit_output_correction_streamed(tensor_row_source(weights), **SETTINGS)


def test_output_trainable_initial_exact_fp32_bf16_and_module_traversal(tmp_path):
    initial = _hybrid()
    model = healing.TrainableQuantizedCorrection(initial)
    factors = model.correction
    assert isinstance(factors, healing.TrainableOutputSharedBasis)
    assert model.shape == initial.shape and model.order == initial.order and model.nbytes == initial.nbytes
    assert factors.shape == initial.correction.shape and factors.ranks == initial.correction.ranks
    assert factors.nbytes == initial.correction.nbytes
    assert factors.groups[0].basis.shape == (5, 2)
    assert all(c.shape == (2, 7) for c in factors.groups[0].coefficients)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    seen = []
    assert model.apply(seen.append) is model and model.base in seen and factors in seen
    exported = model.export()
    assert isinstance(exported, OutputQuantizedCorrection) and exported.nbytes == initial.nbytes
    torch.testing.assert_close(exported.base.codes, initial.base.codes, rtol=0, atol=0)
    torch.testing.assert_close(exported.base.scales.view(torch.int16), initial.base.scales.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(exported.base.codebooks.view(torch.int16), initial.base.codebooks.view(torch.int16), rtol=0, atol=0)
    path = tmp_path / "output_hybrid.safetensors"
    exported.save(path)
    restored = OutputQuantizedCorrection.load(path)
    rng = torch.Generator().manual_seed(15)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 3, 7, generator=rng).to(dtype)
        for idx in range(initial.shape[0]):
            torch.testing.assert_close(factors(idx, x), initial.correction.apply(idx, x), rtol=0, atol=0)
            actual = model(idx, x)
            assert actual.shape == (2, 3, 5) and actual.dtype == dtype
            torch.testing.assert_close(actual, initial.apply(idx, x), rtol=0, atol=0)
            torch.testing.assert_close(actual, restored.apply(idx, x), rtol=0, atol=0)


def test_output_hybrid_gradients_fixed_indices_and_actual_export(tmp_path):
    initial = _hybrid()
    model = healing.TrainableQuantizedCorrection(initial)
    x = torch.randn(12, 7, generator=torch.Generator().manual_seed(6), requires_grad=True)
    expected = torch.randn(12, 5, generator=torch.Generator().manual_seed(8))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    optimizer.zero_grad(set_to_none=True)
    F.mse_loss(model(0, x), expected).backward()
    base, factors = model.base, model.correction
    group = factors.groups[0]
    for parameter in (base.codebook_master, base.log_scale_delta, group.basis, group.coefficients[0], x):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    assert base.log_scale_delta.grad[0].abs().sum() > 0
    assert not base.log_scale_delta.grad[1:].count_nonzero()
    assert group.coefficients[1].grad is None
    assert all(p.grad is None for p in factors.groups[1].parameters())
    assert base.codes.grad is None and not base.codes.requires_grad
    optimizer.step()
    exported = model.export()
    assert exported.nbytes == initial.nbytes and exported.correction.ranks == initial.correction.ranks
    assert torch.equal(exported.base.codes, initial.base.codes)
    assert not exported.base.codebooks[:, 0].count_nonzero()
    path = tmp_path / "trained_output.safetensors"
    exported.save(path)
    restored = OutputQuantizedCorrection.load(path)
    for dtype in (torch.float32, torch.bfloat16):
        inputs = x.detach().to(dtype)
        for idx in range(initial.shape[0]):
            torch.testing.assert_close(model(idx, inputs), restored.apply(idx, inputs), rtol=0, atol=0)


def test_output_hybrid_frozen_scales_and_factors_flags():
    initial = _hybrid()
    model = healing.TrainableQuantizedCorrection(initial, train_scales=False, train_factors=False)
    assert model.base.log_scale_delta is None
    assert all(not parameter.requires_grad for parameter in model.correction.parameters())
    before = [p.detach().clone() for p in model.correction.parameters()]
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
    model(0, torch.randn(8, 7)).square().mean().backward()
    assert model.base.codebook_master.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.correction.parameters())
    optimizer.step()
    assert all(torch.equal(old, new) for old, new in zip(before, model.correction.parameters(), strict=True))
    exported = model.export()
    assert torch.equal(exported.base.scales.view(torch.int16), initial.base.scales.view(torch.int16))
    assert exported.nbytes == initial.nbytes


def test_output_hybrid_train_projection_improves_same_rate_holdout():
    rng = torch.Generator().manual_seed(36)
    weights = torch.randn(2, 5, 7, generator=rng)
    initial = fit_output_correction_streamed(tensor_row_source(weights), rank=1, group_size=2,
                                             block_size=3, scale_group_size=6, quant_group_size=3,
                                             codebook_size=4, sample_size=32, iterations=2, chunk_size=8,
                                             row_chunk=2, oversample=1, seed=5)
    model = healing.TrainableQuantizedCorrection(initial)
    train, holdout = (torch.randn(96, 7, generator=rng) for _ in range(2))
    examples = [(idx, train, F.linear(train, weight)) for idx, weight in enumerate(weights)]

    def objective():
        with torch.no_grad():
            return sum(float(F.mse_loss(model(idx, holdout), F.linear(holdout, weight)))
                       for idx, weight in enumerate(weights))

    before = objective()
    trace = heal_projection(model, examples, steps=50, learning_rate=0.01)
    assert trace[-1] < trace[0] * 0.9
    assert objective() < before * 0.9
    exported = model.export()
    assert exported.nbytes == initial.nbytes and torch.equal(exported.base.codes, initial.base.codes)
    for idx in range(2):
        torch.testing.assert_close(model(idx, holdout), exported.apply(idx, holdout), rtol=0, atol=0)


def test_noncanonical_output_factors_rejected_and_invalid_inputs():
    source = tensor_row_source(torch.tensor([[1., 2.], [3., 4.]]))
    initial = fit_output_correction_streamed(source, rank=1, block_size=2, scale_group_size=2,
                                             quant_group_size=2, codebook_size=2, oversample=1,
                                             sample_size=4, iterations=2, row_chunk=1)
    # Valid decoded values [1,2], but current packer selects max_abs/7 and
    # would silently change them if accepted as initial master factors.
    noncanonical = PackedInt4(torch.tensor([0xA9], dtype=torch.uint8), torch.ones(1, 1, dtype=torch.float16), (1, 2), 2)
    group = replace(initial.correction.groups[0], coefficients=(noncanonical,))
    bad = replace(initial.correction, groups=(group,))
    with pytest.raises(ValueError, match="not canonical"):
        healing.TrainableOutputSharedBasis(bad)
    with pytest.raises(ValueError, match="not canonical"):
        healing.TrainableQuantizedCorrection(OutputQuantizedCorrection(initial.base, bad))
    actual = healing.TrainableOutputSharedBasis(initial.correction)
    with pytest.raises(IndexError, match="expert index"):
        actual(1, torch.ones(2))
    with pytest.raises(ValueError, match="input"):
        actual(0, torch.ones(3))
    unquantized = factorize_group_output_streamed(source, rank=1, quantize=False, row_chunk=1)
    with pytest.raises(ValueError, match="packed INT4"):
        healing.TrainableOutputSharedBasis(unquantized)
