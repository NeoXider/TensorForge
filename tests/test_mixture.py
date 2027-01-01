"""Feasibility tests for the nonlinear shared-basis mixture codec."""

import math

import pytest
import torch
import torch.nn.functional as F

from tensorforge.mixture import MixtureBasis, MixtureFitStats, MixtureGroup, fit_mixture_group


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


def _weights(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(81))


def test_training_reduces_measured_weight_objective_and_is_deterministic():
    weights = _weights(4, 4, 9)
    kwargs = dict(basis_rank=2, basis_count=2, group_size=4, quantize=False,
                  steps=32, learning_rate=0.015)
    codec = fit_mixture_group(weights, **kwargs)
    stats = codec.groups[0].stats
    assert stats.best_float_mse < stats.initial_float_mse
    assert stats.encoded_mse <= stats.initial_encoded_mse
    initial = fit_mixture_group(weights, **(kwargs | {"steps": 0}))
    assert stats.initial_float_mse == pytest.approx(initial.groups[0].stats.initial_float_mse)
    assert stats.initial_encoded_mse == pytest.approx(initial.groups[0].stats.encoded_mse)
    # The measured encoded objective represents the actually stored factors.
    decoded = torch.stack([codec.expert_weight(idx) for idx in range(4)])
    scales = codec.groups[0].weight_scales[:, None, None]
    mse = ((weights - decoded) / scales).double().square().mean().item()
    assert stats.encoded_mse == pytest.approx(mse, abs=1e-6)
    repeat = fit_mixture_group(weights, **kwargs)
    torch.testing.assert_close(codec.groups[0].mix_logits, repeat.groups[0].mix_logits)
    for idx in range(4):
        torch.testing.assert_close(codec.expert_weight(idx), repeat.expert_weight(idx), atol=1e-6, rtol=0)


@pytest.mark.parametrize("out,inp", [(4, 7), (7, 4)])
@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("quantize", [False, True])
def test_transpose_and_factorized_execution_equivalence(out, inp, nonlinear, quantize):
    codec = fit_mixture_group(_weights(3, out, inp), basis_rank=2, basis_count=2,
                              group_size=2, steps=2, quantize=quantize, nonlinear=nonlinear,
                              quant_group_size=3)
    assert codec.shape == (3, out, inp)
    assert codec.transposed is (out > inp)
    assert codec.ranks == (2, 2)
    # Explicitly bound private transform by the smaller feature dimension.
    assert codec.groups[0].expert_coefficients[0].shape == (min(out, inp), min(out, inp))
    assert len(codec.groups[1].left_bases) == 1
    x = _weights(2, 3, inp)
    for idx in range(3):
        expected = F.linear(x, codec.expert_weight(idx))
        torch.testing.assert_close(codec.apply(idx, x), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(codec.to("cpu").expert_weight(idx), codec.expert_weight(idx))
    with pytest.raises(IndexError):
        codec.expert_weight(3)


def test_nonlinear_mixture_can_exceed_each_product_rank():
    # One rank-one basis and an identity private transform. Entrywise
    # SiLU is sufficient to create a higher-rank effective matrix.
    a = torch.eye(3).half()
    u = torch.tensor([[1.0], [2.0], [-1.0]], dtype=torch.float16)
    v = torch.tensor([[1.0, 2.0, -1.0, 0.5]], dtype=torch.float16)
    group = MixtureGroup(
        (a,), (u,), (v,), torch.zeros(1, 1, dtype=torch.float16),
        torch.ones(1), MixtureFitStats(0, 0, 0, 0, 0, False),
    )
    linear = MixtureBasis((1, 3, 4), 1, 1, 1, False, False, 4, (group,))
    nonlinear = MixtureBasis((1, 3, 4), 1, 1, 1, False, True, 4, (group,))
    assert int(torch.linalg.matrix_rank(linear.expert_weight(0))) == 1
    assert int(torch.linalg.matrix_rank(nonlinear.expert_weight(0))) > 1
    torch.testing.assert_close(nonlinear.expert_weight(0), F.silu(u.float() @ v.float()))


@pytest.mark.parametrize("quantize", [False, True])
def test_actual_payload_includes_private_matrices_basis_factors_and_mixing(quantize):
    # Three experts, 3x5 matrices, rank two, two bases. Group size 3;
    # mix logits use FP16 and one FP32 normalization scale per expert.
    codec = fit_mixture_group(_weights(3, 3, 5), basis_rank=2, basis_count=2,
                              group_size=3, quantize=quantize, steps=0, quant_group_size=3)

    def bytes_matrix(rows, cols):
        if not quantize:
            return rows * cols * 2
        groups = math.ceil(cols / 3)
        return math.ceil(rows * groups * 3 / 2) + 2 * rows * groups

    expected = (3 * bytes_matrix(3, 3) + 2 * (bytes_matrix(3, 2) + bytes_matrix(2, 5))
                + 3 * 2 * 2 + 3 * 4)
    assert codec.nbytes == expected


@pytest.mark.parametrize("quantize", [False, True])
def test_safe_serialization_matches_original(quantize, tmp_path):
    codec = fit_mixture_group(_weights(3, 8, 4), basis_rank=2, basis_count=2, group_size=2,
                              quantize=quantize, steps=3, quant_group_size=3)
    path = tmp_path / "mixture.safetensors"
    codec.save(path)
    restored = MixtureBasis.load(path)
    assert restored.nbytes == codec.nbytes
    assert restored.shape == codec.shape
    assert restored.transposed
    assert restored.nonlinear
    assert restored.groups[0].stats == codec.groups[0].stats
    x = _weights(3, 4)
    for idx in range(3):
        torch.testing.assert_close(restored.apply(idx, x), codec.apply(idx, x), atol=0, rtol=0)


def test_zero_weights_dense_input_and_clamped_rank():
    codec = fit_mixture_group(torch.zeros(3, 5), basis_rank=10, basis_count=3, group_size=4,
                              steps=2, quant_group_size=3)
    assert codec.shape == (1, 3, 5)
    assert codec.rank == 10 and codec.ranks == (3,)
    assert len(codec.groups[0].left_bases) == 1
    assert codec.groups[0].stats.encoded_mse == 0
    torch.testing.assert_close(codec.expert_weight(0), torch.zeros(3, 5))


def test_direct_apply_does_not_reconstruct_combined_expert(monkeypatch):
    codec = fit_mixture_group(_weights(2, 5, 6), basis_rank=2, steps=0)
    x = _weights(1, 6)
    expected = F.linear(x, codec.expert_weight(1))

    def fail(*args):
        pytest.fail("the combined expert weight was materialized")

    monkeypatch.setattr(MixtureBasis, "expert_weight", fail)
    torch.testing.assert_close(codec.apply(1, x), expected, atol=1e-5, rtol=1e-5)


def test_reject_invalid_settings():
    w = _weights(2, 3, 4)
    for kwargs in ({"basis_rank": 0}, {"basis_count": -1}, {"group_size": 0}, {"steps": -1},
                   {"quant_group_size": 0}, {"nonlinear": 1}, {"ridge": float("nan")}):
        with pytest.raises(ValueError):
            fit_mixture_group(w, **kwargs)
    with pytest.raises(ValueError, match="finite"):
        fit_mixture_group(torch.tensor([[float("inf")]]))
