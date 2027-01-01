"""Output-oriented streamed factors and hybrid format controls."""

import math

import pytest
import torch
import torch.nn.functional as F

from tensorforge import factorize_group
from tensorforge.codec import BasisGroup, PackedInt4
from tensorforge.output_basis import OutputQuantizedCorrection, OutputSharedBasis, factorize_group_output_streamed
from tensorforge.output_basis import fit_output_correction_streamed
from tensorforge.row_source import RowSource, tensor_row_source
from tensorforge.streamed_codebook import pack_vector_codebook_streamed


def _relative_sse(weights, codec):
    actual = torch.stack([codec.expert_weight(i) for i in range(len(weights))])
    return float((actual - weights).double().square().sum() / weights.double().square().sum())


def _packed_bytes(rows, cols, group):
    groups = math.ceil(cols / group)
    return math.ceil(rows * groups * group / 2) + 2 * rows * groups


def test_known_low_rank_tall_streamed_sketch_no_full_covariance(monkeypatch):
    rng = torch.Generator().manual_seed(7)
    u = torch.randn(61, 5, generator=rng)
    weights = u @ torch.randn(4, 5, 13, generator=rng)
    calls = []

    def reader(expert, begin, end):
        calls.append((expert, begin, end))
        assert end - begin <= 4
        return weights[expert, begin:end]

    source = RowSource(tuple(weights.shape), "cpu", reader)
    actual_eigh = torch.linalg.eigh
    actual_qr = torch.linalg.qr
    shapes = []

    def eigh_spy(value, *args, **kwargs):
        shapes.append(tuple(value.shape))
        assert value.shape == (8, 8)
        return actual_eigh(value, *args, **kwargs)

    def qr_spy(value, *args, **kwargs):
        assert value.shape == (61, 8)
        return actual_qr(value, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", eigh_spy)
    monkeypatch.setattr(torch.linalg, "qr", qr_spy)
    result = factorize_group_output_streamed(source, rank=5, group_size=4, quantize=False,
                                             oversample=3, power_iterations=1, seed=3, row_chunk=4)
    assert shapes == [(8, 8)] and calls
    assert result.ranks == (5,)
    assert result.groups[0].basis.shape == (61, 5)
    assert all(value.shape == (5, 13) for value in result.groups[0].coefficients)
    assert _relative_sse(weights, result) < 1e-6
    assert result.nbytes == (61 * 5 + 4 * 5 * 13) * 2


@pytest.mark.parametrize("quantize", [True, False])
def test_exact_payload_deterministic_direct_and_roundtrip(tmp_path, quantize):
    rng = torch.Generator().manual_seed(12)
    weights = torch.randn(4, 37, 9, generator=rng)
    source = tensor_row_source(weights)
    settings = dict(rank=6, group_size=4, quantize=quantize, quant_group_size=4, oversample=4,
                    power_iterations=2, seed=5, row_chunk=7)
    result = factorize_group_output_streamed(source, **settings)
    repeated = factorize_group_output_streamed(source, **settings)
    assert result.shape == tuple(weights.shape) and result.ranks == (6,)
    basis = result.groups[0].basis
    assert tuple(basis.shape) == (37, 6)
    assert all(tuple(c.shape) == (6, 9) for c in result.groups[0].coefficients)
    expected = (_packed_bytes(37, 6, 4) + 4 * _packed_bytes(6, 9, 4) if quantize
                else (37 * 6 + 4 * 6 * 9) * 2)
    assert result.nbytes == expected
    input_side = factorize_group(weights, rank=6, group_size=4, quantize=quantize, quant_group_size=4)
    assert result.nbytes < input_side.nbytes
    a, metadata = result.tensor_state()
    b, repeated_metadata = repeated.tensor_state()
    assert metadata == repeated_metadata and set(a) == set(b) and all(torch.equal(value, b[key]) for key, value in a.items())
    path = tmp_path / "output.safetensors"
    result.save(path)
    loaded = OutputSharedBasis.load(path)
    assert loaded.nbytes == result.nbytes and loaded.ranks == result.ranks
    x = torch.randn(2, 3, 9, generator=rng)
    for i in range(4):
        torch.testing.assert_close(result.apply(i, x), F.linear(x, result.expert_weight(i)), rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(loaded.apply(i, x), result.apply(i, x), rtol=0, atol=0)


def test_full_width_dense_and_partial_group_rank_clamp():
    rng = torch.Generator().manual_seed(2)
    dense = torch.randn(5, 9, generator=rng)
    full = factorize_group_output_streamed(tensor_row_source(dense), rank=128, quantize=False, row_chunk=2)
    assert full.shape == (1, 5, 9) and full.ranks == (5,)
    torch.testing.assert_close(full.expert_weight(0), dense, rtol=5e-4, atol=1e-3)
    weights = torch.randn(3, 25, 3, generator=rng)
    partial = factorize_group_output_streamed(tensor_row_source(weights), rank=8, group_size=2,
                                              quantize=False, row_chunk=3, oversample=4)
    assert partial.ranks == (6, 3)
    assert _relative_sse(weights, partial) < 1e-6
    zeros = factorize_group_output_streamed(tensor_row_source(torch.zeros(3, 23, 7)), rank=5,
                                            group_size=2, row_chunk=4, oversample=1)
    assert not zeros.expert_weight(2).any()


def test_output_correction_stored_orientation_same_base_and_streamed_residual(tmp_path):
    rng = torch.Generator().manual_seed(17)
    weights = torch.randn(3, 15, 11, generator=rng)
    calls = []

    def reader(expert, start, stop):
        calls.append((expert, start, stop))
        assert stop - start <= 2
        return weights[expert, start:stop]

    source = RowSource(tuple(weights.shape), "cpu", reader)
    options = dict(block_size=4, scale_group_size=5, codebook_size=9, stages=2, seed=10,
                   iterations=3, sample_size=40, chunk_size=9, row_chunk=2)
    base = pack_vector_codebook_streamed(source, **options)
    hybrid = fit_output_correction_streamed(source, rank=3, group_size=2, quant_group_size=4,
                                            oversample=2, **options)
    assert calls and all(stop - start <= 2 for _, start, stop in calls)
    assert hybrid.shape == tuple(weights.shape) and hybrid.order == "base-first"
    assert hybrid.nbytes == hybrid.base.nbytes + hybrid.correction.nbytes
    assert torch.equal(hybrid.base.codes, base.codes) and torch.equal(hybrid.base.codebooks, base.codebooks)
    for group in hybrid.correction.groups:
        assert isinstance(group.basis, PackedInt4) and group.basis.shape == (15, 3)
        assert all(isinstance(c, PackedInt4) and c.shape == (3, 11) for c in group.coefficients)
    path = tmp_path / "hybrid.safetensors"
    hybrid.save(path)
    loaded = OutputQuantizedCorrection.load(path)
    assert loaded.nbytes == hybrid.nbytes and loaded.correction.ranks == (3, 3)
    x = torch.randn(2, 11, generator=rng)
    for expert in range(3):
        torch.testing.assert_close(hybrid.apply(expert, x), F.linear(x, hybrid.expert_weight(expert)),
                                   atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(loaded.apply(expert, x), hybrid.apply(expert, x), rtol=0, atol=0)


def test_invalid_parameters_or_malformed_storage():
    source = tensor_row_source(torch.ones(2, 9, 5))
    for kwargs in ({"rank": 0}, {"group_size": True}, {"row_chunk": 0}, {"oversample": -1},
                   {"power_iterations": True}, {"seed": 2**64}, {"quantize": 1}, {"quant_group_size": 0}):
        with pytest.raises(ValueError):
            factorize_group_output_streamed(source, **kwargs)
    with pytest.raises(ValueError, match="CPU RowSource"):
        factorize_group_output_streamed(RowSource((2, 9, 5), "meta", lambda *_: None))
    result = factorize_group_output_streamed(source, rank=2, quantize=False, oversample=1)
    with pytest.raises(IndexError):
        result.apply(2, torch.ones(5))
    with pytest.raises(ValueError, match="geometry"):
        result.apply(0, torch.ones(4))
    tensors, metadata = result.tensor_state()
    with pytest.raises(ValueError, match="metadata"):
        OutputSharedBasis.from_tensor_state(tensors, {**metadata, "format": "tensorforge-shared-basis-v1"})
    with pytest.raises(ValueError, match="unexpected"):
        OutputSharedBasis.from_tensor_state({**tensors, "extraneous": torch.tensor(0)}, metadata)
    with pytest.raises(ValueError, match="orientation"):
        OutputSharedBasis.from_tensor_state({**tensors, "g0.basis": tensors["g0.basis"].T}, metadata)
    with pytest.raises(ValueError, match="FP16"):
        OutputSharedBasis.from_tensor_state({**tensors, "g0.basis": tensors["g0.basis"].float()}, metadata)
    with pytest.raises(ValueError, match="factor shape"):
        OutputSharedBasis(source.shape, 2, 16, False, 64,
                          (BasisGroup(torch.zeros(2, 9, dtype=torch.float16), result.groups[0].coefficients),))
    hybrid = fit_output_correction_streamed(source, rank=2, codebook_size=4, oversample=1, row_chunk=2,
                                            iterations=2, sample_size=8)
    state, info = hybrid.tensor_state()
    with pytest.raises(ValueError, match="namespace"):
        OutputQuantizedCorrection.from_tensor_state({**state, "unknown": torch.tensor(0)}, info)
    with pytest.raises(ValueError, match="base-first"):
        OutputQuantizedCorrection.from_tensor_state(state, {**info, "order": "factor-first"})


def _activation_example():
    rng = torch.Generator().manual_seed(41)
    weights = torch.zeros(3, 15, 10)
    weights[:, 0, 0] = torch.tensor([3., 3.2, 2.8])
    weights[:, 1, 1:3] = 1.
    latent = torch.randn(96, 1, generator=rng)
    low = torch.randn(96, 10, generator=rng) * .03
    low[:, 1:2] += latent * 10
    low[:, 2:3] += latent * 9
    return weights, low


def _dense_metric(samples, ridge):
    values = samples.float().double()
    hessian = values.T @ values
    hessian /= hessian.diagonal().mean()
    hessian.diagonal().add_(ridge)
    return hessian


def _weighted_sse(weights, codec, samples, ridge=.01):
    energy = error = 0.
    for expert, weight in enumerate(weights):
        hessian = _dense_metric(samples[expert], ridge)
        target = weight.double()
        delta = target - codec.expert_weight(expert).double()
        energy += float(((target @ hessian) * target).sum())
        error += float(((delta @ hessian) * delta).sum())
    return error / energy


def test_activation_metric_matches_dense_covariance_action_and_projected_gram():
    from tensorforge import output_basis as module

    weights, sample = _activation_example()
    source = tensor_row_source(weights)
    ridge = .03
    # The extra experts exercise absent and zero samples (identity objective).
    metrics = module._activation_metrics(source, [sample, None, torch.zeros_like(sample)], ridge)
    q = torch.randn(15, 2, generator=torch.Generator().manual_seed(18))
    z = torch.randn(10, 2, generator=torch.Generator().manual_seed(13))
    hessian = _dense_metric(sample, ridge)
    assert metrics[0] is not None and metrics[1:] == (None, None)
    torch.testing.assert_close(metrics[0].apply(z).double(), hessian @ z.double(), rtol=2e-6, atol=2e-6)
    scale = float(weights.abs().amax())
    explicit = torch.zeros((15, 15), dtype=torch.float64)
    for index, weight in enumerate(weights):
        normalized = weight.double() / scale
        h = hessian if index == 0 else torch.eye(10, dtype=torch.float64)
        explicit += normalized @ h @ normalized.T
    action = module._output_covariance_apply(source, 0, 3, q, scale, 4, metrics)
    gram = module._output_projected_gram(source, 0, 3, q, scale, 4, metrics)
    torch.testing.assert_close(action.double(), explicit @ q.double(), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(gram.double(), q.double().T @ explicit @ q.double(), rtol=2e-6, atol=2e-6)


def test_activation_basis_improves_anisotropic_weighted_sse_same_bytes_without_full_covariance(monkeypatch):
    weights, sample = _activation_example()
    source = tensor_row_source(weights)
    settings = dict(rank=1, group_size=3, quantize=False, oversample=1, power_iterations=1, row_chunk=3, seed=2)
    ordinary = factorize_group_output_streamed(source, **settings)
    actual_eigh = torch.linalg.eigh
    actual_qr = torch.linalg.qr
    actual_addmm = torch.Tensor.addmm_
    seen = []

    def eigh_spy(value, *args, **kwargs):
        seen.append(tuple(value.shape))
        assert value.shape == (2, 2)
        return actual_eigh(value, *args, **kwargs)

    def qr_spy(value, *args, **kwargs):
        assert value.shape == (15, 2)
        return actual_qr(value, *args, **kwargs)

    def addmm_spy(value, *args, **kwargs):
        assert value.shape not in ((10, 10), (15, 15))
        return actual_addmm(value, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", eigh_spy)
    monkeypatch.setattr(torch.linalg, "qr", qr_spy)
    monkeypatch.setattr(torch.Tensor, "addmm_", addmm_spy)
    calibrated = factorize_group_output_streamed(source, calibration=sample, **settings)
    assert calibrated.nbytes == ordinary.nbytes and seen == [(2, 2)]
    before = _weighted_sse(weights, ordinary, [sample] * 3)
    after = _weighted_sse(weights, calibrated, [sample] * 3)
    assert after < before * 0.05, (before, after)


def test_activation_absent_zero_fallback_exact_and_invalid_inputs():
    weights, sample = _activation_example()
    source = tensor_row_source(weights)
    settings = dict(rank=2, group_size=2, quantize=True, quant_group_size=4, oversample=1, row_chunk=3, seed=2)
    ordinary = factorize_group_output_streamed(source, **settings)
    expected, meta = ordinary.tensor_state()
    for calibration in (None, torch.zeros_like(sample), torch.empty(0, 10),
                        [None, torch.empty(0, 10), torch.zeros_like(sample)]):
        actual = factorize_group_output_streamed(source, calibration=calibration, **settings)
        state, actual_meta = actual.tensor_state()
        assert meta == actual_meta and all(torch.equal(value, state[key]) for key, value in expected.items())
    common = factorize_group_output_streamed(source, calibration=sample, **settings)
    per_expert = factorize_group_output_streamed(source, calibration=sample.unsqueeze(0).repeat(3, 1, 1), **settings)
    a, _ = common.tensor_state()
    b, _ = per_expert.tensor_state()
    assert all(torch.equal(value, b[key]) for key, value in a.items())
    for samples in (torch.ones(2, 9), [sample], sample.clone().fill_(float("nan")), torch.empty(3, 10, device="meta")):
        with pytest.raises(ValueError, match="calibration"):
            factorize_group_output_streamed(source, calibration=samples, **settings)
    for ridge in (0, -1., float("nan"), True):
        with pytest.raises(ValueError, match="ridge"):
            factorize_group_output_streamed(source, ridge=ridge, **settings)


def test_activation_output_hybrid_same_payload_and_no_calibration_serialized(tmp_path):
    weights, sample = _activation_example()
    source = tensor_row_source(weights)
    settings = dict(rank=2, group_size=3, block_size=4, scale_group_size=8, codebook_size=4,
                    sample_size=40, iterations=2, chunk_size=8, row_chunk=2, oversample=2, seed=3)
    ordinary = fit_output_correction_streamed(source, **settings)
    aware = fit_output_correction_streamed(source, calibration=[sample, None, sample], ridge=.01, **settings)
    assert aware.nbytes == ordinary.nbytes
    for attribute in ("codes", "scales", "codebooks"):
        assert torch.equal(getattr(ordinary.base, attribute), getattr(aware.base, attribute))
    state, info = aware.tensor_state()
    assert not any("calibration" in key for key in state)
    assert "calibration" not in str(info)
    path = tmp_path / "activation_output.safetensors"
    aware.save(path)
    loaded = OutputQuantizedCorrection.load(path)
    x = torch.randn(2, 10, generator=torch.Generator().manual_seed(9))
    for idx in range(3):
        torch.testing.assert_close(loaded.apply(idx, x), aware.apply(idx, x), rtol=0, atol=0)
        torch.testing.assert_close(loaded.apply(idx, x), F.linear(x, loaded.expert_weight(idx)), rtol=2e-5, atol=2e-5)
