"""Tests for packed storage, common bases, direct computation and safe files."""

import os

import pytest
import torch
from torch.nn import functional as F

from tensorforge import FactorizedLinear, PackedInt4, PackedInt4Linear, SharedBasis
from tensorforge import factorize_group, pack_int4


def test_int4_actual_byte_count_and_shape_for_odd_width():
    tensor = torch.arange(-7, 8, dtype=torch.float32).reshape(3, 5)
    packed = pack_int4(tensor, group_size=3)
    # 3 rows, 2 groups/row, 3 values/group, 2 nibbles per byte.
    assert packed.codes.dtype == torch.uint8
    assert packed.codes.shape == (9,)
    assert packed.scales.dtype == torch.float16
    assert packed.scales.shape == (3, 2)
    assert packed.nbytes == 9 + 12
    reconstructed = packed.dequantize()
    assert reconstructed.shape == tensor.shape
    assert torch.all((reconstructed - tensor).abs() <= 0.6)
    assert packed.dequantize(torch.float16).dtype == torch.float16


def test_int4_exact_integers_and_odd_nibble_padding():
    source = torch.tensor([-7.0, 0.0, 7.0])
    packed = pack_int4(source, group_size=3)
    assert packed.nbytes == 4  # 2 packed bytes + 2 bytes scale.
    assert packed.codes.tolist() == [0x81, 0x8F]
    torch.testing.assert_close(packed.dequantize(), source, rtol=0, atol=0)


def test_int4_zero_small_values_and_3d_shape():
    tensor = torch.zeros(2, 3, 5)
    packed = pack_int4(tensor, group_size=4)
    torch.testing.assert_close(packed.dequantize(), tensor, rtol=0, atol=0)
    small = pack_int4(torch.tensor([1e-10, -1e-10]))
    assert torch.isfinite(small.dequantize()).all()


@pytest.mark.parametrize("group_size", [0, -1, 1.5, True])
def test_bad_quant_group_size(group_size):
    with pytest.raises(ValueError):
        pack_int4(torch.ones(3, 4), group_size)


def test_bad_quant_tensor():
    with pytest.raises(ValueError, match="nonfinite"):
        pack_int4(torch.tensor([float("nan")]))
    with pytest.raises(TypeError):
        pack_int4(torch.ones(3, dtype=torch.int32))
    with pytest.raises(ValueError, match="shape"):
        pack_int4(torch.empty(0, 1))


@pytest.mark.parametrize("quantize", [False, True])
def test_group_indexing_and_direct_forward(quantize):
    generator = torch.Generator().manual_seed(7)
    weights = torch.randn(5, 6, 8, generator=generator)
    codec = factorize_group(weights, rank=4, group_size=2, quantize=quantize, quant_group_size=4)
    assert codec.shape == tuple(weights.shape)
    assert codec.ranks == (4, 4, 4)
    assert [len(g.coefficients) for g in codec.groups] == [2, 2, 1]
    inputs = torch.randn(2, 3, 8, generator=generator)
    errors = []
    for idx in range(5):
        approximate = codec.expert_weight(idx)
        torch.testing.assert_close(codec.apply(idx, inputs), F.linear(inputs, approximate))
        errors.append((approximate - weights[idx]).square().mean())
    assert torch.stack(errors).mean() < weights.square().mean()
    assert codec.nbytes == sum(g.nbytes for g in codec.groups)
    with pytest.raises(IndexError):
        codec.expert_weight(-1)
    with pytest.raises(IndexError):
        codec.apply(5, inputs)


def test_full_rank_reconstruction_and_rank_clamp():
    weights = torch.randn(2, 5, 7, generator=torch.Generator().manual_seed(2))
    codec = factorize_group(weights, rank=128, group_size=2, quantize=False)
    assert codec.rank == 128
    assert codec.ranks == (7,)
    for idx in range(2):
        torch.testing.assert_close(codec.expert_weight(idx), weights[idx], rtol=5e-4, atol=8e-4)

    dense = factorize_group(weights[0], rank=128, group_size=10, quantize=False)
    assert dense.shape == (1, 5, 7)
    assert dense.ranks == (5,)
    torch.testing.assert_close(dense.expert_weight(0), weights[0], rtol=1e-3, atol=2e-3)


def test_known_low_rank_weight_space_and_byte_savings():
    generator = torch.Generator().manual_seed(19)
    basis = torch.randn(8, 32, generator=generator)
    coefficients = torch.randn(4, 64, 8, generator=generator)
    weights = coefficients @ basis
    codec = factorize_group(weights, rank=8, group_size=4, quantize=False)
    reconstructed = torch.stack([codec.expert_weight(i) for i in range(4)])
    relative = torch.linalg.vector_norm(reconstructed - weights) / torch.linalg.vector_norm(weights)
    assert relative.item() < 0.001
    assert codec.nbytes == (8 * 32 + 4 * 64 * 8) * 2
    assert codec.nbytes < weights.numel() * 2


def test_zero_factorization_and_invalid_inputs():
    codec = factorize_group(torch.zeros(3, 4, 5), rank=2)
    assert torch.count_nonzero(codec.expert_weight(1)) == 0
    for rank in [0, -1, True, 2.5]:
        with pytest.raises(ValueError):
            factorize_group(torch.ones(3, 4), rank=rank)
    with pytest.raises(ValueError):
        factorize_group(torch.ones(3, 4, 5, 6))
    with pytest.raises(ValueError, match="nonfinite"):
        factorize_group(torch.tensor([[float("inf")]]))
    with pytest.raises(ValueError):
        codec.apply(0, torch.ones(3, 6))


@pytest.mark.parametrize("quantize", [False, True])
def test_shared_basis_safetensors_round_trip(tmp_path, quantize):
    weights = torch.randn(3, 12, 9, generator=torch.Generator().manual_seed(17))
    codec = factorize_group(weights, rank=5, group_size=2, quantize=quantize, quant_group_size=4)
    path = tmp_path / "basis.safetensors"
    codec.save(path)
    loaded = SharedBasis.load(path)
    assert loaded.nbytes == codec.nbytes
    assert loaded.ranks == codec.ranks
    assert path.stat().st_size >= codec.nbytes
    x = torch.randn(4, 9)
    for idx in range(3):
        torch.testing.assert_close(loaded.apply(idx, x), codec.apply(idx, x), rtol=0, atol=0)


@pytest.mark.parametrize("quantize", [False, True])
def test_shared_basis_tensor_state_v1_layout_and_validation(quantize):
    codec = factorize_group(torch.randn(3, 5, 7, generator=torch.Generator().manual_seed(7)),
                            rank=2, group_size=2, quantize=quantize, quant_group_size=3)
    tensors, info = codec.tensor_state()
    names = {"g0.basis", "g0.e0", "g0.e1", "g1.basis", "g1.e0"}
    expected_names = {f"{name}.{suffix}" for name in names for suffix in ("codes", "scales")} if quantize else names
    assert set(tensors) == expected_names
    assert info == {"format": "tensorforge-shared-basis-v1", "shape": (3, 5, 7), "rank": 2,
                    "group_size": 2, "quantize": quantize, "quant_group_size": 3}
    loaded = SharedBasis.from_tensor_state(tensors, info)
    assert set(tensors) == expected_names and loaded.nbytes == codec.nbytes
    torch.testing.assert_close(loaded.expert_weight(2), codec.expert_weight(2), rtol=0, atol=0)
    with pytest.raises(ValueError, match="not a TensorForge"):
        SharedBasis.from_tensor_state(tensors, {**info, "format": "wrong"})
    with pytest.raises(ValueError, match="tensor count"):
        SharedBasis.from_tensor_state({**tensors, "extra": torch.zeros(1)}, info)
    bad = dict(tensors)
    if quantize:
        bad["g0.basis.scales"] = torch.zeros_like(bad["g0.basis.scales"])
    else:
        bad["g0.basis"] = torch.full_like(bad["g0.basis"], float("nan"))
    with pytest.raises(ValueError):
        SharedBasis.from_tensor_state(bad, info)


def test_int4_safetensors_round_trip(tmp_path):
    codec = pack_int4(torch.randn(5, 9), group_size=7)
    path = tmp_path / "weights.safetensors"
    codec.save(path)
    loaded = PackedInt4.load(path)
    assert loaded.nbytes == codec.nbytes
    torch.testing.assert_close(loaded.codes, codec.codes, rtol=0, atol=0)
    torch.testing.assert_close(loaded.scales, codec.scales, rtol=0, atol=0)
    assert path.stat().st_size > codec.nbytes
    with pytest.raises(ValueError, match="not a TensorForge"):
        SharedBasis.load(path)


def test_linear_wrappers_and_device_dtype_migration():
    linear = torch.nn.Linear(8, 12)
    inputs = torch.randn(3, 8)
    baseline = PackedInt4Linear.from_linear(linear, group_size=4)
    packed = pack_int4(linear.weight, group_size=4)
    torch.testing.assert_close(baseline(inputs), F.linear(inputs, packed.dequantize(), linear.bias))
    assert baseline.nbytes == packed.nbytes + linear.bias.numel() * linear.bias.element_size()
    converted = FactorizedLinear.from_linear(linear, rank=8, quantize=False)
    torch.testing.assert_close(converted(inputs), linear(inputs), rtol=1e-3, atol=5e-4)
    # .to(dtype) must not expand the encoded factors or scales.
    payload = converted.nbytes - converted.bias.numel() * converted.bias.element_size()
    converted = converted.to(torch.float64)
    assert converted.nbytes == payload + converted.bias.numel() * converted.bias.element_size()
    torch.testing.assert_close(converted(inputs.double()), linear.double()(inputs.double()),
                               rtol=1e-3, atol=5e-4)


@pytest.mark.skipif(
    os.environ.get("TENSORFORGE_TEST_CUDA") != "1",
    reason="CUDA tests are opt-in to avoid interference with active GPU workloads",
)
def test_cuda_optional():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    weights = torch.randn(3, 24, 16, device="cuda")
    codec = factorize_group(weights, rank=8, group_size=2, quantize=True)
    inputs = torch.randn(5, 16, device="cuda")
    torch.testing.assert_close(codec.apply(1, inputs), F.linear(inputs, codec.expert_weight(1)),
                               rtol=1e-4, atol=1e-4)
    assert codec.to("cpu").expert_weight(0).device.type == "cpu"
