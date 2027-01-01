"""Numerical TT matrix checks on deterministic CPU tensors only."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tensorforge.tensor_train import TensorTrainMatrix, tensor_train_factorize

torch.set_num_threads(min(2, torch.get_num_threads()))


def random_weight(out, inp):
    rng = torch.Generator(device="cpu").manual_seed(7)
    return torch.randn(out, inp, generator=rng)


def test_full_rank_interleaving_and_direct_application():
    # Asymmetric mode dimensions make an accidental adjacent-axis ordering
    # visible. Interior caps exceed at least one feasible rank and are clamped.
    weight = random_weight(24, 12)
    tt = tensor_train_factorize(weight, [2, 6, 2], [3, 2, 2], [20, 7], storage_dtype=torch.float32)
    assert tt.ranks == (1, 6, 4, 1)
    assert tt.rank_caps == (20, 7)
    assert tt.shape == (24, 12)
    assert [tuple(c.shape) for c in tt.cores] == [(1, 2, 3, 6), (6, 6, 2, 4), (4, 2, 2, 1)]
    torch.testing.assert_close(tt.reconstruct(), weight, atol=4e-6, rtol=2e-5)
    x = random_weight(6, 12).reshape(2, 3, 12)
    torch.testing.assert_close(tt.apply(x), F.linear(x, weight), atol=1e-5, rtol=2e-5)
    torch.testing.assert_close(tt.apply(x[0, 0]), F.linear(x[0, 0], weight), atol=1e-5, rtol=2e-5)
    assert tt.apply(torch.empty(2, 0, 12)).shape == (2, 0, 24)


def test_known_kronecker_product_has_rank_one():
    left = random_weight(3, 2)
    right = random_weight(2, 4)
    weight = torch.kron(left, right)
    tt = tensor_train_factorize(weight, [3, 2], [2, 4], 1, storage_dtype=torch.float32)
    assert tt.ranks == (1, 1, 1)
    torch.testing.assert_close(tt.reconstruct(), weight, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(tt.apply(random_weight(1, 8)), F.linear(random_weight(1, 8), weight),
                               atol=4e-6, rtol=1e-5)


def test_identity_and_single_site():
    tt = tensor_train_factorize(torch.eye(12), [2, 3, 2], [2, 3, 2], 1, storage_dtype=torch.float32)
    x = random_weight(3, 12)
    torch.testing.assert_close(tt.apply(x), x, atol=2e-6, rtol=1e-5)
    original = random_weight(3, 5)
    one_site = tensor_train_factorize(original, [3], [5], [], storage_dtype=torch.float32)
    assert one_site.ranks == (1, 1)
    assert one_site.rank_caps == ()
    original.zero_()  # codec must own its storage even on the single-site path
    torch.testing.assert_close(one_site.reconstruct(), random_weight(3, 5), atol=0, rtol=0)


def test_rank_truncation_has_measured_nonzero_error():
    weight = random_weight(12, 12)
    low = tensor_train_factorize(weight, [3, 4], [4, 3], 1, storage_dtype=torch.float32)
    high = tensor_train_factorize(weight, [3, 4], [4, 3], 8, storage_dtype=torch.float32)
    low_error = (weight - low.reconstruct()).square().sum()
    high_error = (weight - high.reconstruct()).square().sum()
    assert 0 < high_error < low_error
    assert low.nbytes < high.nbytes < weight.numel() * weight.element_size() * 2
    # The direct operator is compared to the same *approximated* weight.
    x = random_weight(3, 12)
    torch.testing.assert_close(low.apply(x), F.linear(x, low.reconstruct()), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("quantize,storage_dtype", [(False, torch.float16), (False, torch.float32), (True, torch.float16)])
def test_payload_bytes_direct_factors_and_safetensors_roundtrip(tmp_path, quantize, storage_dtype, monkeypatch):
    weight = random_weight(12, 24)
    tt = tensor_train_factorize(
        weight, [2, 2, 3], [2, 3, 4], [3, 2], quantize=quantize,
        storage_dtype=storage_dtype, quant_group_size=5,
    )
    expected = 0
    for core in tt.cores:
        expected += core.nbytes if quantize else core.numel() * core.element_size()
    assert expected == tt.nbytes
    if quantize:
        # Flattened core INT4 groups have only one end-padding per core.
        logical = (1 * 2 * 2 * 3, 3 * 2 * 3 * 2, 2 * 3 * 4 * 1)
        assert tt.nbytes == sum((((n + 4) // 5) * 5 + 1) // 2 + 2 * ((n + 4) // 5) for n in logical)
    path = tmp_path / "codec.safetensors"
    tt.save(path)
    restored = TensorTrainMatrix.load(path, device="cpu")
    assert restored.ranks == tt.ranks
    assert restored.rank_caps == tt.rank_caps
    assert restored.nbytes == tt.nbytes < path.stat().st_size
    assert restored.to("cpu").nbytes == tt.nbytes
    dense = restored.reconstruct(torch.float32)
    torch.testing.assert_close(dense, tt.reconstruct(), atol=0, rtol=0)
    x = random_weight(4, 24)
    expected_y = F.linear(x, dense)

    def forbidden(*args, **kwargs):
        pytest.fail("direct TT application must not call dense reconstruction")

    monkeypatch.setattr(TensorTrainMatrix, "reconstruct", forbidden)
    torch.testing.assert_close(restored.apply(x), expected_y, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("outs,ins,rank", [
    ([2, 2], [3], 2), ([2, 2], [2, 2], 2), ([0, 4], [2, 3], 2),
    ([True, 4], [2, 3], 2), ([2, 2], [2, 3], 0), ([2, 2], [2, 3], True),
    ([2, 2], [2, 3], [1, 2]), ([2, 2], [2, 3], [-1]),
])
def test_reject_invalid_dims_and_rank_caps(outs, ins, rank):
    with pytest.raises(ValueError):
        tensor_train_factorize(random_weight(4, 6), outs, ins, rank)


def test_reject_wrong_weight_dtype_storage_and_invalid_class():
    weight = random_weight(4, 6)
    for invalid in (weight.long(), weight.unsqueeze(0)):
        with pytest.raises(ValueError, match="floating two-dimensional"):
            tensor_train_factorize(invalid, [2, 2], [2, 3])
    with pytest.raises(ValueError, match="storage_dtype"):
        tensor_train_factorize(weight, [2, 2], [2, 3], storage_dtype=torch.float64)
    with pytest.raises(ValueError, match="storage_dtype"):
        tensor_train_factorize(weight, [2, 2], [2, 3], quantize=True, storage_dtype=torch.float32)
    tt = tensor_train_factorize(weight, [2, 2], [2, 3], 2, storage_dtype=torch.float32)
    with pytest.raises(ValueError, match="boundary"):
        replace(tt, ranks=(2, 2, 1))
    with pytest.raises(ValueError, match="cap"):
        replace(tt, rank_caps=(1,))
    with pytest.raises(ValueError, match="core"):
        replace(tt, cores=(tt.cores[0].half(), tt.cores[1]))
    with pytest.raises(ValueError, match="input"):
        tt.apply(torch.zeros(5))
    with pytest.raises(TypeError, match="dtype"):
        tt.reconstruct(torch.int16)


def test_reject_archive_without_tt_metadata(tmp_path):
    path = tmp_path / "other.safetensors"
    save_file({"core.0": torch.ones(1, 2, 3, 1)}, str(path))
    with pytest.raises(ValueError, match="metadata"):
        TensorTrainMatrix.load(path)


def test_full_rank_fp32_storage_exact_roundtrip():
    weight = random_weight(4, 4)
    tt = tensor_train_factorize(weight, [2, 2], [2, 2], 4, storage_dtype=torch.float32)
    assert tt.ranks == (1, 4, 1)
    assert [tuple(c.shape) for c in tt.cores] == [(1, 2, 2, 4), (4, 2, 2, 1)]
    torch.testing.assert_close(tt.reconstruct(), weight, rtol=1e-4, atol=1e-4)
    x = random_weight(3, 4)
    torch.testing.assert_close(tt.apply(x), F.linear(x, weight), rtol=1e-4, atol=1e-4)
    assert tt.reconstruct(torch.float16).dtype == torch.float16
    moved = tt.to("cpu")
    assert moved.nbytes == tt.nbytes
    torch.testing.assert_close(moved.apply(x), tt.apply(x), rtol=0, atol=0)


def test_tiny_moe_dims_rank_caps_may_shrink():
    out_dims, in_dims = [8, 8, 6], [8, 8, 12]
    weight = random_weight(384, 768)
    tt16 = tensor_train_factorize(weight, out_dims, in_dims, 16, storage_dtype=torch.float32)
    tt32 = tensor_train_factorize(weight, out_dims, in_dims, 32, storage_dtype=torch.float32)
    tt_big = tensor_train_factorize(weight, out_dims, in_dims, 100, storage_dtype=torch.float32)
    assert tt16.shape == (384, 768)
    assert tt16.rank_caps == (16, 16)
    assert [tuple(c.shape) for c in tt16.cores] == [(1, 8, 8, 16), (16, 8, 8, 16), (16, 6, 12, 1)]
    # Caps above the feasible unfolding ranks shrink the stored bond ranks.
    assert tt_big.ranks == (1, 64, 72, 1)
    assert tt_big.rank_caps == (100, 100)
    assert [tuple(c.shape) for c in tt_big.cores] == [
        (1, 8, 8, 64), (64, 8, 8, 72), (72, 6, 12, 1),
    ]
    for tt in (tt16, tt32, tt_big):
        assert all(r <= c for r, c in zip(tt.ranks[1:-1], tt.rank_caps))
        assert sum(c.numel() * c.element_size() for c in tt.cores) == tt.nbytes
    x = random_weight(5, 768)
    torch.testing.assert_close(tt16.apply(x), F.linear(x, tt16.reconstruct()),
                               rtol=1e-4, atol=1e-4)
    err16 = (weight - tt16.reconstruct()).square().sum()
    err32 = (weight - tt32.reconstruct()).square().sum()
    err_big = (weight - tt_big.reconstruct()).square().sum()
    assert 0 < err16
    assert err32 < err16
    assert err_big <= err16
