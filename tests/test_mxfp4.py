"""Independent OCP E2M1/E8M0 reference fixtures."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import mxfp4
from tensorforge.mxfp4 import MXFP4Bank, decode_mxfp4


def _pack(values):
    nibbles = torch.tensor(values, dtype=torch.uint8)
    return nibbles[..., ::2] | (nibbles[..., 1::2] << 4)


def test_all_codes_nibble_order_and_signs():
    values = list(range(16)) * 2
    packed = _pack(values)
    scales = torch.tensor([127], dtype=torch.uint8)
    expected = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.] * 2)
    decoded = decode_mxfp4(packed, scales)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    assert torch.equal(torch.signbit(decoded), torch.signbit(expected))


def test_exact_block_scales_subnormals_and_requested_dtype_overflow():
    values = _pack([1, 2, 7, 9] * 8 + [1, 2, 7, 9] * 8 + [1, 2, 7, 9] * 8)
    scales = torch.tensor([0, 130, 254], dtype=torch.uint8)
    fp64 = decode_mxfp4(values, scales, dtype=torch.float64)
    expected = torch.tensor([.5, 1., 6., -.5], dtype=torch.float64).repeat(8)
    for i, exponent in enumerate((-127, 3, 127)):
        torch.testing.assert_close(fp64[32 * i:32 * (i + 1)], expected * 2.0**exponent, rtol=0, atol=0)
    with pytest.raises(OverflowError, match="overflow"):
        decode_mxfp4(values, scales)
    high = decode_mxfp4(_pack([0, 1, 2, 9] * 8), scales[-1:])
    assert high[0].item() == 0 and high[1].item() == 2.0**126 and high[2].item() == 2.0**127
    low = decode_mxfp4(values[:16], scales[:1])
    assert low[0].item() == 2.0**-128 and low[1].item() == 2.0**-127
    assert torch.isfinite(low).all()
    half = decode_mxfp4(values[16:32], scales[1:2], dtype=torch.float16)
    torch.testing.assert_close(half, (expected * 8).half(), rtol=0, atol=0)
    with pytest.raises(OverflowError):
        decode_mxfp4(values[:16], torch.tensor([150], dtype=torch.uint8), dtype=torch.float16)


def test_canonical_bank_exact_payload_selected_apply(monkeypatch):
    rng = torch.Generator().manual_seed(7)
    packed = torch.randint(0, 256, (3, 5, 32), generator=rng, dtype=torch.uint8)
    scales = torch.randint(120, 132, (3, 5, 2), generator=rng, dtype=torch.uint8)
    bank = MXFP4Bank(packed, scales)
    assert bank.shape == (3, 5, 64)
    assert bank.nbytes == 3 * 5 * (32 + 2)
    x = torch.randn(2, 3, 64)
    expected = F.linear(x, bank.expert_weight(1))
    actual_decoder = mxfp4.decode_mxfp4
    calls = []

    def spy(packed, scales, **kwargs):
        calls.append(tuple(packed.shape))
        return actual_decoder(packed, scales, **kwargs)

    monkeypatch.setattr(mxfp4, "decode_mxfp4", spy)
    torch.testing.assert_close(bank.apply(1, x), expected)
    assert calls == [(5, 32)]
    assert vars(bank).keys() == {"packed", "scales"}
    with pytest.raises(IndexError):
        bank.expert_weight(3)
    with pytest.raises(IndexError):
        bank.apply(True, x)
    with pytest.raises(ValueError, match="geometry"):
        bank.apply(1, torch.randn(3, 63))


def test_noncontiguous_payload_and_invalid_geometry_dtype_scale():
    packed = torch.zeros(4, 32, dtype=torch.uint8)[:, ::2]
    scales = torch.full((4, 2), 127, dtype=torch.uint8)[:, ::2]
    result = decode_mxfp4(packed, scales)
    assert result.shape == (4, 32) and not result.any()
    with pytest.raises(ValueError, match="uint8"):
        decode_mxfp4(packed.float(), scales)
    with pytest.raises(ValueError, match="aligned"):
        decode_mxfp4(packed[:, :-1], scales)
    with pytest.raises(ValueError, match="one scale"):
        decode_mxfp4(packed, torch.zeros(4, 2, dtype=torch.uint8))
    with pytest.raises(ValueError, match="255"):
        decode_mxfp4(packed, torch.full((4, 1), 255, dtype=torch.uint8))
    with pytest.raises(ValueError, match="output"):
        decode_mxfp4(packed, scales, dtype=torch.uint8)
    with pytest.raises(ValueError, match="3D"):
        MXFP4Bank(packed, scales)
