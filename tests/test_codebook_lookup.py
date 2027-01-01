"""Aligned activation lookup correctness and explicit fallback checks."""

import pytest
import torch
import torch.nn.functional as F

from tensorforge import codebook_lookup as lookup
from tensorforge.vector_codebook import VectorCodebook, pack_vector_codebook


def _codec(stages=1, scale_group_size=8, block_size=4):
    weights = torch.randn(2, 7, 9, generator=torch.Generator().manual_seed(7))
    return pack_vector_codebook(
        weights, block_size=block_size, scale_group_size=scale_group_size,
        stages=stages, codebook_size=8, seed=2, sample_size=40,
        iterations=3, chunk_size=5,
    )


@pytest.mark.parametrize("stages", [1, 2])
def test_aligned_lookup_tail_and_all_tiles_match_decoded_without_decode(monkeypatch, stages):
    codec = _codec(stages=stages)
    decoded = codec.expert_weight(1)
    inputs = torch.randn(2, 3, 9, generator=torch.Generator().manual_seed(10))
    expected = codec.apply(1, inputs)
    torch.testing.assert_close(expected, F.linear(inputs, decoded))
    # Force token, output-row and block chunking. No weight-side fallback is
    # allowed, so an accidental decode cannot satisfy this fixture.
    def forbidden(*args, **kwargs):
        pytest.fail("aligned lookup must not decode weights")
    monkeypatch.setattr(VectorCodebook, "_decode_rows", forbidden)
    monkeypatch.setattr(VectorCodebook, "expert_weight", forbidden)
    monkeypatch.setattr(VectorCodebook, "apply", forbidden)
    actual = lookup.apply_codebook_lookup(
        codec, 1, inputs, token_tile=2, row_tile=3, block_tile=1, fallback=False,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert actual.shape == (2, 3, 7)


def test_hand_constructed_scales_and_residual_codewords():
    codec = VectorCodebook(
        (1, 2, 5), 2, 4,
        torch.tensor([
            [[0, 0], [1, 2], [-1, 0]], [[0, 0], [0.5, 0], [0, -0.5]],
        ], dtype=torch.float16),
        torch.tensor([[[[1, 2, 1], [2, 1, 2]]], [[[0, 1, 2], [1, 2, 0]]]],
                     dtype=torch.uint8),
        torch.tensor([[[2., 4.], [1., 3.]]], dtype=torch.float16),
    )
    inputs = torch.tensor([[2., -2., 2., 1., 4.], [1., 0., -1., 3., -2.]])
    expected = F.linear(inputs, codec.expert_weight(0))
    torch.testing.assert_close(
        lookup.apply_codebook_lookup(codec, 0, inputs, block_tile=1, row_tile=1, fallback=False),
        expected, rtol=0, atol=0,
    )


def test_arbitrary_leading_shapes_empty_and_noncontiguous_inputs():
    codec = _codec(stages=2)
    for inputs in (
        torch.randn(9), torch.randn(3, 9),
        torch.randn(3, 2, 9).transpose(0, 1),
        torch.empty(0, 9), torch.empty(2, 0, 9),
    ):
        result = lookup.apply_codebook_lookup(codec, 0, inputs, token_tile=1, fallback=False)
        assert tuple(result.shape) == (*inputs.shape[:-1], 7)
        torch.testing.assert_close(result, codec.apply(0, inputs), rtol=2e-5, atol=2e-5)


def test_unaligned_and_non_fp32_have_explicit_fallback():
    unaligned = _codec(block_size=4, scale_group_size=3)
    x = torch.randn(3, 9)
    assert not lookup.lookup_supported(unaligned, x)
    torch.testing.assert_close(lookup.apply_codebook_lookup(unaligned, 0, x), unaligned.apply(0, x))
    with pytest.raises(ValueError, match="aligned|divisible"):
        lookup.apply_codebook_lookup(unaligned, 0, x, fallback=False)
    aligned = _codec(stages=2)
    double = x.double()
    assert not lookup.lookup_supported(aligned, double)
    torch.testing.assert_close(lookup.apply_codebook_lookup(aligned, 0, double), aligned.apply(0, double))
    with pytest.raises(ValueError, match="CPU FP32"):
        lookup.apply_codebook_lookup(aligned, 0, double, fallback=False)


def test_workspace_bounds_and_actual_lookup_matmul_tiles(monkeypatch):
    codec = _codec(stages=2)
    inputs = torch.randn(7, 9)
    expected = codec.apply(0, inputs)
    bound = lookup.lookup_workspace_bound(codec, 7, token_tile=2, row_tile=3, block_tile=1)
    assert bound["max_lookup_table_bytes"] == 2 * 1 * codec.codebook_size * 4
    assert bound["max_gathered_tile_bytes"] == 2 * 3 * 1 * 4
    assert bound["group_accumulator_bytes"] == 2 * 7 * 4
    assert bound["returned_output_bytes"] == 7 * 7 * 4

    original = torch.Tensor.__matmul__
    shapes = []

    def spy(left, right):
        result = original(left, right)
        shapes.append(tuple(result.shape))
        return result

    monkeypatch.setattr(torch.Tensor, "__matmul__", spy)
    actual = lookup.apply_codebook_lookup(
        codec, 0, inputs, token_tile=2, row_tile=3, block_tile=1, fallback=False,
    )
    assert shapes and all(len(shape) == 3 and shape[0] <= 2 and shape[1] <= 1
                          and shape[2] == codec.codebook_size for shape in shapes)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert all(value == 0 for value in lookup.lookup_workspace_bound(codec, 0).values())
    with pytest.raises(ValueError, match="aligned"):
        lookup.lookup_workspace_bound(_codec(scale_group_size=3), 2)


def test_invalid_indices_input_dtype_and_tiles():
    codec = _codec()
    inputs = torch.randn(3, 9)
    for idx in (-1, 2, True):
        with pytest.raises(IndexError):
            lookup.apply_codebook_lookup(codec, idx, inputs)
    for bad in (torch.randn(3, 8), torch.tensor(1.0), torch.ones(3, 9, dtype=torch.int64), None):
        with pytest.raises(ValueError, match="input"):
            lookup.apply_codebook_lookup(codec, 0, bad)
    for kwargs in ({"token_tile": 0}, {"block_tile": -1}, {"row_tile": True}):
        with pytest.raises(ValueError, match="positive"):
            lookup.apply_codebook_lookup(codec, 0, inputs, **kwargs)
    with pytest.raises(ValueError, match="fallback"):
        lookup.apply_codebook_lookup(codec, 0, inputs, fallback=1)
    with pytest.raises(TypeError, match="VectorCodebook"):
        lookup.apply_codebook_lookup(None, 0, inputs)
    for count in (-1, True):
        with pytest.raises(ValueError, match="input_tokens"):
            lookup.lookup_workspace_bound(codec, count)


def test_input_gradients_match_dense_decoded_operator():
    codec = _codec(stages=2)
    x1 = torch.randn(4, 9, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    coefficients = torch.randn(4, 7)
    a = lookup.apply_codebook_lookup(codec, 0, x1, token_tile=2, row_tile=3, block_tile=1)
    b = F.linear(x2, codec.expert_weight(0))
    (a * coefficients).sum().backward()
    (b * coefficients).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=2e-5, atol=2e-5)

def test_lookup_benchmark_tiny_synthetic_smoke():
    from benchmarks.benchmark_codebook_lookup import run_slice

    weights = torch.randn(2, 5, 9, generator=torch.Generator().manual_seed(7))
    report = run_slice(
        weights, batches=(1, 3), configurations=((4, 1), (4, 2)),
        fit_settings={"scale_group_size": 8, "codebook_size": 8, "sample_size": 12,
                      "iterations": 2, "chunk_size": 8},
        warmup=0, repeats=1,
    )
    assert report["weight_shape"] == [2, 5, 9]
    assert set(report["variants"]) == {"fp32", "int4", "vq1x4", "vq2x4"}
    for variant in report["variants"].values():
        assert "error" not in variant, variant
        assert variant["stored_payload_bytes"] > 0
        assert variant["serialized_bytes"] > variant["stored_payload_bytes"]
    for name in ("vq1x4", "vq2x4"):
        variant = report["variants"][name]
        assert variant["lookup_equivalence"]["passed"]
        assert variant["lookup_wide_equivalence"]["passed"]
        assert variant["lookup_speedup_vs_row_decode"]["1"] > 0
        assert variant["lookup_wide_speedup_vs_row_decode"]["3"] > 0
        assert variant["reference_execution_timing"]["lookup"]["3"]["expert_calls_per_sample"] == 2
        assert variant["lookup_explicit_workspace_components_bytes"]["3"]["returned_output_bytes"] == 60

def test_lookup_autocast_uses_reference_or_strictly_rejects():
    codec = _codec(stages=2)
    x = torch.randn(3, 9)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = codec.apply(0, x)
        actual = lookup.apply_codebook_lookup(codec, 0, x)
        assert actual.dtype == expected.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="autocast"):
            lookup.apply_codebook_lookup(codec, 0, x, fallback=False)


def test_lookup_extreme_finite_range_uses_reference_or_strictly_rejects():
    codec = VectorCodebook(
        (1, 1, 1), 1, 1,
        torch.tensor([[[0.], [65504.]]], dtype=torch.float16),
        torch.tensor([[[[1]]]], dtype=torch.uint8),
        torch.tensor([[[2 ** -24]]], dtype=torch.float16),
    )
    x = torch.tensor([[1e35]])
    expected = codec.apply(0, x)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(lookup.apply_codebook_lookup(codec, 0, x), expected)
    with pytest.raises(ValueError, match="numeric range"):
        lookup.apply_codebook_lookup(codec, 0, x, fallback=False)
