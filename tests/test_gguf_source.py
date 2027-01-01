"""Synthetic GGUF row-source tests against optional official gguf-py decoding."""
from __future__ import annotations

import hashlib
import os

import pytest
import torch

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
from gguf import quants  # noqa: E402
from tensorforge.gguf_source import GGUFSource  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def _synthetic_blocks(qtype, shape, seed):
    rng = np.random.default_rng(seed)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    assert shape[-1] % block_size == 0
    raw_shape = (*shape[:-1], shape[-1] // block_size * type_size)
    raw = rng.integers(0, 256, raw_shape, dtype=np.uint8)
    blocks = raw.reshape(-1, type_size)
    # Both IQ3 formats begin each block with an FP16 multiplier. Keep all
    # synthetic block multipliers finite; remaining bit fields are valid
    # arbitrary codebook/sign combinations of these formats.
    scales = np.linspace(0.125, 0.5, len(blocks), dtype=np.float16).view(np.uint8).reshape(-1, 2)
    blocks[:, :2] = scales
    return raw


@pytest.fixture
def fixture_gguf(tmp_path):
    path = tmp_path / "fixture.gguf"
    q_xxs = gguf.GGMLQuantizationType.IQ3_XXS
    q_s = gguf.GGMLQuantizationType.IQ3_S
    xxs = _synthetic_blocks(q_xxs, (3, 5, 512), seed=7)
    iq3s = _synthetic_blocks(q_s, (3, 4, 256), seed=31)
    matrix = np.arange(21, dtype=np.float32).reshape(3, 7)
    fp16 = (matrix * 0.125).astype(np.float16)
    unsupported = np.arange(8, dtype=np.int32).reshape(2, 4)
    writer = gguf.GGUFWriter(path, "tensorforge-fixture")
    try:
        writer.add_tensor("blk.0.ffn_down_exps.weight", xxs, raw_dtype=q_xxs)
        writer.add_tensor("blk.0.ffn_up_exps.weight", iq3s, raw_dtype=q_s)
        writer.add_tensor("matrix", matrix)
        writer.add_tensor("matrix_f16", fp16)
        writer.add_tensor("vector", np.arange(4, dtype=np.float32))
        writer.add_tensor("integer_matrix", unsupported)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    return path, {"blk.0.ffn_down_exps.weight": (xxs, q_xxs), "blk.0.ffn_up_exps.weight": (iq3s, q_s),
                  "matrix": (matrix, gguf.GGMLQuantizationType.F32),
                  "matrix_f16": (fp16, gguf.GGMLQuantizationType.F16)}


def test_header_geometry_metadata_only_and_ordinary_rows(fixture_gguf):
    path, data = fixture_gguf
    with GGUFSource(path) as source:
        assert source.architecture == "tensorforge-fixture"
        assert source.file_size_bytes == path.stat().st_size
        assert len(source.tensor_names()) == 6
        assert source.tensor_payload_bytes == sum(info.payload_bytes for info in source.tensor_infos())
        assert source.data_offset > 0
        for name in ("matrix", "matrix_f16"):
            raw, qtype = data[name]
            info = source.tensor_info(name)
            assert info.gguf_shape == (7, 3) and info.logical_shape == (3, 7) and info.bank_shape == (1, 3, 7)
            rows = source.row_source(name)
            assert rows.shape == (1, 3, 7) and rows.device == torch.device("cpu")
            output = rows.read_rows(0, 1, 3)
            expected = torch.from_numpy(quants.dequantize(raw[1:3], qtype).copy())
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert output.dtype == torch.float32 and not output.requires_grad
            assert source.selected_payload_bytes(name) == raw.nbytes
            assert source.selected_payload_bytes(name, [0], row_start=1, row_stop=3) == raw[1:3].nbytes
            assert source.selected_raw_sha256(name, [0], row_start=1, row_stop=3, rows_per_chunk=1) == hashlib.sha256(raw[1:3].tobytes()).hexdigest()
        assert not source.tensor_info("vector").row_supported and not source.tensor_info("integer_matrix").row_supported
        for name in ("vector", "integer_matrix"):
            with pytest.raises(ValueError, match="supported"):
                source.row_source(name)
    assert source.closed
    # Descriptor snapshot remains inspectable; returned tensor does not depend
    # on the now-closed read-only mmap.
    assert source.tensor_info("matrix").bank_shape == (1, 3, 7)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="closed"):
        rows.read_rows(0, 0, 1)


@pytest.mark.parametrize("name", ["blk.0.ffn_down_exps.weight", "blk.0.ffn_up_exps.weight"])
def test_exact_selected_IQ3_rows_quant_geometry_and_raw_hash(fixture_gguf, name):
    path, data = fixture_gguf
    raw, qtype = data[name]
    expected = quants.dequantize(raw, qtype)
    with GGUFSource(path) as source:
        info = source.tensor_info(name)
        assert info.gguf_shape == tuple(reversed(expected.shape))
        assert info.quant_type == qtype.name and info.row_bytes == raw.shape[-1]
        ids = (2, 0)
        row_source = source.row_source(name, ids)
        assert row_source.shape == (2, expected.shape[1], expected.shape[2])
        for logical, actual in enumerate(ids):
            got = row_source.read_rows(logical, 1, 3)
            torch.testing.assert_close(got, torch.from_numpy(expected[actual, 1:3]), rtol=0, atol=0)
            assert torch.isfinite(got).all()
        raw_selected = b"".join(raw[expert, 1:3].tobytes() for expert in ids)
        assert source.selected_payload_bytes(name, ids) == len(ids) * raw.shape[1] * raw.shape[-1]
        assert source.selected_payload_bytes(name, ids, row_start=1, row_stop=3) == len(raw_selected)
        assert source.selected_raw_sha256(name, ids, row_start=1, row_stop=3, rows_per_chunk=1) == hashlib.sha256(raw_selected).hexdigest()
        assert source.selected_raw_sha256(name, tuple(reversed(ids)), row_start=1, row_stop=3) != hashlib.sha256(raw_selected).hexdigest()


def test_no_other_tensor_reads_or_full_bank_decode(fixture_gguf, monkeypatch):
    path, data = fixture_gguf
    name = "blk.0.ffn_down_exps.weight"
    raw, qtype = data[name]
    expected = quants.dequantize(raw[2, 1:3], qtype)
    seen = []
    decodes = []
    with GGUFSource(path) as source:
        target = source._tensors[name]

        class SpyData:
            def __getitem__(self, selection):
                seen.append(selection)
                return target.data[selection]

        class ForbiddenData:
            def __getitem__(self, selection):
                pytest.fail("unrelated tensor was accessed")

        for other_name, tensor in list(source._tensors.items()):
            source._tensors[other_name] = tensor._replace(data=SpyData() if other_name == name else ForbiddenData())
        real_decode = quants.dequantize

        def decoded(tile, quant_type):
            decodes.append((tile.shape, tile.nbytes, quant_type))
            return real_decode(tile, quant_type)

        monkeypatch.setattr(quants, "dequantize", decoded)
        rows = source.row_source(name, [2, 0])
        got = rows.read_rows(0, 1, 3)
        torch.testing.assert_close(got, torch.from_numpy(expected), rtol=0, atol=0)
        assert seen == [(2, slice(1, 3))]
        assert decodes == [((2, raw.shape[-1]), 2 * raw.shape[-1], qtype)]


def test_invalid_selection_geometry_and_stable_file_metadata(fixture_gguf):
    path, _ = fixture_gguf
    name = "blk.0.ffn_up_exps.weight"
    with GGUFSource(path) as source:
        with pytest.raises(KeyError):
            source.row_source("missing")
        for experts in ([], [1, 1], [-1], [3], [True], [0.0]):
            with pytest.raises(ValueError, match="expert_ids"):
                source.row_source(name, experts)
        with pytest.raises(ValueError, match="expert_ids"):
            source.row_source("matrix", [1])
        rows = source.row_source(name, [0])
        with pytest.raises(IndexError):
            rows.read_rows(0, 0, 5)
        with pytest.raises(ValueError, match="row interval"):
            source.selected_payload_bytes(name, row_start=3, row_stop=3)
        with pytest.raises(ValueError, match="rows_per_chunk"):
            source.selected_raw_sha256(name, [0], rows_per_chunk=0)
        metadata = path.stat()
        os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 2_000_000_000))
        with pytest.raises(RuntimeError, match="metadata changed"):
            rows.read_rows(0, 0, 1)
        with pytest.raises(RuntimeError, match="metadata changed"):
            source.selected_raw_sha256(name, [0])


def test_partial_rejected_before_reader_and_invalid_payload_metadata(fixture_gguf, monkeypatch, tmp_path):
    path, _ = fixture_gguf
    partial = tmp_path / "model.gguf.part"
    partial.write_bytes(b"GGUF")
    original_reader = gguf.GGUFReader
    monkeypatch.setattr(gguf, "GGUFReader", lambda *_args, **_kwargs: pytest.fail("partial file opened"))
    with pytest.raises(ValueError, match="complete .gguf"):
        GGUFSource(partial)
    monkeypatch.setattr(gguf, "GGUFReader", original_reader)

    def invalid_reader(source, mode):
        reader = original_reader(source, mode=mode)
        tensor = reader.tensors[0]
        reader.tensors[0] = tensor._replace(n_bytes=tensor.n_bytes + 1)
        return reader

    monkeypatch.setattr(gguf, "GGUFReader", invalid_reader)
    with pytest.raises(ValueError, match="payload geometry"):
        GGUFSource(path)
    # Restore the reader and truncate a synthetic file; the official reader
    # rejects the incomplete declared tensor payload before any row decode.
    monkeypatch.setattr(gguf, "GGUFReader", original_reader)
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(path.read_bytes()[:-128])
    with pytest.raises((ValueError, IndexError)):
        GGUFSource(broken)
