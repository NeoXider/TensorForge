import builtins
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from benchmarks import benchmark_healing_extended as ext
from tensorforge.codec import factorize_group
from tensorforge.healing import TrainableSharedBasis


class NumberTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [int(word) for word in text.split()]


def rows(parts, length, base):
    return [" ".join(str(base + p * 10000 + i) for i in range(length)) for p in range(parts)]


def test_extended_corpora_preserve_calibration_and_use_new_positions(monkeypatch, tmp_path):
    train = rows(8, 1600, 0)
    validation = rows(4, 800, 100000)
    tokenizer = NumberTokenizer()
    calls = []

    def read(split, cache):
        assert cache == tmp_path and split in ("train", "validation")
        calls.append(split)
        return {"train": train, "validation": validation}[split]

    monkeypatch.setattr(ext, "_read_rows", read)
    calibration, updates, evaluation = ext.load_corpus(tokenizer, tmp_path)
    assert calls == ["train", "validation"]
    previous_train = ext.wiki.windows_from_rows(train, tokenizer, "train")
    previous_validation = ext.wiki.windows_from_rows(validation, tokenizer, "validation")
    assert calibration.token_sha256 == previous_train.token_sha256
    assert calibration.input_tokens == 8192
    assert len(updates) == 128 and all(window.shape == (1, 32) for window in updates)
    assert updates[0][0, 0] == 1024 and updates[1][0, 0] == 11024
    assert updates[8][0, 0] == 1056
    train_ids = {int(v) for window in calibration.windows for v in window.flatten()}
    update_ids = {int(v) for window in updates for v in window.flatten()}
    assert len(update_ids) == 4096 and train_ids.isdisjoint(update_ids)
    assert len(evaluation) == 8 and all(window.shape == (1, 129) for window in evaluation)
    assert sum(window.numel() - 1 for window in evaluation) == 1024
    assert evaluation[0][0, 0] == 100513
    old_validation_ids = {int(v) for window in previous_validation.windows for v in window.flatten()}
    new_validation_ids = {int(v) for window in evaluation for v in window.flatten()}
    assert old_validation_ids.isdisjoint(new_validation_ids)
    assert evaluation[0][0, -1] == evaluation[1][0, 0]


def test_offset_reader_rejects_test_split_before_fetch(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def reject_pyarrow(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            pytest.fail("must reject test split before importing pyarrow")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_pyarrow)
    monkeypatch.setattr(ext.wiki, "fetch_split", lambda *_args, **_kwargs: pytest.fail("must not fetch test"))
    with pytest.raises(ValueError, match="train and validation only"):
        ext._read_rows("test", tmp_path)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 5)
        self.embed.requires_grad_(False)
        weights = torch.randn(4, 5, generator=torch.Generator().manual_seed(7))
        self.factor = TrainableSharedBasis(factorize_group(weights, rank=2, quant_group_size=3))

    def forward(self, input_ids, use_cache):
        assert not self.training and not use_cache
        return SimpleNamespace(logits=self.factor(0, self.embed(input_ids)))


def test_training_uses_one_pass_fixed_checkpoints_and_frozen_parameters(monkeypatch):
    torch.manual_seed(3)
    model = ToyModel()
    inputs = [torch.tensor([[i, i + 1, i + 2]]) for i in range(4)]
    teachers = [torch.randn(1, 3, 4) for _ in inputs]
    frozen = model.embed.weight.detach().clone()
    steps = []

    def checkpoint(step):
        steps.append(step)
        return {"step": step}

    monkeypatch.setattr(ext.base, "rss_bytes", lambda: None)
    monkeypatch.setattr(ext.base, "free_ram_bytes", lambda: 5 * 2**30)
    stats = ext.train_once(model, model.factor.parameters(), inputs, teachers, checkpoint,
                           checkpoints=(2, 4), probe_count=2, learning_rate=.01)
    assert steps == [0, 2, 4]
    assert [entry["train_window"] for entry in stats["step_trace"]] == [0, 1, 2, 3]
    assert [entry["step"] for entry in stats["curve"]] == [0, 2, 4]
    assert stats["tensors_receiving_gradients"] == stats["trainable_tensor_count"]
    torch.testing.assert_close(model.embed.weight, frozen, rtol=0, atol=0)
    assert model.embed.weight.grad is None
    model.embed.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="only distinct"):
        ext.train_once(model, model.factor.parameters(), inputs, teachers, checkpoint, checkpoints=(2, 4), probe_count=2)
