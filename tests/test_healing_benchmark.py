from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import benchmark_healing as bench
from tensorforge.codec import factorize_group
from tensorforge.healing import TrainableSharedBasis


def test_fixed_split_selection_is_offline_and_never_opens_test(monkeypatch, tmp_path):
    train = [torch.full((1, 128), i, dtype=torch.long) for i in range(64)]
    validation = [torch.full((1, 129), 100 + i, dtype=torch.long) for i in range(16)]
    calls = []

    def fetch(split, cache, offline=False):
        assert cache == tmp_path and offline and split in ("train", "validation")
        calls.append(split)
        return split

    def load(path, _, split):
        assert path == split
        return SimpleNamespace(windows={"train": train, "validation": validation}[split])

    monkeypatch.setattr(bench.wiki, "fetch_split", fetch)
    monkeypatch.setattr(bench.wiki, "load_windows", load)
    calibration, updates, evaluation = bench.load_corpora(None, tmp_path)
    assert calls == ["train", "validation"]
    assert sum(t.numel() for t in calibration) == 2048
    assert sum(t.numel() for t in updates) == 128
    assert sum(t.numel() - 1 for t in evaluation) == 512
    assert {int(t[0, 0]) for t in calibration}.isdisjoint(int(t[0, 0]) for t in updates)
    assert {int(t[0, 0]) for t in updates} == set(bench.UPDATE_INDICES)
    assert {int(t[0, 0]) for t in evaluation} == {100 + i for i in bench.VALIDATION_INDICES}
    with pytest.raises(ValueError, match="counts"):
        bench.select_windows(train[:-1], validation)


def test_distillation_loss_is_token_normalized_shifted_and_teacher_detached():
    student = torch.tensor([[[1., 0.], [0., 1.], [100., -100.]]], requires_grad=True)
    teacher = torch.tensor([[[0., 1.], [1., 0.], [-100., 100.]]], requires_grad=True)
    expected = F.kl_div(
        student[:, :-1].reshape(-1, 2).log_softmax(dim=-1),
        teacher[:, :-1].reshape(-1, 2).softmax(dim=-1), reduction="batchmean",
    )
    actual = bench.distillation_loss(student, teacher)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert teacher.grad is None
    assert torch.count_nonzero(student.grad[:, -1]) == 0


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 6)
        self.embed.weight.requires_grad_(False)
        weights = torch.randn(4, 6, generator=torch.Generator().manual_seed(7))
        self.factor = TrainableSharedBasis(factorize_group(weights, rank=2, quant_group_size=3))

    def forward(self, input_ids, use_cache):
        assert not use_cache and not self.training
        return SimpleNamespace(logits=self.factor(0, self.embed(input_ids)))


def test_only_factors_updated_and_export_is_equivalent(monkeypatch):
    torch.manual_seed(9)
    model = ToyModel()
    inputs = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[2, 8, 1, 3]])]
    teacher = [torch.randn(1, 4, 4) for _ in inputs]
    frozen = model.embed.weight.detach().clone()
    initial = [p.detach().clone() for p in model.factor.parameters()]
    monkeypatch.setattr(bench.base, "rss_bytes", lambda: None)
    monkeypatch.setattr(bench.base, "free_ram_bytes", lambda: 5 * 2**30)
    model.embed.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="only distinct"):
        bench.train_distillation(model, model.factor.parameters(), inputs, teacher, steps=4)
    model.embed.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="invalid distillation"):
        bench.train_distillation(model, model.factor.parameters(), inputs, teacher, learning_rate=float("nan"))
    training = bench.train_distillation(model, model.factor.parameters(), inputs, teacher, steps=4, learning_rate=.01)
    assert len(training["step_trace"]) == 4
    assert training["tensors_receiving_gradients"] == len(initial)
    assert any(not torch.equal(p, old) for p, old in zip(model.factor.parameters(), initial))
    torch.testing.assert_close(model.embed.weight, frozen, rtol=0, atol=0)
    x = model.embed(inputs[0])
    torch.testing.assert_close(model.factor(0, x), model.factor.export().apply(0, x), rtol=1e-5, atol=1e-6)


def test_expert_adapter_routes_gradients_to_both_factor_banks():
    generator = torch.Generator().manual_seed(19)
    gate = factorize_group(torch.randn(3, 8, 6, generator=generator), rank=2, group_size=2, quant_group_size=3)
    down = factorize_group(torch.randn(3, 6, 4, generator=generator), rank=2, group_size=2, quant_group_size=3)
    initial = bench.base.CompactExperts(F.silu, "shared", basis_gate=gate, basis_down=down)
    trained = bench.build_trainable([initial])[0]
    x = torch.randn(4, 6, generator=generator, requires_grad=True)
    top_k_index = torch.tensor([[0, 1], [1, 2], [2, 0], [1, 0]])
    top_k_weights = torch.full((4, 2), 0.5)
    trained(x, top_k_index, top_k_weights).square().mean().backward()
    assert x.grad is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trained.parameters())
    recovered = bench.export_trainable([trained])[0]
    assert bench.base.compact_bytes(recovered) == bench.base.compact_bytes(initial)
    torch.testing.assert_close(trained(x, top_k_index, top_k_weights), recovered(x, top_k_index, top_k_weights),
                               rtol=1e-5, atol=1e-6)
