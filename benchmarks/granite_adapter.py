"""Reference expert-bank replacement for Hugging Face GraniteMoe (Transformers 5).

Only the routed expert projections are changed. The host model's router,
top-k normalization, residual multipliers, attention, embeddings, and output
head remain untouched. This is a research adapter, not a fused GPU engine.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tensorforge.codec import PackedInt4, SharedBasis, factorize_group, pack_int4
from tensorforge.quantized_correction import QuantizedCorrection
from tensorforge.vector_codebook import VectorCodebook


ExpertCodec = SharedBasis | VectorCodebook | QuantizedCorrection


@dataclass(frozen=True)
class GraniteExpertWeights:
    """Fused gate/up and down banks, each stored in [expert, out, in] order."""

    gate_up: torch.Tensor
    down: torch.Tensor

    @property
    def num_experts(self) -> int:
        return int(self.gate_up.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.gate_up.shape[2])

    @property
    def intermediate_size(self) -> int:
        return int(self.down.shape[2])

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.gate_up, self.down))


def extract_granite_experts(original: nn.Module) -> GraniteExpertWeights:
    """Read the loaded GraniteMoeExperts module's fused projections.

    Transformers 5 converts older checkpoint layouts during load. Raw legacy
    input_linear/output_linear modules are rejected to avoid guessing axes.
    """
    gate = getattr(original, "gate_up_proj", None)
    down = getattr(original, "down_proj", None)
    if not isinstance(gate, torch.Tensor) or not isinstance(down, torch.Tensor):
        raise TypeError("expected loaded GraniteMoeExperts with fused gate_up_proj and down_proj")
    if gate.ndim != 3 or down.ndim != 3:
        raise ValueError("Granite expert banks must be 3D")
    e, twice_inter, hidden = map(int, gate.shape)
    if e <= 0 or hidden <= 0 or twice_inter <= 0 or twice_inter % 2:
        raise ValueError("invalid Granite gate/up shape")
    inter = twice_inter // 2
    if tuple(down.shape) != (e, hidden, inter):
        raise ValueError("Granite down/gate-up shapes disagree")
    if getattr(original, "num_experts", e) != e:
        raise ValueError("Granite expert count does not match router bank")
    if getattr(original, "hidden_dim", hidden) != hidden or getattr(original, "intermediate_dim", inter) != inter:
        raise ValueError("Granite expert dimensions disagree with module metadata")
    if not gate.is_floating_point() or not down.is_floating_point():
        raise TypeError("expected floating-point original weights")
    if gate.device != down.device or gate.dtype != down.dtype:
        raise ValueError("expert projections must share dtype and device")
    return GraniteExpertWeights(gate.detach(), down.detach())


def granite_expert_slots(model: nn.Module) -> list[nn.Module]:
    """Return each MoE owner of a loaded GraniteMoeModel/GraniteMoeForCausalLM.

    Callers can replace slot.experts and restore it afterwards; slot.router is
    always left intact. Refuse unsupported architectures or layouts.
    """
    if getattr(getattr(model, "config", None), "model_type", None) != "granitemoe":
        raise TypeError("expected a loaded GraniteMoe model (model_type=granitemoe)")
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("Granite model has no decoder layers")
    slots: list[nn.Module] = []
    for layer in layers:
        owner = getattr(layer, "block_sparse_moe", None)
        if not isinstance(owner, nn.Module) or not isinstance(getattr(owner, "router", None), nn.Module):
            raise TypeError("expected Granite block_sparse_moe with an existing router")
        if not isinstance(getattr(owner, "experts", None), nn.Module):
            raise TypeError("expected Granite MoE owner with experts module")
        slots.append(owner)
    return slots


class GraniteCompactExperts(nn.Module):
    """Granite expert-bank reference projection and weighted scatter.

    Build via build_granite_compact or build_granite_encoded, on the target
    device, after moving the original model to that device. Packed objects
    are held outside parameters; relocating the outer model afterwards is
    deliberately unsupported.
    """

    def __init__(
        self,
        weights: GraniteExpertWeights,
        act_fn,
        mode: str,
        device: torch.device | str,
        rank: int = 128,
        group_size: int = 4,
        quant_group_size: int = 64,
        quantize: bool = True,
        *,
        encoded: tuple[ExpertCodec, ExpertCodec] | None = None,
    ):
        super().__init__()
        self.num_experts = weights.num_experts
        self.hidden_dim = weights.hidden_size
        self.intermediate_dim = weights.intermediate_size
        self.act_fn = act_fn
        self.mode = mode
        self.original_nbytes = weights.nbytes
        self._device = torch.device(device)
        self.gate_up: torch.Tensor | tuple[PackedInt4, ...] | ExpertCodec
        self.down: torch.Tensor | tuple[PackedInt4, ...] | ExpertCodec
        if encoded is not None and mode != "encoded":
            raise ValueError("pre-fitted codecs require encoded mode")
        if mode == "identity":
            # Detached tensors can share the original's storage on the same
            # device. No parent model or dense expert parameters are retained.
            self.gate_up = weights.gate_up.to(device)
            self.down = weights.down.to(device)
        elif mode == "int4":
            self.gate_up = tuple(pack_int4(w, quant_group_size).to(device) for w in weights.gate_up)
            self.down = tuple(pack_int4(w, quant_group_size).to(device) for w in weights.down)
        elif mode == "shared":
            self.gate_up = factorize_group(
                weights.gate_up, rank, group_size, quantize, quant_group_size=quant_group_size
            ).to(device)
            self.down = factorize_group(
                weights.down, rank, group_size, quantize, quant_group_size=quant_group_size
            ).to(device)
        elif mode == "encoded":
            if encoded is None:
                raise ValueError("encoded mode requires pre-fitted gate/up and down codecs")
            requested = torch.device(device)
            actual = weights.gate_up.device
            if (actual.type != requested.type
                    or (requested.type != "cpu" and requested.index is not None and actual.index != requested.index)):
                raise ValueError("original expert weights must match the requested codec device")
            for codec, original_bank in zip(encoded, (weights.gate_up, weights.down), strict=True):
                if not isinstance(codec, (SharedBasis, VectorCodebook, QuantizedCorrection)):
                    raise TypeError("expected SharedBasis, VectorCodebook or QuantizedCorrection")
                if codec.shape != tuple(original_bank.shape):
                    raise ValueError("pre-fitted codec shape must match the Granite projection bank")
                if self._storage_device(codec) != actual:
                    raise ValueError("pre-fitted codec device must match the original expert weights")
            self.gate_up, self.down = encoded
        else:
            raise ValueError("mode must be identity, int4, shared, or encoded")
        # Normalize CUDA device index (cuda and cuda:0 are equivalent).
        self._device = self._storage_device(self.gate_up)

    @staticmethod
    def _storage_device(bank) -> torch.device:
        if isinstance(bank, torch.Tensor):
            return bank.device
        if isinstance(bank, SharedBasis):
            devices = {matrix.device if isinstance(matrix, torch.Tensor) else matrix.codes.device
                       for group in bank.groups for matrix in (group.basis, *group.coefficients)}
            if len(devices) != 1:
                raise ValueError("all shared factors must use the same device")
            return devices.pop()
        if isinstance(bank, VectorCodebook):
            return bank.codes.device
        if isinstance(bank, QuantizedCorrection):
            return bank.base.codes.device
        return bank[0].codes.device

    @property
    def storage_objects(self) -> tuple[PackedInt4 | ExpertCodec, ...]:
        if self.mode == "int4":
            return (*self.gate_up, *self.down)
        if self.mode in ("shared", "encoded"):
            return (self.gate_up, self.down)
        return ()

    @property
    def nbytes(self) -> int:
        """Exact tensor payload; Python/container/serialization overhead excluded."""
        if self.mode == "identity":
            return self.original_nbytes
        return sum(obj.nbytes for obj in self.storage_objects)

    def _project(self, bank, expert: int, inputs: torch.Tensor) -> torch.Tensor:
        if isinstance(bank, (SharedBasis, VectorCodebook, QuantizedCorrection)):
            return bank.apply(expert, inputs)
        if isinstance(bank, torch.Tensor):
            return F.linear(inputs, bank[expert].to(dtype=inputs.dtype))
        return F.linear(inputs, bank[expert].dequantize(dtype=inputs.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_dim:
            raise ValueError("hidden states must have shape [tokens, hidden_size]")
        if (
            top_k_index.ndim != 2
            or top_k_index.shape != top_k_weights.shape
            or top_k_index.shape[0] != hidden_states.shape[0]
            or top_k_index.dtype != torch.long
        ):
            raise ValueError("routing indices/weights must have matching [tokens, top_k] shape")
        if not hidden_states.is_floating_point() or not top_k_weights.is_floating_point():
            raise ValueError("hidden states and route weights must be floating point")
        if any(t.device != self._device for t in (hidden_states, top_k_index, top_k_weights)):
            raise ValueError("inputs must match the codec device; build the adapter on the target device")
        result = torch.zeros_like(hidden_states)
        if not top_k_index.numel():
            return result
        # The newer Granite eager implementation also accepts num_experts as
        # an ignored padding route; it cannot refer to a real expert.
        if (top_k_index.min() < 0 or top_k_index.max() > self.num_experts):
            raise IndexError("routing index outside bank (except num_experts padding sentinel)")
        for expert in torch.unique(top_k_index).tolist():
            if expert == self.num_experts:
                continue
            # Preserve the host order within each expert: slot first, token
            # second. This also handles duplicate routes without losing mass.
            slot, token = torch.where(top_k_index.T == expert)
            gate, up = self._project(self.gate_up, expert, hidden_states[token]).chunk(2, dim=-1)
            activated = self.act_fn(gate) * up
            routed = self._project(self.down, expert, activated)
            weighted = routed * top_k_weights[token, slot].unsqueeze(-1)
            result.index_add_(0, token, weighted.to(result.dtype))
        return result


def build_granite_compact(
    original: nn.Module,
    mode: str,
    device: torch.device | str = "cpu",
    *,
    rank: int = 128,
    group_size: int = 4,
    quant_group_size: int = 64,
    quantize: bool = True,
) -> GraniteCompactExperts:
    """Replace only the loaded expert bank; leave owner.router and layers intact."""
    weights = extract_granite_experts(original)
    act_fn = getattr(original, "act_fn", None)
    if not callable(act_fn):
        raise TypeError("Granite expert activation must be explicit and callable")
    return GraniteCompactExperts(
        weights, act_fn, mode, device, rank, group_size, quant_group_size, quantize
    )


def build_granite_encoded(
    original: nn.Module,
    gate_up_codec: ExpertCodec,
    down_codec: ExpertCodec,
    device: torch.device | str = "cpu",
) -> GraniteCompactExperts:
    """Attach pre-fitted expert banks without refitting, copying or router changes.

    Both codec shapes and their existing storage devices must match the
    loaded original projections. Fit and move the codecs outside this
    helper; it stores only the supplied compact codec objects.
    """
    weights = extract_granite_experts(original)
    act_fn = getattr(original, "act_fn", None)
    if not callable(act_fn):
        raise TypeError("Granite expert activation must be explicit and callable")
    return GraniteCompactExperts(weights, act_fn, "encoded", device, encoded=(gate_up_codec, down_codec))
