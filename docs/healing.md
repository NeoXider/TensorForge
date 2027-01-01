# Quantization-aware factor recovery

Shared low-rank factors preserve expert IDs and reduce deployment bytes, but
the TinyMoE experiments show substantial quality loss from that bottleneck.
`tensorforge.healing` explores repairing the existing representation with
optimization of its shared bases and expert-specific coefficients. It starts
from an existing `SharedBasis`, including both INT4 and FP16 initializers.

## Representation and training

For group `g` and expert `i`, let the shared basis be `B_g` with shape
`[rank, in]` and the private coefficient be `A_i` with shape `[out, rank]`.
Their decoded values initialize registered FP32 `nn.Parameter` objects. The
forward projection is computed with two linear operators:

```
hidden = x @ Q(B_g).T
y_hat  = hidden @ Q(A_i).T
```

`Q` calls the actual symmetric groupwise INT4 packer and decoder, including
FP16 scale rounding, row padding and the signed integer range `[-7, 7]`.
An identity straight-through estimator gives gradients to the FP32 master
factors via `Q(x).detach() + (x - x.detach())`, algebraically equivalent to
`x + (Q(x) - x).detach()` with exact decoded values in forward. This is a differentiable approximation
to optimizing discrete codes; it does not differentiate the rounding or scale
selection rules. Each export repacks the current master factors into the
ordinary `SharedBasis` representation. Rank, group size, expert count and
expert order remain fixed, so the exported tensor payload occupies the same
number of bytes as its INT4 initializer. An FP16 initializer is exported as
INT4 with the same shape metadata. Serialized file size also includes the
existing safetensors format metadata.

```python
from tensorforge.codec import factorize_group
from tensorforge.healing import TrainableSharedBasis, heal_projection

original = factorize_group(weights, rank=128, group_size=4, quantize=True)
trainable = TrainableSharedBasis(original).to(weights.device)
# Examples contain expert IDs, calibration inputs and original projection outputs.
loss_history = heal_projection(trainable, train_examples, steps=50)
deployed = trainable.export()
deployed.save("healed.safetensors")
```

The optional `heal_projection` helper minimizes elementwise MSE over fixed
teacher outputs, using Adam over the registered factors. It receives only
training examples. An independent test needs separate inputs, teacher targets
and quality metrics. The helper is intended for small projection studies;
its unoptimized fake quantization packs and decodes each selected factor in
each forward call. Training holds unpacked FP32 parameters, gradients and
optimizer buffers; those consume considerably more memory than the compact
export. Full-model training, memory-efficient optimizer state and fused
factor kernels remain separate research tasks.

## Next experiment

Freeze the model backbone, router and every uncompressed parameter. Insert
trainable factors for selected expert projections while preserving routing.
Use only a dedicated training calibration corpus disjoint from existing
validation and test inputs. Optimize the teacher-logit KL and the student
next-token NLL, with the exact INT4 forward simulation enabled. Limit training
steps and memory, then export the packed factors and compare them with the
unhealed rank-128 codec and the ordinary packed INT4 baseline. Freeze choices
on validation before opening a fresh test split. Measure the exact serialized
size, quality metrics and reference inference rate on the same inputs.

The current implementation is a synthetic projection-recovery prototype.
It does not establish improved language-model accuracy, runtime acceleration,
larger-model feasibility or the Mistral Nano compression target.
