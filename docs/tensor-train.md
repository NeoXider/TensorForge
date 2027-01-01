# Tensor-train matrix baseline

This independent reference codec compresses a single floating weight matrix
using an explicit tensor-train factorization. It is not a model loader or an
optimized tensor-network inference engine.

## Mathematical representation

For a matrix W of shape [O,I], choose input and output mode dimensions:

```
O = product(out_dims)
I = product(in_dims)
len(out_dims) = len(in_dims) = d
```

Reshape W into (o1,...,od,i1,...,id), then permute to (o1,i1,...,od,id)
before combining each pair into one mode. Sequential TT-SVD unfolds the
remaining tensor, retains up to the requested number of leading singular
vectors, stores the left singular vectors as a site, and sends the remaining
singular values times right singular vectors to the next site.

The resulting weight corresponds to the contracted product

`W[o1,...,od; i1,...,id] ≈ G1[:,o1,i1,:] G2[:,o2,i2,:] ... Gd[:,od,id,:]`.

Each Gk has shape [r(k-1), out_k, in_k, rk], with r0 = rd = 1.
The requested scalar rank is a cap for each **interior TT bond**, or a
sequence can provide d-1 independent caps. Actual ranks are clamped to
feasible unfolding dimensions. Sign ambiguity is canonicalized; degenerate
singular values can still admit equivalent subspaces.

This rank differs fundamentally from the rank128 shared-basis MoE codec.
A TT bond rank constrains intermediate mode correlations. Shared-basis
rank constrains the input subspace of each expert group. Equal numbers do
not imply the same parameter capacity, byte budget, or approximation error.

## Storage and reconstruction

`tensor_train_factorize` fits the decomposition with FP32 arithmetic,
then stores either FP16 (default), FP32 (numerical reference), or packed
groupwise INT4 cores. The INT4 mode flattens each core before packing, so
only one final quantization group of padding is needed per core instead
of per-row padding on a rank-one boundary. Mode layout is retained in
metadata, and changing the grouping after packing is unsupported.

`TensorTrainMatrix.nbytes` counts exact resident core payload bytes
including INT4 codes, FP16 scales and padding. It does not count Python
objects or filesystem/safetensors headers. `save` and `load` serialize
only safetensors tensor data and JSON metadata, including explicit mode
dimensions, bond ranks/caps and storage dtype. A file can be measured by
its actual filesystem size. Reconstructing the full W is a diagnostic
operation, not the execution path.

```python
import torch
from tensorforge.tensor_train import tensor_train_factorize, TensorTrainMatrix

w = torch.randn(24, 12, device="cpu")
tt = tensor_train_factorize(
    w, out_dims=[2, 6, 2], in_dims=[3, 2, 2], rank=[4, 3],
    quantize=True, quant_group_size=16,
)
x = torch.randn(3, 12)
y = tt.apply(x)                              # reference compact operation
diagnostic_weight = tt.reconstruct(torch.float32)
print(tt.ranks, tt.nbytes)
tt.save("example-tt.safetensors")
restored = TensorTrainMatrix.load("example-tt.safetensors")
```

## Direct contraction

`apply(x)` flattens the leading batch dimensions and starts with an
input-shaped state plus a size-one left bond. At step k it contracts
the current bond and the next input mode against core Gk; the new output
mode and next bond remain in the state. After the final site the bond
is size one and the output modes reshape into the output feature axis.

At step k, the state after the contraction has

`batch * product(out_dims[:k]) * r_k * product(in_dims[k:])`

elements. The reference operator dequantizes only the current core,
but intermediate tensors may be large and are not represented in the
encoded payload byte count. Approximate arithmetic cost at a site is
the number of output-state elements times r_(k-1) * in_k multiply-adds.
Permuting/contracting intermediate modes also costs memory traffic.
Therefore small TT payloads do not guarantee low peak RAM or improved
latency compared to a dense matrix or a tuned INT4 kernel.

## Illustrative byte arithmetic (not a measured model result)

A TinyMoE-shaped down projection [384,768] can be explicitly split
as out_dims=[8,8,6] and in_dims=[8,8,12]. For all feasible interior
bonds retained at the stated cap, the factor counts are:

| Representation | Scalar core elements | Payload (bytes) |
|---|---:|---:|
| Original FP32 | 294,912 | 1,179,648 |
| Original packed INT4, group 64 | 294,912 | 156,672 |
| TT rank 16, FP16 cores | 18,560 | 37,120 |
| TT rank 16, INT4 flattened cores, group 64 | 18,560 | 9,860 |
| TT rank 32, FP16 cores | 69,888 | 139,776 |
| TT rank 32, INT4 flattened cores, group 64 | 69,888 | 37,128 |

These are analytical storage counts, not measured accuracy or speed. The
matricization, dimension factorization and ranks constrain the subspace and
can badly approximate a general pretrained matrix. FP32 cores with all
feasible bond ranks provide a numerical roundtrip reference; low-rank
truncation and INT4 storage introduce approximation. Unit tests use small
synthetic structured and random CPU tensors and compare direct contractions
against the corresponding reconstructed matrix. A synthetic
[out_dims=[8, 8, 6], in_dims=[8, 8, 12]] matrix of shape [384, 768] is also
exercised with scalar rank caps 16 and 32; caps above the feasible unfolding
ranks shrink, for example cap 100 gives bond ranks (1, 64, 72, 1). The test
suite caps PyTorch to at most two CPU threads. No trained-model inference
or production speed claim is made by this baseline.
