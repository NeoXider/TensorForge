# Nonlinear mixtures of shared compact bases

The original TensorForge codec has one common orthogonal basis per expert group. Every resulting expert's effective matrix rank is capped by that basis rank. The initial TinyMoE experiments show significant downstream degradation at an aggressive rank of 128. This feasibility prototype tests a richer structural representation while preserving the original expert identities.

The implementation in [tensorforge/mixture.py](../tensorforge/mixture.py) was written independently from the mathematical concept of learned shared-basis mixtures. The published [MoBE](https://arxiv.org/abs/2508.05257) and [SLBF](https://arxiv.org/abs/2610.09342) papers provide related concepts. See the [implementation comparison](implementation-comparison.md) for limitations and code reuse status. No upstream implementation code was reused.

## Mathematical representation

Given a group of g weights W_e of original shape d_out × d_in, orient each matrix so its smaller feature dimension is on the row side. Call that dimension m = min(d_out,d_in), with n = max(d_out,d_in). Let Z_e denote the oriented weight normalized by its expert-specific RMS scale s_e.

The prototype stores a private square transform A_e of shape m × m, private mixture logits z_e, and k shared factor pairs U_j and V_j of shapes m × r and r × n. Its reconstructed normalized matrix is:

```text
alpha_e = softmax(z_e)
C_j = U_j V_j
B_e = phi(sum_j alpha_e,j C_j)
Ẑ_e = A_e B_e
```

Here phi is elementwise SiLU in the nonlinear variant and the identity in the linear ablation. Multiply by s_e and undo the orientation to obtain the expert's approximate full weight.

Rank r caps each product C_j. A linear mixture of k rank-r products has rank at most min(m,n,kr), and applying elementwise nonlinearity can produce higher rank because it changes individual matrix entries. Therefore the nonlinear representation with basis rank 128 can express matrices whose effective rank exceeds 128. It is not equivalent to relabeling the original rank-128 SVD. The tests include a rank-one shared basis for which SiLU produces a higher-rank matrix.

An expert's mixture coefficients are learned from the weight reconstruction objective, rather than predicted from individual tokens. They are distinct from the original MoE router weights and the expert identity stays intact.

## Fitting

The fitter works with small CPU groups of the pretrained weights using weight-space reconstruction MSE. It performs no full-model training and consumes no language-model calibration corpus.

1. Normalize each expert by a stable RMS scale. Zero groups are handled explicitly.
2. Assign experts to deterministic subgroup anchors and initialize their mean matrices using truncated SVD with balanced U/V factors. Initialize the mixture logits to favor the corresponding anchor.
3. Fit each private A_e with regularized least squares for its initial effective mixed basis.
4. Optimize the private A_e, logits z_e and shared U/V factors together using a small fixed number of Adam steps on normalized weights only. Track the best finite objective. Inference orientation is retained throughout.
5. Encode the factors into packed INT4 or FP16 matrices, with FP16 mixture logits and FP32 expert normalization scales. Refit each private transform against the actual decoded mixture and retain the better of the two encoded private candidates.
6. Evaluate the encoded initial and encoded trained groups, and retain whichever achieves lower measured normalized weight MSE.

This last comparison is important because quantizing a fitted representation may change the result. The stored objective statistics report the actual selected encoded matrices, including quantization and scale rounding.

The method uses the same broad parameterization family as related research, but this implementation starts from deterministic mean/SVD initialization, fits only small contiguous groups, uses a deliberately short optimizer schedule, and checks the packed representation itself. The prototype does not implement SLBF's gauge fixing, its published model-specific schedules, learned grouping, activation-weighted residuals, or an optimized serving plugin. Its simple square transforms can dominate the storage budget, especially on nearly square projections.

## Payload accounting and execution

The uncompressed group contains gmn coefficients. The representation uses:

```text
private transforms = g m²
shared basis products = k r (m+n)
mixture logits = g k
normalization scales = g
```

These are coefficient counts. Actual storage additionally depends on precision, packed quantization scales and padding. The public `nbytes` property sums actual stored buffers, including both FP16 logits and FP32 normalization scales. It does not include stat/object overhead or temporary inference operands. Compare measured safetensors file sizes when file-size budgets are required.

The square private transform cost is substantial. For example, with 16 experts, dimensions 768 × 4096, two bases and rank 128, the structural coefficients (before accounting for precision) require roughly 21.2% of those of the original matrices. The corresponding idealized single-common-basis factorization uses about 16.9%. Whether the richer representation justifies the extra coefficients depends on measured output quality.

The reference `apply` operation computes the selected expert's effective basis and then uses separate matrix products for A and B. When the original matrix was transposed, those products are applied in reverse order with the required transpositions. The implementation materializes the mixed basis for one selected expert, potentially the size of one oriented original matrix. It does not multiply A and B into a dense full expert matrix on the direct execution path, and it does not reconstruct the bank of all expert matrices. However, decoding U/V and multiplying their products can be expensive in memory and time. This is a feasibility prototype for studying the matrix representation and should not be assumed to provide deployment throughput benefits.

## Usage

```python
from tensorforge.mixture import fit_mixture_group, MixtureBasis

# W is a pretrained floating CPU expert bank [experts, out, in].
codec = fit_mixture_group(
    W,
    basis_rank=128, basis_count=2, group_size=4,
    steps=20, quantize=True, nonlinear=True,
)
print(codec.nbytes)
print(codec.groups[0].stats)
y = codec.apply(expert_idx, x)
codec.save("mixture.safetensors")
restored = MixtureBasis.load("mixture.safetensors")
```

The optional `nonlinear=False` parameter provides a linear multi-basis ablation. Setting `steps=0` keeps the deterministic initialization and post-encoding refit. Requested ranks clamp to the smaller matrix dimension and basis counts clamp to the number of experts in the last or short group.

Safe standalone serialization stores the factors, mixture logits, scales and explicit versioned metadata in one safetensors file. No pickle loading is used. It is separate from the current whole-model tensor archive format. The fit statistics record the observed normalized weight objective at creation time. They cannot be independently remeasured from the encoded file without access to the original expert weights.

## Narrow evaluation plan

Before trying a complete trained checkpoint, compare a small real expert bank against the existing single shared-basis codec, using identical weights, group size, device and precision.

| Variant | Treatment |
|---|---|
| Single shared basis | Existing orthogonal subspace, private low-rank coefficients |
| Linear mixture, steps 0 | Learned-format representation with SVD initialization and encoded refit |
| Linear mixture, steps 20 | Same representation with weight-space optimization |
| Nonlinear mixture, steps 0 | Add SiLU to the shared basis mixture |
| Nonlinear mixture, steps 20 | Combined nonlinear representation and short optimization |

Measure actual payload and serialized bytes for each setting. Select parameter choices at comparable byte budgets, since the rank names refer to different structures. Compare normalized reconstruction MSE, direct expert output error on identical inputs, and reference execution time separately from fitting duration and peak working set. Report exact matrix shape, expert count, group size, basis count, rank, steps, seed or deterministic initialization rule and precision.

If the nonlinear variant offers better quality at a comparable byte budget, run a separate downstream language-model ablation, keeping nonexpert weights and the original router fixed. A lower weight MSE alone cannot establish better downstream capability retention. Negative results at the same budget are useful for selecting the matrix shapes and representations to investigate next.

## Verification

```powershell
py -3.13 -m pytest -q tests/test_mixture.py
```

The synthetic CPU tests cover fitting-objective selection, determinism, linear and nonlinear rank behavior, transpose orientation, execution equivalence, expert identity, storage accounting, and safetensors round trips. Model-level benchmarking and heavy real-weight experiments are separate milestones.
