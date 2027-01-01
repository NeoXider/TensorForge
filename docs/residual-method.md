# Low-bit private expert corrections

The original shared-basis codec uses rank-limited factors for each expert. This reference extension retains those factors and gives each expert the option of a private, independently packed ternary correction. It addresses the severe accuracy degradation measured with rank-128 sharing in the first TinyMoE comparison.

The implementation lives in [tensorforge/residual.py](../tensorforge/residual.py). It is an experiment against the existing packed INT4 baseline. Full-model quality and throughput remain to be measured with this representation.

## Representation

For expert e, let A_e and B_g be the decoded private coefficient and shared basis matrices already provided by the original codec. Form the residual against the **decoded stored** factors:

```text
Ŵ_e = A_e B_g
D_e = W_e − Ŵ_e
W̃_e = A_e B_g + T_e
```

T_e is either a packed ternary approximation of D_e or absent. The router and the expert count remain unchanged. The shared basis retains its requested rank (128 by default, with existing shape-dependent clamping). A dense private residual can increase the effective rank of the final approximate weight, so rank 128 describes the shared subspace.

The reference forward operator calculates the shared low-rank projection directly and, if selected, decodes the expert's private residual temporarily and adds its linear projection:

```text
y = (x B_gᵀ) A_eᵀ + x T_eᵀ
```

The combined original dense weight matrix is not materialized in this direct path. The correction itself is decoded to a dense temporary matrix, along with the compact basis and coefficient factors when those need decoding. A fused device kernel would be a later optimization.

## Ternary coding and scales

Each row contains fixed-size groups of input coefficients, normally 64 per group. Every entry takes one of three values, -s, 0, or +s, where s is a stored FP16 group scale.

For a fixed count k of nonzero entries, the optimal nonzero subset in weight-space squared error consists of the k largest residual magnitudes in that group. Its unconstrained scale is their mean. The encoder considers the candidate scale for every k from one through the group size, rounds each to finite FP16 precision, and evaluates the corresponding reduction in squared error. The zero representation is also available. Given the selected stored scale, the nearest ternary value is chosen for every entry.

This is a deterministic groupwise scale search. The stored FP16 rounding is included in candidate evaluation. Sorting is performed in bounded batches of groups. It minimizes weight-space error per group. Activation calibration is used separately for input-factor estimation and accepting or rejecting the encoded correction.

Symbols 0, 1, and 2 represent -1, 0, and +1 respectively. Symbol 3 is reserved and invalid. A byte holds four two-bit symbols, least-significant bits first. Padding uses the zero symbol and is included in the byte count.

For a residual matrix of O output rows, I input columns, and quantization group size G, set Q = ceil(I/G). Its exact resident payload is:

```text
codes  = ceil(O * Q * G / 4) bytes
scales = 2 * O * Q bytes
total  = codes + scales
```

For large aligned rows with group size 64, the residual alone uses approximately 2.25 bits per original coefficient including scales. The full expert payload also includes the shared factors and private coefficients.

## Correction selection at a byte budget

With calibration samples X_e, acceptance scores the average squared output error per observed input row. Experts with no nonzero calibration observations use squared weight reconstruction error instead. Without calibration, every expert uses weight error. Calibration-conditioned and fallback weight-error gains have different scales, so sparse calibration coverage should be reported when comparing a mixed allocation.

The candidate is accepted only when its decoded version improves the corresponding measured objective. Under a byte budget, the base must fit first. The remaining bytes constrain the number of residuals. Every candidate has the same encoded dimensions and therefore the same actual payload cost within a given bank. The allocator keeps the highest measured improvements per byte, with expert index as the deterministic tie breaker. This is optimal for the supplied fixed-cost candidate set, without establishing that the base rank, grouping and residual format jointly minimize quality loss.

The `ResidualBasis.nbytes` value is actual resident factor and correction tensor payload. A serialized file additionally contains a header and metadata. Compare actual file sizes when the operative budget is serialized bytes.

## Usage

```python
from tensorforge import factorize_group, pack_int4
from tensorforge.residual import residual_factorize_group

# W is a pretrained floating expert bank [experts, out, in].
reference_bytes = sum(pack_int4(w, group_size=64).nbytes for w in W)
base = factorize_group(W, rank=128, group_size=4, quantize=True)
codec = residual_factorize_group(
    W,
    rank=128,
    calibration=expert_input_samples,
    residual_bits=2,
    byte_budget=reference_bytes,
    quant_group_size=64,
)

# To add private corrections to an existing base, without fitting it again:
reuse = residual_factorize_group(
    W, prefit=base, calibration=expert_input_samples,
    byte_budget=reference_bytes,
)
assert codec.nbytes <= reference_bytes
assert reuse.nbytes <= reference_bytes
y = codec.apply(expert_idx, x)
codec.save("expert-bank.safetensors")
```

When calibration is provided and no prefit basis is passed, the reference activation-aware codec fits the base. Passing a prefit basis reuses its rank, grouping and precision. In that case, `calibration` scores only the new residuals. The currently supported residual precision is two-bit ternary. A budget smaller than the selected base payload raises an error instead of silently exceeding the limit or removing experts.

`PackedTernary` and `ResidualBasis` support safetensors save/load, using explicit versioned metadata and separate tensor buffers. No Python pickle is used. Error statistics in a serialized artifact record the objective measured during fitting. Loading restores the stored representation without access to the original weights or calibration set, so those statistics cannot be independently re-evaluated by the loader.

## Proposed matched-payload comparison

1. Reuse the pinned TinyMoE teacher and existing evaluation/calibration splits.
2. Record dense packed INT4 expert bytes per projection bank. Apply that exact resident budget to an ordinary rank-128 base plus ternary private corrections, then to an activation-aware rank-128 base plus the same corrections.
3. Keep the uncompressed nonexpert weights and router identical. Measure share-only factorization, share-plus-residual variants and dense INT4. Report actual chosen residual expert IDs, residual bytes, complete weight bytes and serialized file sizes.
4. Compare teacher KL, perplexity and teacher top-1 on the identical held-out tokens. Compare the CPU/GPU reference forward and decode speeds, valid memory measurements, and calibration coverage.
5. If denser corrections substantially recover quality, sweep smaller fixed budgets and independently compare the sparse correction in `tensorforge/adaptive.py`.

The first decision is whether the ternary correction can materially recover lost quality at the original INT4 payload limit. If it cannot, the result gives a useful constraint on residual precision, group size and basis choices. The experiment does not yet establish a 95% quality target or frontier-model retention.

## Verification

```powershell
py -3.13 -m pytest -q tests/test_residual.py
```

These are local CPU tests for actual packed byte counts, scale search, padding, candidate selection under budgets, calibration rejection, direct execution, expert identity, and safetensors round trips of mixed base representations. Larger model evaluations are a separate step.
