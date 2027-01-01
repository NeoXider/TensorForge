# Implementation comparison and next experiment

This note records a source inspection of public MoE compression implementations and a concrete experiment following TensorForge's first shared-basis baseline. The inspected repositories were read through GitHub metadata and small text files at pinned revisions. No external implementation was executed, no models were downloaded for this comparison, and no upstream code was copied into TensorForge.

## What the public implementations do

### SLBF — Shared Low-rank Basis Factorization

[Paper](https://arxiv.org/abs/2610.09342) and [repository at ea6254e](https://github.com/ctxGou/MoE-Compression/tree/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02).

**Reuse status:** GitHub reports a null repository license. The pinned tree has no root LICENSE file and the request for one returned HTTP 404. The package metadata has no license declaration. The nested `scripts/eval/mixtral/tasks/LICENSE.lm-eval.md` does not establish a license for the training or runtime code. We can study the paper and observed implementation behavior, then implement the mathematics independently in TensorForge. Copying repository code requires clarification or permission from its rights holder.

#### Training and representation

- [train_lrbase.py](https://github.com/ctxGou/MoE-Compression/blob/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02/train_lrbase.py), class `LRBMoBE`, learns an expert-specific A matrix, shared low-rank U/V bases and expert-specific mixture logits. Each shared basis is built by multiplying U and V, weighted by the expert's softmax mixture, passed through an elementwise nonlinearity and multiplied by A. This is a richer nonlinear parameterization than a fixed shared orthogonal subspace.
- The trainer optimizes weight reconstruction MSE, with normalization options and Adam/AdamW. The source supports alternative schedules, learning-rate groups and orthogonal/gauge-related operations. It does not need token activation traces for this weight-fitting objective.
- [configs/mixtral_slbf_k832.yaml](https://github.com/ctxGou/MoE-Compression/blob/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02/configs/mixtral_slbf_k832.yaml) specifies Mixtral's 32 layers and eight experts, eight shared bases of rank 832, and 8,000 optimization epochs in the checked recipe. The gate and up projections are compressed. Down projections remain unchanged. The reported rank is the inner rank of its basis factorization and must not be interpreted as the rank of the final reconstructed expert.
- [get_hf_model_from_wab.py](https://github.com/ctxGou/MoE-Compression/blob/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02/get_hf_model_from_wab.py) reconstructs standard Hugging Face expert tensors, including optional gauge fixing. Evaluating this materialized checkpoint tests approximation quality. It cannot establish compact execution speed, serialized size or deployment peak memory.

#### Runtime

[models/vllm_mixtral_slbf.py](https://github.com/ctxGou/MoE-Compression/blob/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02/models/vllm_mixtral_slbf.py), class `MixtralSLBFMoEBlock`, is an implemented runtime path for Mixtral. The vLLM plugin targets a specific version historically.

- Gauge-fixed factors store identity pivot rows implicitly. The runtime reconstructs the remaining basis rows using a smaller matrix product, fills pivot rows by scatter and assembles one dense tensor of all unmixed bases for each compressed projection at forward time.
- It selects experts using the original Mixtral routing weights, mixes shared bases only for active experts, and builds their effective basis matrices. Each active expert then computes its input through the private A and effective basis factors in succession, applies the original FFN activation, and uses the ordinary down projection.
- It does not materialize the complete original bank of expert weights for that runtime path. Dense intermediate basis tensors are nevertheless allocated and their construction cost must be measured. Python loops over active expert IDs also remain.
- The checked README describes a pack and unpack workflow but `scripts/build/mixtral/pack_gauge_fixed.py` and `scripts/build/mixtral/unpack_to_materialized.py` were absent from the pinned tree and returned 404. The remaining training, evaluation and runtime files are present. Full end-to-end reproducibility of the documented compact-checkpoint packaging workflow has not been established here.
- [models/vllm_mixtral_naive_moe.py](https://github.com/ctxGou/MoE-Compression/blob/ea6254e666e1fadf6f4c0fac1bb988378f2d4f02/models/vllm_mixtral_naive_moe.py) provides an expert-loop reference path. A fair comparison should include both such a reference and an optimized standard MoE implementation.

The paper's favorable accuracy retention at moderate parameter reduction is interesting evidence for richer bases. Achieving the same accuracy at rank 128 or on Mistral Nano requires a new controlled experiment.

### MoBE — Mixture-of-Basis-Experts

[Paper](https://arxiv.org/abs/2508.05257) and [repository at 7f3501d](https://github.com/inclusionAI/MoBE/tree/7f3501da2a9f7b12d773cb52c454a0be0ceeb185).

**Reuse status:** GitHub reports a null repository license. Root LICENSE is absent (HTTP 404). [LEGAL.md](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/LEGAL.md) describes the governing language for source comments, without granting a repository-wide software license. The generated Qwen model file has an Apache-2.0 header originating from upstream Transformers, which establishes neither the license of every project file nor the terms on every model-specific modification. Treat the trainer and project-specific changes as unavailable for copying pending clarification.

- [train.py](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/train.py) learns expert-specific A matrices and mixtures of shared, full B matrices via weight reconstruction MSE. SLBF additionally factorizes these B matrices.
- [train_group.py](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/train_group.py) permits separate groups of experts and the README recommends two groups for Kimi-K2-Instruct. Grouping is therefore already part of prior work.
- [get_mobe.py](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/get_mobe.py) emits the native compressed model. [get_hf_model.py](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/get_hf_model.py) reconstructs a standard model for compatible serving engines. The latter path expands weights and should not be reported as native compact runtime.
- The project includes native Hugging Face model wrappers for explicit architectures, such as [models/modeling_qwen3_mobe.py](https://github.com/inclusionAI/MoBE/blob/7f3501da2a9f7b12d773cb52c454a0be0ceeb185/models/modeling_qwen3_mobe.py). The reviewed README marks SGLang fused-MoE inference as unimplemented.

### LorExperts and BTExperts

[Paper and method equations](https://arxiv.org/html/2608.07814v1).

The paper links no implementation repository and exact-name GitHub repository searches for LorExperts and BTExperts returned zero hits at inspection time. This does not establish that no other implementation exists. We have no source code or implementation license to verify.

Its mechanism is particularly relevant: experts cluster around local dominant weights, with each member represented as a low-rank delta. The paper describes activation-weighted residual fitting using whitening and SVD. Its observations warn that experts can co-activate while having nearly orthogonal weight vectors. Merging based only on co-activation or raw weight similarity is consequently risky. Some benchmark scores degrade substantially around 50% expert compression, despite preserving the router and improving relative to tested alternatives.

## TensorForge's current baseline

The implementation in [codec.py](../tensorforge/codec.py) fits a top input-side subspace of weight matrices pulled from each contiguous expert group. It computes this using FP32 covariance eigendecomposition, or direct truncated SVD when that is smaller. Each expert receives an independent coefficient matrix. When the basis is stored as packed INT4 or FP16, the coefficients are refitted against the decoded stored basis. [linear.py](../tensorforge/linear.py) exposes a compact two-matmul operator for dense layers.

| Property | TensorForge reference | SLBF/MoBE/LorExperts directions |
|---|---|---|
| Expert identity and router | Preserved | Preserved by their reconstruction approaches |
| Shared representation | One orthogonal input basis per contiguous group | Multiple learned bases and expert mixtures, or local dominant weights and deltas |
| Objective | Weight-space reconstruction, including refit to the encoded basis | Learned weight reconstruction or activation-weighted residual fitting |
| Private corrections | Private coefficients only | Separate anchors, residuals or richer mixtures |
| Rank and grouping | Uniform rank argument and fixed contiguous group size | Model-specific basis rank and configurable groups |
| Runtime | Selected factors decoded temporarily, two linear operations compute the expert projection | Mixtral-specific effective-basis reconstruction and expert-loop runtime, or complete materialization for standard evaluation |
| Lo-fi storage | Actual INT4 nibbles, FP16 scales, padding, payload and serialized accounting | Published factor representations mainly use ordinary floating-point storage |

Our baseline is intentionally simpler. It is an independent structural codec with real packed buffers, not a replication of SLBF's learned nonlinear mixtures. It has no activation calibration, residuals, sensitivity-based allocation or fused CUDA kernel yet.

### First measured evidence

[TinyMoE benchmark report](../results/benchmark_real.json) records the first CPU reference comparison on 409 held-out tokens. Selected results:

| Method | Serialized expert bytes | NLL-derived perplexity | Teacher top-1 agreement | Teacher KL |
|---|---:|---:|---:|---:|
| FP32 teacher | — | 1879.11 | 100% | 0 |
| Groupwise INT4 | 37,643,520 | 1870.56 | 81.42% | 0.0293 |
| Shared basis rank 128, INT4 factors | 12,045,920 | 12103.93 | 6.60% | 2.21 |

The rank-128 expert artifact is about 3.13× smaller than the dense INT4 expert artifact on this run, but incurs severe model-output degradation. This is a small fixture and a short held-out set. It establishes that plain weight-space sharing at this aggressive rank is insufficient for the current model. The reported peak memory of the combined evaluation retains the teacher and other temporary buffers and is not a deployment memory measurement.

## Next hypothesis: activation-weighted adaptive factors with private corrections

The next step should prioritize output fidelity at a fixed serialized budget. Preserve every expert and the router throughout, and independently implement the following mathematical approach.

### 1. Capture routed inputs, with bounded memory

For each compressed projection collect X_e, the activations actually delivered to expert e on calibration prompts. Gate and up projections use the routed hidden states, while the down projection receives the corresponding gated intermediate activation. Do not mix the two input distributions. Accumulate FP32 second moments per expert, online or one layer at a time:

```text
H_e = X_eᵀ X_e / n_e + λ I
```

Regularize and use a shared fallback moment when an expert has too few observed tokens. Set an explicit cap for retained samples and covariance memory. Keep calibration and scoring corpus disjoint.

### 2. Fit a shared activation-aware basis

For a fixed group, use an expert-balanced pooled moment H_g = L_g L_gᵀ. Find the top right singular subspace of the stacked whitened weights W_e L_g. Map that basis back to the original input coordinates. Then encode B in the target representation and fit each A_e against the decoded stored basis B using the expert's own covariance:

```text
A_e = W_e H_e Bᵀ (B H_e Bᵀ + ε I)⁻¹
```

Use a linear solve rather than an explicit inverse. The encoded basis may lose orthogonality or rank, requiring regularization and a stable fallback. The objective is squared output reconstruction error on routed inputs rather than uniform weight reconstruction error.

### 3. Add a low-rank private residual

For the remaining per-expert error E_e = W_e - A_e B, fit a rank-s_e residual by taking a truncated SVD in its own whitened coordinates and mapping back:

```text
W_e ≈ A_e B + P_e Q_e
y = (x Bᵀ) A_eᵀ + (x Q_eᵀ) P_eᵀ
```

Encode P_e and Q_e, and score the fully decoded approximation again. A small optional expert-specific residual may protect directions lost by the group's common subspace. This operator computes a sum of two factorized projections without reconstructing the dense matrix.

Start with shared ranks 64, 96 and 128, and residual ranks 0, 8, 16, 32 and 64 where the overall per-expert nominal rank is at most 128. Treat any residuals beyond rank 128 or dense fallback experts as separately labeled experiments. Rank 128 means matrix decomposition rank, not a 128× compression guarantee. For unequal group budgets or ranks, a versioned codec must store each group's actual rank and residual metadata explicitly.

### 4. Allocate by real bytes and observed error

Establish candidate group/precision/rank configurations. For each candidate, compute its actual serialized byte cost and calibration reconstruction loss. Use greedy marginal improvement in held-out calibration loss per added byte to allocate a fixed global budget, with model-level held-out scoring deciding acceptance. Cap rare-expert underfitting by a minimum quality safeguard or a separately reported higher-rank fallback. Keep expert IDs stable and use contiguous groups as a reproducible baseline before trying functional or weight-based clustering.

Uniform rank 128 applies a different reduction to each shape. Compare the selected rank against each projection's input and output dimensions. For a three-projection expert, treating gate/up and down separately matters. Candidate factors at different bit widths also need accounting for groupwise scales, padding and metadata. No compression multiplier should be inferred solely from nominal matrix rank.

### Narrow ablation plan

**Fixture A:** reuse the already downloaded TinyMoE checkpoint and its pinned revision. First reproduce the existing 12-sentence held-out report with the new adapter to test numerical equivalence. For the extended experiment, create a deterministic calibration split of 64 distinct text samples (up to 128 tokens each) and a disjoint test split of 64 samples (up to 128 tokens each), balanced across text, code and multilingual samples. Publish exact text or immutable dataset row IDs, preprocessing, split hash and seed. Report the exact token count and per-expert calibration coverage.

Prior to the full evaluation, use one early, one middle and one late MoE layer to check intermediate reconstruction and collect memory costs. Fit sequentially on CPU. Keep original model, calibration tensors and one group of weights within a bounded working set.

| Variant | Treatment | Budget/contrast |
|---|---|---|
| A0 | Original teacher and unmodified adapter | Equivalence and quality reference |
| A1 | Dense groupwise INT4, same scale/group layout as packed factors | Dense compact baseline |
| A2 | Contiguous group shared SVD, INT4 factors, rank 128 | Reproduce current results |
| A3 | Independent-expert SVD, INT4 factors | Select nearest payload size to A2 and report exact difference |
| A4 | Shared activation-weighted basis, no residual | Set rank/precision for nearest payload size to A2 |
| A5 | Shared basis + private residual | Select lower shared rank and private correction under A2's serialized budget |
| A6 | Adaptive shared rank + residual allocation | Match total serialized budget of A2, then sweep to nearest A1 budget |

Keep the nonexpert weights, expert count, tokenizer, router configuration, activation capture procedure, eval splits, and CPU/GPU timing conditions fixed across treatments. Report actual chosen ranks, factor bytes, total model bytes, NLL/perplexity, KL teacher divergence, teacher top-1, expert reconstruction metric, token count, prefill/decode speed, and separately isolated runtime peak memory. Evaluate matched byte budgets with actual serialized files and disclose any budget mismatch. An especially useful first milestone is reducing KL and perplexity of rank-128 sharing while preserving a smaller expert artifact than INT4. Equality to the dense INT4 baseline's quality is a later acceptance target.

Once one ablation clearly improves quality per model byte on the full TinyMoE model, run the same method on Granite, with direct model adapters and parity checks. Keep GPU timing optional until resources are actually available. Do not compare PyTorch timing against a highly optimized GGUF runtime as if the two implementations were equivalent.

## Next trained model candidates

The exact repos, revisions, metadata and config were checked through the Hugging Face model API. Gated downloads and full benchmark execution are separate tasks. Neither checkpoint was downloaded here.

| Model | Pinned revision | Safetensors bytes | Architecture |
|---|---|---:|---|
| [Granite 3.0 1B-a400m Instruct](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct/tree/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445) | ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445 | 2,669,283,096 (2.67 GB) | 24 layers, hidden 1024, intermediate 512, 32 experts, top 8, BF16 |
| [Granite 3.0 3B-a800m Instruct](https://huggingface.co/ibm-granite/granite-3.0-3b-a800m-instruct/tree/51ced9b4d6ecb3a6671e2e52c937bc12a4a470a5) | 51ced9b4d6ecb3a6671e2e52c937bc12a4a470a5 | 6,748,626,432 (6.75 GB) | 32 layers, hidden 1536, intermediate 512, 40 experts, top 8, BF16 |

Both metadata entries declare Apache-2.0 and identify the architecture as `GraniteMoeForCausalLM` (`granitemoe`). Granite's expert layouts and routing must be adapted and checked numerically before substituting the compressed projections. The 1B checkpoint is the more practical next candidate, while 3B provides a larger follow-up after the same quality thresholds are met.

## Scope and potential contribution

SLBF already implements learned shared mixtures, and LorExperts already proposes activation-weighted low-rank private corrections. Adaptive rank and shared computation have related prior work. Combining these ideas is an experiment, not evidence of novelty by itself. TensorForge's prospective contribution is the measured, independently implemented combination of packed storage, activation-aware shared projections, adaptive expert-specific corrections, and compact operators at an explicit byte budget, tested on consumer hardware without deleting experts. Reproduce existing comparisons before asserting improvements or universality.
