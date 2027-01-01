# Research note

## Objective

Reduce stored neural weights and memory traffic while retaining useful model behavior. The format is intended to support groups of matrices and ordinary linear operators first. Supporting additional architectures requires operator adapters, runtime work and evaluation on each architecture.

The first hypothesis is that shared low-rank bases with individual expert coefficients or residuals produce better quality per stored byte than aggressive scalar quantization for some MoE models. A compact representation alone does not establish that inference uses less peak memory or runs faster.

## Relevant research

| Work | Main idea | Evidence and limitation |
| --- | --- | --- |
| [MoBE](https://arxiv.org/abs/2508.05257) | Experts reconstructed from common basis matrices and expert-specific components. | Reports 24–30% parameter reduction with relatively small measured accuracy changes on selected MoE models. |
| [SLBF](https://arxiv.org/abs/2610.09342) and [implementation](https://github.com/ctxGou/MoE-Compression) | Additionally factorize each shared basis to permit richer basis mixtures under a fixed parameter budget. | Reports encouraging downstream metrics without calibration data. Its deployment evaluation notes reconstruction overhead and a memory-throughput tradeoff. |
| [LorExperts and BTExperts](https://arxiv.org/abs/2608.07814) | Cluster experts, keep group anchors and approximate each remaining expert with a private low-rank correction. | Retains expert identities and offers compute sharing. At approximately 50% expert compression, some downstream scores, particularly MMLU, still degrade materially. Co-activation of experts does not imply similar weights. |
| [SVD-LLM](https://arxiv.org/abs/2403.07378) | Activation-aware, truncation-sensitive low-rank compression. | Shows the value of calibration and layer-level correction. A weight reconstruction metric alone can miss downstream behavior. |
| [Neural Weight Compression](https://arxiv.org/abs/2510.11234) | Train a learned codec directly on model weights. | Motivates experiments with compact latent representations and learned correction codecs. Decoder overhead must be included. |
| [Tensor-network compression pipeline](https://arxiv.org/abs/2602.01613) | Alternative structured representations with selective compression. | Provides another design family to test against ordinary matrix factorization. |

SLBF's published average task accuracy table reports these results.

| Model | Total parameter reduction | Original score | SLBF score | Relative score |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B-2507 | 36% | 84.9 | 82.4 | 97.1% |
| Gemma4-26B-A4B-it | 37% | 85.1 | 81.8 | 96.1% |
| Qwen3.5-122B-A10B | 34% | 86.3 | 88.0 | 102.0% |

These are reported research results on the authors' benchmark suite, with total-model parameter reduction as the denominator. They have not measured Nano or established that a particular compressed byte size will retain the same capabilities.

Source — [SLBF §5, Table 2](https://arxiv.org/html/2610.09342v1).

## First representation

For an expert matrix W of shape d_out by d_in, the group shares an input-side basis B of shape r by d_in. Each expert e has its own coefficient matrix A_e of shape d_out by r, so

```text
W_e ≈ A_e B
y_e = (x Bᵀ) A_eᵀ
```

The original expert router selects e as usual. This preserves separately addressable expert operators, although reconstruction may change the output of each operator. Groups can also share an output-side basis by representing the transposed matrices.

For g experts of equal shape, the parameter counts of the original and factorized group are respectively:

```text
original = g * d_out * d_in
factorized = (g * d_out + d_in) * r
ratio = factorized / original
```

This ratio counts scalar parameters. Packed bytes depend on each representation's dtype, scales, element padding, metadata and additional correction terms. A compact output-side basis requires paired dimensions to be exchanged in this expression.

Start with linear algebra and deterministic grouping. Later, compare learned bases, input-activation-weighted objectives, layer-specific and projection-specific rank choices, and residuals. Use an identical held-out set and count every stored factor and scale.

## Nano target: illustrative size model

The [Mistral Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) describe a 95B-class MoE, with routed expert latent dimension 768, expert hidden dimension 4096, 512 routed experts and 10 activated per token.

For a 16-expert group, one 4096 × 768 projection per expert, and a shared basis with the same effective storage cost per scalar as its original weight, rank 128 requires about 16.9% of the original projection parameters. Under idealized assumptions, the factorized part is roughly 5.9 times smaller. Down projections can use an output-side basis to obtain the equivalent count.

The following model-size sketch assumes 53.4 decimal GB initially, with roughly 47.9 GB in the routed expert projections eligible for the same reduction, and 5.5 GB fixed. It assumes equal effective bits per scalar, group size 16, and no private residuals or additional metadata. Rank 128 means the matrix factorization rank.

| Rank | Estimated model bytes (GB) |
| ---: | ---: |
| 384 | 29.7 |
| 256 | 21.7 |
| 192 | 17.6 |
| 128 | 13.6 |

These are arithmetic estimates under a single representation. Higher-precision factors, retained tensors, residuals, runtime buffers and alignment can shift the result substantially. The first target of 25–30 GB with 95% of baseline quality is an experimental acceptance goal. The 13–20 GB range will be explored only where the measured quality-size frontier supports it.

### Verified official checkpoint layout

For [NemoChonk Nano revision `001e8a3`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18), HTTP range reads of the four safetensors headers and the weight index identify 28 main routed banks and one MTP bank, each with all 512 experts and two matrices of logical shapes `[4096,768]` and `[768,4096]`. The files total 63,290,582,542 bytes, including 49,627,004,928 bytes of packed expert weights/scales, 13,656,846,782 bytes of BF16/F32 tensors and 6,730,832 bytes of headers. Only metadata ranges were retrieved. The 53.4 GB scenario above uses a different assumed nonexpert budget.

With these verified dimensions, group size 16, INT4 shared factors, rank 128, K256 vector dictionaries and FP16 scale groups of 64, the following are calculated weight payloads in decimal GB. The ideal nonexpert INT4 column assumes all BF16 tensors achieve 4.25 bits/weight and F32 tensors remain unchanged; actual eligible tensors, alignment and inference allocations require measurement.

| Representation | Expert GB | Original nonexperts included | Ideal nonexpert INT4 included |
| --- | ---: | ---: | ---: |
| Shared rank128 | 5.22 | 18.87 | 8.97 |
| VQ4 + rank128 | 31.49 | 45.15 | 35.24 |
| VQ8 + rank128 | 19.81 | 33.47 | 23.56 |
| VQ16 + rank128 | 13.98 | 27.63 | 17.72 |

The near-20 GB hybrid scenario therefore requires both a much lower-rate base and compressed nonexperts. No quality or runtime result for this checkpoint is established by the sizing calculation.

### Text-only GGUF budget

The user's 53.4 GB baseline matches the published [MXFP4_MOE text GGUF](https://huggingface.co/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/64d2042e3ac9b91ec9b0db412442d1ec0706d785). Its exact file size is 53,382,550,176 bytes; the converter reports 28 routed banks in the text model and separate MTP (3.53 GB) and vision (3.38 GB) files. Using the verified expert geometry, the 28 main banks account for 47.916 GB of MXFP4 payload. Replacing only these with the VQ16 + rank128 representation gives a calculated text-only payload of about **18.96 GB**, including the unchanged GGUF remainder. Including compressed MTP and unchanged vision gives about 24.64 GB. The latter estimates assume the same logical expert geometry, existing nonexpert contents and negligible new container overhead. Actual Nano quality at that rate remains to be measured.

### Factor orientation and byte allocation

For `g` experts of shape `[out,in]`, input-side shared factors store `r*(in+g*out)` scalars. Output-side shared factors use `r*(out+g*in)` scalars with the same rank and a reversed order of the two projections. With rank 128, groups of 16 and INT4 group size 64, Nano `w1` needs 4,508,672 input-side factor bytes or 1,114,112 output-side bytes; `w2` favors the input side at 1,114,112 bytes. Orienting each projection toward the smaller factor payload gives 2,228,224 factor bytes per paired group. With per-group K256 dictionaries and the unchanged text GGUF remainder, calculated text-only payloads are **15.93 GB** at VQ16/VQ16, **18.75 GB** at VQ8/VQ16 and **21.56 GB** at VQ8/VQ8. This releases capacity for higher-rate codebooks in sensitive projections while preserving rank 128. These are size estimates; output-side approximation quality and end-to-end execution require experiments.

## Experiment design

1. **Baseline.** Load the same pinned trained checkpoint, run its normal evaluation and verify that the reference adapter is equivalent before transforming its weights.
2. **Scalar quantization.** Measure a groupwise symmetric INT4 codec with actual packed bytes, FP16 scales and padding. Keep nonexpert weights, inputs and runtime conditions fixed.
3. **Shared basis.** Sweep rank, group size, precision and later private correction size. Include a single-expert factorization as an ablation.
4. **Quality.** Use held-out text for NLL/perplexity and measure teacher token top-1 agreement and KL divergence. On stronger models add reasoning, coding, multilingual and tool-call tasks. Downstream task scores should be reported independently.
5. **Size.** Record actual weight-buffer bytes and serialized file size if files are emitted. Compare the complete model and compressed portion separately, and describe each baseline's effective bits per original parameter.
6. **Performance.** Report matrix-level and end-to-end inference measurements separately, with warm-up, repeats, device, context length, dtype, token counts, elapsed time and measured peak RAM/VRAM when available.
7. **Matched budgets.** Compare competing codecs at similar effective byte budgets. Report the nearest measured points if perfect matching is impossible.

The PyTorch reference may decode packed factor tensors into temporary floating-point tensors. Therefore measured speed applies to the actual evaluated implementation and hardware. A specialized CUDA implementation is a separate milestone. Holding a compact representation in memory and temporarily expanding selected factors is distinct from an implementation that materializes the full reconstructed model.

## Reproducibility and scaling

The initial real-model benchmark uses the MIT-licensed [TinyMoE checkpoint](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained) at revision `0c1d097c964b949bc0092fa8e99c88c325421167`. It is small enough to exercise real expert routing on local hardware. Larger checkpoints require fresh evaluation to assess frontier-model capability retention.

Record random seed, runtime and library versions, fixture revision, complete experiment flags and raw aggregate measurements. Keep calibration and evaluation samples disjoint. Publish results with artifacts small enough for source control, while storing checkpoints and generated large outputs locally.

The next research phase is adaptive per-layer and per-expert ranks, followed by output corrections and compact inference kernels. A GPU runtime can then explore reusing a group basis product across co-activated experts without reconstructing the original dense matrix.
