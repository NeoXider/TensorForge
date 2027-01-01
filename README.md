# TensorForge

**Build smaller neural networks from the weights we already have.**

TensorForge investigates shared tensor bases, low-rank reconstruction and expert-specific corrections for structural neural-weight compression and compact execution on consumer hardware.

The first target is mixture-of-experts (MoE) compression without deleting experts. Rank **128** is the initial factorization target. A 13–20 GB Mistral 5 Nano is a research hypothesis, with quality, memory and throughput measured against the original model and ordinary quantized baselines. The initial full-model quality target is at least **70% of the source model's score on matched held-out tasks**, with 90–100% the research ambition.

## Research mission and orchestration

> Act as TensorForge's technical lead and research orchestrator. Develop a reusable weight representation and runtime, beginning with MoE compression that preserves expert identities. Reproduce published methods, then investigate adaptive rank, shared bases and individual corrections. Measure accuracy, perplexity, teacher-output divergence, serialized size, peak RAM/VRAM and inference speed on identical workloads.
>
> Delegate independent implementation, research and verification tasks through [NeoXider Agents](https://github.com/NeoXider/neoxider-agents). Prefer the best available free OpenCode models, with native GPT agents as a fallback. The orchestrator owns design decisions, reviews diffs and tests, checks measured evidence, manages Git and publishes reproducible artifacts. Advance in verified milestones and protect active user workloads.

## Starting point

- Compact tensor codec and PyTorch reference execution for dense projections and groups of expert matrices.
- Trained fixture — [TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained), pinned to revision `0c1d097c964b949bc0092fa8e99c88c325421167`.
- Compare original weights, byte-packed groupwise INT4 and shared-basis factorization at matching byte budgets where possible.
- Keep large weights and experiment caches local. Publish small, anonymized measurements with configuration and reproduction steps.

The prototype has an initial trained-model benchmark. The Nano size target remains unverified. Read the [research note](docs/research.md) for the numerical rationale, publications and limitations, and the [implementation comparison](docs/implementation-comparison.md) for the inspected source implementations and next ablation.

## Initial benchmark

TinyMoE 99.8M, 409 held-out tokens from 12 texts, two CPU threads, PyTorch reference runtime.

| Method | Full weight payload (MB) | Expert payload (MB) | Perplexity ↓ | Teacher KL ↓ | Decode (tok/s) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 teacher | 399.27 | 283.12 | 1879.1 | 0.0000 | 25.1 |
| Groupwise INT4 | 153.76 | 37.60 | 1870.6 | 0.0293 | 9.6 |
| Shared rank 64 + INT4 | 122.16 | 6.01 | 31837.9 | 3.1574 | 13.0 |
| Shared rank 128 + INT4 | 128.17 | 12.01 | 12103.9 | 2.2137 | 14.9 |
| Shared rank 192 + INT4 | 134.17 | 18.02 | 5423.6 | 1.2638 | 11.2 |

Rank 128 reduced expert payload by 68% relative to dense INT4. Full weight payload fell by 17% because nonexpert weights remained at their original precision. The quality target was missed by a wide margin. Activation-aware fitting and private residuals are the next experiments.

MB denotes decimal megabytes of stored tensor payload, including quantization scales and padding. PyTorch reference decode rates include fixed-prompt prefill and four cached steps, with temporary decoding of selected factors. Peak process memory in the report includes the retained teacher and evaluation buffers, so deployment memory savings remain unmeasured.

See the [real benchmark report](results/benchmark_real.json) for exact bytes and measurements and the [benchmark methodology](docs/benchmark-methodology.md) for reproduction. Initial tests passed 37, with one CUDA-specific test skipped.

## Activation-aware experiment

On the same TinyMoE holdout and payload budget, calibration on 32 disjoint texts reduced rank-128 PPL from 12103.9 to 3246.6. Rank 256 reached PPL 1949.4 at 24.02 MB expert weights (INT4: 1870.6 at 37.60 MB). It still had KL 0.536 and teacher top-1 agreement 40.6% versus INT4 KL 0.029 and agreement 81.4%. Rank 192 was unstable (activation PPL 21030.1). Shared bases have not yet demonstrated acceptable fidelity across ranks. [Raw CPU results](results/benchmark_activation_cpu.json). On a separate 12-text exploratory validation set, rank 128 with QR and ridge 0.01 reached PPL 2027.2 (FP32 1955.9) at the same payload. Teacher agreement was 42.8% and KL 0.741, far behind INT4 (80.6%, 0.029). [Conditioning sweep](results/benchmark_activation_conditioning_cpu.json).

### Independent holdout

Fixed QR settings and budget policies were evaluated on 24 new texts (707 tokens). The best variant under the rank-128 expert budget used QR rank 64 + selected ternary residuals: 126.31 MB total payload, 10.15 MB expert payload, PPL 1816.89, KL 0.730, top-1 39.9%. INT4 used 153.76 MB total / 37.60 MB experts, PPL 1520.15, KL 0.030, top-1 82.9%. Reference cached decode measured 26.2 vs 12.8 tok/s; this compares PyTorch operators, not optimized INT4 kernels. The FP32 PPL was 1514.14. [Raw final holdout results](results/benchmark_final_holdout_cpu.json). In that experiment, adaptive sparse correction was worse and rank-128 weight-space ternary accepted no corrections. A later [exploratory residual-scale experiment](results/benchmark_calibrated_residual_cpu.json) on 20 new texts fitted ternary scales to actual activations. It allowed corrections to all 160 rank-128 expert-projection pairs. PPL fell from 2671.2 to 2228.5, but 148.07 MB total payload was close to the 153.76 MB INT4 baseline (PPL 1982.7). The rank-64 calibrated correction was worse than its weight-space version at the same bytes. This shows why local reconstruction error alone is insufficient. The quality target remains unmet.

### Conventional GGUF CPU baseline

The same TinyMoE checkpoint was converted with the official llama.cpp b13880 Windows CPU release and measured with two CPU threads (zero GPU layers).

| GGUF format | Full file (MB) | Prompt 128 (tok/s) | Generation 32 (tok/s) |
|---|---:|---:|---:|
| F16 | 200.44 | 1042.0 | 154.6 |
| Q4_K_M | 74.82 | 860.9 | 280.6 |
| Q2_K | 61.03 | 1639.9 | 418.0 |

Both K-quants required fallback quantization for 41 of 103 tensors because of the fixture's narrow matrix dimensions. These are complete GGUF files and synthetic llama-bench workloads, with a different measurement scope from the PyTorch expert-codec tests. See [raw GGUF results](results/benchmark_gguf_cpu.json) and the [GGUF methodology](docs/gguf-baseline.md).

### Full-weight comparison

On 24 new texts with exactly the same INT4 nonexpert weights, the full INT4 baseline used 53.16 MB and PPL 1795.41. QR rank64 plus private ternary corrections used 25.71 MB (48.37% of the INT4 payload) and PPL 1954.12 (+8.84%); teacher top-1 agreement was 38.0% versus INT4 72.0%. QR rank128 used 27.57 MB and PPL 2732.46; private rank128 corrections were all rejected by the calibration gate. Reference decode was 3.88 tok/s for rank64 corrections versus 5.31 tok/s for full INT4 (one repeat, includes prefill). [Full-weight report](results/benchmark_full_weight_cpu.json).

### Official WikiText-2 test

With 8192 train calibration tokens and 2048 validation targets, the preselected variants were published in the [immutable test lock](results/benchmark_wikitext_test_lock.json) before fetching the official test split. On 2048 test targets, FP32 PPL was 263.54, expert-only INT4 PPL 264.71 (37.60 MB experts, teacher top-1 89.4%), and the rank-128 weight-ternary variant PPL 302.01 (29.10 MB experts, top-1 69.7%). Rank128 without residual gave PPL 503.81 and rank192 422.37. The best preselected structural variant reduced expert bytes by 22.6% but did not meet the quality target. [Validation](results/benchmark_wikitext_validation_cpu.json) · [Locked test](results/benchmark_wikitext_test_cpu.json).

### Granite 1.3B full-model smoke

On the pinned Granite instruct checkpoint, two fixed texts (55 scored targets) gave BF16 original 2669.26 MB / PPL 16.78, expert INT4 895.07 MB / PPL 24.22, and shared rank128 380.35 MB / PPL 1,193,589.88 with zero teacher top-1 agreement. The unmodified adapter matched original logits exactly. Rank128 compressed the original expert tensors dramatically but was unusable on this functional smoke. Two CPU threads, one timing repeat, fixed BF16 nonexperts; no general quality conclusion from two texts. [Actual larger-model report](results/benchmark_granite_cpu_smoke.json).

### Full-shape vector codebooks and rank-128 correction

On 1,024 new WikiText-2 validation targets, with unchanged FP32 nonexpert weights and three CPU timing repeats:

| Method | Experts (MB) | Full payload (MB) | PPL ↓ | Teacher top-1 ↑ | Cached decode (tok/s) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 283.12 | 399.27 | 236.95 | 100.0% | 47.73 |
| Expert INT4 | 37.60 | 153.76 | 240.66 | 88.1% | 16.53 |
| Shared QR rank128 | 12.01 | 128.17 | 570.61 | 48.0% | 23.40 |
| VQ, 4-D vectors | 19.95 | 136.10 | 274.65 | 65.0% | 6.74 |
| VQ, 4-D vectors + rank128 | 31.96 | 148.11 | 252.56 | 81.1% | 5.47 |

The hybrid reduced expert payload by 15.0% at +4.94% perplexity versus INT4 (teacher KL 0.0784 vs 0.0256). Full payload fell by 3.7% and reference decoding was slower. These are exploratory text metrics. [All ten configurations](results/benchmark_vector_correction_cpu.json) · [Methodology](docs/vector-correction-methodology.md).

On a second 1,024-target validation span, the ordinary VQ4 + rank128 hybrid reached PPL 195.23 versus 190.63 for INT4, at the same 31.96 vs 37.60 MB expert payload. Diagonal activation-sensitive VQ kept exact payload and serialized sizes across all three matched pairs, but PPL increased slightly for each pair (hybrid VQ4: 196.71). [Matched-rate experiment](results/benchmark_vector_correction_activation_cpu.json).

With the remaining eligible weights also packed to INT4, the complete TinyMoE payload was 53.16 MB / PPL 182.76 for full INT4, 47.52 MB / PPL 186.19 for VQ4 + rank128 (10.6% additional byte reduction, teacher top-1 77.9% versus 83.1%), and 34.37 MB / PPL 269.69 for VQ16 + rank128. The lower-rate variant missed the fidelity target. [Complete-weight experiment](results/benchmark_vector_full_weight_cpu.json).

On a new 1,024-target validation span, full INT4 reached PPL 283.75. The ordinary VQ16 + rank128 hybrid gave 476.83 and the inverse-Cholesky feedback variant gave 558.73 at the identical 34.37 MB full payload. None of the 40 proposed alternating updates improved the train-only objective, so the refined variant retained the feedback initialization. [Raw matched-byte results](results/benchmark_feedback_full_weight_cpu.json) · [Methodology](docs/feedback-methodology.md).

A fixed-index [hybrid QAT experiment](results/benchmark_hybrid_healing_stream_teacher_cpu.json) learns dictionary values, scales and INT4 rank128 factors at constant deployment bytes. After 128 train-only CPU updates with streamed FP32 teacher targets, the ordinary VQ16 hybrid improved from PPL 277.28 to 251.00 and teacher top-1 from 53.5% to 58.5% at exactly 34.37 MB; full INT4 scored PPL 171.95. The fixed train-probe KL decreased from 0.594 to 0.312 and final fake-vs-export logit error was zero on the fixed probe. [Methodology](docs/hybrid-healing-methodology.md).

On Granite 1.3B, replacing just layer 0 preserved the other 23 layers and the router. The selected INT4 bank used 26.74 MB / PPL 33.82, and VQ4 + rank128 used 19.45 MB / PPL 36.58 on 256 validation targets. This is a partial-model transfer evaluation. [Granite selected-layer report](results/benchmark_granite_vector_layer0_cpu.json).

The [pinned Nano header-based sizing model](docs/research.md#verified-official-checkpoint-layout) accounts for all 29 routed banks including MTP. With idealized INT4 nonexperts, a VQ16 + rank128 hybrid would require about 17.72 GB of weights; that low-rate variant's quality is unverified.

The published 53.38 GB Nano text-only GGUF uses 28 routed banks. Retaining its existing nonexpert remainder and applying VQ16 + rank128 to those banks gives an illustrative text payload of 18.96 GB. [Text-only sizing](docs/research.md#text-only-gguf-budget).

TensorForge can now retrieve and validate exact MXFP4 byte ranges for selected experts from the pinned official Nano safetensors. Layer 5, experts 0–15, was fetched offline-cache validated at 53,477,376 packed bytes. The local weights are ignored by Git; the [source receipt](results/nano_mxfp4_source_receipt.json) contains only geometry, model revision and hashes. A streamed randomized grouped basis fitter also avoids constructing a full input-width covariance for truncated-rank fits.

An exact streamed expert-axis Gram analysis of those real Nano tensors found mean pairwise cosine similarities of 0.000872 (`w1`) and 0.000823 (`w2`). The shared mean anchor captures about 6.33% of energy, and the leading eight expert-axis directions capture 50.56% and 50.64% respectively. This selected bank exhibits weak full-matrix sharing. [Structural analysis](results/benchmark_nano_structure_cpu.json).

The [actual streamed Nano projection comparison](results/benchmark_nano_slice_streamed_cpu.json) reduced the 53.48 MB selected MXFP4 pair to 15.08 MB with VQ16 + rank128 (18.98 GB extrapolated text payload). Relative squared projection error against decoded MXFP4 was about 0.51 and 0.55 on synthetic probes, so fidelity remains inadequate. At batch 1, the native hybrid processed 857 and 506 expert-input rows/s versus 345 and 335 for native INT4. Sampled process RSS stayed below 370 MB during the streamed run. VQ8 + rank128 reached lower error at 21.36 MB per group, corresponding to 24.61 GB of text weights. These are isolated projection measurements using real Nano weights.

On the same Nano group, storing the `w1` shared factors in output orientation allowed a higher-rate VQ8 base at 8.98 MB versus 9.24 MB for the earlier input-oriented VQ16 hybrid; relative weight SSE fell from 0.508 to 0.333. Paired with input-oriented VQ16 on `w2`, the measured group payload is 14.82 MB and the arithmetic text estimate is 18.75 GB. The energy-weighted paired weight SSE decreases from 0.531 to 0.441. Native batch-1 rates were 836 and 808 expert-input rows/s versus 321 and 345 for the corresponding INT4 kernels in that run. [Actual mixed-orientation slice](results/benchmark_nano_slice_orientation_cpu.json).

A second independently fetched group from the last main routed Nano layer (layer 66, experts 0–15) repeated the 14.82 MB mixed payload. Its paired relative weight SSE improved from 0.545 with uniform input VQ16 to 0.459, and native batch-1 speed was 2.15×/2.00× versus the respective INT4 kernels. Expert-axis structural statistics remained close to layer 5. [Late-layer projection comparison](results/benchmark_nano_slice_orientation_layer66_cpu.json) · [Structural analysis](results/benchmark_nano_structure_layer66_cpu.json) · [Source receipt](results/nano_mxfp4_source_receipt_layer66.json).

A [lossless audit of both cached MXFP4 groups](results/benchmark_nano_mxfp4_lossless_cpu.json) compressed 106.96 MB of original packed archives to 98.91 MB with zlib and verified exact SHA-256 restoration. The derived VQ group64 FP16 scales have only 43/7 unique values in layer 5 and 23/12 in layer 66. Exact indexed scale storage would save about 2.26 MB per paired group (71.9% of its scale bytes), leaving an arithmetic **19.54 GB** text-weight estimate for oriented VQ8/VQ8 if that pattern holds throughout Nano. This is additional lossless scale storage within a lossy weight representation. [Audit methodology](docs/mxfp4-lossless-methodology.md).

The [measured lossless indexed-scale packing comparison](results/benchmark_nano_scale_packing_cpu.json) now confirms the scale savings on actual fitted VQ8/VQ8 hybrid banks from both Nano groups. Each paired payload fell from 17,965,056 bytes to 15,704,164 (layer 5) or 15,704,134 (layer 66), with bitwise-identical reconstructed weights, reference projections and native outputs after roundtrip. The extrapolated text-weight arithmetic is 21.56 → 19.54 GB; its local source-relative weight SSE remains 0.313–0.333. The historical native selected-expert scale-view path was 2.55–3.28× slower at batch 1 and 1.23–1.33× slower at batch 8 than the identical ordinary native hybrid. These are measured projection-slice results, not a full Nano quality, VRAM or generation benchmark. [Scale-packing methodology and direct indexed native reproduction](docs/nano-scale-packing-methodology.md).

The [direct indexed native evaluation](results/benchmark_nano_scale_packing_fused_cpu.json) completed all four fitted projection banks with bitwise parity against ordinary native and selected-view native outputs. Direct indexed execution was 2.10–2.79× faster than its matched selected-view path at batch 1; its median time was 1.073–1.214× the ordinary native kernel at batch 1 and 0.971–1.123× at batch 8. The native kernel eliminates the 98,304-byte Python FP16 selected-scale view per expert call, and introduces a 4,096-byte table-validation bitmap. The exact packed bytes and hypothetical text-weight estimate of 19.5377 GB are unchanged. [Detailed timings](docs/nano-scale-packing-methodology.md#completed-direct-indexed-native-measurements).
A fresh TinyMoE full-model validation study tested activation-aware output factors on gate/up and input factors on down. Ordinary input-side VQ16 + rank128 used 34.37 MB / PPL 325.59; the oriented VQ8/VQ16 mix used 32.58 MB / PPL 315.37, and oriented VQ8/VQ8 used 34.01 MB / PPL 281.85. Full INT4 scored 219.75 at 53.16 MB. These fixed-rate variants retain the expert IDs and requested rank 128; further recovery is necessary for the fidelity target. [Full-weight orientation experiment](results/benchmark_oriented_full_weight_cpu.json).

Fixed-byte QAT supports both orientations, streamed FP32 teacher targets, and an explicitly supplied, independently verified adaptive allocation plan. [Oriented QAT methodology](docs/hybrid-healing-methodology.md).

The [real GGUF slice comparison](results/benchmark_nano_gguf_slice_cpu.json) reads a complete 37.21 GB mixed-quantization GSQ IQ3_XXS Nano file through bounded expert rows. The indexed VQ8 + rank128 paired payloads were 17,297,840 bytes (layer 3) and 17,188,722 bytes (layer 37), giving arithmetic text-weight estimates of 19.95 GB and 19.85 GB with the actual 4,451,637,820-byte nonrouted tensor remainder. Source-relative weight SSE was 0.327–0.342 for the hybrid and 0.0135–0.0186 for newly packed groupwise INT4. The matched direct-indexed native hybrid was 1.43–2.07× faster than native INT4 at batch 1 and 1.69–2.72× at batch 8. These are local matrix projections on selected decoded GGUF weights; complete conversion, runnable model integration and language quality remain unverified. [GGUF row source](docs/gguf-row-source.md) · [GGUF slice methodology](docs/nano-gguf-slice-methodology.md).

The [first physical GGUF overlay](results/benchmark_nano_gguf_overlay_cpu.json) stores the two layer-3 projection groups with all 16 selected experts, 17,297,840 bytes of codec tensors and 36,875,877 serialized bytes including the exact original GGUF header. The stored archive's selected projections matched its loaded codecs bitwise, and explicit resume verified the completed artifact without re-fitting. The portable [GGUF model container](docs/gguf-model-archive.md) supports resumable full conversion with exact nonrouted raw tensors; integration into a full Nano inference engine remains a separate milestone.

Published size baselines include Xylolabs IQ1_S at 21.53 GB and IQ1_M at 24.74 GB, and ISTA-DASLab GSQ-RCO IQ2_XXS at 28.14 GB (2.25 bpw). The 19.85–19.95 GB structural estimate is below these complete GGUF file sizes; a matched full-model accuracy test is still required. [Xylolabs quantizations](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF) · [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).

The [matched extreme-rate overlay comparison](results/benchmark_gguf_group_archive_cpu.json) retains rank128 and groups of 16 experts while widening the scale group to 256 input coordinates. VQ32 stored 6,035,736 bytes for the real paired group (9.86 GB extrapolated); VQ64 stored 4,495,640 bytes (8.48 GB extrapolated). The measured source-relative weight SSE rose to 0.765–0.772 and 0.872–0.877 respectively, compared with 0.336–0.342 for VQ8. Both compact native operators remained faster than the matched native INT4 projection, but the error motivates fixed-budget recovery rather than claiming usable full-model quality. [Methodology](docs/gguf-group-rate-methodology.md).

The [Heretic GSQ-RCO 3.25-bit experiment](results/benchmark_heretic_gguf_group_archive_cpu.json) repeats the paired-group comparison on a distinct completed 40.11 GB GGUF. Its actual nonrouted tensor remainder is 4,483,672,636 bytes. Observed VQ8, VQ32 and two-stage VQ64 payloads extrapolate to 19.98, 9.89 and 9.98 GB of text weights respectively. Relative weight SSE is 0.336–0.340 for VQ8, 0.765–0.772 for VQ32, and 0.806–0.820 for VQ64×2. VQ32 is the better of the two approximately 10 GB initializers on these projections. The complete model's accuracy remains unmeasured.

An [actual adaptive orientation experiment](results/benchmark_adaptive_oriented_streamed_cpu.json) allocates per-layer VQ rates using model-level teacher KL measured on independent train probes, under the uniform mixed variant's exact byte and D8-unit ceilings. On new validation, uniform VQ8/VQ16 used 32.58 MB / PPL 293.03, the additive allocator used 32.29 MB / PPL 280.04, and joint train-only refinement used 32.14 MB / PPL 278.18 (full INT4: 53.16 MB / PPL 201.97). The selected plan retains ten D8 projection units, corresponding to the same hypothetical 18.75 GB Nano text budget. Streamed capture limited resident calibration payload to 28.34 MB rather than 264.31 MB. [Methodology](docs/adaptive-oriented-methodology.md).

The [completed adaptive GPU QAT experiment](results/benchmark_hybrid_healing_adaptive_256_cuda_train.json) used the frozen allocation and 256 train-only Adam updates on an RTX 3090. On the fixed 1,024-target validation corpus, PPL improved from 319.569 to **294.201**, teacher KL from 0.49345 to 0.35079, and top-1 agreement from 58.50% to 63.38%. The ordinary packed initial and healed checkpoints both used exactly **32,137,728 bytes** of full weight payload. FP32 scored PPL 231.396, and full INT4 reached 241.6499 at 53,162,496 bytes. CUDA updates took 615.52 s (641.28 s including fixed train probes); validation and export ran on CPU. The exact scale-index audit of VQ base tensors reduced 9,265,152 bytes to 8,634,478 before healing and to 8,634,758 afterward. These are TinyMoE weight, training and validation results; full Nano fidelity and generation remain research milestones. [CUDA reproduction](docs/hybrid-healing-methodology.md#completed-adaptive-cuda-recovery).

The [low-rate VQ32 QAT experiment](results/benchmark_hybrid_healing_vq32_sg256_cpu.json) used the scale-group-256 recipe with 128 fixed CPU updates on TinyMoE. PPL improved from 456.779 to 415.986, teacher KL from 0.97411 to 0.74419, and top-1 from 45.80% to 48.44% at exactly 26,087,936 full-weight bytes. The packed export retained the original assignments and deployment byte count. Recovery at this rate is still far below the matched INT4 baseline, so additional fixed-byte optimization is required before a 10 GB Nano quality claim.

The [real Heretic fixed-byte refinement](results/benchmark_heretic_gguf_reassignment_refit_cpu.json) alternates [code reassignment](results/benchmark_heretic_gguf_reassignment_cpu.json) with a frozen-VQ rank128 correction refit. Both projection groups accepted both steps: decoded-source relative weight SSE fell from 0.76489 to 0.76079 to 0.75616 (up), and from 0.77227 to 0.76747 to 0.76227 (down). The pair retained exactly 6,034,932 tensor bytes and 6,042,540 serialized group bytes. The improvement is modest at the same 9.89 GB arithmetic weight estimate; downstream Nano task quality is still unmeasured. [Methodology](docs/gguf-reassignment-methodology.md).

### Native CPU lookup pilot

For a real TinyMoE down-projection bank, VQ4 uses 0.67 MB versus 1.25 MB for INT4. Both native kernels used one CPU thread. Batch-1 VQ lookup took 0.152 ms per expert versus 0.290 ms for direct packed INT4 (1.92×); at batch 8 the speedup reached 2.97×. The VQ projection matched the decoded weights within 9.0e-7 absolute output error. These timings characterize the portable matrix kernels. [Native and PyTorch projection results](results/benchmark_native_int4_lookup_cpu.json) · [Build instructions](docs/native-lookup.md).

In the [complete TinyMoE runtime evaluation](results/benchmark_native_model_factors_cpu.json) with unchanged FP32 nonexperts and identical fitted weights for each pair, cached decode reached 35.97 tok/s for native INT4, 52.07 for native VQ4, and 31.07 for VQ4 + native rank128 factors. The hybrid was 4.33× faster than its PyTorch row decoder (7.17 tok/s) and 1.29× faster than its native-base-only path. Each paired native path retained 100% top-1 agreement with its row-decoded reference across all 1,032 logit positions. The hybrid remains 13.6% slower than the native INT4 reference at this workload, while reducing expert bytes by 15.0%. [Earlier base-only run](results/benchmark_native_model_cpu.json).

## Experiment tools

- [Granite 1.3B transfer slice](results/benchmark_granite_slice_cpu.json): all 32 expert down projections and router, raw BF16 33.62 MB, INT4 8.98 MB (relative SSE 0.0124), shared rank128 2.57 MB (SSE 0.5948). This verifies another architecture's tensor codec, without full-model quality evidence.
- [QAT healing](docs/healing.md): fixed 12-step teacher-KL recovery on train-only windows reduced training KL by 49.1%, but held-out validation PPL barely changed (566.46 to 564.29, INT4 176.01) at identical 12.01 MB expert payload. Real exported logits matched fake-quantized logits exactly. [Raw exploratory report](results/benchmark_healing_cpu.json). A larger fixed run on 128 distinct train windows improved separate validation PPL 463.15 to 425.92 (-8.0%), KL 0.952 to 0.794 and top-1 47.7% to 52.0% at unchanged payload. INT4 remained much better (PPL 211.60, top-1 91.6%); reference decode did not improve. [Extended QAT report](results/benchmark_healing_extended_cpu.json).

- [Tensor-train baseline](docs/tensor-train.md): a real TinyMoE expert-bank slice shrank from 9.45 MB to 0.091 MB with rank16 INT4 cores, but relative weight SSE was 0.914. Rank32 INT4 reached SSE 0.721 at 0.309 MB, worse than shared rank128 at a similar payload. [Raw TT results](results/benchmark_tt_slice_cpu.json).

- [Nonlinear mixed bases](docs/mixture-basis.md): on one real projection bank, two compact bases lowered normalized weight SSE from 0.6142 (shared rank128) to 0.3391 at 940096 bytes vs 313344; INT4 achieved 0.0117 at 1253376 bytes. [Raw slice measurement](results/benchmark_mixture_slice_cpu.json).

- [Tensor archive v1–v4](docs/archive-format.md) supports lossless passthrough, packed INT4, input/output shared bases, vector codebooks and both hybrid orientations with lazy tensor and selected-expert linear access. Version 4 adds opt-in exact indexed scales.

- [Private two-bit residual corrections](docs/residual-method.md) preserve expert identities and are available for the next matched-budget ablation.
- [CUDA setup and Granite MoE benchmark](docs/cuda-setup.md) cover the pinned 1.3B checkpoint, adapter and repeatable GPU commands.

## Roadmap

| Milestone | Evidence required |
| --- | --- |
| Reference codec | Deterministic reconstruction, exact stored-byte accounting, numerical fixture tests |
| Trained small MoE | Pinned checkpoint, held-out quality and throughput comparisons |
| Adaptive compression | Rank and group-size sweep with fixed size/quality constraints |
| GPU recovery and execution | Reproduce fixed-byte GPU QAT, then measure packed inference memory and speed with compact operators |
| Nano text weights at approximately 19 GB | Convert all routed groups, verify actual stored bytes and held-out model quality |
| GGUF and full-model runtime | Implement the compact representation in the GGUF/runtime path, then measure generation speed and VRAM against the ordinary baseline |
| Larger checkpoints | Reproducible evaluations of Qwen-class MoE and full Mistral 5 Nano |

## Local development

Use an isolated Python environment or an existing environment that already has PyTorch. Choose a PyTorch build compatible with the intended device.

```sh
python -m venv .venv
# Activate the environment before installation
python -m pip install -e ".[eval,test]"
python -m pytest -q
```

Keep disposable experiment scratch and build artifacts in the ignored local `temp/` directory, and keep model caches in the ignored logical `.cache/` paths.

The reference codec lives in `tensorforge/`. Model-level and matrix-level benchmark scripts live in `benchmarks/`. Run their `--help` for current options. CPU results are valid with the device stated explicitly. GPU experiments should use available memory while leaving existing applications and servers undisturbed.

Third-party checkpoints, datasets and dependencies retain their respective licenses.
