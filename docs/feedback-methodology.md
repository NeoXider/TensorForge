# Full-weight Hessian feedback and shared-correction study

## Research objective

The low-rate vector-codebook experiments established an actual storage tradeoff
on TinyMoE. A vector dictionary with 256 entries over 16-coordinate blocks
uses only 0.5 index bits per weight before scales and dictionary bytes. Adding
rank-128 shared factors improves capacity, but the prior ordinary VQ16 hybrid
had substantially higher perplexity than full INT4 on its evaluated
validation span. The next experiment asks whether Hessian-guided error
feedback and alternating refits improve quality at the same actual stored
weight bytes.

## Related work and method

- [GPTQ, Frantar et al. (2022)](https://arxiv.org/abs/2210.17323) applies
  approximate second-order information to sequential weight quantization.
  [Reference implementation](https://github.com/IST-DASLab/gptq).
- [CALDERA, Saha et al. (2024)](https://arxiv.org/abs/2405.18886) optimizes a
  quantized matrix plus quantized low-rank factors under an activation-weighted
  criterion. [Reference implementation](https://github.com/pilancilab/caldera).
- [QuIP#, Tseng et al. (2024)](https://arxiv.org/abs/2402.04396) combines
  block LDLQ vector rounding, randomized Hadamard incoherence, lattice
  codebooks and finetuning. [Reference implementation](https://github.com/Cornell-RelaxML/quip-sharp).
- [VPTQ, Liu et al. (2024)](https://arxiv.org/abs/2409.17066) develops
  second-order optimization for very low-rate long-vector quantization,
  including channel-level refinement and residual/outlier treatments.
  [Reference implementation](https://github.com/microsoft/VPTQ).

TensorForge independently implements a simpler CPU reference. Start with the
ordinary deterministic K256 shared vector dictionary and stored FP16 row-group
scales. For each expert's train input matrix `X`, form the normalized
regularized covariance `H = X.T X / mean(diag(X.T X)) + ridge I`, and an upper
triangular Cholesky factor `U` satisfying `U.T U = H^-1`. For a vector block
`b:end`, transform its target and dictionary by a right-triangular solve with
`U[b:end,b:end]`. Assign a nearest stored codeword in that transformed space.
The decoded block error then updates the remaining unencoded columns through
`U[b:end,end:]`. The original expert's indices remain if its actual decoded
regularized reconstruction error would increase. Missing or zero inputs,
invalid numerical factorizations and blocks crossing scale groups fall back to
the ordinary codec. Only the resulting dictionary, indices and scales are
stored.

The hybrid represents the expert as a quantized base `Q` plus factors `C B`,
where `B` is shared by four consecutive experts and has rank at most 128.
`C` is expert-specific. For base-first fitting with feedback, the factors are
fit against the actual decoded residual `W - Q`. Factor-first fitting is an
optional order with the same two storage components. Each alternating round
first refits `Q` against the current decoded factors and then refits factors
against the current decoded `Q`. Each candidate must reduce the measured
train objective and retain the same payload. The procedure does not reproduce
any upstream algorithm or claim its published results. Upstream code and model
weights were not copied into these new implementations.

For each fitted bank, the alternating objective sums the decoded reconstruction
error under per-expert regularized normalized train covariance. For expert
error matrix `E`, a populated covariance contributes `||E X.T||² / (N * mean(X²))`
plus `ridge * ||E||²`, and missing/zero samples contribute weight-space SSE.
The aggregate is divided by the equivalent original teacher weight energy
(one if the energy is zero). Reported objective values and accepted component
updates come exclusively from the train inputs. Lower reconstruction objective
must be checked against held-out next-token performance independently.

## Fixed configurations

Every run includes FP32 original reference,
identity routing control, packed INT4 nonexpert weights with original FP32
experts, full groupwise INT4 and the existing ordinary VQ16 hybrid. All modes
except original and identity share the same packed nonexpert objects and
content SHA-256. All routers, norms, biases and the existing small raw tensors
are retained according to the previous full-weight policy. The same eligible
outside-expert linears and tied embedding/head tables are packed once with
INT4, including every compressed variant.

| Expert configuration | Purpose |
|---|---|
| `fp32` | Original teacher |
| `identity_custom` | Routing identity control |
| `nonexpert_int4_experts_fp32` | Isolate the nonexpert INT4 policy |
| `full_int4` | Conventional whole-weight INT4 |
| `nonexpert_int4_hybrid_base_first_vq1x16` | Ordinary VQ16 + rank-128 factors |
| `feedback_vq16_r0` | Feedback VQ16 + rank-128 factors |
| `feedback_vq16_r1` | Same initialization and one alternating round |
| `feedback_vq8_r0` (optional) | Wider-rate feedback VQ8 hybrid; ordinary VQ8 partner is included |
| `feedback_factor_first_vq16_r0` (optional) | Factor-first feedback VQ16 hybrid |

Use the fixed ordinary dictionary-fitting settings (seed 0, FP16 dictionary
and scales, K256, one stage, block width 16 or optional 8, scale-group width
64, sample size 4,096, six iterations, chunk size 4,096). Factors use rank
128, groups of four experts, INT4 group size 64, ridge 0.01 and orthonormalization.
Rates include actual code indices, FP16 scales, dictionaries, factors, padding
and separate safetensors headers. No extra inference metadata or calibration
samples are stored by the feedback or alternating methods.

The benchmark checks exact measured independent packed expert bytes, entire
weight payload, measured serialized expert files and summed full weight file
bytes against each ordinary matched base-first partner. A size mismatch is a
failure. The optional factor-first variant must match resident weight bytes;
its differently sized order string can change the serialized header length.
The report records actual serialized bytes and whether they match. Every
compressed mode also checks the fixed nonexpert content digest and object
identity before and after timing.

## Corpus and diagnostics

Use the existing pinned TinyMoE checkpoint and verified official WikiText-2
raw train and validation files. The original FP32 teacher supplies held-out
next-token logits. For calibration, first install the fixed INT4 nonexpert
backbone. Capture expert activations from that transformer's train forward
passes, without the output head. Use the same authenticated 8,192 train input
tokens (eight partitions of 1,024 tokens), and paired deterministic reservoir
of at most 768 samples per expert with seed 1701. This keeps the activation
domain consistent across ordinary and feedback hybrid configurations.

For the new exploratory validation use four row partitions with two windows
per partition at offsets 1,541 and 1,669, each of 129 inputs. The prior
full-weight study consumed offsets 1,284–1,540 inclusive. A window has 128
next-token targets and one preceding context token. Adjacent windows overlap
only on the context token, for 1,024 targets. The report retains partition
bounds, offsets, token hashes, model and dataset revisions, and the pinned
train/validation artifact hashes. The earlier locked official test evaluation
remains separate. These feedback configurations never access the test split.

Each fitted gate/up and down bank produces a checkpointed diagnostic record
with its exact order, rounds, rank list, resident bytes, normalized initial
and final objectives, energy normalizer and objective delta. For alternating
rounds the record also contains before, candidate and retained objective,
payload and rank checks, and acceptance/rejection reason for each component.
Aggregates combine the normalized objectives weighted by teacher energy and
count attempted/accepted component updates per projection and round. The
feedback-only initialization has zero alternating steps. Its internal per-expert
feedback gate statistics are not retained by this composed diagnostic API.
When both VQ16 r0 and r1 are selected, the harness checks that their deterministic
initialization objectives, ranks and bytes agree across all banks. No raw
activation tensors or text are included in the report.

## Reproduction

Run in the existing TensorForge checkout. The model and dataset caches must
already be present. Both are loaded locally and verified against pinned
digests. The experiment is CPU-only, uses two Torch intra-op threads and one
inter-op thread, and checks at least 5 GiB available RAM, 2 GiB free project and
temporary disk space, and 3 GiB free RAM before each replacement variant.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_feedback_full_weight --out results/benchmark_feedback_full_weight_cpu.json
```

The default evaluates the seven non-optional modes. A fixed subset can be
selected explicitly with `--modes`; required controls and corresponding
ordinary matched partners are always included. Round counts are properties of
the predeclared modes, not a validation-tuned flag.

```powershell
py -3.13 -B -m benchmarks.benchmark_feedback_full_weight --modes feedback_vq16_r0 --out results/benchmark_feedback_full_weight_r0_cpu.json
```

Fit progress and diagnostics are checkpointed after each projection bank and
quality/timing after each completed mode. Existing result paths are refused.
The previous ordinary VQ16 full-weight fit took about 16 seconds on the local
reference CPU. Hessian feedback includes additional covariance/factorization
and sequential block work, and one alternating round repeats the component
fits. Expect the full experiment to take several minutes; actual end-to-end
and fit durations are measured by the run, without using this estimate as a
speed claim.

## Measurements and limitations

Quality is compared against the same FP32 teacher and next-token targets using
NLL, perplexity, teacher KL and top-1 agreement. The exact identity control is
required. Prefill and true four-step cached decode use the same fixed
32-token prompt with the initial cache prefill excluded from the decode timer.
Every timing has one warmup and three measured repetitions. Fit time and
sampled memory usage are recorded separately. Memory includes retained original
experts, teacher logits and activation reservoirs; it is not the memory of a
standalone deployed compressed model. Serialized totals count separate weight
files with headers and exclude runtime buffers and a model manifest.

These are CPU reference operators and an exploratory English Wikipedia
validation subset. They do not establish production inference speed,
multilingual, reasoning or coding capability. Calibration reconstruction
improvement on a real model must translate into held-out prediction quality
before scaling the approach to larger architectures.
