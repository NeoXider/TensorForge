# Train-sensitive adaptive mixed-orientation allocation

## Research objective

The actual mixed-orientation TinyMoE comparison evaluated uniform choices for
all layers. A whole-model allocation can instead spend a higher-rate VQ base
where it has the strongest effect on model predictions, while preserving the
same rank, factor orientation, expert identities and nonexpert policy. The
budget is the actual measured expert payload of the selected reference, uniform
`oriented_vq8_vq16`, with a second target-alignment constraint described below.

This method measures model-level sensitivity at fixed train inputs after
substituting each candidate layer. It does not infer a rate policy from local
matrix weight error, activation frequency alone or held-out validation scores.
The independently authored exact discrete allocator operates on measured bytes
and these train-only scores.

## Related work

- [HAWQ-V2, Dong et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html)
  uses Hessian-trace sensitivity and a Pareto-frontier method for mixed
  precision selection.
- [MoPEQ, Chitty-Venkata et al. (2025)](https://arxiv.org/abs/2509.02512)
  uses estimated Hessian sensitivity for expert-level mixed precision and
  studies the difference between sensitivity and expert activation frequency.
- [MoEQuant, Chen et al. (2025)](https://proceedings.mlr.press/v267/chen25aa.html)
  addresses imbalanced expert observations and correlations between expert
  assignments and calibration samples with balanced sampling and affinity-aware
  quantization.
- [MixQuant, Misra et al. (2026)](https://arxiv.org/abs/2607.23047)
  studies how layer sensitivity depends on upstream quantization choices and
  constructs budget-adaptive layer scores.

The present experiment uses a simpler fixed four-option vocabulary at each
TinyMoE layer, actual model output KL as sensitivity, an exact discrete
multiple-choice solver, and a fixed set of joint plan trials. The external
research motivates these design decisions. Their reported accuracies and
throughput do not establish this prototype's performance.

## Candidate encoding and data policy

Use the existing pinned TinyMoE checkpoint and verified official WikiText-2
raw train and validation files. The original FP32 model supplies validation
teacher logits before any replacement. Install the existing packed INT4
nonexpert policy once. It preserves routers, norms and other fixed data, and
retains actual tied embedding/output storage. Every compressed candidate uses
those identical nonexpert modules and bytes.

Calibration uses the authenticated prior 8,192 train input tokens: eight row
partitions containing their first 1,024 tokens. Capture paired gate/up and
down activations from the packed nonexpert transformer backbone, excluding its
output head. Retain up to 768 deterministic paired samples per expert with seed
1701, the same domain and settings as
[the uniform orientation study](oriented-full-weight-methodology.md).

For each model layer fit four unique projection codecs once: gate/up output
orientation with VQ16 or VQ8, and down input orientation with VQ16 or VQ8.
Each uses rank 128, group size four, the ordinary one-stage K256 vector
base, fixed VQ scale group 64, INT4 factors with quantization group 64 and
train-aware residual factor fitting. Combine those banks into four compact
candidate modules sharing the appropriate two codec objects.

| Candidate name | Gate/up | Down | D8 units |
|---|---|---|---:|
| `oriented_vq16_vq16` | Output-side VQ16 | Input-side VQ16 | 0 |
| `oriented_vq8_vq16` (uniform reference) | Output-side VQ8 | Input-side VQ16 | 1 |
| `oriented_vq16_vq8` | Output-side VQ16 | Input-side VQ8 | 1 |
| `oriented_vq8_vq8` | Output-side VQ8 | Input-side VQ8 | 2 |

Every candidate has all expert IDs and the same logical bank geometry. Actual
candidate bytes are counted from independent unique backing storage. The report
retains the four projection fit durations and actual per-bank dimensions,
orientation, clamped ranks and payload for each layer.

## Model-level train sensitivity

Select one distinct 32-token train probe window per row partition at offset
2,048, for eight windows and 256 total input tokens. These positions are later
than prior calibration and optimization windows, including the reserved range
through 2,047. The probe teacher is the packed-nonexpert model retaining all
original FP32 expert modules. This isolates rate choices in the same deployed
nonexpert domain.

For each of 10 layers and four candidates, substitute only that candidate's
expert module, keeping every other layer's original experts. Run all eight
train probes and compute mean teacher-to-student shifted next-token KL across
248 targets. Tiny negative numerical KL cancellation is clamped to zero after
aggregating the actual token counts. Nonfinite logits or scores fail the
measurement. Restore the original expert in a finally block after every
candidate, including failures. Retain the actual score, unique payload bytes
and probe time for every one of the 40 candidate measurements.

## Exact rate allocation and joint refinement

The byte ceiling is the sum of actual expert payload bytes for the uniform
`oriented_vq8_vq16` plan. A second integer ceiling is 10 total D8 units, one per
layer of the uniform reference. Each D8 projection contributes one unit. TinyMoE
has asymmetric gate/up and down rate costs, so using only its byte ceiling could
allocate a larger number of higher-rate projections than the target Nano sizing
permits. The second ceiling keeps that allocation's corresponding Nano
arithmetic at or below the uniform target.

An exact Pareto dynamic program chooses one candidate per layer to minimize
summed train sensitivity subject to both ceilings. The state keys are exact
integer `(bytes, D8 units)`. Scores compare as exact sums of the supplied finite
numeric values, without budget bins or rounding. Ties are resolved by smaller
resident byte count and then lexicographic mode choices. A partial plan is
pruned when another compatible prefix consumes no more bytes or units and has
no worse ordered objective. The exact unconstrained byte-only optimum is also
recorded as a diagnostic alongside the constrained additive optimum. It does
not supply the selected full-model configuration.

Additive single-layer scores are a proxy because actual layer interactions can
change the quality of combined substitutions. Before any selected-model
validation, enumerate all feasible alternatives changing exactly two layers
of the constrained additive optimum. Sort these candidates by exact summed
sensitivity, bytes and lexicographic choices. Evaluate up to eight top
alternatives on the same packed-nonexpert train probe teacher, as complete
candidate models. Also evaluate the initial additive plan once on those
probes. Choose the smallest actual joint train KL, then bytes and lexicographic
choices on ties. Both the byte and D8 constraints apply to every joint trial.
No observed validation metric changes the search, budget, or selected plan.

## Held-out evaluation and receipt

Fresh official validation windows are at offsets 2,569 and 2,697 in each of four
row partitions, after the previously consumed validation span ending at
position 2,568. Each input has 129 tokens, with 128 distinct prediction targets
and one preceding context token. Adjacent windows share only that context
token, for 1,024 total targets. The report stores partition/window positions,
counts, SHA-256 token hashes and pinned train/validation artifact hashes. A
previous locked official test evaluation remains separate from this method,
which never reads the test artifact.

Measure the original FP32 teacher, identity routing control, packed nonexpert
INT4 with original experts, conventional whole-weight INT4, the uniform
oriented VQ8/VQ16 control and the selected adaptive model. If the joint
refinement changes the initial additive plan, measure that additive plan as an
additional fixed comparison. These measurements do not affect the allocation.
Quality uses NLL, perplexity, teacher KL and top-1 agreement over the same fixed
validation targets. Every timed comparison uses two CPU threads, one warmup
and three measured repetitions, the same 32-token prompt and four cached
one-token decode steps. Initial cache prefill is excluded from decode time.

Measure actual selected expert files and complete resident model payload with
independent backing storage accounting, and report actual serialized weight
file sizes. Verify exact unchanged nonexpert identities/content before and
after candidate stages. The selected receipt stores the ordered 10 layer mode
names, expert byte and D8 ceilings, actual expert and full-model payload,
unused byte budget, code-index SHA-256 in layer/projection order, unchanged
nonexpert content SHA-256, additive local score and actual joint probe KL.
The report has a completion flag that requires all required results, no
failures and exact agreement between measured selected bytes/digests and the
receipt. It additionally records a diagnostic whole-expert SHA-256 over
canonical layer/projection order, codec type/shape/order metadata, component
metadata and sorted tensor names, shapes, dtypes and exact tensor bytes.
This is the actual selected payload's digest, distinct from the fixed
code-index hash. No codecs, original weights, raw logits or local paths are
published in the receipt. A follow-up refit uses the same pinned calibration
and fitting configuration. Code indices and byte/nonexpert identities are
verified by that workflow, and the full expert digest is an optional additional
refit diagnostic because numerical factor fitting can vary slightly.

## Separate Nano arithmetic

A D8 unit at Nano's known group geometry increases VQ storage by the same
amount for either projection, unlike TinyMoE's asymmetric costs. The report
therefore maps each selected TinyMoE layer's mode to the hypothetical paired
Nano group payload from the orientation arithmetic. It averages those same
format-size values across the ten selected layer modes, multiplies by the
known 896 routed Nano groups and adds the fixed 5,466,821,280-byte text-model
remainder. It retains the exact rational result, rounding the reported byte
estimate upward. The uniform target is 18,748,609,184 bytes (18.7486 decimal GB).
These are hypothetical text-weight estimates under average rate assignment.
Nano layers can have different language-model sensitivity and the TinyMoE
choice is not an empirically validated Nano layer plan.

## Reproduction and resource scope

Run in the existing TensorForge checkout. The model and dataset files must
already be present in their ignored local caches, and the benchmark verifies
pinned digests locally. No network download or GPU model execution is used.
The default resource preflight requires at least 5 GiB free host RAM and 2 GiB free
project/temporary disk. Available memory is checked against 3 GiB before
candidate model measurements and between fitting, sensitivity and joint phases.
Two Torch intra-op threads and one inter-op thread bound CPU threading.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_adaptive_oriented --out results/benchmark_adaptive_oriented_cpu.json
```

The experiment stores checkpoints after every candidate score, joint trial
and complete-model evaluation. Existing output paths are refused. Per-bank
fit, aggregate sensitivity, exact selection and joint-trial durations are
recorded separately. Fitting the four unique banks per layer avoids redundant
fits of shared candidate projection encodings. Expect several minutes of CPU
work dominated by the 40 full-model train probe evaluations and selected
validation runs, pending actual measurements.

## Low-memory streamed adaptive mode

Explicit `--streamed` retains the same model, train calibration windows, train
sensitivity probes, candidate codecs, dual budget solver and joint shortlist.
Instead of retaining all ten layers' paired activation reservoirs together,
capture exactly one original layer at a time on the same packed-nonexpert
transformer backbone. The complete original forward path remains active for
capture. Each layer uses the same private reservoir seed as the all-layer
method (`1701 + 1009 * global_layer_index`), cap, input order and hook behavior.
After fitting that layer's four unique projection codecs, release its captured
activation tensors before scoring its four single-layer candidate probes or
capturing the next layer. Model-free tests verify exact retained samples,
coverage summary and actual codec payload digest against the all-layer path on
a deterministic small model.

The report retains the same per-layer and aggregate coverage records, adding
cumulative capture payload, maximum resident single-layer capture payload and
capture-pass count/duration. The sequence of independent backbone passes may
take substantially longer than capturing every layer in one pass. A previous
all-layer TinyMoE capture retained approximately 264 MB of activation tensors;
single-layer capture bounds that portion of simultaneous storage to one
layer's measured payload.

The original FP32 held-out validation teacher is captured to an owned
temporary per-window safetensors cache, using the existing lazy QAT teacher
storage utility. Each cached window is verified against its exact file length
and SHA-256, FP32 dtype, shape, finiteness and logical tensor hash when accessed.
Validation scoring obtains one indexed teacher target at a time, including
original FP32 teacher self-quality. Validation's 1,032 input positions at
32,000 vocabulary logits require approximately 132 MB as resident FP32 targets;
the streamed path records actual logical/cache file bytes and ordered content
hash instead of retaining the list. The train sensitivity probe teacher for the
eight short windows remains resident. The temporary validation cache is removed
on success or failure. No raw target logits or cache paths are included in the
report.

```powershell
py -3.13 -B -m benchmarks.benchmark_adaptive_oriented --streamed --out results/benchmark_adaptive_oriented_streamed_cpu.json
```

This explicit mode uses a 3.5 GiB startup free-RAM requirement and 2 GiB phase
floor, with the same 2 GiB project/temporary disk preflight. It samples host
free RAM and process RSS before and after each layer capture, per-projection
fit, train probe, joint trial and complete validation/timing stage, and
periodically during the long captures. It aborts with the available checkpoint
if sampled resources fall below the floor. No resource polling occurs inside
the actual timed prefill/decode loops. The report distinguishes these sampled
memory observations from transient peak allocations. The default unstreamed
mode retains its original 5/3 GiB gates, all-layer capture and resident
validation teacher.

Reported resident bytes count the selected model weight buffers only,
independently of retained unselected candidates. Separate serialized files
include actual headers. No executable model archive manifest, optimizer state
or runtime cache is included in those stored weight sizes. Sampled process RSS
includes all retained candidate codecs, original experts, teacher and captured
activations, and can miss transient peaks. These results remain an exploratory
English Wikipedia next-token comparison; they cannot establish downstream
reasoning, coding, multilingual accuracy or actual Nano inference speed.
