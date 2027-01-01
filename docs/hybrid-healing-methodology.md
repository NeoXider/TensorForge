# Fixed-byte hybrid QAT recovery

## Research objective

Recover prediction quality of a very low-rate VQ16 plus rank-128 hybrid without
changing the stored vector assignments, shared rank, expert count or deployment
size. The initial representation may be the ordinary calibrated hybrid, its
Hessian-feedback initialization or feedback followed by one fixed alternating
round. The initial choice is made before this experiment's new validation data
are evaluated, using the earlier comparison in
[Feedback methodology](feedback-methodology.md).

The prepared run uses `--initial ordinary`, which performed best among the
previously measured VQ16 configurations on the preceding validation span. The
CLI also offers the predeclared `feedback-r0` (default) and `feedback-r1`
initializations for controlled follow-up experiments. A different choice needs
its own result path and must be fixed before running.

## Trainable representation

Every hybrid expert weight has the same existing form `W ≈ Q + C B`. `Q` is a
full-shape VQ16 bank with a shared FP16 K256 codebook, one uint8 index per block
and an FP16 scale per 64 input values. `B` is a rank-128 shared input-side basis
per group of four experts, and `C` is the expert's coefficient matrix. Both
factors are stored in groupwise INT4. All expert IDs and existing router
semantics are retained.

For QAT, the code indices are copied into fixed uint8 buffers. Codeword zero is
preserved. The remaining FP16 dictionary entries are represented by trainable
FP32 masters, and each scale has a trainable bounded FP32 log-scale delta
around its initial FP16 bits. Each shared factor has a trainable FP32 master.
The forward path uses straight-through fake FP16 and fake INT4 rounding, so
optimization takes place using the values that the eventual packed export can
represent. Adam updates only these parameter groups:

| Group | Learning rate |
|---|---:|
| Dictionary centroid masters | 0.001 |
| Log-scale delta masters | 0.001 |
| Shared basis and expert coefficient masters | 0.0001 |

The optimizer must exactly cover the registered FP32 hybrid masters, with
no duplicate parameters. Every update checks finite loss, gradients and
masters, and rejects gradients on frozen model parameters. The report records
parameter count, tensor count and parameter bytes per optimizer group, as well
as the number of tensors that actually receive gradients. Router, attention,
nonexpert weight tables and original expert parameters remain frozen. No
optimizer state or FP32 master parameter is added to the deployed archive.

## Fixed whole-weight policy

Original FP32 and identity adapter are the pre-compression controls. All
compressed variants use the exact same installed packed INT4 nonexpert
backbone. The prior full-weight policy quantizes eligible external linears and
embedding/output head weights, preserving actual tied storage, original
routers, norms, biases and small raw tensors. The original FP32 model supplies
both train teacher logits and validation teacher logits before any replacement.
Hybrid calibration uses activation reservoirs captured on the packed
nonexpert transformer backbone, without the output head.

The benchmark scores five fixed configurations: original FP32, custom
identity, full INT4, the selected ordinary packed VQ16 hybrid initialization,
and the final ordinary packed hybrid export after 128 QAT updates. Both
hybrids are evaluated with the ordinary packed reference operations, including
the unchanged nonexpert encoding. Tensor storage accounting independently
counts actual distinct buffers, and real temporary safetensors files measure
serialized bytes. The exact expert and whole-model resident and serialized
weight bytes must agree between the initial and final hybrid. The benchmark
also checks the packed nonexpert object identities and content SHA-256 before
and after each inference measurement, and checks the same content digest and
object identities while the QAT masters are installed.

## Data, training and held-out evaluation

Use the existing pinned TinyMoE checkpoint and verified official WikiText-2
raw train and validation files. The same authenticated 8,192 train input
tokens (eight partitions of 1,024 tokens) provide the initial calibration
reservoirs with at most 768 paired activation samples per expert and seed 1701.
The next 512 tokens of each train partition provide 16 distinct 32-token update
windows, at offsets from 1,024 to 1,504 inclusive in steps of 32. The windows
cover positions 1,024–1,535, disjoint from calibration positions 0–1,023.
Interleave the eight partitions per update offset, giving 128 optimizer updates
and 4,096 train input tokens. This is the same authenticated update schedule as
the earlier rank-only recovery experiment. All train targets are fixed shifted
next-token teacher logits. The fixed loss is mean teacher-to-student KL over
those shifted positions.

Record the mean train probe KL on the first eight update windows before and
after the complete schedule. These probes are in-sample, and the per-step loss
trace and probe measurements do not select a checkpoint. Only the completed
128-step export is evaluated on held-out validation. During training, progress
reports include only fixed train losses, updated step count, timing and
sampled memory. No validation metrics are used by the optimizer.

For new exploratory validation use four row partitions with windows at offsets
1,798 and 1,926, following the prior feedback study that ended at offset 1,797.
Each validation input window has 129 tokens, supplying 128 distinct prediction
targets and one preceding context token. Adjacent windows overlap by that
context token only. Score a total of 1,024 new targets. The report stores the
model and dataset revisions, pinned train/validation artifact hashes,
partition/window positions, counts and SHA-256 token hashes. The earlier
locked official test evaluation remains separate. This QAT experiment never
reads the test artifact.

## Exact export invariants

Before training, compare actual initial packed logits, fake-quantized logits
and an initial ordinary export on the identical first train update window.
After training, compare fake-quantized logits and final ordinary packed export
on that same fixed train probe. The maximum absolute logit difference must be
at most `1e-4` and all compared logits must be finite. No validation data is
needed for these equivalence checks.

For every gate/up and down bank the trained export must preserve VQ geometry,
exact uint8 indices, number and dimensions of experts, correction rank list,
scale and quantization group geometry, and payload bytes. Byte-level index
SHA-256 hashes and direct tensor equality verify this across initial and final
exports. Held-out validation uses the ordinary packed export and compares its
actual resident and serialized expert/whole-model bytes with the initial model.

## Reproduction

Run in the existing TensorForge checkout. The model and dataset files must
already be present in their ignored local caches, and are checked against
pinned digests. The default benchmark runs on CPU using two Torch intra-op threads
and one inter-op thread. The preflight requires at least 5 GiB available RAM,
2 GiB free project disk and 2 GiB free temporary disk. Training checks sampled
RSS against 4.5 GiB and available system RAM against a 1 GiB minimum before
training and after each update. This is a sampled resource guard rather than
an allocation limit or deployment memory measurement.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial ordinary --out results/benchmark_hybrid_healing_cpu.json
```

A different initial codec can be selected with `--initial feedback-r0` or
`--initial feedback-r1` and a distinct result path. The update schedule,
optimizer groups, rates and validation offsets are fixed. Existing output
paths are refused. The local report is updated as baseline and packed
comparisons finish, initial feedback banks fit and each 16-step training
interval completes.

## Mixed input/output factor recovery

The oriented initialization study retains the same optimizer, teacher,
fixed code indices and nonexpert policy. It starts from an already packed
mixed rank-128 hybrid fitted on train activations. The supported uniform
choices are:

| Initial codec | Gate/up VQ and correction | Down VQ and correction |
|---|---|---|
| `oriented-vq8-vq16` | VQ8, output-side factors | VQ16, input-side factors |
| `oriented-vq16-vq8` | VQ16, output-side factors | VQ8, input-side factors |
| `oriented-vq8-vq8` | VQ8, output-side factors | VQ8, input-side factors |

For output factors the shared basis is `U[out,rank]` and the private factor
is `C_e[rank,in]`. Fake-quantized training and packed export preserve
`U C_e`; input-side expert factors retain their original orientation. The
initial report records each layer and projection, block size, actual ranks,
factor layouts and payload bytes. Export checks include codec type and
orientation, factor shapes, ranks, actual payload bytes, fixed uint8 code
index hash and full resident/serialized byte parity. Nonexpert content stays
fixed. Initial fake/export and final fake/export logits are compared on the
same train probe.

An explicit `--train-steps 256` extends only an oriented or adaptive study.
Each of the eight train partitions contributes 32 distinct 32-token update
windows at offsets 1024 through 2016, in the same interleaved order. The
first 128 update windows have exactly the legacy update-token hash, and the
full 256-window token hash is pinned separately before the model is loaded.
The 128-step schedule remains the default. Both reuse the authenticated
8,192-token calibration corpus and capture original FP32 teacher targets
before packing nonexperts. The new validation windows start at 2312 and
2440 in each of four official validation partitions, after the offsets
through 2311 previously measured. Their token hash is pinned and they
contribute 1,024 scored targets. The official test split is never read.

```powershell
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial oriented-vq8-vq16 --train-steps 256 --stream-teacher --out results/benchmark_hybrid_healing_oriented_256_cpu.json
```

### Experimental 10 GB rate targets

The [matched Nano GGUF group experiment](../results/benchmark_gguf_group_archive_cpu.json)
estimated 9.86 GB of text weights for VQ32 and 8.48 GB for VQ64, from
measured group payloads with 16 experts, rank 128 and scale groups of 256
input coordinates. Source-relative weight SSE was 0.765–0.772 and
0.872–0.877 respectively. These estimates motivate lower-rate TinyMoE
quality recovery experiments with the existing train-only activation-aware
residual fit and fixed-index QAT. TinyMoE retains its original expert
group size of four and factor quantization group size of 64.

| Experimental initial codec | VQ width | Stages | Ideal index bits per weight |
|---|---:|---:|---:|
| `oriented-vq32-sg256` | 32 | 1 | 0.25 |
| `oriented-vq64x2-sg256` | 64 | 2 | 0.25 |
| `oriented-vq64-sg256` | 64 | 1 | 0.125 |

Both banks use the specified VQ width and scale groups of 256; the gate/up
correction has output orientation and the down correction has input
orientation. The two-stage VQ64 mode has the same ideal index rate as
one-stage VQ32, with a different dictionary cost. Actual stored payloads
include scales, dictionary, padding, factors and fixed packed nonexperts.
The report checks the initial codec settings and verifies exact geometry,
fixed index hashes and packed/serialized weight bytes after export.

```powershell
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial oriented-vq32-sg256 --train-steps 128 --stream-teacher --train-device cpu --out results/benchmark_hybrid_healing_vq32_sg256_cpu.json
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial oriented-vq64x2-sg256 --train-steps 128 --stream-teacher --train-device cpu --out results/benchmark_hybrid_healing_vq64x2_sg256_cpu.json
```

These are explicit exploratory modes, also available with the fixed
256-update schedule. They reuse the earlier orientation validation offsets
(2312, 2440), while the official test split remains untouched. The adaptive
allocator continues to use its original four-mode candidate universe.
The target of retaining at least 70% of source-model quality requires matched
task scores on a later held-out evaluation; teacher KL, agreement and
perplexity are intermediate prediction-quality measurements.

In the completed VQ32 run, ordinary packed deployment bytes remained exactly
fixed. The separate exact scale-index audit changed the indexed VQ base payload
from 3,037,322 to 3,037,442 bytes (+120 bytes); the adaptive CUDA run changed
it by +280 bytes. Future fixed-budget QAT for indexed-scale archives must
constrain scale-table cardinalities and check the actual indexed serialization
after export.

### Adaptive allocation

An adaptive study instead supplies an explicit completed allocation report
for the same pinned model. The receipt must contain ten ordered oriented
layer modes, a measured expert budget, selected/full-model resident and
serialized weight bytes, and exact selected code-index and nonexpert content
SHA-256 digests. The benchmark independently recomputes the count of VQ8
projections from the ordered modes, enforces both the measured expert byte
budget and the 10-unit VQ8 cap, and verifies the exact projected Nano text
size arithmetic against the uniform allocation. These are fixed budget
checks before fitting or validation.

Each prescribed layer is refitted with the same oriented fitting procedure.
The initial measurement verifies the actual resident and separate serialized
weight-file bytes, fixed code-index digest and nonexpert content against the
completed allocation receipt before evaluating the new validation windows.
The receipt identifies those byte counts and code assignments; independently
refitted dictionary or factor values may differ. The report checks their
stored geometry and measures the actual initial model's quality. The result
stores the allocation receipt's SHA-256, selected modes, projected size
arithmetic and verified numbers, without a local file path or corpus content.

```powershell
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial adaptive --allocation-report results/benchmark_adaptive_oriented_streamed_cpu.json --train-steps 256 --stream-teacher --out results/benchmark_hybrid_healing_adaptive_256_cpu.json
```

The two-step choices and distinct validation positions are predeclared.
For 256 updates the original FP32 train targets occupy roughly 1.05 GB
before file headers, so `--stream-teacher` is useful on memory-constrained
hosts. The existing resource guards, CPU reference timing and optional
explicit CUDA-training mode remain unchanged. The reported initial and
final quality metrics are exploratory; fixed-byte recovery on real Nano
has not been established by this TinyMoE protocol.

The prior 128-step factor-only QAT fit took approximately 94 seconds on the
same reference CPU. This hybrid experiment additionally learns shared
codewords and per-group scales and propagates through the packed nonexpert
head/backbone. The original FP32 teacher logits must be generated for 128 train
windows and validation. Allow several minutes for full model preparation,
training and measurements, depending on local resources. The actual elapsed
training and sampled memory are included in the report.

## Optional low-memory teacher target storage

The default keeps all original FP32 train-update logits in CPU memory until
QAT finishes. With `--stream-teacher`, capture the exact same teacher logits
before installing the packed backbone, one predeclared 32-token update window
at a time. Store each as a separate FP32 safetensors tensor in an owned local
temporary directory. The selected 128- or 256-window train schedule, original
teacher, shifted KL targets and optimizer groups remain the same. Teacher logits for the eight
validation windows remain in memory because validation is measured separately.

For this model's vocabulary, the 128 train windows contain approximately
0.52 GB of FP32 logits before file headers. Streamed training loads only the
current update or probe target using its fixed index. Every cached file is
checked for actual length and SHA-256, exact tensor-content hash, expected
shape, FP32 dtype and finite values before use. The report records total
logical target bytes, measured serialized cache bytes, ordered aggregate target
hashes and capture time. No raw target logits or temporary paths are included
in the report. The temporary cache is removed on success or failure, and no
teacher weights or extra deployment data are added to the compressed model.

```powershell
py -3.13 -B -m benchmarks.benchmark_hybrid_healing --initial ordinary --stream-teacher --out results/benchmark_hybrid_healing_stream_teacher_cpu.json
```

This mode keeps the same startup RAM, disk and sampled training memory guards.
Capture duration includes the temporary writes and checks, and update and
probe duration includes verified target reloads. These are preparation and
training costs. Inference timing remains the same CPU benchmark of the ordinary
packed initial and healed exports.

## Optional CUDA training

By default every phase runs on CPU. With `--train-device cuda`, the original
teacher, packed nonexpert installation, calibration, initial fitting,
baseline measurements, fake/export equivalence and validation all remain on
CPU. Only the fixed Adam updates (128 or 256, as selected) and their train probes move to the
current visible CUDA device. A CUDA-enabled PyTorch interpreter is required;
select the intended GPU in that process's `CUDA_VISIBLE_DEVICES` and ensure
at least 6 GiB free GPU memory before invoking the study. The benchmark checks
CUDA availability and free memory before accessing the checkpoint, checks that
headroom again immediately before moving the training module, and rejects an
unavailable or insufficient CUDA device. It does not silently select CPU.

```powershell
& $CUDA_PYTHON -B -m benchmarks.benchmark_hybrid_healing --initial ordinary --train-device cuda --out results/benchmark_hybrid_healing_cuda_train.json
```

Use the existing CUDA interpreter setup described in
[Local CUDA preparation](cuda-setup.md), with `$CUDA_PYTHON` pointing to that
interpreter. The CUDA path moves the registered fake-quantization masters and
nonexpert backbone together, transferring only one fixed teacher/activation
window at a time for optimizer steps. The CUDA timer explicitly synchronizes
before and after each update. It records actual PyTorch CUDA allocated and
reserved peaks, initial memory and sampled minimum free GPU memory, alongside
the unchanged host-memory checks.

Nonexpert content SHA-256 must match across CPU to CUDA and CUDA to CPU
migration. Tensor object identities may be re-established after each transfer
and are verified within each device phase. The trained model returns to CPU
before fake-versus-packed export equivalence, index/geometry/byte checks and
validation timing. Only the training device changes in this optional variant.
CPU inference results remain directly comparable to the CPU-trained version.

The temporary teacher-cache mode also combines with CUDA training. Each indexed
teacher target is verified on CPU before transfer to the selected CUDA device.
All baseline and final export validation continues to run on CPU.

```powershell
& $CUDA_PYTHON -B -m benchmarks.benchmark_hybrid_healing --initial ordinary --train-device cuda --stream-teacher --out results/benchmark_hybrid_healing_stream_teacher_cuda_train.json
```

## Completed adaptive CUDA recovery

The [actual adaptive 256-update CUDA report](../results/benchmark_hybrid_healing_adaptive_256_cuda_train.json)
uses the [completed streamed allocation](../results/benchmark_adaptive_oriented_streamed_cpu.json)
and its exact receipt. The ten ordered layer modes consume 16,576,512 expert
bytes within the 17,018,880-byte expert ceiling and exactly ten VQ8 units.
The run preserves that allocation and validates actual refit bytes and fixed
code-index hashes. Teacher preparation, initial fitting, final export and
validation use CPU; fixed training updates use `cuda:0` on the NVIDIA GeForce
RTX 3090.

| Mode | Full weight payload (bytes) | Validation PPL | Teacher KL | Teacher top-1 |
|---|---:|---:|---:|---:|
| FP32 teacher | 399,269,376 | 231.396 | 0 | 100% |
| Full INT4 | 53,162,496 | 241.6499 | 0.05303 | 82.03% |
| Adaptive hybrid initial | 32,137,728 | 319.569 | 0.49345 | 58.50% |
| Adaptive hybrid after 256 CUDA updates | 32,137,728 | 294.201 | 0.35079 | 63.38% |

The validation corpus is the fixed oriented span at offsets 2312 and 2440,
1,024 prediction targets. PPL improves by 7.94%, mean teacher KL by 28.91%,
and top-1 agreement rises by 4.88 percentage points at the same full weight
payload and 32,199,576 serialized weight-file bytes. Full INT4 retains better
quality on this corpus, while the hybrid uses 39.55% fewer weight bytes.
The fixed train-probe KL decreases from 0.55980 to 0.23608. Final fake and
ordinary packed export logits agree exactly on the fixed train equivalence
probe. All 240 trainable tensors received gradients; the report records the
nonexpert content and code-index checks.

GPU update time is 615.516 seconds, with 641.278 seconds including the two
fixed train-probe evaluations. These are synchronized update/probe durations;
initial model fitting, teacher generation, disk preparation and CPU validation
are separate phases. Streamed teacher targets comprise 1,048,576,000 logical
FP32 bytes and 1,048,598,528 actual safetensors file bytes. Their capture and
verification took 17.604 seconds. The CUDA allocator's measured training peak
is 1,381,993,984 allocated bytes and 1,434,451,968 reserved bytes. These values
characterize this TinyMoE QAT phase. Actual Nano training or deployment VRAM
has not been measured by this experiment.

The separate exact scale-index audit checks the twenty VQ bases before and
after QAT. Ordinary VQ base payload stays at 9,265,152 bytes; exact indexed
scale storage gives 8,634,478 bytes initially and 8,634,758 after healing
(savings of 630,674 and 630,394 bytes). The audit concerns exact repacking of
stored FP16 scales and leaves the ordinary packed quality comparisons above
unchanged.

### Windows reproduction of the completed CUDA run

The measured Windows CUDA environment uses PyTorch `2.14.1+cu126`,
`psutil==7.2.2` (stable ABI) and PyArrow 24. Install these dependencies into
the selected CUDA interpreter alongside the existing evaluation packages. An attempted
late import of PyArrow native modules in this local environment crashed;
preload `pyarrow.dataset`, `pyarrow.parquet` and `psutil` before importing
Torch and running the benchmark. This was the successful launch sequence.
Keep any disposable scratch under the ignored local `temp/` directory and
select only the intended CUDA device for this process. The existing logical
`.cache/` model and dataset paths must point to the verified cached files.

```powershell
& $CUDA_PYTHON -m pip install 'psutil==7.2.2' 'pyarrow==24.*'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
New-Item -ItemType Directory -Force temp | Out-Null
$env:TEMP = (Resolve-Path temp).Path
$env:TMP = $env:TEMP
& $CUDA_PYTHON -X faulthandler -u -B -c 'import pyarrow.dataset, pyarrow.parquet, psutil; import runpy; runpy.run_module("benchmarks.benchmark_hybrid_healing",run_name="__main__")' --initial adaptive --allocation-report results/benchmark_adaptive_oriented_streamed_cpu.json --train-steps 256 --stream-teacher --train-device cuda --out results/benchmark_hybrid_healing_adaptive_256_cuda_train_reproduced.json
```

Use an unused report filename and the same completed allocation receipt.
The result is an exploratory held-out TinyMoE quality measure; the proposed
19 GB Nano weight representation still requires a complete checkpoint/runtime
conversion and corresponding quality evaluation.
## Evaluation and limitations

Every configuration is compared against the same original FP32 teacher with
NLL, perplexity, teacher KL and top-1 agreement over the 1,024 held-out targets.
Timing uses the same fixed 32-token prompt and four cached one-token steps.
Initial cache prefill is excluded from the decode timer. One warmup and three
actual measured repetitions are reported for prefill and decode. The fit and
training times are separate from inference timing.

The measured weight payload excludes optimizer state, FP32 masters and KV
cache. Sampled process RSS includes retained original weights, packed backbone,
teacher logits, trainable parameters and Adam state. It is not the memory of
a standalone compressed deployment. These eager CPU reference measurements
and small English Wikipedia validation span provide a controlled recovery
comparison. They cannot establish general reasoning, coding or multilingual
capability or the inference speed of fused native kernels.
