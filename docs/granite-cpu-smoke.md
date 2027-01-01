# Granite 1B local CPU smoke

This experiment tests actual model loading, expert replacement, next-token
metrics and reference CPU execution across all 24 layers. It expands the
completed Granite projection-bank experiment to the full 1B-a400m instruct
checkpoint with fixed rank 128. It uses the two pre-existing English and German
sentences as a small functional smoke. Broader quality conclusions require a
larger locked held-out evaluation.

## Run when the CPU slot is available

Use the already verified `ibm-granite/granite-3.0-1b-a400m-instruct` snapshot at
revision `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445`. The selected pinned files total
2,673,985,163 bytes. No download is required. From the project root in PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

py -3.13 -B -m benchmarks.benchmark_granite --local-only --approve-load --device cpu --dtype bfloat16 --ranks 128 --max-sentences 2 --warmup 0 --repeats 1 --out results/benchmark_granite_cpu_smoke.json
```

Use a new result path for subsequent runs to preserve comparisons. The CPU build
of PyTorch 2.14.1 and Transformers 5.16.1 is installed locally. A synthetic
2-layer Granite model ran on CPU in BF16 with original, identity, INT4 and shared
expert adapters. Its identity logits matched exactly, compact logits were finite,
and its four-step cached decode completed for all compact variants. It did not
load checkpoint weights. This confirms the small configuration's BF16 operators
and adapter API on the installed environment.

## Measurements

Four variants reload one original model at a time:

- BF16 original (teacher).
- BF16 identity adapter as a routing/activation control. The harness stops if
  its maximum absolute logit difference exceeds 0.125 or teacher KL exceeds
  0.0001.
- Packed, groupwise INT4 experts (group size 64).
- Shared rank-128 expert bases and individual coefficients, both INT4, across
  consecutive groups of four experts. The router and all non-expert parameters
  remain in the original BF16 representation for all four variants.

The report includes teacher KL, perplexity against the same next-token targets,
mean NLL and top-1 agreement, along with expert payload, actual serialized expert
files and non-expert parameter bytes. Tied embedding/head parameters are counted
once. Whole-model size including serialized experts is an accounting sum; the
benchmark does not serialize the entire combined checkpoint. CPU memory values
are RSS samples, and the timed four-step cached decode includes prefill. Both
prefill and decode use a single recorded iteration, so timings are coarse
reference measurements.

## Resource check and fallback

The harness checks for 8 GiB available RAM and 5 GiB free project-disk space
before each BF16 variant. CPU-only runs use at most two Torch intra-op threads
and one inter-op thread. The immediately preceding preparation check found
15.78 GiB available RAM and approximately 35.34 GiB free on the project and
system temporary drives. Recheck both before starting the workload. Prefer at
least 12 GiB available RAM to retain headroom for the running service and the
brief expert-conversion allocations. The Windows temporary directory also needs
5 GiB free because serialization is performed there.

The full model's two expert banks per layer contain approximately 2.42 GB of
raw BF16 parameters across 24 layers. Rank fitting uses FP32 covariance and
coefficients per bank, while serialized expert files are generated one at a
time. Expect peak conversion allocations above the model payload. Four model
loads, serialization and 384 shared group fits (192 for each projection type)
will dominate wall time. The previous Granite slice accessed only one of 48
banks and used a smaller covariance; a full run may take several minutes or
longer, even with two short inputs. This is a planning estimate pending the
first real model run.

Only start after other project CPU benchmarks finish. Observe available RAM,
CPU use, benchmark progress and the active service's existing listener, without
restarting or changing the service. Stop the benchmark's own process if memory
pressure threatens the active workload, the service becomes unresponsive, or
an unrecoverable model/adapter error occurs. Retain the completed slice result
and retry the full smoke once resources are available. If BF16 actually fails
on the full checkpoint, investigate the concrete error first. The same four
variants can be repeated in FP32 on CPU with a separate output path and at least
12 GiB of available RAM required by the harness. A GPU run needs a released GPU
and is a separate measurement.

A successful smoke has all four configurations, a passing identity control,
finite next-token metrics and valid prefill/decode measurements. An interrupted
run may have no result file because the harness writes it only after evaluation
finishes.
