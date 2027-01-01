# Local CUDA preparation and Granite experiments

## Verified interpreters

The project is prepared for the existing Windows machine. The following imports
were checked on CPU, without allocating a CUDA tensor or changing either
environment.

| Interpreter | PyTorch build | Transformers | Safetensors | Hugging Face Hub |
|---|---|---|---|---|
| `py -3.13` | `2.14.1+cpu` | 5.16.1 | 0.8.0 | 1.14.0 |
| CUDA environment (`$CUDA_PYTHON`) | `2.14.1+cu126` | 5.27.1 | 0.8.0 | 2.8.0 |

The latter reports its compiled CUDA version as 12.6. This is build metadata;
actual GPU availability and measurements must still be verified after the
operator releases the device. Both interpreters imported the Granite experts
and Mixtral experts with the expected fused projection layout. No packages
were installed.

From a PowerShell session in your TensorForge checkout, set `$PROJECT_ROOT`
and the executable path for your CUDA-enabled Python environment. Reuse these
variables in the subsequent commands. To re-check build metadata safely on CPU:

```powershell
$PROJECT_ROOT = (Get-Location).Path
$CUDA_PYTHON = 'C:/path/to/cuda-environment/Scripts/python.exe'
Set-Location $PROJECT_ROOT
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $CUDA_PYTHON -B -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)"
```

## TinyMoE GPU run

Only run the following GPU benchmark after the operator releases any existing
workload using the required GPU memory. The benchmark binds no
ports, changes no global configuration, and does not manage those processes.
Check available CUDA memory first:

```powershell
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

The fixture has already been cached locally under the pinned path:

```
.cache/huggingface/models--FlameF0X--TinyMoE-100m-2x8-retrained/
  snapshots/0c1d097c964b949bc0092fa8e99c88c325421167/
```

The snapshot contains the 399,307,544-byte weight file plus tokenizer/config
files. The benchmark verifies this snapshot's pinned digest manifest. Use
`--local-only` to avoid remote metadata checks and downloads, and a distinct
result path to preserve CPU measurements.

```powershell
Set-Location $PROJECT_ROOT
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:CUDA_VISIBLE_DEVICES = '0'
& $CUDA_PYTHON -B -m benchmarks.benchmark_real --local-only --approve-load --cache-dir .cache/huggingface --device cuda:0 --ranks 64,128,192 --warmup 1 --repeats 3 --out results/benchmark_real_cuda.json
```

This command requires at least 3 GiB free host RAM and 4 GiB free CUDA memory
(checked by the benchmark). Timings are synchronized before and after each
CUDA measurement. Decode is the defined four-step cached reference workload,
including its prompt prefill. The benchmark retains original and compact
weights for comparisons, so its reported peak memory is combined evaluation
memory. It does not represent a compact-only deployment footprint.

## Next benchmark: Granite 3.0

Metadata was read from the pinned public IBM model repositories. No model
weight loading was needed to identify the layouts.

| Checkpoint | Pinned revision | Layers | Experts/layer | Active/token | Hidden/intermediate |
|---|---|---:|---:|---:|---|
| [Granite 3.0 1B-a400m instruct](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct/tree/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445) | `ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445` | 24 | 32 | 8 | 1024 / 512 |
| [Granite 3.0 3B-a800m instruct](https://huggingface.co/ibm-granite/granite-3.0-3b-a800m-instruct/tree/51ced9b4d6ecb3a6671e2e52c937bc12a4a470a5) | `51ced9b4d6ecb3a6671e2e52c937bc12a4a470a5` | 32 | 40 | 8 | 1536 / 512 |

Both use SiLU expert gates and the `granitemoe` architecture. The initial
model-level benchmark supports only the **1B-a400m instruct** pin, licensed
Apache-2.0. Its hosted weight file contains 1,334,628,352 BF16 parameters,
with a file size of 2,669,283,096 bytes. The selected complete model/tokenizer
manifest totals 2,673,985,163 bytes. No 3B weights are fetched by this script.

The local 1B-instruct snapshot has been prepared and verified against the
manifest. Its cache location is:

```
.cache/huggingface/models--ibm-granite--granite-3.0-1b-a400m-instruct/
  snapshots/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445/
```

### Prepare the 1B snapshot without loading it

The download command requires at least 25 GiB free disk space and 5 GiB
free host RAM. It uses one download worker, pins the selected filenames,
verifies their upstream metadata, and hashes the local files after download.
The only download destination is the project's ignored `.cache/huggingface`.

```powershell
Set-Location $PROJECT_ROOT
$env:PYTHONDONTWRITEBYTECODE = '1'
py -3.13 -B -m benchmarks.benchmark_granite --download
```

### Evaluate the pinned 1B checkpoint after GPU release

```powershell
Set-Location $PROJECT_ROOT
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:CUDA_VISIBLE_DEVICES = '0'
& $CUDA_PYTHON -B -m benchmarks.benchmark_granite --local-only --approve-load --device cuda:0 --dtype bfloat16 --ranks 128 --warmup 1 --repeats 3 --out results/benchmark_granite_cuda.json
```

For CPU evaluation, use `py -3.13 -B` with `--device cpu` and a separate
output file. Defaults are BF16 and CPU; the script requires 8 GiB host RAM
for BF16 CPU evaluation, 12 GiB for FP32 CPU. GPU evaluation requires 5 GiB
free host RAM and 8 GiB (BF16) or 12 GiB (FP32) free device memory. At least
5 GiB free disk space is required for evaluation serialization and reporting.

Only one model is loaded per variant, and the original expert banks are
released after replacement. The nonexpert weights, router, dtype, token IDs,
and residual multipliers are fixed across configurations. The output contains
actual codec payload/serialized bytes, NLL, perplexity, teacher top-1
agreement, KL, prefill and cached decode timings; CPU memory is an RSS sample
and CUDA memory is peak allocated bytes, including conversion where labeled.
Failed timing phases are recorded in the result and cause a nonzero exit status.

## Adapter and limitations

Granite in Transformers 5 stores expert weights in fused `gate_up_proj`
`[E, 2*intermediate, hidden]` and `down_proj` `[E, hidden, intermediate]`
inside `block_sparse_moe.experts`. The current Transformers versions differ
in the order of the router's returned tuple, but call the experts with the
same signature. The adapter replaces only that expert bank, preserving the
host router and its normalization, weighted scatter, residual scaling, and
nonexpert parameters. Newer Granite's optional out-of-bank padding sentinel
is ignored instead of treated as a real expert. Legacy unconverted expert
layouts fail closed.

`benchmarks.granite_adapter.granite_expert_slots(model)` returns the MoE
owners for a loaded Granite model. `extract_granite_experts(original)`
exposes the fused banks; `build_granite_compact(original, mode, device,
rank=128)` builds an identity, packed INT4, or shared-basis reference bank.
Its `nbytes` reports actual tensor payload, and `storage_objects`
exposes codec objects for serialization. Build on the target device before
replacing `owner.experts`: the packed buffers are not standard model
parameters and are not moved by a later call to the outer model's `.to()`.

A CPU-only regression suite uses a locally constructed tiny, deterministic
Granite model. It checks matching identity logits, router preservation,
duplicate and padded route behavior, low-rank and INT4 execution, and lower
codec payload sizes. These tests are functional preparation; they are not
results for trained Granite or CUDA inference. The current reference codec
does not provide fused CUDA kernels or guaranteed production throughput.

References: [Granite 3.0 1B model card](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct),
[Granite MoE in Transformers](https://huggingface.co/docs/transformers/model_doc/granitemoe).
