# TensorForge benchmark methodology

## Scope and checkpoint

- Real-model harness: `benchmarks/benchmark_real.py`. Linear/expert-level
  harness: `benchmarks/benchmark_linear.py`. Tests: `tests/test_benchmark.py`.
- Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained`, pinned revision
  `0c1d097c964b949bc0092fa8e99c88c325421167` (enforced in code; any other
  revision is refused). Expected Mixtral shape: 10 layers, 8 experts,
  hidden 384, intermediate 768, vocab 32000 — mismatch aborts the run.
- Download safety: total repo size is checked against a 450 MB cap before
  `snapshot_download`; only `*.json`, `*.txt`, `*.safetensors`,
  `pytorch_model.bin` patterns are fetched; cache defaults to
  `.cache/huggingface`. `trust_remote_code=False` everywhere.
- Resource gates: a load requires explicit `--approve-load`; free RAM must
  be ≥ 3 GiB (override `--allow-low-ram`); CUDA is refused unless ≥ 4 GiB
  VRAM is free. Torch threads are capped at 2. No ports are bound. The
  default device is CPU.

## Evaluation text

Twelve short original sentences (EN/DE/FR/ES/IT/PT/NL/PL/JA/ZH/AR/HI)
authored for this harness and fixed in `benchmark_real.SENTENCES`. They are
not training or calibration data and contain no private/generated data.
Reports store only a SHA-256 of the joined texts plus language tags, not
the texts themselves. Truncation: 64 tokens per sentence, batch size 1.

## What is replaced, what is not

Only expert weights are compressed: `gate_up_proj` `[E, 2*inter, hidden]`
and `down_proj` `[E, hidden, inter]` per layer (installed Transformers
5.16.1 `MixtralExperts`). The original router (`block_sparse_moe.gate`),
all non-expert weights, dtypes and devices are untouched, so compressed
configs are directly comparable to FP32. No expert is dropped.

Compressed execution is a drop-in `CompactExperts` module mirroring the HF
per-expert loop: select tokens routed to each expert, apply gate/up with
the expert's (dequantized or basis-applied) weights, SiLU-gate, apply the
down projection, scale by the router weight, and `index_add_` back. Only
experts that actually receive tokens are touched in a forward pass — there
is no full-model dense materialization of compact weights.

Modes:

| Mode | Meaning |
|---|---|
| `fp32` | unmodified checkpoint (teacher) |
| `fp16` | separate baseline, whole model cast to FP16; CUDA + `--include-fp16` only |
| `identity_custom` | original tensors through the custom per-expert adapter; must match FP32 logits (max abs diff ≤ 1e-4) or the run fails nonzero |
| `int4_group64` | each expert matrix packed with `pack_int4(..., group_size=64)`, dequantized per routed expert |
| `shared_rank{R}` | `factorize_group(..., rank=R, group_size=4, quantize=True, quant_group_size=64)`; rank sweep via `--ranks 64,128,192` |

## Metrics

Per config, against the FP32 teacher on the same tokens:

- **NLL / perplexity** against the real next-token ids (shifted), mean over tokens.
- **Teacher top-1 agreement**: fraction of positions where argmax matches the FP32 teacher.
- **Teacher KL**: mean `KL(teacher || student)` over positions.

Bytes (measured, never estimated):

- `compact_bytes_codec_nbytes`: sum of codec `.nbytes` (payload + scales + padding as accounted by the codec).
- `serialized_bytes`: actual file size from the codec's `.save(path)`
  (safetensors) into a temp directory; `serialized_method` records
  `core_save_safetensors`, or `unavailable_no_save_method` / `save_failed:*`
  with `null` bytes when unavailable. Serialized size can exceed `.nbytes`
  (metadata), which is exactly why both are reported.
- Expert FP32 bytes and **full-model bytes**: `model_byte_accounting` sums
  `named_parameters()` (duplicate/tied parameters, e.g. embed↔lm_head,
  counted once), splits expert vs non-expert params. Per config,
  `full_model_param_bytes = nonexpert_bytes + compact_bytes`, with
  compression ratios vs both expert-only FP32 and full-model FP32.
  Non-expert FP32 bytes are identical across compressed configs.

Timing: warmup + median of `--repeats` wall-clock runs of (a) full forward
(prefill) on a fixed prompt and (b) 4 single-token decode steps with KV
cache, same input/settings for every config. **These are PyTorch reference
timings**: int4 dequantizes per routed expert on every call and shared
basis uses `apply` per routed expert. They are *not* an optimized runtime
(e.g. GGUF kernels) and must not be read as deployment throughput; their
value is relative comparison of reference paths under identical conditions.
Decode timing records an explicit error if the installed cache API fails —
it is never faked.

`benchmark_linear.py` does the same accounting at expert-matrix level
(synthetic seeded or `--weights-file` real tensors): reconstruction
MSE/RMSE/relative RMSE for gate_up and down, routed-MLP output error vs
FP32, codec/serialized bytes, and routed reference timing.

## Memory labelling (important)

During a benchmark process the original expert tensors, the FP32 teacher
logits, and the compact variant are **all retained simultaneously** (needed
for sequential config comparison). Therefore `peak_memory_bytes_*` fields
are labelled `combined_evaluation` and carry a note: they are an upper-bound
evaluation footprint, **not** a deployment footprint. Deployment size
claims must use the byte accounting above (codec `.nbytes` / serialized
file sizes + unchanged non-expert bytes), not process RSS.

Optional `--fresh-process-memory` spawns a fresh `benchmark_linear`
subprocess (synthetic Mixtral-shaped experts, 1 thread) that reports its
own end-of-run RSS. That is an expert-only fresh-process proof point; it
still excludes the non-expert model and is labelled as such in the report.

## Failure behaviour

Any config error, an FP32 baseline failure, or identity-adapter mismatch
(> 1e-4 max abs logit diff) makes the process write the JSON report with a
`failures` list and exit nonzero. There is no success claim when a variant
errored. `benchmark_linear.py` behaves the same way.

## Running

```powershell
# Tests / compile (no model, no download):
py -3.13 -m pytest tests/test_benchmark.py -q
py -3.13 -m py_compile benchmarks/benchmark_real.py benchmarks/benchmark_linear.py tests/test_benchmark.py

# Linear harness (synthetic seeded Mixtral-shaped weights, real codec):
py -3.13 -m benchmarks.benchmark_linear --ranks 64,128,192 --out results/benchmark_linear.json

# Real model (only after parent resource check; CPU, <=2 threads):
py -3.13 -m benchmarks.benchmark_real --approve-load --ranks 64,128,192 --fresh-process-memory --out results/benchmark_real.json
```

Report default path: `results/benchmark_real.json` (sanitized: no sentence
texts, no credentials). Model cache: `.cache/huggingface` (ignored).

## Limitations

- Reference dequantize/apply timing, not fused/optimized kernels; routing
  imbalance makes per-run expert-hit sets vary, so timing repeats matter.
- Quality is measured on 12 short authored sentences (~hundreds of tokens):
  enough for smoke-level NLL/KL/top-1 comparisons, not a capability eval.
- FP16 baseline is CUDA-only here (skipped on CPU).
- Sequential in-process config comparison inflates measured RSS (see above);
  use byte accounting for size claims.
