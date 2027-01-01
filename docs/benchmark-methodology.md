# TensorForge benchmark methodology

## Scope and checkpoint

- Real-model harness: `benchmarks/benchmark_real.py`. Linear/expert-level
  harness: `benchmarks/benchmark_linear.py`. Tests: `tests/test_benchmark.py`.
- Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained`, pinned revision
  `0c1d097c964b949bc0092fa8e99c88c325421167` (enforced in code; any other
  revision is refused). Expected Mixtral shape: 10 layers, 8 experts,
  hidden 384, intermediate 768, vocab 32000 — mismatch aborts the run.
- Download safety: total repo size is checked against a 450 MiB cap before
  downloading. Only the six pinned model, tokenizer and configuration files
  are fetched. The cache defaults to `.cache/huggingface`. The loader uses
  safetensors exclusively and disables remote code.
- The pinned cache snapshot path, file sizes and digests are validated
  before loading (Git blob SHA-1 for small files and SHA-256 for the
  model safetensors). Cache-internal blob links are permitted. External
  links and unexpected files are rejected. `--local-only` skips remote
  metadata requests and resolves only an existing verified snapshot.
- Resource gates: free RAM must be ≥ 3 GiB when measurable (override
  `--allow-low-ram`). CUDA is refused unless ≥ 4 GiB VRAM is free on
  the selected device. Torch threads are capped at 2. No ports are bound.
  The default device is CPU. The old `--approve-load` flag remains accepted
  for compatibility but is no longer required.

## Evaluation text

Twelve short original sentences (EN/DE/FR/ES/IT/PT/NL/PL/JA/ZH/AR/HI)
authored for this harness and fixed in `benchmark_real.SENTENCES`. They
are independent of compression calibration and contain no private data.
The source model's full training corpus was not independently audited.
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
| `fp16` | separate baseline, whole model cast to FP16 after all FP32 comparisons, so teacher weights used by compact variants are unaffected. CUDA + `--include-fp16` only |
| `identity_custom` | original tensors through the custom per-expert adapter; must match FP32 logits (max abs diff ≤ 1e-4) or the run fails nonzero |
| `int4_group64` | each expert matrix packed with `pack_int4(..., group_size=64)`, dequantized per routed expert. The label reflects the selected `--quant-group-size` |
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
- The initial CPU report is preserved. Its `identity_custom` row correctly
  reports the original full-model payload, but the redundant derived
  compression ratio and serialized-weights total in that control are
  incorrect because no new expert file was serialized. Future reports
  correct the ratio to 1.0 and leave the inapplicable serialization
  measurement blank. The INT4 and shared-basis rows are unaffected.

Timing uses warmup and the median of `--repeats` wall-clock runs for
(a) full forward (prefill) on a fixed prompt and (b) a cached prompt
prefill followed by four single-token forwards, repeating the last prompt
token. The historical CPU decode number includes prompt prefill time and
counts only the four decode tokens, a conservative end-to-end rate.
Future reports label this explicitly with token counts. CUDA timings
synchronize the selected device before and after each measured sample,
including the first sample after warmup. CPU wall-clock timing is unchanged.
**These are PyTorch reference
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
for sequential config comparison). Therefore historical
`peak_memory_bytes_*` fields are labelled `combined_evaluation`.
CPU values are RSS sampled after evaluation and timing, not measured peaks.
CUDA values are maximum allocated device bytes since a device-specific
reset. Future reports include an explicit `memory_metric`. These values
describe the combined evaluation footprint. Deployment size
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

# Real model (first run downloads only the pinned fixture; CPU, <=2 threads):
py -3.13 -m benchmarks.benchmark_real --ranks 64,128,192 --out .local/benchmark_real_repro.json

# Repeat using only the verified local cache:
py -3.13 -m benchmarks.benchmark_real --local-only --ranks 64,128,192 --out .local/benchmark_real_offline.json
```

The original measured report is checked in at
[`results/benchmark_real.json`](../results/benchmark_real.json).
Use a separate output path for reproductions to preserve it. Reports contain
a text hash and language tags. Model cache: `.cache/huggingface` (ignored).

## Limitations

- Reference dequantize/apply timing, not fused/optimized kernels; routing
  imbalance makes per-run expert-hit sets vary, so timing repeats matter.
- Quality is measured on 12 short authored sentences (~hundreds of tokens):
  enough for smoke-level NLL/KL/top-1 comparisons, not a capability eval.
- FP16 baseline is CUDA-only here (skipped on CPU).
- Sequential in-process config comparison inflates measured RSS (see above);
  use byte accounting for size claims.
