# Pinned WikiText-2 evaluation protocol

This benchmark expands the authored short-text experiments to a deterministic
subset of the official [WikiText-2 raw v1 dataset](https://huggingface.co/datasets/Salesforce/wikitext).
The dataset is from the WikiText language-modeling work by Merity et al.,
[Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843), sourced
from Wikipedia under Creative Commons Attribution-ShareAlike and GFDL as
applicable. Use the original dataset page for attribution and licensing terms.
No copied dataset text, token IDs, or dataset files are published here.
Only public source identities, digests and aggregate statistics belong in
reports. All downloads remain in the ignored local cache.

## Split isolation and deterministic sampling

The repository pins dataset revision
`b08601e04326c79dfdd32d625aee71d232d685c3` and the three raw-v1 parquet
files by exact byte length and SHA-256 digest. The standard TinyMoE checkpoint
is loaded exclusively from the existing verified local snapshot.
A fresh, independent benchmark must complete in this sequence:

1. Validation calibrates on the official train split and measures the
   predeclared configurations on the official validation split. It never
   downloads or reads the test parquet.
2. Lock explicitly selects test candidates and records the completed
   validation report's SHA-256, exact settings, pinned source identities and
   train-window hash. INT4 and FP32 are always selected anchors. Residual
   methods automatically require their QR rank128 prefit.
3. Test verifies that lock and its linked validation report before it can
   fetch or read the official test parquet. No test configuration may be
   added or tuned after viewing its results. Existing locks and reports are
   not overwritten.

Tokenization uses the pinned model tokenizer with no added special tokens.
Each selected dataset row is encoded with two trailing newline separators.
Train is partitioned into eight equally spaced, contiguous row intervals.
The first 1,024 token IDs of each interval form eight 128-token calibration
windows, totaling 8,192 input tokens. Validation and test each use four
equally spaced row intervals. The first 513 token IDs in each make four
129-token windows with a single overlapping context token, totaling 2,048
scored next-token targets per evaluated split. Windows never cross partition
boundaries. This is a fixed deterministic subset, not the entire dataset,
and separate row tokenization is part of the specified protocol.

Calibration captures the original Mixtral router's input and post-gate expert
activations with deterministic, paired reservoirs capped at 768 rows per
expert. Reports include actual coverage, samples retained and token-window
SHA-256 identities. Every method preserves all expert IDs and the same
nonexpert FP32 weights.

## Model configurations

- Original FP32 and packed symmetric INT4 experts (group 64).
- Activation-aware QR rank128 (ridge 0.01), and rank192 (ridge 0.1), fixed
  from the earlier exploratory validation.
- QR rank128 with the original weight-space ternary correction versus the
  calibrated-scale ternary correction. Both start from the exact same
  QR prefits and use actual per-projection INT4 payload ceilings. Calibrated
  residual ridge 0.01, minimum two samples, 64-row regression chunks.

Quality reports use actual next-token NLL, perplexity, teacher KL divergence
and top-one agreement. Each student window is scored against its FP32
teacher window, then aggregated by its scored token count. Runtime reports
measure PyTorch reference prefill and cache-decode with fixed input tokens.
They do not measure optimized production CUDA or llama.cpp kernels. RSS
includes the original model and calibration reservoir, so it is not isolated
deployment peak memory.

WikiText is English prose. These experiments cannot alone establish general
instruction-following, code execution, multilingual accuracy or 95% quality
preservation. Select candidates from validation metrics at actual payload
budgets and evaluate the frozen selection only on the test split.

## Reproduction (CPU, offline model)

The model and benchmark use the project's installed PyTorch, Transformers,
safetensors and PyArrow. PyArrow is required only for this parquet experiment.
If absent, coordinate the dependency installation before running.

```powershell
# Validation downloads only the small train and validation parquet files,
# if absent, verifying their pinned sizes and hashes before use.
py -3.13 -m benchmarks.benchmark_wikitext --phase validation --approve-load

# Review validation, then explicitly lock the subset to evaluate.
# Example selection only: choose based on observed validation tradeoffs.
py -3.13 -m benchmarks.benchmark_wikitext --phase lock --select qr_rank128,qr_rank192,calibrated_ternary_rank128

# This requires the matching validation report and immutable test lock.
py -3.13 -m benchmarks.benchmark_wikitext --phase test --approve-load
```

All default dataset paths are beneath `.cache/wikitext/`, and model access
is offline under `.cache/huggingface/`. Pass `--offline` to refuse network
access for the dataset as well. Train and validation downloads total roughly
7 MB, and the test parquet is under 1 MB.
