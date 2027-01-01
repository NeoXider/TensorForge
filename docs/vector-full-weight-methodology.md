# Full-weight vector correction comparison

This exploratory TinyMoE experiment measures complete resident model weight
storage and actual separate serialized weight files after applying the same
packed nonexpert policy to every compressed variant. It complements the
[expert-only comparison](vector-correction-methodology.md), in which the
nonexpert tensors remain FP32.

## Fixed model and data

The existing pinned TinyMoE checkpoint, verified local WikiText-2 raw train
and validation parquet files, and previously authenticated 8,192-token
training calibration windows are reused. Four independently tokenized
validation partitions supply new 129-token windows at offsets 1284 and
1412 per partition, after the offsets through 1283 used in earlier studies.
Each window contributes 128 prediction targets and shares one context token
with the next window, giving 1,024 scored targets. The official test split
is never opened. Reports include positions, partition boundaries and token
hashes, without corpus text or local paths.

The original FP32 model supplies validation teacher logits. An identity
expert adapter must reproduce the original model's routing before the
nonexpert policy is installed. The same `pack_nonexperts` policy used in
the initial full-weight experiment then packs embeddings, output head and
eligible outside-MoE matrices into groupwise INT4. Router, normalization,
bias and other small tensors retain their original representation. Tied
embedding and output-head storage is counted once. Every compact variant
uses the exact same retained nonexpert objects and content digest.

Train activations are captured from the original expert modules after the
packed nonexpert policy is installed, with seed 1701 and reservoir cap 768.
The hybrid correction factors use this deployed input domain. VQ itself
uses the ordinary weight-space vector dictionary fit. No validation data
enters either fitting objective.

## Fixed modes

| Mode | Nonexpert weight policy | Expert weight policy |
|---|---|---|
| `fp32` | FP32 | Original FP32 |
| `identity_custom` | FP32 | Identity adapter |
| `nonexpert_int4_experts_fp32` | Packed INT4 policy | Original FP32 |
| `full_int4` | Same packed policy | Per-expert packed INT4 |
| `nonexpert_int4_vq1x4` | Same packed policy | VQ1x4 |
| `nonexpert_int4_hybrid_base_first_vq1x8` | Same packed policy | VQ1x8 plus rank-128 correction |
| `nonexpert_int4_hybrid_base_first_vq1x4` | Same packed policy | VQ1x4 plus rank-128 correction |
| `nonexpert_int4_hybrid_base_first_vq1x16` | Same packed policy | VQ1x16 plus rank-128 correction |

The vector codebook settings are one stage, 256 FP16 entries, FP16 scale
per 64 input weights, seed 0, 4,096 sampled blocks, six fitting iterations and
4,096-block chunks. All hybrid corrections fit rank 128, groups of four
experts, INT4 group size 64 and activation-aware ridge 0.01 with
orthonormalization. The d16 mode deliberately reduces the ideal index rate
to 0.5 bits/weight, before scale, dictionary and factor overhead. This is a
budget-driven experiment; the quality of d16 must be established by actual
measurements.

## Reproduce and interpret

From the project checkout with the evaluation dependencies installed and the
verified model and dataset files already cached:

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
py -3.13 -B -m benchmarks.benchmark_vector_full_weight
```

The script writes a new `results/benchmark_vector_full_weight_cpu.json`
by default and rejects an existing output. Use `--out` for another new
JSON path inside `results/`. It has no download or GPU mode.
The initial resource check requires at least 5 GiB free host RAM and 2 GiB
on the temporary-file volume for serialization measurements.

The report includes independent unique expert and nonexpert backing-storage
counts, cross-checked against the complete model's stored weight tensors.
Serialized weight-file bytes are actual expert and separate nonexpert
safetensors file sizes including headers. They do not include a complete
model runtime manifest, tokenizer, KV cache or model buffers. The report
also includes next-token perplexity, teacher KL and top-1 agreement on the
same 1,024 validation targets, fitting time, and reference CPU prefill plus
four cache-reuse decode steps using the fixed 32-token prompt. Each timing
has one warmup and three repetitions; decode timing excludes the initial
prefill. RSS is sampled during fitting and evaluation and includes retained
teacher logits, original experts, activation reservoirs and other process
allocations. It does not establish compact-only deployment memory or speed
with optimized native kernels.
