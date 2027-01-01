# Exact MXFP4 storage audit

The lossless experiment operates on the verified local packed Nano slices for
layers 5 and 66, each with selected expert IDs 0–15. It uses Python's standard
library only, with one sequential CPU workload and byte reads of at most
1 MiB. It verifies the pinned model revision, source receipts, local archive
length and SHA-256, safetensors header geometry and every selected source
tensor hash. It requires the already cached slices and performs no network
requests or model inference.

## Reproduction

```powershell
py -3.13 -m benchmarks.benchmark_mxfp4_lossless --out results/benchmark_nano_mxfp4_lossless_cpu.json
```

The default cache locations are `.cache/nano-mxfp4` and
`.cache/nano-mxfp4-l66-e0-15`. To audit the same pinned slices in another local
folder, pass repeatable `--cache-dir` arguments. The output must be a new JSON
file under `results/`. Reports contain source digests, selected IDs, histogram
counts, aggregate sizes and timings.

## Storage measurements

The four packed tensors have two representations: two E2M1 nibbles per weight
byte and one E8M0 scale byte per MX block of 32 logical weights. The experiment
counts every byte in each tensor. For weight arrays it derives the 16-symbol
nibble histogram from the low and high nibble counts. Scales have their own
256-symbol byte histogram. Shannon zero-order entropy is calculated over each
histogram, using `H = -sum(p * log2(p))`. Summing the per-tensor `N * H`
values gives an independent-symbol payload estimate in bits. This estimate
excludes headers, the frequency tables and coding overhead. Correlations
across blocks, rows and experts may change what a different lossless encoder
can achieve.

The actual generic compressor is zlib level 6 applied to the complete local
`packed.safetensors` byte stream (including its header). The compressed
stream is written to an owned temporary file, and measured using its actual
file size. Bounded decompression must recover precisely the original byte
count and SHA-256. The temporary file is removed after verification. Both
layers are measured separately and the selected sample totals use actual
summed bytes. This experiment measures lossless disk storage and does not
establish random-access weight decoding speeds, deployment memory or model
quality.

## Exact dictionary representation of derived VQ scales

Our ordinary VQ base uses a stored FP16 max-absolute scale per row group of
64 logical weight values. Each group covers two adjacent official MXFP4
blocks of 32. The audit derives these VQ scale bits directly from the packed
source. Within each MX block, take the maximum absolute E2M1 code (magnitudes
0, 0.5, 1, 1.5, 2, 3, 4 and 6) and multiply by the block's exact E8M0 power
of two. Take the larger of the two MX-block amplitudes, use unit scale for a
zero group, clamp nonzero tiny amplitudes to the smallest positive FP16
subnormal, then round to binary16. Overflow and the reserved E8M0 byte 255
are rejected. This matches the ordinary VQ scale construction for these
aligned row groups without allocating floating point expert matrices.

Count exact FP16 bit patterns within each projection's derived scale array.
A dictionary containing all `U` distinct bit patterns requires `2 * U` bytes.
Using fixed-width indices of `ceil(log2(U))` bits (zero bits for a single
unique pattern) requires `ceil(N * bits / 8)` bytes for `N` scales. Each index
exactly identifies the original binary16 bits; this arithmetic representation
preserves every scale value. The estimate excludes stored metadata and any
new runtime kernel. It applies to scale arrays of the ordinary VQ base;
its full weight approximation retains the base codec's quantization error.
