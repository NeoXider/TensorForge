# Conventional GGUF CPU baseline

This experiment measures the same trained TinyMoE checkpoint using official llama.cpp CPU binaries and conventional k-quants. It complements the TensorForge PyTorch reference experiments with an independent, optimized runtime. The two benchmark harnesses have different measurement scopes and are reported separately.

## Fixture and provenance

- Checkpoint — [FlameF0X/TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained/tree/0c1d097c964b949bc0092fa8e99c88c325421167), pinned revision `0c1d097c964b949bc0092fa8e99c88c325421167`. Existing local checkpoint, verified file by file with the same digest checks as the PyTorch harness. No model was downloaded for this run.
- Engine — [llama.cpp b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880), commit `2836c22f36f803f83b7bf6804f52f3d8ace96562`, reported version 1.3.0-dev, Windows x86_64.
- Official CPU asset — `llama-b13880-bin-win-cpu-x64.zip` (27,845,554 bytes), SHA-256 `7e68d505477f6389defca1a1108e3e2c513cdbce4ac6589070062e284c3c24f0` verified against GitHub release metadata. Extracted tool files were checked against this verified archive.
- Converter — sparse official source checkout pinned to the same commit, with `conversion/` and `gguf-py/`. Conversion used the existing local Python environment without installing a compiler or dependencies globally. All three GGUF files were produced locally and hashed.
- Device — Intel Core i7-10700K @ 3.80 GHz (8 physical / 16 logical cores), Windows, two CPU threads, no GPU layers. The CPU-only tool build selected its Haswell-class backend. Approximately 8.35 GiB of physical RAM was free before the benchmark. No server, port binding or Strata interaction occurred.

## Measured GGUF results

The [raw CPU report](../results/benchmark_gguf_cpu.json) records exact file sizes and SHA-256 hashes, quantizer fallback counts, per-repetition throughput, and perplexity tool output.

| GGUF format | Full file bytes | Ratio vs F16 | Prompt 128 (tok/s) | Generation 32 (tok/s) | Chunked perplexity |
|---|---:|---:|---:|---:|---:|
| F16 | 200,436,896 | 1.00× | 1042.00 | 154.61 | 2185.85 ± 524.36 |
| Q4_K_M | 74,824,384 | 2.68× | 860.88 | 280.58 | 2197.79 ± 530.54 |
| Q2_K | 61,031,104 | 3.28× | 1639.89 | 417.96 | 2197.45 ± 525.27 |

These are complete model files including vocabulary and GGUF metadata. They are distinct from the TensorForge benchmark's expert or tensor payload counts.

### Tensor-level fallback matters

The official quantizer reported 41 fallback tensors out of 103 for both K-quant formats. This fixture has narrow projection dimensions that are incompatible with some requested block sizes. The quantizer selected fallback types, including Q5_0 for some Q4_K_M expert projections and Q4_0 for some Q2_K expert projections. The actual quantizer-reported weighted average was **5.9387 bits per weight for Q4_K_M** and **4.8332 bits per weight for Q2_K**. These file labels therefore cannot be interpreted as literal four- and two-bit storage for every TinyMoE tensor.

F16 contains predominantly FP16 weights and retained FP32 tensors. Its tool-reported model payload was 199,712,256 bytes before vocabulary and file metadata.

### Evaluation scopes

- **Speed.** llama-bench uses synthetic inputs with a 128-token prompt and a separate 32-token generation test, three warmed repetitions, batch and microbatch 128, two CPU threads. The table shows arithmetic mean tokens per second. It is not the same decode workload as TensorForge's short fixed prompt plus four cached forwards with included prefill and reference adapter. Do not compare the two speed columns as paired measurements of kernel improvements.
- **Perplexity.** The same twelve baseline held-out text strings were joined with newline separators (SHA-256 identical to the original PyTorch report's text hash). llama-perplexity tokenized the concatenated corpus using the GGUF vocabulary, context 64, batch 64, one sequence. It reported six complete chunks for each model. The exact [perplexity implementation at b13880](https://github.com/ggml-org/llama.cpp/blob/2836c22f36f803f83b7bf6804f52f3d8ace96562/tools/perplexity/perplexity.cpp) scores the second half of a default chunk and excludes the final prediction without a next-token target. At context 64 this is 31 scored positions per complete chunk, or 186 positions for six chunks. Tokenization, chunk boundaries and context differ from the original PyTorch test's 409 positions across individual sentences. The reported uncertainty is the perplexity tool's own estimate. The small differences between F16 and K-quants on this short corpus should not establish quality equivalence or capability retention.
- **Memory.** The report contains verified file sizes and the tool's loaded model-weight byte count. Peak runtime RAM/VRAM was not measured. Free RAM was checked before conversion, quantization and benchmark groups.

## Reproduce locally

The helper [benchmarks/benchmark_gguf.py](../benchmarks/benchmark_gguf.py) prepares the pinned official tools in the ignored `.cache/llama-b13880` directory. Python 3.13 and the existing evaluation environment containing PyTorch, Transformers and tokenizer dependencies were used. The pinned TinyMoE snapshot must already exist in TensorForge's `.cache/huggingface` (or supply its cache directory). No pretrained weight download is triggered by this helper.

```powershell
# Once, download and verify official CPU binaries and exact converter source.
py -3.13 -m benchmarks.benchmark_gguf --stage prepare

# Convert F16 and quantize both K formats using the verified local fixture.
# Run once in a new work directory, with at least 4 GiB free physical RAM.
py -3.13 -m benchmarks.benchmark_gguf --stage convert

# Offline CPU bench and perplexity, preserving the original checked-in report.
py -3.13 -m benchmarks.benchmark_gguf --stage bench --out .local/benchmark_gguf_repro.json
```

Conversion refuses to overwrite an existing unknown GGUF output. For a fresh conversion choose a new `--work-dir` and prepare its tools. Repeated benchmarking verifies generated model hashes against the local manifest and can reuse them. The optional `--skip-perplexity` measures throughput alone.

All model weights, downloaded upstream tools and full tool logs remain in the ignored cache. The published report contains only model/engine revisions, hashes, measured file sizes, tool statistics and the held-out corpus hash.
