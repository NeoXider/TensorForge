# Comparing saved GGUF overlay rates

This benchmark opens existing complete two-projection Nano GGUF overlays and compares their actual stored codec representation. It never refits the hybrid variants. A complete local source GGUF is required for all source identity checks and local weight/projection metrics. A `.part` download is rejected.

The variants must contain the same paired up/down tensors from one layer, the same ordered expert IDs, source offsets/lengths/hashes, rank, orientation, and matched remaining fitting settings. Vector block width, scale-group width and stage count can differ. For example, VQ32 with one stage and VQ64 with two stages have the same nominal code-index bit rate when their codebook size is the same; actual payload bytes include dictionaries, scales and factors and are reported separately. In the current experiment VQ8, VQ32 and optional VQ64 use the same 16 experts and rank 128. Scale-group 256 is the number of adjacent input coordinates sharing a scale; expert group size remains 16.

```powershell
. .\.local\tensorforge-temp.ps1
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
py -3.13 -B -m benchmarks.benchmark_gguf_group_archive --gguf <completed.gguf> --archive baseline=temp/nano-overlay-blk3-g0 --archive vq32=temp/<vq32-overlay> --archive vq64=temp/<vq64-overlay> --native-library <indexed-native-dll> --out results/benchmark_gguf_group_archive_cpu.json
```

Omit the VQ64 argument if that overlay has not yet completed. The `--native-library` flag is optional; supplying it requires the direct indexed-scale export, and a failed native path fails the comparison. Native INT4 and stored hybrid projection use the same selected expert sweep, same input probes, one native thread, one warmup, three real repeats, batch 1 and 8. The hybrid uses direct indexed lookup plus native factors when its stored codec uses indexed scales, and ordinary lookup for a stored ordinary codec. There is no silent fallback to PyTorch. The reference projection timings use two CPU threads; source timing includes decoded GGUF row reads and local FP32 multiplication, not an optimized IQ runtime. Native timing excludes archive loading/hash verification.

Metrics include actual group payload bytes, actual group serialized bytes, whole overlay size including source header and manifest, relative weight and fixed 32-row projection SSE against the exact decoded source, stored codec vs archive bitwise parity across all selected experts, and matched INT4 controls fitted once from the same source rows. Reference weight checks decode one expert at a time and source input rows are bounded by the configured row chunk. Only one compact hybrid variant is loaded at a time. Archive and source paths are not published in the curated report.

Arithmetic extrapolates the observed up/down pair across all routed groups and adds the actual unchanged nonrouted GGUF tensor bytes. In the current Nano case with 28 layers, 512 experts and 16 experts per group, the multiplier is 896 pairs. Source header/alignment and actual group file overhead are separate; the extrapolation is a hypothetical text weight payload, not a converted whole-model file size or model deployment memory. Local projection SSE is not a language-model task score. Full-model quality, throughput, runtime integration and the 10 GB goal need separate measurements.
