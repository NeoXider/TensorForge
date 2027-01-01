"""Pinned, conventional llama.cpp CPU baseline for the local TinyMoE fixture.

The only network activity is preparation of the pinned official CPU tools
and converter source. Conversion and evaluation use the verified local
checkpoint, no server, no GPU offload and two CPU threads.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent.parent
TAG = "b13880"
COMMIT = "2836c22f36f803f83b7bf6804f52f3d8ace96562"
SOURCE_URL = "https://github.com/ggml-org/llama.cpp.git"
ASSET = f"llama-{TAG}-bin-win-cpu-x64.zip"
ASSET_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{ASSET}"
ASSET_SHA256 = "7e68d505477f6389defca1a1108e3e2c513cdbce4ac6589070062e284c3c24f0"
ASSET_BYTES = 27_845_554
MODEL_ID = "FlameF0X/TinyMoE-100m-2x8-retrained"
MODEL_REVISION = "0c1d097c964b949bc0092fa8e99c88c325421167"
THREADS = 2
QUANTS = ("F16", "Q4_K_M", "Q2_K")


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS),
        "NUMEXPR_NUM_THREADS": str(THREADS),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LLAMA_ARG_OFFLINE": "1",
    })
    # Do not let an unrelated running llama server's arguments configure
    # these independent offline CPU tools.
    for key in list(env):
        if key.startswith("LLAMA_ARG_") and key != "LLAMA_ARG_OFFLINE":
            del env[key]
    env.pop("NO_LOCAL_GGUF", None)
    return env


def _run(command: list[str], cwd: Path, timeout: int = 180, check=True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        list(map(str, command)), cwd=cwd, env=_child_env(),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if check and result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exit {result.returncode}: "
                           f"{(result.stderr + result.stdout)[-2400:]}")
    return result


def _free_ram_bytes() -> int:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                ("extended_virtual", ctypes.c_ulonglong),
            ]
        info = MemoryStatus()
        info.length = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return info.available
        raise RuntimeError("could not measure free physical RAM")
    return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))


def _resource_check() -> int:
    free = _free_ram_bytes()
    if free < 4 * (1024 ** 3):
        raise RuntimeError(f"requires at least 4 GiB free physical RAM, found {free / 2**30:.2f} GiB")
    return free


def _verify_zip(path: Path) -> None:
    if path.stat().st_size != ASSET_BYTES or _digest(path) != ASSET_SHA256:
        raise ValueError(f"unexpected SHA-256 or size for pinned official asset {path.name}")


def _safe_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    seen = set()
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        if (name.is_absolute() or ".." in name.parts or "\\" in info.filename
                or ":" in info.filename or info.filename.startswith("/")
                or ((info.external_attr >> 16) & 0o170000) == 0o120000):
            raise ValueError("unsafe path or symlink in CPU tool archive")
        key = str(name).casefold()
        if key in seen:
            raise ValueError("duplicate paths in CPU tool archive")
        seen.add(key)
        if not info.is_dir():
            members.append(info)
    return members


def _extract_and_verify(asset: Path, destination: Path) -> None:
    with zipfile.ZipFile(asset) as archive:
        members = _safe_zip_members(archive)
        if not destination.exists():
            destination.mkdir()
            archive.extractall(destination)
        actual = {file.relative_to(destination).as_posix().casefold()
                  for file in destination.rglob("*") if file.is_file()}
        expected = {PurePosixPath(info.filename).as_posix().casefold() for info in members}
        if actual != expected:
            raise ValueError("unexpected files in extracted CPU tool directory")
        for info in members:
            extracted = destination / info.filename
            if not extracted.resolve().is_relative_to(destination.resolve()):
                raise ValueError("extracted tool path escapes directory")
            with archive.open(info) as file:
                official = hashlib.file_digest(file, "sha256").hexdigest()
            if extracted.stat().st_size != info.file_size or _digest(extracted) != official:
                raise ValueError(f"extracted file differs from official archive: {info.filename}")


def _verify_source(source: Path) -> None:
    head = _run(["git", "rev-parse", "HEAD"], source).stdout.strip()
    if head != COMMIT:
        raise ValueError(f"unexpected converter source commit: {head}")
    if _run(["git", "status", "--porcelain"], source).stdout.strip():
        raise ValueError("converter source contains unreviewed changes")


def prepare_tools(work: Path, allow_download: bool) -> tuple[Path, Path]:
    work.mkdir(parents=True, exist_ok=True)
    asset = work / ASSET
    if not asset.exists():
        if not allow_download:
            raise FileNotFoundError("CPU tools unavailable, run --stage prepare once")
        temporary = asset.with_suffix(".part")
        with urllib.request.urlopen(ASSET_URL, timeout=90) as response, temporary.open("wb") as file:
            received = 0
            for block in iter(lambda: response.read(1024 * 1024), b""):
                received += len(block)
                if received > ASSET_BYTES:
                    raise ValueError("official ZIP exceeds expected size")
                file.write(block)
        _verify_zip(temporary)
        temporary.replace(asset)
    _verify_zip(asset)
    destination = work / "bin"
    if not destination.exists() and not allow_download:
        raise FileNotFoundError("tool directory unavailable, run --stage prepare")
    _extract_and_verify(asset, destination)
    bins = {name: list(destination.rglob(name)) for name in
            ("llama-quantize.exe", "llama-bench.exe", "llama-perplexity.exe")}
    if any(len(files) != 1 for files in bins.values()):
        raise ValueError("required CPU launchers are missing or ambiguous")
    bin_dir = bins["llama-bench.exe"][0].parent
    if any(files[0].parent != bin_dir for files in bins.values()):
        raise ValueError("CPU launchers are in different directories")
    source = work / "source"
    if not source.exists():
        if not allow_download:
            raise FileNotFoundError("converter source unavailable, run --stage prepare")
        _run(["git", "-c", "core.symlinks=false", "clone", "--depth", "1",
              "--branch", TAG, "--filter=blob:none", "--sparse", SOURCE_URL, str(source)], ROOT)
        _run(["git", "sparse-checkout", "set", "conversion", "gguf-py", "requirements"], source)
    _verify_source(source)
    return bin_dir, source


def _model_snapshot(cache_dir: Path) -> Path:
    snapshot = cache_dir / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / MODEL_REVISION
    # Reuse the benchmark harness's pinned file sizes and digests, in a
    # short-lived process so the parent does not retain a second Torch runtime.
    _run([sys.executable, "-c",
          "from benchmarks.benchmark_real import verify_snapshot; "
          "import sys; verify_snapshot(sys.argv[1], sys.argv[2])",
          str(snapshot), str(cache_dir)], ROOT)
    return snapshot


def _write_log(path: Path, result: subprocess.CompletedProcess, started: float) -> None:
    path.write_text(f"elapsed_s={time.perf_counter() - started:.3f}\n"
                    f"exit={result.returncode}\n--- stdout ---\n{result.stdout}"
                    f"\n--- stderr ---\n{result.stderr}", encoding="utf-8")


def convert_models(work: Path, bin_dir: Path, source: Path, cache_dir: Path) -> dict:
    _resource_check()
    snapshot = _model_snapshot(cache_dir)
    model_dir = work / "models"
    model_dir.mkdir(exist_ok=True)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    manifest_path = model_dir / "manifest.json"
    manifest = {"model": MODEL_ID, "revision": MODEL_REVISION, "converter_commit": COMMIT, "files": {}}
    f16 = model_dir / "tinymoe-F16.gguf"
    # Refuse to overwrite existing unknown checkpoints. Existing verified
    # model files can be reused through the bench stage.
    if any(model_dir.glob("*.gguf")):
        raise ValueError("GGUF files already exist. Use --stage bench to verify/reuse them or a new work directory.")
    started = time.perf_counter()
    result = _run([sys.executable, str(source / "convert_hf_to_gguf.py"), str(snapshot),
                   "--outtype", "f16", "--outfile", str(f16), "--use-temp-file",
                   "--model-name", "TensorForge TinyMoE fixture"], ROOT, timeout=240, check=False)
    _write_log(logs / "convert.log", result, started)
    if result.returncode:
        raise RuntimeError(f"pinned converter failed: {(result.stderr + result.stdout)[-2000:]}")
    for quant in QUANTS:
        path = model_dir / f"tinymoe-{quant}.gguf"
        if quant != "F16":
            _resource_check()
            started = time.perf_counter()
            result = _run([str(bin_dir / "llama-quantize.exe"), "--max-buffer-size", "128",
                           str(f16), str(path), quant, str(THREADS)], ROOT, timeout=180, check=False)
            _write_log(logs / f"{quant}.log", result, started)
            if result.returncode:
                manifest["files"][quant] = {"error": (result.stderr + result.stdout)[-1000:]}
                continue
        with path.open("rb") as file:
            if file.read(4) != b"GGUF":
                raise ValueError(f"invalid GGUF output: {quant}")
        manifest["files"][quant] = {
            "filename": path.name, "bytes": path.stat().st_size, "sha256": _digest(path),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _read_manifest(work: Path) -> dict:
    model_dir = work / "models"
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["model"], manifest["revision"], manifest["converter_commit"]) != (
            MODEL_ID, MODEL_REVISION, COMMIT):
        raise ValueError("unexpected GGUF source manifest")
    if set(manifest["files"]) != set(QUANTS) or "error" in manifest["files"]["F16"]:
        raise ValueError("incomplete GGUF source manifest")
    for quant, entry in manifest["files"].items():
        if quant not in QUANTS:
            raise ValueError("unknown quant type")
        if "error" in entry:
            continue
        path = model_dir / f"tinymoe-{quant}.gguf"
        if (entry["filename"] != path.name or path.stat().st_size != entry["bytes"]
                or _digest(path) != entry["sha256"]):
            raise ValueError(f"local GGUF file changed: {quant}")
    return manifest


def _heldout_text(work: Path) -> tuple[Path, dict]:
    # Read the literal held-out sentence list without loading Torch into this
    # benchmark process. The CPU reference creates no model or inference API.
    tree = ast.parse((ROOT / "benchmarks/benchmark_real.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "SENTENCES":
            sentences = ast.literal_eval(node.value)
            break
    else:
        raise ValueError("could not locate the baseline's literal held-out text")
    text = "\n".join(content for _, content in sentences)
    target = work / "heldout.txt"
    target.write_bytes(text.encode("utf-8"))
    return target, {
        "sentences": len(sentences), "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "context": 64, "scope": "concatenated baseline texts with newline separators, llama.cpp chunked perplexity",
    }


def _throughput_rows(result: subprocess.CompletedProcess) -> list[dict]:
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench did not return JSON rows")
    if ({(row["n_prompt"], row["n_gen"]) for row in rows} != {(128, 0), (0, 32)}
            or any(row["n_threads"] != THREADS or row["n_gpu_layers"] != 0
                   or len(row["samples_ts"]) != 3 for row in rows)):
        raise ValueError("llama-bench results do not match the requested CPU-only configuration")
    fields = ("n_prompt", "n_gen", "n_threads", "avg_ts", "stddev_ts", "samples_ts",
              "n_gpu_layers", "model_size", "model_n_params", "model_type", "avg_ns")
    return [{field: row[field] for field in fields if field in row} for row in rows]


def _perplexity(result: subprocess.CompletedProcess) -> dict:
    result_text = result.stdout + "\n" + result.stderr
    matches = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.eE+-]+)(?:\s*\+/-\s*([0-9.eE+-]+))?", result_text)
    if result.returncode or not matches:
        return {"error": (result.stderr + result.stdout)[-1000:]}
    value, uncertainty = matches[-1]
    chunks = re.search(r"calculating perplexity over\s+(\d+)\s+chunks", result_text)
    return {"perplexity": float(value), "uncertainty": float(uncertainty) if uncertainty else None,
            "chunks_reported": int(chunks.group(1)) if chunks else None}


def _quantization_summary(log: Path) -> dict:
    if not log.is_file():
        return {}
    text = log.read_text(encoding="utf-8")
    quant_size = re.search(r"quant size\s*=\s*([0-9.]+) MiB\s*\(\s*([0-9.]+) BPW\)", text)
    fallback = re.search(r"(\d+) of (\d+) tensor\(s\) required fallback quantization", text)
    summary = {}
    if quant_size:
        summary.update({"reported_quantized_mib": float(quant_size.group(1)),
                        "reported_bits_per_weight": float(quant_size.group(2))})
    if fallback:
        summary.update({"fallback_tensor_count": int(fallback.group(1)),
                        "total_tensor_count": int(fallback.group(2))})
    return summary


def benchmark(work: Path, bin_dir: Path, include_perplexity=True) -> dict:
    free = _resource_check()
    manifest = _read_manifest(work)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    version = _run([str(bin_dir / "llama-bench.exe"), "--version"], ROOT)
    report = {
        "schema": 1, "model": MODEL_ID, "revision": MODEL_REVISION,
        "engine": {"repo": SOURCE_URL, "tag": TAG, "commit": COMMIT,
                   "windows_cpu_asset": ASSET, "asset_sha256": ASSET_SHA256,
                   "version": "\n".join(line for line in (version.stdout + version.stderr).splitlines()
                                         if line.startswith(("version:", "built with")))},
        "device": "CPU", "threads": THREADS, "free_ram_bytes": free,
        "throughput_scope": "llama-bench synthetic prompt 128, generation 32, three repetitions",
        "results": {},
    }
    if include_perplexity:
        heldout, report["perplexity_corpus"] = _heldout_text(work)
    for quant, entry in manifest["files"].items():
        report["results"][quant] = dict(entry)
        if "error" in entry:
            continue
        if quant != "F16":
            report["results"][quant]["quantization_summary"] = _quantization_summary(logs / f"{quant}.log")
        _resource_check()
        path = work / "models" / entry["filename"]
        started = time.perf_counter()
        result = _run([str(bin_dir / "llama-bench.exe"), "-m", str(path),
                       "--offline", "-dev", "none", "-ngl", "0", "-nkvo", "1", "-nopo", "1",
                       "-t", str(THREADS), "-p", "128", "-n", "32", "-b", "128", "-ub", "128",
                       "-r", "3", "-o", "json"], ROOT, timeout=180, check=False)
        _write_log(logs / f"{quant}-bench.log", result, started)
        if result.returncode:
            report["results"][quant]["throughput_error"] = (result.stderr + result.stdout)[-1500:]
            continue
        rows = _throughput_rows(result)
        report["results"][quant]["throughput"] = rows
        if include_perplexity:
            _resource_check()
            started = time.perf_counter()
            result = _run([str(bin_dir / "llama-perplexity.exe"), "-m", str(path), "-f", str(heldout),
                           "--offline", "-dev", "none", "-ngl", "0", "--no-kv-offload", "--no-op-offload",
                           "-t", str(THREADS), "-tb", str(THREADS), "-c", "64", "-b", "64", "-ub", "64"],
                          ROOT, timeout=180, check=False)
            _write_log(logs / f"{quant}-perplexity.log", result, started)
            report["results"][quant]["perplexity"] = _perplexity(result)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "convert", "bench", "all"), default="all")
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".cache/llama-b13880")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_gguf_cpu.json")
    parser.add_argument("--skip-perplexity", action="store_true")
    args = parser.parse_args(argv)
    work = args.work_dir.resolve()
    cache = args.cache_dir.resolve()
    try:
        bin_dir, source = prepare_tools(work, allow_download=args.stage in ("prepare", "all"))
        if args.stage in ("convert", "all"):
            convert_models(work, bin_dir, source, cache)
        if args.stage in ("bench", "all"):
            report = benchmark(work, bin_dir, include_perplexity=not args.skip_perplexity)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out}")
            if any("error" in entry or "throughput_error" in entry for entry in report["results"].values()):
                return 1
        return 0
    except Exception as exc:
        print(f"GGUF baseline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
