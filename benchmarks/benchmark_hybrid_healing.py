"""Offline fixed-byte QAT recovery of VQ + rank-128 TinyMoE experts.

FP32 teacher logits are captured before packing nonexperts. The selected
initial hybrid, frozen original router/backbone, and fixed code indices are
preserved through predeclared train updates. Only packed codec exports
are measured on the new official validation targets.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from benchmarks import benchmark_activation as activation
from benchmarks import benchmark_feedback_full_weight as feedback
from benchmarks import benchmark_full_weight as full
from benchmarks import benchmark_healing as healing
from benchmarks import benchmark_healing_extended as extended
from benchmarks import benchmark_oriented_full_weight as oriented
from benchmarks import benchmark_real as base
from benchmarks import benchmark_vector_correction as vector
from benchmarks import benchmark_vector_full_weight as previous
from benchmarks import benchmark_wikitext as wiki
from tensorforge.hybrid_healing import TrainableQuantizedCorrection
from tensorforge.embedding import unique_storage_nbytes
from tensorforge.output_basis import OutputQuantizedCorrection
from tensorforge.quantized_correction import QuantizedCorrection

ROOT = Path(__file__).resolve().parents[1]
LEGACY_INITIAL_MODES = {"ordinary": feedback.D16_MODE, "feedback-r0": "feedback_vq16_r0", "feedback-r1": "feedback_vq16_r1"}
ORIENTED_INITIAL_MODES = {"oriented-vq8-vq16": "oriented_vq8_vq16", "oriented-vq16-vq8": "oriented_vq16_vq8",
                          "oriented-vq8-vq8": "oriented_vq8_vq8"}
EXTREME_INITIAL_MODES = {"oriented-vq32-sg256": "oriented_vq32_sg256",
                         "oriented-vq64x2-sg256": "oriented_vq64x2_sg256",
                         "oriented-vq64-sg256": "oriented_vq64_sg256"}
ALL_ORIENTED_INITIAL_MODES = {**ORIENTED_INITIAL_MODES, **EXTREME_INITIAL_MODES}
INITIAL_MODES = {**LEGACY_INITIAL_MODES, **ALL_ORIENTED_INITIAL_MODES, "adaptive": None}
ORIENTATION_STUDIES = (*ALL_ORIENTED_INITIAL_MODES, "adaptive")
ADAPTIVE_LAYERS = 10
ADAPTIVE_D8_UNIT_BUDGET = 10
TRAIN_PARTITIONS = 8
TRAIN_START = 1024
TRAIN_WINDOW = 32
UPDATES_PER_PARTITION = 16
TRAIN_STEPS = TRAIN_PARTITIONS * UPDATES_PER_PARTITION
EXTENDED_TRAIN_STEPS = 256
VALIDATION_PARTITIONS = 4
VALIDATION_START = 1798
ORIENTED_VALIDATION_START = 2312
EXTENDED_UPDATE_SHA256 = "3ad31106ff4e4033deca13d366af4305673453ffcf4e3e9ad9e093e57583f90f"
ORIENTED_VALIDATION_SHA256 = "217872fb5f835fca8ef9132d688092f415ddecba6b6551e0a67c2cadf2f9671b"
VALIDATION_TARGETS = 128
VALIDATION_WINDOWS_PER_PARTITION = 2
THREADS = 2
WARMUP = 1
REPEATS = 3
PROBE_COUNT = 8
LEARNING_RATES = {"centroid": 1e-3, "log_scale": 1e-3, "factor": 1e-4}
LOGIT_TOLERANCE = 1e-4
TRAINING_RSS_LIMIT = int(4.5 * 2**30)
TRAINING_FREE_MIN = 2**30
CUDA_TRAINING_FREE_MIN = 6 * 2**30


def select_corpus(train_rows, validation_rows, tokenizer, *, train_steps=TRAIN_STEPS, orientation_study=False):
    if type(train_steps) is not int or train_steps not in (TRAIN_STEPS, EXTENDED_TRAIN_STEPS):
        raise ValueError("unsupported fixed training schedule")
    if train_steps != TRAIN_STEPS and not orientation_study:
        raise ValueError("extended steps require an orientation or adaptive study")
    windows_per_partition = train_steps // TRAIN_PARTITIONS
    validation_start = ORIENTED_VALIDATION_START if orientation_study else VALIDATION_START
    calibration = wiki.windows_from_rows(train_rows, tokenizer, "train")
    update_groups = extended._partition_windows(train_rows, tokenizer, TRAIN_PARTITIONS, TRAIN_START,
                                                TRAIN_WINDOW, TRAIN_WINDOW, windows_per_partition)
    validation_groups = extended._partition_windows(validation_rows, tokenizer, VALIDATION_PARTITIONS, validation_start,
                                                    VALIDATION_TARGETS + 1, VALIDATION_TARGETS, VALIDATION_WINDOWS_PER_PARTITION)
    updates = [update_groups[part][index] for index in range(windows_per_partition) for part in range(TRAIN_PARTITIONS)]
    validation = [window for group in validation_groups for window in group]
    update_positions = [(part, TRAIN_START + index * TRAIN_WINDOW)
                        for index in range(windows_per_partition) for part in range(TRAIN_PARTITIONS)]
    validation_positions = [(part, validation_start + index * VALIDATION_TARGETS)
                            for part in range(VALIDATION_PARTITIONS) for index in range(VALIDATION_WINDOWS_PER_PARTITION)]
    update_meta = healing._window_metadata(updates, update_positions, "train")
    evaluation_meta = healing._window_metadata(validation, validation_positions, "validation")
    update_meta["prediction_targets"] = sum(window.numel() - 1 for window in updates)
    evaluation_meta["prediction_targets"] = sum(window.numel() - 1 for window in validation)
    evaluation_meta["row_partition_bounds"] = [(part * len(validation_rows) // VALIDATION_PARTITIONS,
                                                (part + 1) * len(validation_rows) // VALIDATION_PARTITIONS)
                                               for part in range(VALIDATION_PARTITIONS)]
    if (calibration.input_tokens != 8192 or len(updates) != train_steps or update_meta["input_tokens"] != train_steps * TRAIN_WINDOW
            or evaluation_meta["prediction_targets"] != 1024):
        raise ValueError("unexpected fixed WikiText calibration/update/validation token counts")
    if orientation_study:
        prefix = healing._window_metadata(updates[:TRAIN_STEPS], update_positions[:TRAIN_STEPS], "train")
        update_meta["prefix_128_window_ids_sha256"] = prefix["window_ids_sha256"]
    return calibration, updates, validation, update_meta, evaluation_meta


def load_corpus(tokenizer, cache_dir, *, train_steps=TRAIN_STEPS, orientation_study=False):
    return select_corpus(extended._read_rows("train", cache_dir),
                         extended._read_rows("validation", cache_dir), tokenizer,
                         train_steps=train_steps, orientation_study=orientation_study)


def verify_corpus_hashes(calibration, updates, validation, *, train_steps, orientation_study):
    expected_update = extended.UPDATE_SHA256 if train_steps == TRAIN_STEPS else EXTENDED_UPDATE_SHA256
    if calibration.token_sha256 != extended.CALIBRATION_SHA256 or updates["window_ids_sha256"] != expected_update:
        raise ValueError("pinned train calibration or fixed update token hashes changed")
    if orientation_study and (updates.get("prefix_128_window_ids_sha256") != extended.UPDATE_SHA256
                              or validation["window_ids_sha256"] != ORIENTED_VALIDATION_SHA256):
        raise ValueError("pinned 128-update prefix or new validation token hash changed")


def build_trainable(initial):
    return [base.CompactExperts(compact.act_fn, "shared",
                                basis_gate=TrainableQuantizedCorrection(compact.basis_gate),
                                basis_down=TrainableQuantizedCorrection(compact.basis_down))
            for compact in initial]


def export_trainable(trainables):
    return [base.CompactExperts(compact.act_fn, "shared", basis_gate=compact.basis_gate.export(),
                                basis_down=compact.basis_down.export()) for compact in trainables]


def hybrid_banks(compacts):
    return [codec for compact in compacts for codec in (compact.basis_gate, compact.basis_down)]


def scale_index_payload(compacts):
    from tensorforge.indexed_scale_codebook import pack_indexed_scales

    banks = []
    for index, codec in enumerate(hybrid_banks(compacts)):
        indexed = pack_indexed_scales(codec.base)
        banks.append({"bank": index, "ordinary_vq_bytes": codec.base.nbytes,
                      "indexed_vq_bytes": indexed.nbytes, "indexed": indexed is not codec.base})
    return {"banks": banks, "ordinary_vq_bytes": sum(b["ordinary_vq_bytes"] for b in banks),
            "indexed_vq_bytes": sum(b["indexed_vq_bytes"] for b in banks)}


def code_index_sha256(compacts):
    """Digest exact stored uint8 code assignments in fixed layer/projection order."""
    digest = hashlib.sha256()
    for index, codec in enumerate(hybrid_banks(compacts)):
        codes = codec.base.codes
        if codes.dtype != torch.uint8:
            raise ValueError("hybrid code indices must remain uint8")
        header = json.dumps([index, list(codes.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(memoryview(codes.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def _geometry(codec: QuantizedCorrection | OutputQuantizedCorrection):
    if not isinstance(codec, (QuantizedCorrection, OutputQuantizedCorrection)):
        raise TypeError("expected packed input/output hybrid codec")
    vq, factors = codec.base, codec.correction
    orientation = "output" if isinstance(codec, OutputQuantizedCorrection) else "input"
    layouts = tuple((tuple(group.basis.shape), tuple(tuple(c.shape) for c in group.coefficients))
                    for group in factors.groups)
    return (orientation, type(codec).__name__, type(factors).__name__, codec.shape, codec.order, codec.nbytes,
            vq.shape, vq.block_size, vq.scale_group_size, vq.codebook_size, vq.stages,
            factors.shape, factors.rank, factors.group_size, factors.quant_group_size,
            factors.quantize, factors.ranks, layouts)


def verify_fixed_format(initial, exported):
    before, after = hybrid_banks(initial), hybrid_banks(exported)
    if not before or len(before) != len(after):
        raise RuntimeError("hybrid bank or expert count changed during training")
    for packed, result in zip(before, after, strict=True):
        if _geometry(packed) != _geometry(result):
            raise RuntimeError("hybrid export changed stored geometry, rank or payload")
        if not torch.equal(packed.base.codes, result.base.codes):
            raise RuntimeError("hybrid export changed fixed uint8 code indices")
    a, b = code_index_sha256(initial), code_index_sha256(exported)
    if a != b:
        raise RuntimeError("hybrid code index digest changed")
    return {"banks": len(before), "same_code_indices": True, "same_geometry_ranks_and_payload": True,
            "code_indices_sha256_initial": a, "code_indices_sha256_exported": b}


def verify_size_parity(initial_entry, exported_entry):
    keys = ("expert_payload_bytes_independent", "expert_serialized_bytes", "nonexpert_payload_bytes",
            "nonexpert_serialized_weight_files_bytes", "full_model_payload_bytes", "full_model_weight_files_bytes")
    initial = {key: initial_entry[key] for key in keys}
    exported = {key: exported_entry[key] for key in keys}
    same_nonexperts = initial_entry["nonexpert_content_sha256"] == exported_entry["nonexpert_content_sha256"]
    if initial != exported or not same_nonexperts:
        raise RuntimeError("hybrid train/export changed resident, serialized or nonexpert bytes")
    return {"matched_payload_and_serialized_bytes": True, "matched_nonexpert_content": same_nonexperts,
            "initial_bytes": initial, "exported_bytes": exported}


def allocation_nano_estimate(modes):
    """Independently reproduce the arithmetic size estimate for a fixed declared plan."""
    geometry = oriented.nano_arithmetic()
    paired_sum = sum(geometry["estimates"][mode]["paired_group_payload_bytes"] for mode in modes)
    average = Fraction(paired_sum, len(modes))
    total = average * geometry["main_routed_groups"] + geometry["fixed_text_remainder_bytes"]
    uniform = geometry["estimates"]["oriented_vq8_vq16"]["estimated_text_weight_bytes"]
    units = sum(block == 8 for mode in modes for block in oriented.ORIENTED_MODES[mode])
    return {"d8_projection_units": units, "average_paired_group_payload_bytes": float(average),
            "estimated_text_weight_bytes": (total.numerator + total.denominator - 1) // total.denominator,
            "exact_text_byte_numerator": total.numerator, "exact_text_byte_denominator": total.denominator,
            "estimated_decimal_gb": float(total) / 1e9, "uniform_estimated_text_weight_bytes": uniform,
            "within_uniform_nano_size_estimate": total <= uniform}


def load_allocation_report(path):
    """Consume only a completed pinned adaptive selection receipt, without validation-based selection."""
    raw = Path(path).read_bytes()
    report = json.loads(raw)
    model = report.get("model") if isinstance(report, dict) else None
    if (not isinstance(report, dict) or type(report.get("schema")) is not int or report["schema"] != 1
            or not isinstance(model, dict) or model.get("id") != base.MODEL_ID or model.get("revision") != base.PINNED_REVISION
            or report.get("completed") is not True or report.get("failures") != []):
        raise ValueError("a completed failure-free allocation report for the pinned model is required")
    allocation, configs = report.get("selected_allocation"), report.get("configs")
    if not isinstance(allocation, dict) or not isinstance(configs, dict):
        raise ValueError("allocation report lacks the fixed selected plan and measured configurations")
    selected, uniform = configs.get("adaptive_oriented"), configs.get("uniform_oriented_vq8_vq16")
    modes = allocation.get("layer_modes")
    if not isinstance(modes, list) or len(modes) != ADAPTIVE_LAYERS or any(
            not isinstance(mode, str) or mode not in oriented.ORIENTED_MODES for mode in modes):
        raise ValueError("allocation must contain exactly ten ordered oriented layer modes")
    if not isinstance(selected, dict) or not isinstance(uniform, dict):
        raise ValueError("allocation report is missing the selected and uniform controls")
    estimate = allocation_nano_estimate(modes)
    units = estimate["d8_projection_units"]
    unit_fields = ((allocation.get("d8_unit_budget"), ADAPTIVE_D8_UNIT_BUDGET),
                   (uniform.get("selected_d8_units"), ADAPTIVE_D8_UNIT_BUDGET),
                   (allocation.get("selected_d8_units"), units), (selected.get("selected_d8_units"), units))
    if any(type(value) is not int or value != expected for value, expected in unit_fields) or units > ADAPTIVE_D8_UNIT_BUDGET:
        raise ValueError("allocation D8 projection units do not match the fixed cap and layer modes")
    measured_estimate = allocation.get("nano_arithmetic_estimate")
    if (not estimate["within_uniform_nano_size_estimate"] or not isinstance(measured_estimate, dict)
            or any(type(measured_estimate.get(key)) is not type(value) or measured_estimate[key] != value
                   for key, value in estimate.items())):
        raise ValueError("allocation Nano arithmetic estimate does not match the selected layer modes or uniform cap")
    budget = allocation.get("expert_budget_bytes")
    expert = allocation.get("selected_expert_payload_bytes")
    total = allocation.get("full_model_payload_bytes")
    if (any(type(value) is not int or value <= 0 for value in (budget, expert, total))
            or expert > budget or expert >= total
            or uniform.get("expert_payload_bytes_independent") != budget
            or selected.get("expert_payload_bytes_independent") != expert
            or selected.get("full_model_payload_bytes") != total):
        raise ValueError("allocation budget or measured payload bytes do not match")
    code_hash, nonexpert_hash = allocation.get("code_indices_sha256"), allocation.get("nonexpert_content_sha256")
    for digest in (code_hash, nonexpert_hash):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("allocation receipt must include exact code and nonexpert SHA256 digests")
    if (selected.get("nonexpert_content_sha256") != nonexpert_hash
            or uniform.get("nonexpert_content_sha256") != nonexpert_hash):
        raise ValueError("allocation nonexpert digest differs from its measured controls")
    if selected.get("code_indices_sha256") != code_hash:
        raise ValueError("allocation code index digest differs from the measured selected control")
    nonexpert = total - expert
    serialized_controls = []
    for config, expert_payload in ((selected, expert), (uniform, budget)):
        serialized = {key: config.get(key) for key in ("expert_serialized_bytes", "nonexpert_serialized_weight_files_bytes",
                                                       "full_model_weight_files_bytes")}
        if (any(type(value) is not int or value <= 0 for value in serialized.values())
                or config.get("nonexpert_payload_bytes") != nonexpert
                or config.get("full_model_payload_bytes") != nonexpert + expert_payload
                or serialized["expert_serialized_bytes"] < expert_payload
                or serialized["nonexpert_serialized_weight_files_bytes"] < nonexpert
                or serialized["full_model_weight_files_bytes"] != serialized["expert_serialized_bytes"] + serialized["nonexpert_serialized_weight_files_bytes"]):
            raise ValueError("allocation measured serialized or nonexpert byte counts do not match")
        serialized_controls.append(serialized)
    if serialized_controls[0]["nonexpert_serialized_weight_files_bytes"] != serialized_controls[1]["nonexpert_serialized_weight_files_bytes"]:
        raise ValueError("allocation selected and uniform nonexpert serialized bytes differ")
    return {"report_sha256": hashlib.sha256(raw).hexdigest(), "layer_modes": modes,
            "expert_budget_bytes": budget, "selected_expert_payload_bytes": expert,
            "full_model_payload_bytes": total, "code_indices_sha256": code_hash,
            "nonexpert_content_sha256": nonexpert_hash, "d8_unit_budget": ADAPTIVE_D8_UNIT_BUDGET,
            "selected_d8_units": units, "nano_arithmetic_estimate": estimate, **serialized_controls[0]}


def verify_allocation_refit(receipt, model, originals, compacts, nonexperts, snapshot):
    banks = hybrid_banks(compacts)
    expert_bytes = unique_storage_nbytes(tensor for codec in banks for tensor in vector._codec_tensors(codec))
    payload = previous.complete_payload(model, originals, compacts, nonexperts["weight_storage_bytes"], expert_bytes)
    code_hash = code_index_sha256(compacts)
    if (expert_bytes != sum(codec.nbytes for codec in banks)
            or expert_bytes != receipt["selected_expert_payload_bytes"] or payload != receipt["full_model_payload_bytes"]
            or code_hash != receipt["code_indices_sha256"] or snapshot[1] != receipt["nonexpert_content_sha256"]):
        raise RuntimeError("re-fitted adaptive initial payload or code/nonexpert digest differs from allocation receipt")
    return {"expert_payload_bytes": expert_bytes, "full_model_payload_bytes": payload,
            "code_indices_sha256": code_hash, "nonexpert_content_sha256": snapshot[1], "matched_receipt": True,
            "scope": "refitted resident bytes, fixed code indices and nonexpert content; full expert tensor equality not established"}


def verify_allocation_serialization(receipt, expert, nonexpert_serialized):
    actual = {"expert_serialized_bytes": expert["expert_serialized_bytes"],
              "nonexpert_serialized_weight_files_bytes": nonexpert_serialized,
              "full_model_weight_files_bytes": expert["expert_serialized_bytes"] + nonexpert_serialized}
    if any(value != receipt.get(key) for key, value in actual.items()):
        raise RuntimeError("re-fitted adaptive initial serialized bytes differ from allocation receipt")
    return {**actual, "matched_serialized_bytes": True}


def initial_mode_settings(initial, allocation=None):
    if initial == "adaptive":
        if allocation is None:
            raise ValueError("adaptive initialization requires an explicit allocation receipt")
        return {"kind": "adaptive_oriented_hybrid", "layer_modes": allocation["layer_modes"],
                "mode_settings": {mode: oriented.mode_settings(mode) for mode in dict.fromkeys(allocation["layer_modes"])}}
    if initial in ALL_ORIENTED_INITIAL_MODES:
        return oriented.mode_settings(ALL_ORIENTED_INITIAL_MODES[initial])
    return feedback.mode_settings(LEGACY_INITIAL_MODES[initial])


def optimizer_groups(model, trainables):
    """Require optimizer groups to partition exactly the registered trainable masters."""
    categorized = {name: [] for name in LEARNING_RATES}
    for codec in hybrid_banks(trainables):
        if not isinstance(codec, TrainableQuantizedCorrection):
            raise TypeError("optimizer needs trainable hybrid codecs")
        categorized["centroid"].append(codec.base.codebook_master)
        categorized["log_scale"].append(codec.base.log_scale_delta)
        categorized["factor"].extend(codec.correction.parameters())
    params = [parameter for group in categorized.values() for parameter in group]
    if any(not isinstance(parameter, torch.nn.Parameter) or not parameter.requires_grad or parameter.dtype != torch.float32
           for parameter in params):
        raise ValueError("optimizer must receive every trainable FP32 hybrid master")
    ids = {id(parameter) for parameter in params}
    actual = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if not ids or len(ids) != len(params) or ids != actual or any(not group for group in categorized.values()):
        raise ValueError("only distinct registered hybrid masters may be optimized")
    groups = [{"params": parameters, "lr": LEARNING_RATES[name], "name": name}
              for name, parameters in categorized.items()]
    frozen = [parameter for parameter in model.parameters() if id(parameter) not in ids]
    if any(parameter.grad is not None for parameter in frozen):
        raise RuntimeError("frozen parameter already has a gradient")
    return groups, frozen


def _resource_sample():
    rss, free = base.rss_bytes(), base.free_ram_bytes()
    if rss is None or free is None:
        raise RuntimeError("training resource measurements unavailable")
    if rss > TRAINING_RSS_LIMIT:
        raise RuntimeError("combined training RSS safety cap exceeded")
    if free < TRAINING_FREE_MIN:
        raise RuntimeError("free host RAM fell below 1 GiB during training")
    return rss, free


def check_cuda_resources(device):
    free, total = torch.cuda.mem_get_info(device)
    if free < CUDA_TRAINING_FREE_MIN:
        raise RuntimeError("CUDA hybrid QAT requires at least 6 GiB free GPU memory")
    return {"free_cuda_bytes": int(free), "total_cuda_bytes": int(total)}


def preflight_train_device(requested):
    if requested == "cpu":
        return torch.device("cpu"), {"device": "cpu"}
    if requested != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA training requires available CUDA-enabled PyTorch")
    device = torch.device("cuda", torch.cuda.current_device())
    resources = check_cuda_resources(device)
    return device, {"device": str(device), "cuda_name": torch.cuda.get_device_name(device), **resources}


def migrate_training_model(model, trainables, device, expected_digest):
    """Re-establish object identities after migration, preserving exact nonexpert content."""
    model.to(device)
    if any(tensor.device != device for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError("QAT device migration left a registered tensor on another device")
    snapshot = previous.nonexpert_snapshot(model, trainables)
    if snapshot[1] != expected_digest:
        raise RuntimeError("nonexpert weight content changed during QAT device migration")
    return snapshot


@dataclass(frozen=True)
class _TeacherTargetReceipt:
    shape: tuple[int, ...]
    tensor_bytes: int
    serialized_bytes: int
    content_sha256: str
    file_sha256: str


def _logit_digest(target: torch.Tensor) -> str:
    contiguous = target.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(contiguous.numpy()).cast("B")).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ordered_digest(digests) -> str:
    digest = hashlib.sha256()
    for value in digests:
        digest.update(bytes.fromhex(value))
    return digest.hexdigest()


class TeacherTargetSequence(Sequence[torch.Tensor]):
    """One verified FP32 update target per indexed read from a private temporary directory."""

    def __init__(self, directory: Path, receipts: Sequence[_TeacherTargetReceipt]):
        self._directory = directory
        self._receipts = tuple(receipts)

    def _path(self, index: int) -> Path:
        return self._directory / f"target-{index:04d}.safetensors"

    def __len__(self) -> int:
        return len(self._receipts)

    def __getitem__(self, index: int) -> torch.Tensor:
        if type(index) is not int:
            raise TypeError("teacher target access requires one integer index")
        index = index + len(self) if index < 0 else index
        if not 0 <= index < len(self):
            raise IndexError("teacher target index outside fixed train windows")
        receipt = self._receipts[index]
        path = self._path(index)
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != receipt.serialized_bytes
                or _file_digest(path) != receipt.file_sha256):
            raise RuntimeError("teacher target file size or SHA256 mismatch")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {"logits"}:
                raise RuntimeError("invalid teacher target tensor layout")
            metadata = handle.get_slice("logits")
            if tuple(metadata.get_shape()) != receipt.shape or metadata.get_dtype() != "F32":
                raise RuntimeError("teacher target shape or dtype mismatch")
            # Own the current target's storage so no mmap prevents deleting the
            # temporary safetensors file after the training run on Windows.
            target = handle.get_tensor("logits").clone()
        if (target.dtype != torch.float32 or tuple(target.shape) != receipt.shape
                or target.numel() * target.element_size() != receipt.tensor_bytes
                or not torch.isfinite(target).all().item() or _logit_digest(target) != receipt.content_sha256):
            raise RuntimeError("teacher target content, shape, dtype or finite-value verification failed")
        return target

    def metadata(self) -> dict:
        return {"streamed": True, "storage_format": "temporary per-window FP32 safetensors",
                "target_count": len(self), "logical_target_bytes": sum(item.tensor_bytes for item in self._receipts),
                "cached_file_bytes": sum(item.serialized_bytes for item in self._receipts),
                "ordered_target_content_sha256": _ordered_digest(item.content_sha256 for item in self._receipts),
                "ordered_cached_file_sha256": _ordered_digest(item.file_sha256 for item in self._receipts),
                "verify_each_read": "file SHA256/size, exact tensor SHA256, shape, FP32 dtype and finiteness",
                "training_target_file_io_included_in_timing": True}


@contextmanager
def stream_teacher_updates(model, updates, *, parent_directory=None):
    """Capture the original teacher's update targets individually and clean all files on exit."""
    with tempfile.TemporaryDirectory(prefix="tensorforge-qat-teacher-", dir=parent_directory) as temp:
        directory = Path(temp)
        receipts = []
        vocab = None
        for index, ids in enumerate(updates):
            _resource_sample()
            target = healing.teacher_logits(model, [ids])[0].detach().cpu().contiguous()
            if (target.dtype != torch.float32 or target.ndim != 3 or tuple(target.shape[:2]) != tuple(ids.shape)
                    or target.shape[-1] <= 0 or not torch.isfinite(target).all().item()):
                raise ValueError("original teacher must produce finite FP32 update logits with the fixed input shape")
            if vocab is not None and vocab != target.shape[-1]:
                raise ValueError("teacher target vocabulary width changed")
            vocab = target.shape[-1]
            path = directory / f"target-{index:04d}.safetensors"
            tensor_bytes = target.numel() * target.element_size()
            content_digest = _logit_digest(target)
            save_file({"logits": target}, str(path))
            serialized = path.stat().st_size
            if serialized < tensor_bytes:
                raise RuntimeError("teacher target serialization size mismatch")
            receipts.append(_TeacherTargetReceipt(tuple(target.shape), tensor_bytes, serialized,
                                                   content_digest, _file_digest(path)))
            del target
        yield TeacherTargetSequence(directory, receipts)


def resident_teacher_metadata(teacher) -> dict:
    return {"streamed": False, "storage_format": "resident FP32 tensors", "target_count": len(teacher),
            "logical_target_bytes": sum(target.numel() * target.element_size() for target in teacher),
            "cached_file_bytes": 0, "ordered_target_content_sha256": _ordered_digest(_logit_digest(target) for target in teacher),
            "training_target_file_io_included_in_timing": False}


def train_fixed(model, trainables, updates, teacher, *, expected_steps=TRAIN_STEPS,
                probe_count=PROBE_COUNT, progress=None, device="cpu"):
    """One fixed pass on train windows; probe traces never select model checkpoints."""
    if (type(expected_steps) is not int or expected_steps <= 0 or len(updates) != expected_steps
            or len(updates) != len(teacher) or not 1 <= probe_count <= len(updates)):
        raise ValueError("invalid fixed train window schedule")
    device = torch.device(device)
    groups, frozen = optimizer_groups(model, trainables)
    params = [parameter for group in groups for parameter in group["params"]]
    if any(parameter.device != device for parameter in (*params, *frozen)):
        raise RuntimeError("hybrid optimizer parameters do not share the selected training device")
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_initial = {"allocated_bytes": torch.cuda.memory_allocated(device),
                        "reserved_bytes": torch.cuda.memory_reserved(device)}
        min_cuda_free = int(torch.cuda.mem_get_info(device)[0])
    parameter_ids = {id(parameter) for parameter in params}
    trained = set()
    model.eval()
    optimizer = torch.optim.Adam(groups)
    def objective(index):
        ids = updates[index].to(device)
        target = teacher[index].detach().to(device)
        loss = healing.distillation_loss(model(input_ids=ids, use_cache=False).logits, target)
        if not torch.isfinite(loss).item():
            raise RuntimeError("nonfinite hybrid distillation loss")
        return loss

    def probe():
        with torch.no_grad():
            return sum(float(objective(index)) for index in range(probe_count)) / probe_count

    rss, free = _resource_sample()
    peak_rss, min_free = rss, free
    initial_probe = probe()
    rss, free = _resource_sample()
    peak_rss, min_free = max(peak_rss, rss), min(min_free, free)
    trace = []
    update_seconds = 0.0
    for index in range(expected_steps):
        if is_cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(index)
        loss.backward()
        if any(parameter.grad is not None for parameter in frozen):
            raise RuntimeError("frozen model parameter received a gradient")
        observed = set()
        for parameter in params:
            if parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all().item():
                    raise RuntimeError("nonfinite hybrid master gradient")
                observed.add(id(parameter))
        if not observed or not observed.issubset(parameter_ids):
            raise RuntimeError("invalid hybrid gradient routing")
        trained.update(observed)
        optimizer.step()
        if any(not torch.isfinite(parameter).all().item() for parameter in params):
            raise RuntimeError("nonfinite hybrid master after optimizer step")
        if is_cuda:
            torch.cuda.synchronize(device)
        update_seconds += time.perf_counter() - started
        trace.append({"step": index + 1, "train_window": index, "kl_before_update": float(loss.detach())})
        rss, free = _resource_sample()
        peak_rss, min_free = max(peak_rss, rss), min(min_free, free)
        if is_cuda:
            min_cuda_free = min(min_cuda_free, int(torch.cuda.mem_get_info(device)[0]))
        if progress is not None and ((index + 1) % 16 == 0 or index + 1 == expected_steps):
            checkpoint = {"steps_completed": index + 1, "step_trace": list(trace), "initial_train_probe_kl": initial_probe,
                          "update_seconds": update_seconds, "sampled_max_training_rss_bytes": peak_rss,
                          "sampled_min_free_ram_bytes": min_free, "train_device": str(device)}
            if is_cuda:
                checkpoint["cuda_memory"] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                             "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                                             "sampled_min_free_bytes": min_cuda_free}
            progress(checkpoint)
    optimizer.zero_grad(set_to_none=True)
    final_probe = probe()
    rss, free = _resource_sample()
    peak_rss, min_free = max(peak_rss, rss), min(min_free, free)
    result_groups = {
        group["name"]: {"learning_rate": group["lr"], "parameter_count": sum(p.numel() for p in group["params"]),
                        "parameter_bytes": sum(p.numel() * p.element_size() for p in group["params"]),
                        "tensor_count": len(group["params"]),
                        "tensors_receiving_gradients": sum(id(p) in trained for p in group["params"])}
        for group in groups
    }
    if any(not item["tensors_receiving_gradients"] for item in result_groups.values()):
        raise RuntimeError("one or more optimizer groups received no gradient")
    result = {"steps_completed": expected_steps, "step_trace": trace, "update_seconds": update_seconds,
            "train_device": str(device),
            "initial_train_probe_kl": initial_probe, "final_train_probe_kl": final_probe,
            "train_probe_window_indices": list(range(probe_count)),
            "train_probe_note": "fixed in-sample train update windows, no validation or selection",
            "sampled_max_training_rss_bytes": peak_rss, "sampled_min_free_ram_bytes": min_free,
            "trainable_parameter_count": sum(parameter.numel() for parameter in params),
            "trainable_parameter_bytes": sum(parameter.numel() * parameter.element_size() for parameter in params),
            "trainable_tensor_count": len(params), "tensors_receiving_gradients": len(trained),
            "optimizer_groups": result_groups, "frozen_parameters_received_no_gradient": True}
    if is_cuda:
        torch.cuda.synchronize(device)
        result["cuda_memory"] = {"initial": cuda_initial, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                                 "sampled_min_free_bytes": min(min_cuda_free, int(torch.cuda.mem_get_info(device)[0]))}
    return result


def verify_logits(left, right, label):
    if left.shape != right.shape or not torch.isfinite(left).all().item() or not torch.isfinite(right).all().item():
        raise RuntimeError(f"nonfinite or mismatched {label} logits")
    maximum = float((left - right).abs().max())
    if maximum > LOGIT_TOLERANCE:
        raise RuntimeError(f"{label} logits differ by {maximum} beyond {LOGIT_TOLERANCE}")
    return {"max_abs_logit_difference": maximum, "tolerance": LOGIT_TOLERANCE, "passed": True,
            "probe_split": "train", "probe_update_window_index": 0}


def _record_failure(report, phase, exc):
    report["failures"].append(f"{phase}: {type(exc).__name__}")
    print(f"{phase}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def run(args):
    with ExitStack() as teacher_storage:
        return _run(args, teacher_storage)


def _run(args, teacher_storage):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1701)
    orientation_study = args.initial in ORIENTATION_STUDIES
    train_steps = getattr(args, "train_steps", TRAIN_STEPS)
    allocation_path = getattr(args, "allocation_report", None)
    if (args.initial == "adaptive") != (allocation_path is not None):
        raise ValueError("only adaptive initialization requires an explicit allocation report")
    allocation = load_allocation_report(allocation_path) if allocation_path is not None else None
    free = previous.check_resources()
    train_device, train_device_preflight = preflight_train_device(args.train_device)
    if shutil.disk_usage(ROOT).free < 2 * 2**30:
        raise RuntimeError("at least 2 GiB free project disk required")
    snapshot = activation._snapshot_path(args.model_cache)
    base.verify_snapshot(str(snapshot), str(args.model_cache))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    calibration, updates, validation, update_metadata, evaluation = load_corpus(
        tokenizer, args.cache_dir, train_steps=train_steps, orientation_study=orientation_study,
    )
    verify_corpus_hashes(calibration, update_metadata, evaluation, train_steps=train_steps, orientation_study=orientation_study)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float32).to("cpu").eval()
    model.requires_grad_(False)
    if issues := base.validate_config(model.config):
        raise ValueError(f"pinned model config mismatch: {issues}")
    slots = [base.get_moe(layer) for layer in model.model.layers]
    originals = [slot.experts for slot in slots]
    if orientation_study:
        layer_modes = allocation["layer_modes"] if allocation is not None else [ALL_ORIENTED_INITIAL_MODES[args.initial]] * len(originals)
        if len(layer_modes) != len(originals):
            raise RuntimeError("initial oriented plan does not match the loaded layer count")
    original_nonexperts = full.nonexpert_accounting(model, originals)
    original_serialized = full.serialize_nonexperts(model, originals)
    original_snapshot = previous.nonexpert_snapshot(model, originals)
    raw_experts = vector.raw_expert_accounting(originals)
    original_full_payload = previous.complete_payload(model, originals, None, original_nonexperts["weight_storage_bytes"],
                                                      raw_experts["expert_payload_bytes_independent"])
    prompt, equivalence_probe = validation[0][:, :32], updates[0]
    teacher_validation = healing.teacher_logits(model, validation)
    started = time.perf_counter()
    if args.stream_teacher:
        teacher_updates = teacher_storage.enter_context(stream_teacher_updates(model, updates))
        teacher_metadata = teacher_updates.metadata()
    else:
        teacher_updates = healing.teacher_logits(model, updates)
        teacher_metadata = resident_teacher_metadata(teacher_updates)
    teacher_metadata["capture_seconds"] = time.perf_counter() - started
    teacher_metadata["validation_teacher_resident"] = True
    report = {
        "schema": 1, "scope": "exploratory fixed-byte hybrid QAT recovery on new official validation offsets",
        "model": {"id": base.MODEL_ID, "revision": base.PINNED_REVISION},
        "dataset": {"id": wiki.DATASET_ID, "revision": wiki.DATASET_REVISION, "config": wiki.DATASET_CONFIG,
                    "artifacts": {name: wiki.ARTIFACTS[name].sha256 for name in ("train", "validation")}},
        "data": {"calibration": {"split": "train", **calibration.metadata()}, "updates": update_metadata,
                 "evaluation": evaluation, "position_definition": "partition index and token offset within its own stream"},
        "settings": {"selected_initial": args.initial, "initial_mode": initial_mode_settings(args.initial, allocation),
                     "teacher": "original FP32 before packing nonexperts", "train_steps": train_steps,
                     "stream_teacher": args.stream_teacher,
                     "optimizer": "Adam", "learning_rates": LEARNING_RATES, "calibration_cap": wiki.CAP,
                     "reservoir_seed": 1701, "threads": THREADS, "warmup": WARMUP, "repeats": REPEATS,
                     "timing_prompt_tokens": prompt.numel(), "training_rss_cap_bytes": TRAINING_RSS_LIMIT,
                     "training_min_free_ram_bytes": TRAINING_FREE_MIN, "train_device": str(train_device),
                     "cuda_training_min_free_bytes": CUDA_TRAINING_FREE_MIN},
        "environment": {"device": "cpu", "dtype": "float32", "torch": torch.__version__, "free_ram_at_start_bytes": free,
                        "training_device_preflight": train_device_preflight},
        "original_nonexperts": {**original_nonexperts, "serialized_weight_files_bytes": original_serialized,
                                "content_sha256": original_snapshot[1]},
        "teacher_update_storage": teacher_metadata,
        "raw_experts": raw_experts, "original_full_model_payload_bytes": original_full_payload,
        "original_full_model_weight_files_bytes": original_serialized + raw_experts["expert_serialized_bytes"],
        "configs": {}, "failures": [],
        "limitations": [
            "Fixed train-only schedule and new official validation offsets (1798,1926); no test data access in this study.",
            "Train probe windows are in-sample; only the initial and final ordinary packed hybrid are evaluated on validation.",
            "All compressed variants share the same packed nonexpert objects/content; only FP32 centroid, log-scale and factor masters train.",
            "Resident and serialized weight accounting excludes optimizer state, runtime buffers and a model manifest.",
            "Sampled RSS includes original experts, teacher and trainable masters/optimizer, not compact deployment peak.",
            "Speed is eager CPU reference with true four cached decode steps excluding initial prefill, no fused-kernel inference claim.",
        ],
    }
    if orientation_study:
        report["scope"] = "exploratory fixed-byte mixed-orientation hybrid QAT recovery on new official validation offsets"
        report["settings"]["orientation_study"] = True
        report["settings"]["selected_layer_modes"] = layer_modes
        report["limitations"][0] = "Fixed train-only schedule and new official validation offsets (2312,2440); no test data access in this study."
        if allocation is not None:
            report["allocation_receipt"] = allocation
    if args.initial in EXTREME_INITIAL_MODES:
        report["scope"] = "exploratory fixed-byte low-rate mixed-orientation hybrid QAT recovery"
        report["limitations"][0] = "Fixed train-only schedule and previously measured orientation-validation offsets (2312,2440); no official test access."

    def swap(modules):
        for slot, module in zip(slots, modules, strict=True):
            slot.experts = module
        model.eval()

    def measure(name, compacts, nonexperts, serialized, weight_snapshot, fit_seconds):
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        if compacts is None or name == "identity_custom":
            expert = {key: value for key, value in raw_experts.items() if key != "original_elements"}
        else:
            expert = vector.encoded_accounting(compacts, raw_experts["original_elements"])
        payload = previous.complete_payload(model, originals, compacts, nonexperts["weight_storage_bytes"],
                                            expert["expert_payload_bytes_independent"])
        if allocation is not None and name == "hybrid_initial":
            report["adaptive_refit_verification"].update(verify_allocation_serialization(allocation, expert, serialized))
        quality = base.compute_quality(teacher_validation, teacher_validation, validation) if name == "fp32" else wiki.stream_quality(
            model, teacher_validation, validation, identity=name == "identity_custom")
        previous.validate_quality(name, quality)
        timing = activation.measure_speed(model, prompt, WARMUP, REPEATS)
        if issues := vector.timing_issues(timing, REPEATS):
            for issue in issues:
                print(f"{name} timing: {issue}", file=sys.stderr, flush=True)
                timing[issue.split(":", 1)[0]] = {"error": "timing failed; details in terminal"}
            report["failures"].append(f"{name}: timing validation failed")
        previous.verify_nonexperts(model, originals, nonexperts, weight_snapshot)
        entry = {
            **expert, "nonexpert_payload_bytes": nonexperts["weight_storage_bytes"],
            "nonexpert_serialized_weight_files_bytes": serialized, "nonexpert_content_sha256": weight_snapshot[1],
            "full_model_payload_bytes": payload, "full_model_weight_files_bytes": serialized + expert["expert_serialized_bytes"],
            "compression_ratio_vs_fp32_full_model": original_full_payload / payload,
            "expert_fit_seconds": fit_seconds, "combined_rss_sample_bytes": base.rss_bytes(),
            "quality_vs_fp32_teacher": quality, "timing": timing,
        }
        report["configs"][name] = entry
        activation._write_report(args.out, report)
        print(name, "PPL", quality["perplexity"], "full payload bytes", payload, flush=True)
        return entry

    try:
        rss, available = _resource_sample()
        report["pretraining_resource_samples"] = {"after_teacher_logits": {"rss_bytes": rss, "free_ram_bytes": available}}
        measure("fp32", None, original_nonexperts, original_serialized, original_snapshot, 0.0)
        started = time.perf_counter()
        identity = [previous.build_variant("identity_custom", original) for original in originals]
        fit_seconds = time.perf_counter() - started
        swap(identity)
        measure("identity_custom", identity, original_nonexperts, original_serialized, original_snapshot, fit_seconds)
        swap(originals)
        del identity
        gc.collect()
        started = time.perf_counter()
        report["nonexpert_policy"] = full.pack_nonexperts(model)
        report["nonexpert_pack_seconds"] = time.perf_counter() - started
        if any(slot.experts is not original for slot, original in zip(slots, originals, strict=True)):
            raise RuntimeError("nonexpert policy replaced an expert module")
        packed_nonexperts = full.nonexpert_accounting(model, originals)
        packed_serialized = full.serialize_nonexperts(model, originals)
        packed_snapshot = previous.nonexpert_snapshot(model, originals)
        if allocation is not None and packed_snapshot[1] != allocation["nonexpert_content_sha256"]:
            raise RuntimeError("packed nonexpert digest differs from adaptive allocation receipt")
        report["fixed_nonexperts"] = {**packed_nonexperts, "serialized_weight_files_bytes": packed_serialized,
                                      "content_sha256": packed_snapshot[1]}
        started = time.perf_counter()
        int4 = [previous.build_variant("full_int4", original) for original in originals]
        fit_seconds = time.perf_counter() - started
        swap(int4)
        measure("full_int4", int4, packed_nonexperts, packed_serialized, packed_snapshot, fit_seconds)
        swap(originals)
        del int4
        gc.collect()
        started = time.perf_counter()
        captures = activation.capture_model(model.model, originals, calibration.windows, cap=wiki.CAP, seed=1701)
        report["calibration_coverage"] = activation.coverage_summary(captures, wiki.CAP)
        report["calibration_coverage"].update(capture_seconds=time.perf_counter() - started,
                                              forward_scope="packed nonexpert transformer backbone, no output head",
                                              nonexpert_content_sha256=packed_snapshot[1])
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        initial = []
        diagnostics_records = []
        layout_records = []
        fit_seconds = 0.0
        for layer, (original, capture) in enumerate(zip(originals, captures, strict=True)):
            def checkpoint_bank(record, index=layer):
                diagnostics_records.append({"layer": index, **record})
                report["initial_feedback_diagnostics"] = feedback.summarize_banks(diagnostics_records, 2 * len(originals))
                activation._write_report(args.out, report)
                print("initial fit layer", index, record["projection"], "seconds", round(record["fit_seconds"], 2), flush=True)

            started = time.perf_counter()
            if orientation_study:
                selected_mode = layer_modes[layer]
                compact, layout = oriented.build_variant(selected_mode, original, capture)
                fit_seconds += time.perf_counter() - started
                layout_records.extend({"layer": layer, "selected_mode": selected_mode, **record} for record in layout)
                report["initial_oriented_layout"] = oriented.summarize_layouts(layout_records, 2 * len(originals))
                activation._write_report(args.out, report)
                print("initial oriented fit layer", layer, selected_mode, flush=True)
            else:
                compact, diagnostics = feedback.build_variant(LEGACY_INITIAL_MODES[args.initial], original, capture, on_bank=checkpoint_bank)
                fit_seconds += (sum(record["fit_seconds"] for record in diagnostics)
                                if diagnostics else time.perf_counter() - started)
            initial.append(compact)
        del captures
        gc.collect()
        if orientation_study:
            if not report["initial_oriented_layout"]["complete"]:
                raise RuntimeError("oriented initial layout is missing projection records")
            if allocation is not None:
                report["adaptive_refit_verification"] = verify_allocation_refit(
                    allocation, model, originals, initial, packed_nonexperts, packed_snapshot,
                )
            activation._write_report(args.out, report)
        swap(initial)
        initial_entry = measure("hybrid_initial", initial, packed_nonexperts, packed_serialized, packed_snapshot, fit_seconds)
        initial_logits = healing.teacher_logits(model, [equivalence_probe])[0]
        trainables = build_trainable(initial)
        swap(trainables)
        rss, available = _resource_sample()
        report["pretraining_resource_samples"]["after_trainable_attachment"] = {"rss_bytes": rss, "free_ram_bytes": available}
        if previous.nonexpert_snapshot(model, trainables) != packed_snapshot:
            raise RuntimeError("nonexpert weight objects/content changed in QAT model")
        initial_fake = healing.teacher_logits(model, [equivalence_probe])[0]
        report["initial_fake_equivalence"] = verify_logits(initial_logits, initial_fake, "initial actual vs fake")
        initial_export = export_trainable(trainables)
        report["initial_export_geometry"] = verify_fixed_format(initial, initial_export)
        report["initial_scale_index_payload"] = scale_index_payload(initial_export)
        swap(initial_export)
        previous.verify_nonexperts(model, originals, packed_nonexperts, packed_snapshot)
        exported_logits = healing.teacher_logits(model, [equivalence_probe])[0]
        report["initial_export_equivalence"] = verify_logits(initial_logits, exported_logits, "initial actual vs export")
        del initial_export, initial_logits, initial_fake, exported_logits
        swap(trainables)
        gc.collect()
        activation._write_report(args.out, report)

        def progress(update):
            report["training_progress"] = {
                **update, "teacher_target_file_io_included_in_update_seconds": args.stream_teacher,
            }
            activation._write_report(args.out, report)
            print("hybrid training step", update["steps_completed"], "KL", update["step_trace"][-1]["kl_before_update"], flush=True)

        training_snapshot = packed_snapshot
        cuda_attached = False
        try:
            if train_device.type == "cuda":
                report["training_device_migration"] = {"pre_move_cuda_resources": check_cuda_resources(train_device),
                                                        "cpu_initial_nonexpert_sha256": packed_snapshot[1]}
                cuda_attached = True
                training_snapshot = migrate_training_model(model, trainables, train_device, packed_snapshot[1])
                report["training_device_migration"]["cuda_nonexpert_sha256"] = training_snapshot[1]
                activation._write_report(args.out, report)
            started = time.perf_counter()
            report["training"] = train_fixed(model, trainables, updates, teacher_updates, expected_steps=train_steps,
                                             progress=progress, device=train_device)
            report["training"]["including_fixed_train_probes_seconds"] = time.perf_counter() - started
            report["training"]["teacher_target_file_io_included_in_update_and_probe_seconds"] = args.stream_teacher
            if previous.nonexpert_snapshot(model, trainables) != training_snapshot or any(
                    parameter.grad is not None for original in originals for parameter in original.parameters()):
                raise RuntimeError("frozen nonexpert/original expert parameters changed during QAT")
        finally:
            if cuda_attached:
                packed_snapshot = migrate_training_model(model, trainables, torch.device("cpu"), packed_snapshot[1])
                report["training_device_migration"]["cpu_returned_nonexpert_sha256"] = packed_snapshot[1]
                torch.cuda.synchronize(train_device)
                torch.cuda.empty_cache()
                activation._write_report(args.out, report)
        fake_final = healing.teacher_logits(model, [equivalence_probe])[0]
        healed_export = export_trainable(trainables)
        report["final_export_geometry"] = verify_fixed_format(initial, healed_export)
        report["final_scale_index_payload"] = scale_index_payload(healed_export)
        swap(healed_export)
        del trainables, initial, teacher_updates
        teacher_storage.close()
        gc.collect()
        final_logits = healing.teacher_logits(model, [equivalence_probe])[0]
        report["final_export_equivalence"] = verify_logits(fake_final, final_logits, "final fake vs export")
        activation._write_report(args.out, report)
        final_entry = measure("hybrid_healed_export", healed_export, packed_nonexperts, packed_serialized, packed_snapshot,
                              report["training"]["update_seconds"])
        report["same_deployment_bytes"] = verify_size_parity(initial_entry, final_entry)
        initial_quality, final_quality = initial_entry["quality_vs_fp32_teacher"], final_entry["quality_vs_fp32_teacher"]
        report["healed_minus_initial_quality"] = {key: final_quality[key] - initial_quality[key] for key in
                                                  ("nll", "perplexity", "kl_teacher_mean", "top1_teacher_agreement")}
    except Exception as exc:
        _record_failure(report, "hybrid healing", exc)
    finally:
        swap(originals)
        activation._write_report(args.out, report)
    print(json.dumps({"out": args.out.name, "failures": report["failures"]}), flush=True)
    return 1 if report["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", choices=tuple(INITIAL_MODES), default="feedback-r0")
    parser.add_argument("--train-steps", type=int, choices=(TRAIN_STEPS, EXTENDED_TRAIN_STEPS), default=TRAIN_STEPS,
                        help="fixed 128 or 256 distinct train windows; 256 requires an orientation/adaptive study")
    parser.add_argument("--allocation-report", type=Path, help="completed pinned allocation receipt for --initial adaptive")
    parser.add_argument("--train-device", choices=("cpu", "cuda"), default="cpu",
                        help="optional CUDA optimizer updates only; all fits and validation stay on CPU")
    parser.add_argument("--stream-teacher", action="store_true", help="temporarily cache each original FP32 update target to disk")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/wikitext")
    parser.add_argument("--model-cache", type=Path, default=ROOT / ".cache/huggingface")
    parser.add_argument("--out", type=Path, default=ROOT / "results/benchmark_hybrid_healing_cpu.json")
    args = parser.parse_args(argv)
    if args.train_steps != TRAIN_STEPS and args.initial not in ORIENTATION_STUDIES:
        parser.error("--train-steps 256 requires an oriented or adaptive initial codec")
    if (args.initial == "adaptive") != (args.allocation_report is not None):
        parser.error("--allocation-report is required only with --initial adaptive")
    if args.allocation_report is not None and not args.allocation_report.is_file():
        parser.error("--allocation-report must be an existing JSON file")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out.suffix != ".json" or args.out.exists():
        parser.error("--out must be a new JSON path inside project results")
    try:
        return run(args)
    except Exception as exc:
        print(f"Hybrid healing benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
