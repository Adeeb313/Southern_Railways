"""Benchmark and numerical parity suite for OpenVINO FP32 vs PyTorch FP32 (OHE-MRI)."""

from __future__ import annotations

import csv
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov
import torch
import yaml
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_cpu_inference import latency_stats, preprocess_rgb_resized  # noqa: E402
from dataset import OHEStructuralDataset  # noqa: E402
from evaluate_structural import extract_peaks  # noqa: E402
from openvino_inference import OpenVINOPredictor, _sigmoid  # noqa: E402
from visualize_comparisons import load_verified_model  # noqa: E402
from visualize_predictions import resolve_image_path  # noqa: E402


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> Tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) on Windows."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return (
                round(pmc.WorkingSetSize / (1024 * 1024), 2),
                round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
            )
    except Exception:
        pass
    return 0.0, 0.0


def _torch_forward_head_ac(model: torch.nn.Module, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    hw = (x.shape[2], x.shape[3])
    with torch.inference_mode():
        f = model.encoder(x)
        seg_l = model.head_a(f, hw)
        cp_l = model.head_c(f, seg_l, hw)
    return seg_l.cpu().numpy(), cp_l.cpu().numpy()


def _torch_forward_all(model: torch.nn.Module, x: torch.Tensor) -> Dict[str, np.ndarray]:
    with torch.inference_mode():
        out = model(x)
    return {k: v.cpu().numpy() for k, v in out.items()}


def check_numerical_parity(
    base_model: torch.nn.Module,
    full_model: torch.nn.Module,
    val_rgb_list: List[np.ndarray],
    ov_root: Path,
    num_frames: int = 16,
) -> List[Dict[str, Any]]:
    """Compare PyTorch FP32 vs OpenVINO FP32 logits, heatmaps, and CP coordinates."""
    torch.set_num_threads(4)
    frames = val_rgb_list[:num_frames]
    results: List[Dict[str, Any]] = []

    cases = [
        ("baseline_head_ac", base_model, False, (480, 640), 1, "480x640_bs1"),
        ("baseline_head_ac", base_model, False, (384, 512), 2, "384x512_bs2"),
        ("full_multitask_head_ac", full_model, False, (480, 640), 1, "480x640_bs1"),
        ("full_multitask_head_ac", full_model, False, (384, 512), 2, "384x512_bs2"),
        ("full_multitask_all_heads", full_model, True, (480, 640), 1, "480x640_bs1"),
        ("full_multitask_all_heads", full_model, True, (384, 512), 2, "384x512_bs2"),
    ]

    for variant, pt_model, all_heads, hw, bs, tag in cases:
        xml_path = ov_root / variant / f"{variant}_{tag}_fp32.xml"
        ov_pred = OpenVINOPredictor(xml_path, device="CPU", num_threads=4, num_streams=1, performance_hint="LATENCY")

        seg_diffs: List[float] = []
        seg_mean_diffs: List[float] = []
        cp_logit_diffs: List[float] = []
        cp_prob_diffs: List[float] = []
        cp_prob_mean_diffs: List[float] = []
        coord_diffs: List[float] = []
        head_b_max_diffs: List[float] = []

        for i in range(0, len(frames), bs):
            batch_frames = frames[i : i + bs]
            if len(batch_frames) < bs:
                break
            batch_np = ov_pred.preprocess_frames(batch_frames, hw)
            x_pt = torch.from_numpy(batch_np)

            ov_out = ov_pred.infer_raw(batch_np)
            if all_heads:
                pt_out = _torch_forward_all(pt_model, x_pt)
                pt_seg = pt_out["seg_logits"]
                pt_cp = pt_out["contact_point_logits"]
                for k, v in pt_out.items():
                    if k not in ("seg_logits", "contact_point_logits"):
                        head_b_max_diffs.append(float(np.max(np.abs(v - ov_out[k]))))
            else:
                pt_seg, pt_cp = _torch_forward_head_ac(pt_model, x_pt)

            ov_seg = ov_out["seg_logits"]
            ov_cp = ov_out["contact_point_logits"]

            seg_diffs.append(float(np.max(np.abs(pt_seg - ov_seg))))
            seg_mean_diffs.append(float(np.mean(np.abs(pt_seg - ov_seg))))
            cp_logit_diffs.append(float(np.max(np.abs(pt_cp - ov_cp))))

            pt_prob = _sigmoid(pt_cp)
            ov_prob = _sigmoid(ov_cp)
            cp_prob_diffs.append(float(np.max(np.abs(pt_prob - ov_prob))))
            cp_prob_mean_diffs.append(float(np.mean(np.abs(pt_prob - ov_prob))))

            for b in range(bs):
                pt_peaks = extract_peaks(pt_prob[b, 0], threshold=0.30, min_dist=10)
                ov_peaks = extract_peaks(ov_prob[b, 0], threshold=0.30, min_dist=10)
                if pt_peaks and ov_peaks:
                    px1, py1, _ = pt_peaks[0]
                    px2, py2, _ = ov_peaks[0]
                else:
                    py1, px1 = np.unravel_index(np.argmax(pt_prob[b, 0]), pt_prob[b, 0].shape)
                    py2, px2 = np.unravel_index(np.argmax(ov_prob[b, 0]), ov_prob[b, 0].shape)
                coord_diffs.append(float(np.hypot(px1 - px2, py1 - py2)))

        rec: Dict[str, Any] = {
            "variant": variant,
            "shape_tag": tag,
            "frames_checked": len(coord_diffs),
            "max_abs_seg_logit_diff": round(float(np.max(seg_diffs)), 8),
            "mean_abs_seg_logit_diff": round(float(np.mean(seg_mean_diffs)), 8),
            "max_abs_cp_logit_diff": round(float(np.max(cp_logit_diffs)), 8),
            "max_abs_cp_prob_diff": round(float(np.max(cp_prob_diffs)), 8),
            "mean_abs_cp_prob_diff": round(float(np.mean(cp_prob_mean_diffs)), 8),
            "max_cp_coord_diff_px": round(float(np.max(coord_diffs)), 4),
            "mean_cp_coord_diff_px": round(float(np.mean(coord_diffs)), 4),
        }
        if head_b_max_diffs:
            rec["max_abs_head_b_diff"] = round(float(np.max(head_b_max_diffs)), 8)
        results.append(rec)
        print(
            f"[PARITY] {variant} ({tag}): max_seg={rec['max_abs_seg_logit_diff']:.2e}, "
            f"max_cp_prob={rec['max_abs_cp_prob_diff']:.2e}, max_coord_diff={rec['max_cp_coord_diff_px']} px",
            flush=True,
        )
    return results


def evaluate_ov_accuracy(
    xml_path: Path,
    val_ds: OHEStructuralDataset,
    val_rgb_list: List[np.ndarray],
    hw: Tuple[int, int],
    bs: int,
    variant_name: str,
) -> Dict[str, Any]:
    """Evaluate Seg IoU, Seg Dice, and Contact-Point L2 error across all 88 validation frames."""
    pred = OpenVINOPredictor(xml_path, device="CPU", num_threads=4, num_streams=1, performance_hint="LATENCY")
    ious, dices, cp_errs = [], [], []
    cp_det = cp_gt_cnt = 0

    n = len(val_ds)
    for start in range(0, n, bs):
        end = min(start + bs, n)
        batch_indices = list(range(start, end))
        batch_rgbs = [val_rgb_list[i] for i in batch_indices]
        if len(batch_rgbs) < bs:
            # Pad to static batch size
            pad_needed = bs - len(batch_rgbs)
            batch_rgbs = batch_rgbs + [batch_rgbs[-1]] * pad_needed

        tensors = []
        scales = []
        for rgb in batch_rgbs:
            chw, sx, sy = preprocess_rgb_resized(rgb, hw)
            tensors.append(chw)
            scales.append((sx, sy))
        batch_np = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
        out = pred.infer_raw(batch_np)
        seg_logits = out["seg_logits"]
        cp_logits = out["contact_point_logits"]

        for b_idx, ds_idx in enumerate(batch_indices):
            sample = val_ds[ds_idx]
            seg_gt = sample["seg_mask"].numpy()
            panto_valid = bool(sample["pantograph_valid"].item())
            cp_valid = bool(sample["contact_point_valid"].item())
            cp_gt_hm = sample["contact_point_heatmap"].numpy()
            sx, sy = scales[b_idx]

            seg_pred_small = np.argmax(seg_logits[b_idx], axis=0).astype(np.uint8)
            if hw != (480, 640):
                seg_pred = cv2.resize(seg_pred_small, (640, 480), interpolation=cv2.INTER_NEAREST)
            else:
                seg_pred = seg_pred_small

            frame_ious, frame_dices = [], []
            for cid in range(1, 17):
                if cid == 16 and not panto_valid:
                    continue
                gt_c = seg_gt == cid
                gt_a = int(gt_c.sum())
                if gt_a == 0:
                    continue
                p_c = seg_pred == cid
                inter = int(np.logical_and(p_c, gt_c).sum())
                union = int(np.logical_or(p_c, gt_c).sum())
                frame_ious.append(inter / max(1, union))
                frame_dices.append((2.0 * inter) / max(1, int(p_c.sum()) + gt_a))
            if frame_ious:
                ious.append(float(np.mean(frame_ious)))
                dices.append(float(np.mean(frame_dices)))

            cp_prob = _sigmoid(cp_logits[b_idx, 0])
            if cp_valid and cp_gt_hm.max() >= 0.9:
                cp_gt_cnt += 1
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                peaks = extract_peaks(cp_prob, threshold=0.30, min_dist=10)
                if peaks:
                    cp_det += 1
                    px, py, _ = peaks[0]
                    cp_errs.append(float(np.hypot(px * sx - gx, py * sy - gy)))
                else:
                    py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                    cp_errs.append(float(np.hypot(px * sx - gx, py * sy - gy)))

    rec = {
        "variant": variant_name,
        "resolution": f"{hw[0]}x{hw[1]}",
        "batch_size": bs,
        "frames_evaluated": n,
        "mean_frame_seg_iou": round(float(np.mean(ious)), 4),
        "mean_frame_seg_dice": round(float(np.mean(dices)), 4),
        "cp_mean_error_px": round(float(np.mean(cp_errs)), 2) if cp_errs else None,
        "cp_median_error_px": round(float(np.median(cp_errs)), 2) if cp_errs else None,
        "cp_detection_rate": round(cp_det / max(1, cp_gt_cnt), 4),
    }
    print(
        f"[ACC] {variant_name} ({hw[0]}x{hw[1]} bs={bs}): IoU={rec['mean_frame_seg_iou']}, "
        f"Dice={rec['mean_frame_seg_dice']}, CP_err={rec['cp_mean_error_px']} px, Det={rec['cp_detection_rate']}",
        flush=True,
    )
    return rec


def _bench_pytorch(
    model: torch.nn.Module,
    frames: List[np.ndarray],
    hw: Tuple[int, int],
    bs: int,
    variant_label: str,
    all_heads: bool = False,
    num_threads: int = 4,
) -> Dict[str, Any]:
    torch.set_num_threads(num_threads)
    batches = [frames[i : i + bs] for i in range(0, len(frames) - (len(frames) % bs), bs)]

    # Warmup
    t_w0 = time.perf_counter()
    x_w = torch.from_numpy(OpenVINOPredictor.preprocess_frames(batches[0], hw))
    if all_heads:
        _ = _torch_forward_all(model, x_w)
    else:
        _ = _torch_forward_head_ac(model, x_w)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    pre_ms, inf_ms, post_ms, tot_ms = [], [], [], []
    for batch in batches:
        t0 = time.perf_counter()
        batch_np = OpenVINOPredictor.preprocess_frames(batch, hw)
        x = torch.from_numpy(batch_np)
        t1 = time.perf_counter()
        if all_heads:
            out = _torch_forward_all(model, x)
            seg_l, cp_l = out["seg_logits"], out["contact_point_logits"]
        else:
            seg_l, cp_l = _torch_forward_head_ac(model, x)
        t2 = time.perf_counter()
        _ = OpenVINOPredictor.postprocess_batch(seg_l, cp_l, orig_hw=None, threshold=0.30, min_dist=10)
        t3 = time.perf_counter()

        pre_ms.append(((t1 - t0) * 1000.0) / bs)
        inf_ms.append(((t2 - t1) * 1000.0) / bs)
        post_ms.append(((t3 - t2) * 1000.0) / bs)
        tot_ms.append(((t3 - t0) * 1000.0) / bs)

    cur_rss, peak_rss = get_process_memory_mb()
    stats_tot = latency_stats(tot_ms)
    stats_inf = latency_stats(inf_ms)
    return {
        "runtime": "pytorch_fp32",
        "device": "CPU",
        "variant": variant_label,
        "resolution": f"{hw[0]}x{hw[1]}",
        "batch_size": bs,
        "threads": num_threads,
        "streams": 1,
        "hint": "default",
        "warmup_ms": round(warmup_ms, 2),
        "preproc_mean_ms": round(float(np.mean(pre_ms)), 2),
        "infer_mean_ms": stats_inf["mean_ms"],
        "infer_median_ms": stats_inf["median_ms"],
        "postproc_mean_ms": round(float(np.mean(post_ms)), 2),
        "total_mean_ms": stats_tot["mean_ms"],
        "total_median_ms": stats_tot["median_ms"],
        "total_p90_ms": stats_tot["p90_ms"],
        "total_p95_ms": stats_tot["p95_ms"],
        "fps": round(1000.0 / stats_tot["mean_ms"], 2),
        "rss_mb": cur_rss,
        "peak_rss_mb": peak_rss,
    }


def _bench_openvino(
    xml_path: Path,
    frames: List[np.ndarray],
    hw: Tuple[int, int],
    bs: int,
    variant_label: str,
    device: str,
    num_threads: int,
    num_streams: int,
    hint: str,
) -> Dict[str, Any]:
    pred = OpenVINOPredictor(
        xml_path=xml_path,
        device=device,
        num_threads=num_threads,
        num_streams=num_streams,
        performance_hint=hint,
        force_fp32=True,
    )
    batches = [frames[i : i + bs] for i in range(0, len(frames) - (len(frames) % bs), bs)]

    t_w0 = time.perf_counter()
    w_np = OpenVINOPredictor.preprocess_frames(batches[0], hw)
    _ = pred.infer_raw(w_np)
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    pre_ms, inf_ms, post_ms, tot_ms = [], [], [], []
    for batch in batches:
        t0 = time.perf_counter()
        batch_np = OpenVINOPredictor.preprocess_frames(batch, hw)
        t1 = time.perf_counter()
        out = pred.infer_raw(batch_np)
        t2 = time.perf_counter()
        _ = OpenVINOPredictor.postprocess_batch(
            out["seg_logits"], out["contact_point_logits"], orig_hw=None, threshold=0.30, min_dist=10
        )
        t3 = time.perf_counter()

        pre_ms.append(((t1 - t0) * 1000.0) / bs)
        inf_ms.append(((t2 - t1) * 1000.0) / bs)
        post_ms.append(((t3 - t2) * 1000.0) / bs)
        tot_ms.append(((t3 - t0) * 1000.0) / bs)

    cur_rss, peak_rss = get_process_memory_mb()
    stats_tot = latency_stats(tot_ms)
    stats_inf = latency_stats(inf_ms)
    return {
        "runtime": "openvino_fp32",
        "device": device,
        "variant": variant_label,
        "resolution": f"{hw[0]}x{hw[1]}",
        "batch_size": bs,
        "threads": num_threads if device == "CPU" else 0,
        "streams": num_streams if device == "CPU" else 0,
        "hint": hint,
        "warmup_ms": round(warmup_ms, 2),
        "preproc_mean_ms": round(float(np.mean(pre_ms)), 2),
        "infer_mean_ms": stats_inf["mean_ms"],
        "infer_median_ms": stats_inf["median_ms"],
        "postproc_mean_ms": round(float(np.mean(post_ms)), 2),
        "total_mean_ms": stats_tot["mean_ms"],
        "total_median_ms": stats_tot["median_ms"],
        "total_p90_ms": stats_tot["p90_ms"],
        "total_p95_ms": stats_tot["p95_ms"],
        "fps": round(1000.0 / stats_tot["mean_ms"], 2),
        "rss_mb": cur_rss,
        "peak_rss_mb": peak_rss,
    }


def probe_iris_xe_gpu(
    ov_root: Path,
    full_model: torch.nn.Module,
    bench_frames: List[np.ndarray],
) -> Dict[str, Any]:
    """Probe Intel Iris Xe GPU device, FP32 parity, and latency if compilation succeeds."""
    core = ov.Core()
    devices = core.available_devices
    info: Dict[str, Any] = {
        "available_devices": devices,
        "gpu_detected": "GPU" in devices,
        "gpu_full_name": None,
        "gpu_status": "not_available",
        "parity": None,
        "benchmarks": [],
    }
    if "GPU" not in devices:
        return info

    try:
        info["gpu_full_name"] = core.get_property("GPU", "FULL_DEVICE_NAME")
    except Exception as exc:
        info["gpu_full_name"] = f"error: {exc}"

    try:
        gpu_rows = []
        for hw, bs, tag in [((480, 640), 1, "480x640_bs1"), ((384, 512), 2, "384x512_bs2")]:
            xml_path = ov_root / "full_multitask_head_ac" / f"full_multitask_head_ac_{tag}_fp32.xml"
            row = _bench_openvino(
                xml_path=xml_path,
                frames=bench_frames,
                hw=hw,
                bs=bs,
                variant_label="full_multitask_head_ac",
                device="GPU",
                num_threads=0,
                num_streams=0,
                hint="LATENCY",
            )
            gpu_rows.append(row)
            print(
                f"[GPU BENCH] full_multitask_head_ac ({tag}): mean={row['total_mean_ms']} ms/frame ({row['fps']} FPS)",
                flush=True,
            )

        # Quick parity check on 4 frames for GPU 480x640_bs1
        xml_480 = ov_root / "full_multitask_head_ac" / "full_multitask_head_ac_480x640_bs1_fp32.xml"
        gpu_pred = OpenVINOPredictor(xml_480, device="GPU", performance_hint="LATENCY", force_fp32=True)
        seg_diffs, cp_prob_diffs = [], []
        for frame in bench_frames[:4]:
            b_np = OpenVINOPredictor.preprocess_frames([frame], (480, 640))
            ov_out = gpu_pred.infer_raw(b_np)
            pt_seg, pt_cp = _torch_forward_head_ac(full_model, torch.from_numpy(b_np))
            seg_diffs.append(float(np.max(np.abs(pt_seg - ov_out["seg_logits"]))))
            cp_prob_diffs.append(float(np.max(np.abs(_sigmoid(pt_cp) - _sigmoid(ov_out["contact_point_logits"])))))

        info["parity"] = {
            "frames_checked": 4,
            "max_abs_seg_logit_diff": round(float(np.max(seg_diffs)), 8),
            "max_abs_cp_prob_diff": round(float(np.max(cp_prob_diffs)), 8),
        }
        info["benchmarks"] = gpu_rows
        info["gpu_status"] = "ok"
    except Exception as exc:
        info["gpu_status"] = f"failed: {exc}"
        print(f"[GPU PROBE] failed: {exc}", flush=True)

    return info


def main() -> None:
    ov_models_root = PROJECT_ROOT / "06_models" / "ohe_structural" / "openvino"
    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "openvino"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "configs" / "ohe_structural_baseline.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(PROJECT_ROOT / "configs" / "ohe_structural_full.yaml", "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    base_model = load_verified_model(
        base_cfg, PROJECT_ROOT / "06_models" / "ohe_structural" / "baseline" / "best_checkpoint.pth"
    ).eval()
    full_model = load_verified_model(
        full_cfg, PROJECT_ROOT / "06_models" / "ohe_structural" / "full_multitask" / "best_checkpoint.pth"
    ).eval()

    val_ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / full_cfg["dataset"]["val_coco"],
        targets_dir=PROJECT_ROOT / full_cfg["dataset"]["targets_dir"],
    )
    val_rgb_list = [
        np.array(Image.open(resolve_image_path(im["file_name"], PROJECT_ROOT)).convert("RGB"))
        for im in val_ds.images
    ]
    bench_frames = val_rgb_list[:24]

    print("1/4 Checking numerical parity (PyTorch FP32 vs OpenVINO FP32)...", flush=True)
    parity_rows = check_numerical_parity(base_model, full_model, val_rgb_list, ov_models_root, num_frames=16)
    with open(out_dir / "openvino_parity_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "openvino_version": ov.get_version(),
                "torch_version": torch.__version__,
                "parity_results": parity_rows,
            },
            f,
            indent=2,
        )

    print("2/4 Running 88-frame validation accuracy check (OpenVINO FP32)...", flush=True)
    acc_rows = [
        evaluate_ov_accuracy(
            ov_models_root / "baseline_head_ac" / "baseline_head_ac_480x640_bs1_fp32.xml",
            val_ds,
            val_rgb_list,
            (480, 640),
            1,
            "baseline_head_ac",
        ),
        evaluate_ov_accuracy(
            ov_models_root / "baseline_head_ac" / "baseline_head_ac_384x512_bs2_fp32.xml",
            val_ds,
            val_rgb_list,
            (384, 512),
            2,
            "baseline_head_ac",
        ),
        evaluate_ov_accuracy(
            ov_models_root / "full_multitask_head_ac" / "full_multitask_head_ac_480x640_bs1_fp32.xml",
            val_ds,
            val_rgb_list,
            (480, 640),
            1,
            "full_multitask_head_ac",
        ),
        evaluate_ov_accuracy(
            ov_models_root / "full_multitask_head_ac" / "full_multitask_head_ac_384x512_bs2_fp32.xml",
            val_ds,
            val_rgb_list,
            (384, 512),
            2,
            "full_multitask_head_ac",
        ),
    ]
    with open(out_dir / "openvino_accuracy_report.json", "w", encoding="utf-8") as f:
        json.dump({"validation_frames": len(val_ds), "accuracy_results": acc_rows}, f, indent=2)

    print("3/4 Benchmarking PyTorch FP32 vs OpenVINO FP32 on CPU...", flush=True)
    bench_rows: List[Dict[str, Any]] = []

    # PyTorch reference benchmarks (4 threads)
    for hw, bs in [((480, 640), 1), ((384, 512), 2)]:
        bench_rows.append(_bench_pytorch(base_model, bench_frames, hw, bs, "baseline_head_ac", all_heads=False))
        bench_rows.append(_bench_pytorch(full_model, bench_frames, hw, bs, "full_multitask_head_ac", all_heads=False))
        bench_rows.append(_bench_pytorch(full_model, bench_frames, hw, bs, "full_multitask_all_heads", all_heads=True))

    # OpenVINO CPU benchmarks
    ov_variants = ["baseline_head_ac", "full_multitask_head_ac", "full_multitask_all_heads"]
    ov_thread_configs = [
        (4, 1, "LATENCY"),
        (4, 2, "THROUGHPUT"),
        (8, 1, "LATENCY"),
    ]
    for variant in ov_variants:
        for hw, bs, tag in [((480, 640), 1, "480x640_bs1"), ((384, 512), 2, "384x512_bs2")]:
            xml_path = ov_models_root / variant / f"{variant}_{tag}_fp32.xml"
            for threads, streams, hint in ov_thread_configs:
                row = _bench_openvino(
                    xml_path=xml_path,
                    frames=bench_frames,
                    hw=hw,
                    bs=bs,
                    variant_label=variant,
                    device="CPU",
                    num_threads=threads,
                    num_streams=streams,
                    hint=hint,
                )
                bench_rows.append(row)
                print(
                    f"[CPU BENCH] {row['runtime']} {variant} ({tag}) t={threads} s={streams} {hint}: "
                    f"mean={row['total_mean_ms']} ms/frame ({row['fps']} FPS)",
                    flush=True,
                )

    print("4/4 Probing Intel Iris Xe GPU...", flush=True)
    gpu_info = probe_iris_xe_gpu(ov_models_root, full_model, bench_frames)
    all_rows = bench_rows + gpu_info.get("benchmarks", [])

    # Save CSV
    csv_path = out_dir / "openvino_benchmark_summary.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    core = ov.Core()
    cpu_name = core.get_property("CPU", "FULL_DEVICE_NAME") if "CPU" in core.available_devices else "unknown"
    report = {
        "hardware": {
            "cpu_full_name": cpu_name,
            "openvino_version": ov.get_version(),
            "torch_version": torch.__version__,
            "available_devices": core.available_devices,
        },
        "bench_frames": len(bench_frames),
        "parity_results": parity_rows,
        "accuracy_results": acc_rows,
        "benchmarks": all_rows,
        "iris_xe_gpu": gpu_info,
    }
    report_path = out_dir / "openvino_benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] Saved reports to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
