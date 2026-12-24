"""
benchmark_cpu_inference.py
--------------------------
Comprehensive CPU inference benchmark and accuracy validation for the
OHE Structural Understanding models (Baseline & Full Multi-Task) on Intel CPU.

Measures:
  1. Component-level breakdown (decode, preprocess, encoder, Head A, Head B, Head C, postprocess, render/write)
  2. Configurations A-F across resolutions (480x640, 384x512, 320x426) and batch sizes (1, 2, 4)
  3. PyTorch CPU thread sweep (1, 2, 4, 6, 8 threads)
  4. Head A+C fast-path numerical equivalence vs full Head A+B+C forward
  5. 88-image validation accuracy (Seg IoU, Seg Dice, CP L2 error px, CP detection rate) across resolutions
  6. OpenVINO availability check (without unauthorized installation)

Saves CSV and JSON reports under `08_outputs/ohe_structural/performance_optimization/`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from dataset import IMAGENET_MEAN, IMAGENET_STD, OHEStructuralDataset  # noqa: E402
from evaluate_structural import extract_peaks  # noqa: E402
from visualize_comparisons import load_verified_model  # noqa: E402
from visualize_predictions import resolve_image_path  # noqa: E402

CONFIG_MATRIX: List[Tuple[str, Tuple[int, int], int]] = [
    ("A", (480, 640), 1),
    ("B", (384, 512), 1),
    ("C", (320, 426), 1),
    ("D", (384, 512), 2),
    ("E", (384, 512), 4),
    ("F", (480, 640), 2),
]


def preprocess_rgb_resized(rgb_u8: np.ndarray, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, float, float]:
    """Resizes RGB [480,640,3] to target_hw maintaining aspect ratio, returns CHW float32 + (sx, sy)."""
    oh, ow = rgb_u8.shape[:2]
    th, tw = target_hw
    if (oh, ow) != (th, tw):
        interp = cv2.INTER_AREA if th < oh else cv2.INTER_LINEAR
        rgb_resized = cv2.resize(rgb_u8, (tw, th), interpolation=interp)
    else:
        rgb_resized = rgb_u8
    sx = ow / float(tw)
    sy = oh / float(th)
    img_f32 = (rgb_resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
    img_norm = (img_norm_in := (img_f32 - IMAGENET_MEAN) / IMAGENET_STD)
    return img_norm_in, sx, sy


def latency_stats(ms_list: List[float]) -> Dict[str, float]:
    arr = np.array(ms_list, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p90_ms": round(float(np.percentile(arr, 90)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def benchmark_component_breakdown(
    full_model: torch.nn.Module,
    val_rgb_list: List[np.ndarray],
    video_path: Optional[Path],
    num_frames: int = 20,
) -> Dict[str, Any]:
    """Measures each pipeline stage separately on 480x640 bs=1."""
    torch.set_num_threads(4)
    decode_ms, preproc_ms, enc_ms, ha_ms, hb_ms, hc_ms, post_ms, render_ms = [], [], [], [], [], [], [], []

    cap = cv2.VideoCapture(str(video_path)) if (video_path and video_path.is_file()) else None
    k = np.ones((21, 21), dtype=np.uint8)
    tmp_out = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "_tmp_bench.mp4"
    tmp_out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 480))

    try:
        for i in range(min(num_frames, len(val_rgb_list))):
            if cap is not None:
                t0 = time.perf_counter()
                ok, bgr = cap.read()
                decode_ms.append((time.perf_counter() - t0) * 1000.0)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else val_rgb_list[i]
            else:
                rgb = val_rgb_list[i]

            t0 = time.perf_counter()
            chw, _, _ = preprocess_rgb_resized(rgb, (480, 640))
            tensor = torch.from_numpy(chw).unsqueeze(0)
            preproc_ms.append((time.perf_counter() - t0) * 1000.0)

            with torch.inference_mode():
                t0 = time.perf_counter()
                fpn = full_model.encoder(tensor)
                enc_ms.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                seg_l = full_model.head_a(fpn, (480, 640))
                ha_ms.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                _ = full_model.head_b(fpn, (480, 640))
                hb_ms.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                cp_l = full_model.head_c(fpn, seg_l, (480, 640))
                hc_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            seg_m = seg_l[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
            cp_p = torch.sigmoid(cp_l[0, 0]).cpu().numpy()
            if cp_p.max() >= 0.30:
                _ = cv2.dilate(cp_p, k)
            post_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            bgr_vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cs = seg_m == 3
            if np.any(cs):
                bgr_vis[cs] = (0.62 * bgr_vis[cs] + 0.38 * np.array([230, 210, 0])).astype(np.uint8)
            writer.write(bgr_vis)
            render_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if cap is not None:
            cap.release()
        writer.release()
        tmp_out.unlink(missing_ok=True)

    return {
        "video_decode_ms": round(float(np.mean(decode_ms)), 2) if decode_ms else None,
        "preprocess_ms": round(float(np.mean(preproc_ms)), 2),
        "encoder_ms": round(float(np.mean(enc_ms)), 2),
        "head_a_seg_ms": round(float(np.mean(ha_ms)), 2),
        "head_b_continuity_ms": round(float(np.mean(hb_ms)), 2),
        "head_c_contact_point_ms": round(float(np.mean(hc_ms)), 2),
        "postprocess_ms": round(float(np.mean(post_ms)), 2),
        "render_and_write_ms": round(float(np.mean(render_ms)), 2),
    }


def benchmark_config_matrix(
    models: Dict[str, torch.nn.Module],
    val_rgb_list: List[np.ndarray],
    bench_frames: int = 32,
    cpu_threads: int = 4,
) -> List[Dict[str, Any]]:
    torch.set_num_threads(cpu_threads)
    proc = psutil.Process()
    rows: List[Dict[str, Any]] = []

    for model_name, model in models.items():
        for cfg_id, hw, bs in CONFIG_MATRIX:
            pre_times, inf_times = [], []
            n_batches = max(1, bench_frames // bs)

            # Warmup (2 batches)
            warm_t = torch.randn(bs, 3, hw[0], hw[1])
            with torch.inference_mode():
                f = model.encoder(warm_t)
                s = model.head_a(f, hw)
                _ = model.head_c(f, s, hw)

            for b_idx in range(n_batches):
                t_pre = time.perf_counter()
                batch_chws = []
                for j in range(bs):
                    rgb = val_rgb_list[(b_idx * bs + j) % len(val_rgb_list)]
                    chw, _, _ = preprocess_rgb_resized(rgb, hw)
                    batch_chws.append(chw)
                t_in = torch.from_numpy(np.stack(batch_chws, axis=0))
                pre_ms = ((time.perf_counter() - t_pre) * 1000.0) / bs
                pre_times.append(pre_ms)

                t_inf = time.perf_counter()
                with torch.inference_mode():
                    f = model.encoder(t_in)
                    s = model.head_a(f, hw)
                    _ = model.head_c(f, s, hw)
                inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / bs
                inf_times.append(inf_ms)

            stats = latency_stats(inf_times)
            rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
            rows.append({
                "model": model_name,
                "config_id": cfg_id,
                "resolution": f"{hw[0]}x{hw[1]}",
                "batch_size": bs,
                "cpu_threads": cpu_threads,
                "preproc_mean_ms": round(float(np.mean(pre_times)), 2),
                **stats,
                "peak_rss_mb": rss_mb,
            })
    return rows


def benchmark_threads(
    model: torch.nn.Module,
    val_rgb_list: List[np.ndarray],
    hw: Tuple[int, int] = (384, 512),
    bs: int = 2,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    t_in = torch.from_numpy(np.stack([preprocess_rgb_resized(val_rgb_list[i], hw)[0] for i in range(bs)], axis=0))
    for th in (1, 2, 4, 6, 8):
        torch.set_num_threads(th)
        with torch.inference_mode():
            f = model.encoder(t_in)
            s = model.head_a(f, hw)
            _ = model.head_c(f, s, hw)
        times = []
        for _ in range(8):
            t0 = time.perf_counter()
            with torch.inference_mode():
                f = model.encoder(t_in)
                s = model.head_a(f, hw)
                _ = model.head_c(f, s, hw)
            times.append(((time.perf_counter() - t0) * 1000.0) / bs)
        results.append({
            "cpu_threads": th,
            "resolution": f"{hw[0]}x{hw[1]}",
            "batch_size": bs,
            **latency_stats(times),
        })
    return results


def verify_head_ac_equivalence(full_model: torch.nn.Module, val_rgb_list: List[np.ndarray]) -> Dict[str, Any]:
    """Verifies Head A+C-only forward matches full Head A+B+C forward bit-for-bit."""
    max_seg_diff = 0.0
    max_cp_diff = 0.0
    with torch.inference_mode():
        for rgb in val_rgb_list[:5]:
            chw, _, _ = preprocess_rgb_resized(rgb, (480, 640))
            x = torch.from_numpy(chw).unsqueeze(0)
            out_full = full_model(x)
            f = full_model.encoder(x)
            s = full_model.head_a(f, (480, 640))
            c = full_model.head_c(f, s, (480, 640))
            max_seg_diff = max(max_seg_diff, float((out_full["seg_logits"] - s).abs().max()))
            max_cp_diff = max(max_cp_diff, float((out_full["contact_point_logits"] - c).abs().max()))
    return {"max_seg_logit_diff": max_seg_diff, "max_cp_logit_diff": max_cp_diff, "exact_match": max_seg_diff == 0.0 and max_cp_diff == 0.0}


def evaluate_resolution_accuracy(
    model: torch.nn.Module,
    val_ds: OHEStructuralDataset,
    val_rgb_list: List[np.ndarray],
    hw: Tuple[int, int],
) -> Dict[str, Any]:
    """Evaluates Seg IoU, Seg Dice, and Contact-Point L2 error on all 88 validation frames."""
    torch.set_num_threads(4)
    ious, dices, cp_errs = [], [], []
    cp_det = cp_gt_cnt = 0

    for idx in range(len(val_ds)):
        sample = val_ds[idx]
        rgb = val_rgb_list[idx]
        seg_gt = sample["seg_mask"].numpy()
        panto_valid = bool(sample["pantograph_valid"].item())
        cp_valid = bool(sample["contact_point_valid"].item())
        cp_gt_hm = sample["contact_point_heatmap"].numpy()

        chw, sx, sy = preprocess_rgb_resized(rgb, hw)
        x = torch.from_numpy(chw).unsqueeze(0)
        with torch.inference_mode():
            f = model.encoder(x)
            seg_l = model.head_a(f, hw)
            cp_l = model.head_c(f, seg_l, hw)

        seg_pred_small = seg_l[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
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

        cp_prob = torch.sigmoid(cp_l[0, 0]).cpu().numpy()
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

    return {
        "resolution": f"{hw[0]}x{hw[1]}",
        "mean_frame_seg_iou": round(float(np.mean(ious)), 4),
        "mean_frame_seg_dice": round(float(np.mean(dices)), 4),
        "cp_mean_error_px": round(float(np.mean(cp_errs)), 2) if cp_errs else None,
        "cp_median_error_px": round(float(np.median(cp_errs)), 2) if cp_errs else None,
        "cp_detection_rate": round(cp_det / max(1, cp_gt_cnt), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Intel CPU Benchmark & Accuracy Validation for OHE Structural Models.")
    parser.add_argument("--bench-frames", type=int, default=24)
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load(open(PROJECT_ROOT / "configs/ohe_structural_baseline.yaml", encoding="utf-8"))
    full_cfg = yaml.safe_load(open(PROJECT_ROOT / "configs/ohe_structural_full.yaml", encoding="utf-8"))
    base_model = load_verified_model(base_cfg, PROJECT_ROOT / "06_models/ohe_structural/baseline/best_checkpoint.pth")
    full_model = load_verified_model(full_cfg, PROJECT_ROOT / "06_models/ohe_structural/full_multitask/best_checkpoint.pth")

    val_ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / full_cfg["dataset"]["val_coco"],
        targets_dir=PROJECT_ROOT / full_cfg["dataset"]["targets_dir"],
    )
    val_rgb_list = [
        np.array(Image.open(resolve_image_path(im["file_name"], PROJECT_ROOT)).convert("RGB"))
        for im in val_ds.images
    ]

    sample_video = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"

    print("1/5 Running component breakdown...")
    breakdown = benchmark_component_breakdown(full_model, val_rgb_list, sample_video, num_frames=16)

    print("2/5 Verifying Head A+C equivalence...")
    equiv = verify_head_ac_equivalence(full_model, val_rgb_list)

    print("3/5 Running Config A-F matrix...")
    matrix_rows = benchmark_config_matrix({"baseline": base_model, "full_multitask": full_model}, val_rgb_list, bench_frames=args.bench_frames)

    print("4/5 Running CPU thread sweep (1,2,4,6,8)...")
    thread_rows = benchmark_threads(full_model, val_rgb_list, hw=(384, 512), bs=2)

    acc_rows = []
    if not args.skip_accuracy:
        print("5/5 Running 88-frame resolution accuracy validation (480x640, 384x512, 320x426)...")
        for hw in ((480, 640), (384, 512), (320, 426)):
            acc_rows.append(evaluate_resolution_accuracy(full_model, val_ds, val_rgb_list, hw))

    openvino_installed = importlib.util.find_spec("openvino") is not None

    # Save CSV & JSON
    csv_path = out_dir / "cpu_benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        w.writeheader()
        w.writerows(matrix_rows)

    report = {
        "hardware": {"cpu": "Intel Core i5-1135G7", "logical_cpus": os.cpu_count(), "mkldnn": torch.backends.mkldnn.is_available()},
        "openvino_installed": openvino_installed,
        "openvino_install_command": "C:\\Users\\mohda\\miniconda3\\envs\\mlops_project\\python.exe -m pip install openvino" if not openvino_installed else None,
        "component_breakdown_480x640_bs1": breakdown,
        "head_ac_equivalence": equiv,
        "config_matrix_results": matrix_rows,
        "thread_sweep_384x512_bs2": thread_rows,
        "resolution_accuracy_88_val_frames": acc_rows,
    }
    json_path = out_dir / "cpu_benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Benchmark complete. Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
