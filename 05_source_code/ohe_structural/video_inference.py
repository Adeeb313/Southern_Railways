"""
video_inference.py
------------------
Phase 1 video inference pipeline for the Southern Railway OHE-MRI Inspection System.
Runs the trained Baseline (Head A + C) and Full Multi-Task (Heads A + B + C)
models independently on identical video frames, saving compressed NumPy raw
predictions and structured JSON/CSV coordinate records.

Strictly no tracking, smoothing, interpolation, or GCS operations.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from evaluate_structural import extract_peaks
from heads import OHEStructuralModel
from video_reader import (
    LetterboxTransform,
    extract_video_metadata,
    iter_video_frames,
    preprocess_frame_for_model,
    save_video_metadata,
)
from visualize_comparisons import load_verified_model

# Exact evaluation pipeline contact-point & endpoint decoding parameters
CP_DETECTION_THRESHOLD = 0.30
CP_MIN_DIST_PX = 10
EP_DETECTION_THRESHOLD = 0.35
EP_MIN_DIST_PX = 4


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ohe_video_inference")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(sh)
    log.addHandler(fh)
    return log


def decode_contact_point(
    cp_logits: torch.Tensor,
    transform: LetterboxTransform,
) -> Tuple[np.ndarray, Optional[float], Optional[float], float, bool]:
    """
    Decodes Head C contact-point logits using the exact evaluation threshold (0.30)
    and NMS min_dist (10). Returns (cp_prob_map, x_orig, y_orig, confidence, detected).
    When detected is False, x_orig and y_orig are None (never carried over).
    """
    cp_prob = torch.sigmoid(cp_logits[0, 0]).cpu().numpy()
    peaks = extract_peaks(cp_prob, threshold=CP_DETECTION_THRESHOLD, min_dist=CP_MIN_DIST_PX)
    if peaks:
        px, py, conf = peaks[0]
        x_orig, y_orig = transform.map_point_to_original(float(px), float(py))
        return cp_prob, round(x_orig, 2), round(y_orig, 2), round(float(conf), 4), True
    max_conf = float(cp_prob.max())
    return cp_prob, None, None, round(max_conf, 4), False


def run_baseline_on_frame(
    model: OHEStructuralModel,
    tensor: torch.Tensor,
    transform: LetterboxTransform,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Runs Baseline model (Head A + Head C only; Head B is never accessed)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(tensor)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    seg_mask = preds["seg_logits"][0].argmax(dim=0).cpu().numpy().astype(np.uint8)
    cp_prob, x_orig, y_orig, conf, detected = decode_contact_point(preds["contact_point_logits"], transform)

    record = {
        "x": x_orig,
        "y": y_orig,
        "confidence": conf,
        "detected": detected,
        "inference_time_ms": round(elapsed_ms, 2),
    }
    arrays = {
        "seg_mask": seg_mask,
        "contact_point_heatmap": cp_prob.astype(np.float16),
    }
    return record, arrays


def run_full_on_frame(
    model: OHEStructuralModel,
    tensor: torch.Tensor,
    transform: LetterboxTransform,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Runs Full Multi-Task model (Heads A, B, and C)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(tensor)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    seg_mask = preds["seg_logits"][0].argmax(dim=0).cpu().numpy().astype(np.uint8)
    cp_prob, x_orig, y_orig, conf, detected = decode_contact_point(preds["contact_point_logits"], transform)

    cl_prob = torch.sigmoid(preds["centerline_logits"][0, 0]).cpu().numpy()
    cl_mask = (cl_prob > 0.5).astype(np.uint8)
    undir = preds["orientation_undirected"][0].cpu().numpy().astype(np.float16)
    tangent = preds["tangent_directed"][0].cpu().numpy().astype(np.float16)
    ep_int_prob = torch.sigmoid(preds["endpoint_interior_logits"][0, 0]).cpu().numpy()
    ep_exit_prob = torch.sigmoid(preds["endpoint_exit_logits"][0, 0]).cpu().numpy()

    ep_int_pts = [
        {
            "x": round(transform.map_point_to_original(float(px), float(py))[0], 2),
            "y": round(transform.map_point_to_original(float(px), float(py))[1], 2),
            "confidence": round(float(c), 4),
        }
        for px, py, c in extract_peaks(ep_int_prob, threshold=EP_DETECTION_THRESHOLD, min_dist=EP_MIN_DIST_PX)
    ]
    ep_exit_pts = [
        {
            "x": round(transform.map_point_to_original(float(px), float(py))[0], 2),
            "y": round(transform.map_point_to_original(float(px), float(py))[1], 2),
            "confidence": round(float(c), 4),
        }
        for px, py, c in extract_peaks(ep_exit_prob, threshold=EP_DETECTION_THRESHOLD, min_dist=EP_MIN_DIST_PX)
    ]

    record = {
        "x": x_orig,
        "y": y_orig,
        "confidence": conf,
        "detected": detected,
        "centerline_pixel_count": int(cl_mask.sum()),
        "interior_endpoints": ep_int_pts,
        "exit_endpoints": ep_exit_pts,
        "inference_time_ms": round(elapsed_ms, 2),
    }
    arrays = {
        "seg_mask": seg_mask,
        "contact_point_heatmap": cp_prob.astype(np.float16),
        "centerline_prob": cl_prob.astype(np.float16),
        "orientation_undirected": undir,
        "tangent_directed": tangent,
        "endpoint_interior_prob": ep_int_prob.astype(np.float16),
        "endpoint_exit_prob": ep_exit_prob.astype(np.float16),
    }
    return record, arrays


def run_video_inference(
    video_path: Path,
    baseline_cfg_path: Path,
    full_cfg_path: Path,
    baseline_ckpt_path: Path,
    full_ckpt_path: Path,
    output_dir: Path,
    stride: int = 1,
    start_frame: int = 0,
    max_frames: Optional[int] = 100,
) -> Dict[str, Any]:
    meta_dir = output_dir / "input_video_metadata"
    base_dir = output_dir / "raw_predictions" / "baseline"
    full_dir = output_dir / "raw_predictions" / "full_multitask"
    comb_dir = output_dir / "raw_predictions" / "combined"
    logs_dir = output_dir / "logs"
    rep_dir = output_dir / "reports"
    for d in (meta_dir, base_dir, full_dir, comb_dir, logs_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    log = setup_logger(logs_dir / "inference.log")

    with open(baseline_cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(full_cfg_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    torch.set_num_threads(int(full_cfg["training"].get("cpu_threads", 4)))

    meta = extract_video_metadata(video_path, stride=stride, start_frame=start_frame, max_frames=max_frames)
    save_video_metadata(meta, meta_dir / "video_metadata.json")
    log.info(
        f"Video: {video_path.name} | {meta.width}x{meta.height} @ {meta.fps:.2f} FPS | "
        f"Total={meta.total_frames} | Stride={stride} | MaxFrames={max_frames}"
    )

    log.info(f"Loading Baseline checkpoint: {baseline_ckpt_path}")
    base_model = load_verified_model(base_cfg, baseline_ckpt_path)
    log.info(f"Loading Full Multi-Task checkpoint: {full_ckpt_path}")
    full_model = load_verified_model(full_cfg, full_ckpt_path)

    base_records: List[Dict[str, Any]] = []
    full_records: List[Dict[str, Any]] = []
    combined_records: List[Dict[str, Any]] = []

    for count, (frame_idx, timestamp_s, bgr_frame) in enumerate(
        iter_video_frames(video_path, stride=stride, start_frame=start_frame, max_frames=max_frames), 1
    ):
        tensor, transform = preprocess_frame_for_model(bgr_frame)

        base_rec, base_arr = run_baseline_on_frame(base_model, tensor, transform)
        full_rec, full_arr = run_full_on_frame(full_model, tensor, transform)

        np.savez_compressed(base_dir / f"frame_{frame_idx:06d}.npz", **base_arr)
        np.savez_compressed(full_dir / f"frame_{frame_idx:06d}.npz", **full_arr)

        base_records.append({"frame_idx": frame_idx, "timestamp_s": timestamp_s, **base_rec})
        full_records.append({"frame_idx": frame_idx, "timestamp_s": timestamp_s, **full_rec})

        cp_diff: Optional[float] = None
        if base_rec["detected"] and full_rec["detected"]:
            cp_diff = round(
                math.hypot(base_rec["x"] - full_rec["x"], base_rec["y"] - full_rec["y"]),
                2,
            )

        combined_records.append({
            "frame_idx": frame_idx,
            "timestamp_s": timestamp_s,
            "baseline_x": base_rec["x"],
            "baseline_y": base_rec["y"],
            "baseline_confidence": base_rec["confidence"],
            "baseline_detected": base_rec["detected"],
            "full_x": full_rec["x"],
            "full_y": full_rec["y"],
            "full_confidence": full_rec["confidence"],
            "full_detected": full_rec["detected"],
            "cp_difference_px": cp_diff,
        })

        if count % 25 == 0 or (max_frames is not None and count == max_frames):
            log.info(f"Processed {count} frames (latest frame_idx={frame_idx}, t={timestamp_s:.2f}s).")

    with open(base_dir / "baseline_predictions.json", "w", encoding="utf-8") as f:
        json.dump(base_records, f, indent=2)
    with open(full_dir / "full_multitask_predictions.json", "w", encoding="utf-8") as f:
        json.dump(full_records, f, indent=2)
    with open(comb_dir / "combined_predictions.json", "w", encoding="utf-8") as f:
        json.dump(combined_records, f, indent=2)

    csv_cols = [
        "frame_idx",
        "timestamp_s",
        "baseline_x",
        "baseline_y",
        "baseline_confidence",
        "baseline_detected",
        "full_x",
        "full_y",
        "full_confidence",
        "full_detected",
        "cp_difference_px",
    ]
    with open(comb_dir / "combined_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in combined_records:
            w.writerow({k: ("" if row[k] is None else row[k]) for k in csv_cols})

    base_det_count = sum(1 for r in base_records if r["detected"])
    full_det_count = sum(1 for r in full_records if r["detected"])
    both_det_diffs = [r["cp_difference_px"] for r in combined_records if r["cp_difference_px"] is not None]

    report = {
        "video_path": str(video_path.resolve()),
        "video_dimensions": [meta.width, meta.height],
        "fps": meta.fps,
        "frames_processed": len(combined_records),
        "stride": stride,
        "baseline_checkpoint": str(baseline_ckpt_path),
        "full_checkpoint": str(full_ckpt_path),
        "baseline_detections": base_det_count,
        "full_detections": full_det_count,
        "both_detected_count": len(both_det_diffs),
        "mean_cp_difference_px": round(float(np.mean(both_det_diffs)), 2) if both_det_diffs else None,
        "mean_baseline_inference_ms": round(float(np.mean([r["inference_time_ms"] for r in base_records])), 2) if base_records else 0.0,
        "mean_full_inference_ms": round(float(np.mean([r["inference_time_ms"] for r in full_records])), 2) if full_records else 0.0,
        "outputs": {
            "video_metadata": str(meta_dir / "video_metadata.json"),
            "baseline_npz_count": len(list(base_dir.glob("frame_*.npz"))),
            "full_npz_count": len(list(full_dir.glob("frame_*.npz"))),
            "combined_csv": str(comb_dir / "combined_predictions.csv"),
            "combined_json": str(comb_dir / "combined_predictions.json"),
        },
    }
    with open(rep_dir / "inference_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info(
        f"Inference complete: {report['frames_processed']} frames | "
        f"Baseline det={base_det_count}, Full det={full_det_count} | "
        f"Avg ms: Base={report['mean_baseline_inference_ms']}, Full={report['mean_full_inference_ms']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="OHE Structural Phase 1 Video Inference Pipeline.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video (.mp4, .avi, .mov)")
    parser.add_argument("--baseline-config", type=str, default="configs/ohe_structural_baseline.yaml")
    parser.add_argument("--full-config", type=str, default="configs/ohe_structural_full.yaml")
    parser.add_argument("--baseline-ckpt", type=str, default="06_models/ohe_structural/baseline/best_checkpoint.pth")
    parser.add_argument("--full-ckpt", type=str, default="06_models/ohe_structural/full_multitask/best_checkpoint.pth")
    parser.add_argument("--output-dir", type=str, default="08_outputs/ohe_structural/video_inference")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--preview-frames", type=int, default=100, help="Number of frames for preview (0 = full video)")
    args = parser.parse_args()

    max_frames = None if args.preview_frames == 0 else args.preview_frames
    run_video_inference(
        video_path=Path(args.video) if Path(args.video).is_absolute() else PROJECT_ROOT / args.video,
        baseline_cfg_path=PROJECT_ROOT / args.baseline_config,
        full_cfg_path=PROJECT_ROOT / args.full_config,
        baseline_ckpt_path=PROJECT_ROOT / args.baseline_ckpt,
        full_ckpt_path=PROJECT_ROOT / args.full_ckpt,
        output_dir=PROJECT_ROOT / args.output_dir,
        stride=args.stride,
        start_frame=args.start_frame,
        max_frames=max_frames,
    )


if __name__ == "__main__":
    main()
