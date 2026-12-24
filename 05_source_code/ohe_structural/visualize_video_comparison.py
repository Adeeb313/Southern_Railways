"""
visualize_video_comparison.py
-----------------------------
Phase 2 of the Southern Railway OHE-MRI video inference pipeline.
Consumes saved Prompt 1 predictions from `08_outputs/ohe_structural/video_inference/`
and the original video to render:
  1. `baseline/annotated_video/baseline_inference.mp4`
  2. `full_multitask/annotated_video/full_multitask_inference.mp4`
  3. `comparison/annotated_video/model_comparison.mp4`
  4. Representative frame PNGs (`baseline/frames/`, `full_multitask/frames/`, `comparison/frames/`)
  5. `reports/video_inference_metrics.csv` and `reports/video_visualization_report.json`

Strictly no retraining, no tracking, no smoothing, no interpolation, and no GCS operations.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from dataset import load_project_class_mapping
from evaluate_structural import extract_peaks
from visualize_comparisons import build_seg_overlay

EP_DETECTION_THRESHOLD = 0.35
EP_MIN_DIST_PX = 4


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ohe_video_vis")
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


def draw_hud_banner(
    frame_bgr: np.ndarray,
    lines: List[str],
    banner_height: int = 58,
) -> np.ndarray:
    """Draws a semi-transparent dark top HUD banner with crisp white text."""
    out = frame_bgr.copy()
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (out.shape[1], banner_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)
    y = 18
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18
    return out


def draw_contact_point_marker(
    frame_bgr: np.ndarray,
    detected: bool,
    x: Optional[float],
    y: Optional[float],
    color_bgr: Tuple[int, int, int],
    label_prefix: str,
) -> np.ndarray:
    """Draws prominent contact-point circle if detected, or NO VALID DETECTION text."""
    out = frame_bgr.copy()
    if detected and x is not None and y is not None:
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(out, (cx, cy), 12, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 10, color_bgr, 2, cv2.LINE_AA)
        cv2.drawMarker(out, (cx, cy), color_bgr, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    else:
        cv2.putText(
            out,
            f"{label_prefix}: NO VALID DETECTION",
            (10, out.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def draw_full_structural_overlays(
    frame_bgr: np.ndarray,
    full_npz: Dict[str, np.ndarray],
    show_centerlines: bool = True,
    show_orientation: bool = True,
    show_tangents: bool = True,
    show_endpoints: bool = True,
) -> np.ndarray:
    """Overlays toggleable Head B structural predictions onto a BGR frame."""
    out = frame_bgr.copy()
    cl_prob = full_npz["centerline_prob"].astype(np.float32)
    cl_mask = cl_prob > 0.5

    if show_centerlines and np.any(cl_mask):
        # Thin cyan centerline pixels
        out[cl_mask] = (255, 230, 0)

    ys, xs = np.where(cl_mask)
    if (show_orientation or show_tangents) and len(xs) > 0:
        undir = full_npz["orientation_undirected"].astype(np.float32)
        tangent = full_npz["tangent_directed"].astype(np.float32)
        seen_u = set()
        seen_t = set()
        for px, py in zip(xs, ys):
            if show_orientation:
                bu = (int(px) // 20, int(py) // 20)
                if bu not in seen_u:
                    seen_u.add(bu)
                    c2, s2 = float(undir[0, py, px]), float(undir[1, py, px])
                    theta = 0.5 * math.atan2(s2, c2)
                    dx, dy = int(round(math.cos(theta) * 7)), int(round(math.sin(theta) * 7))
                    cv2.line(out, (int(px) - dx, int(py) - dy), (int(px) + dx, int(py) + dy), (80, 240, 255), 1, cv2.LINE_AA)
            if show_tangents:
                bt = (int(px) // 28, int(py) // 28)
                if bt not in seen_t:
                    seen_t.add(bt)
                    ct, st = float(tangent[0, py, px]), float(tangent[1, py, px])
                    ex, ey = int(round(px + ct * 11)), int(round(py + st * 11))
                    cv2.arrowedLine(out, (int(px), int(py)), (ex, ey), (0, 140, 255), 1, cv2.LINE_AA, tipLength=0.35)

    if show_endpoints:
        ep_int_prob = full_npz["endpoint_interior_prob"].astype(np.float32)
        ep_exit_prob = full_npz["endpoint_exit_prob"].astype(np.float32)
        for px, py, _ in extract_peaks(ep_int_prob, threshold=EP_DETECTION_THRESHOLD, min_dist=EP_MIN_DIST_PX):
            cv2.drawMarker(out, (px, py), (255, 0, 255), cv2.MARKER_TRIANGLE_UP, 8, 1, cv2.LINE_AA)
        for px, py, _ in extract_peaks(ep_exit_prob, threshold=EP_DETECTION_THRESHOLD, min_dist=EP_MIN_DIST_PX):
            cv2.rectangle(out, (px - 4, py - 4), (px + 4, py + 4), (100, 255, 100), 1)

    return out


def render_baseline_frame(
    bgr_frame: np.ndarray,
    base_npz: Dict[str, np.ndarray],
    rec: Dict[str, Any],
    frame_idx: int,
    timestamp_s: float,
    sampled_label: str = "",
) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    overlay_rgb = build_seg_overlay(rgb, base_npz["seg_mask"], alpha=0.42)
    vis = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    vis = draw_contact_point_marker(
        vis, rec["detected"], rec["x"], rec["y"], (0, 0, 255), "Baseline"
    )
    coord_s = f"({rec['x']:.1f}, {rec['y']:.1f})" if rec["detected"] else "NONE"
    line1 = f"BASELINE (Head A+C) | Frame {frame_idx} | t={timestamp_s:.2f}s {sampled_label}".strip()
    line2 = f"Det={rec['detected']} | CP={coord_s} | Conf={rec['confidence']:.3f}"
    return draw_hud_banner(vis, [line1, line2], banner_height=46)


def render_full_frame(
    bgr_frame: np.ndarray,
    full_npz: Dict[str, np.ndarray],
    rec: Dict[str, Any],
    frame_idx: int,
    timestamp_s: float,
    sampled_label: str = "",
    show_centerlines: bool = True,
    show_orientation: bool = True,
    show_tangents: bool = True,
    show_endpoints: bool = True,
) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    overlay_rgb = build_seg_overlay(rgb, full_npz["seg_mask"], alpha=0.42)
    vis = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    vis = draw_full_structural_overlays(
        vis,
        full_npz,
        show_centerlines=show_centerlines,
        show_orientation=show_orientation,
        show_tangents=show_tangents,
        show_endpoints=show_endpoints,
    )
    vis = draw_contact_point_marker(
        vis, rec["detected"], rec["x"], rec["y"], (0, 255, 0), "Full Multi-Task"
    )
    coord_s = f"({rec['x']:.1f}, {rec['y']:.1f})" if rec["detected"] else "NONE"
    line1 = f"FULL MULTI-TASK (Heads A+B+C) | Frame {frame_idx} | t={timestamp_s:.2f}s {sampled_label}".strip()
    line2 = f"Det={rec['detected']} | CP={coord_s} | Conf={rec['confidence']:.3f} | CL_px={rec['centerline_pixel_count']}"
    return draw_hud_banner(vis, [line1, line2], banner_height=46)


def render_comparison_frame(
    base_vis: np.ndarray,
    full_vis: np.ndarray,
    comb_rec: Dict[str, Any],
    sampled_label: str = "",
) -> np.ndarray:
    side_by_side = np.hstack([base_vis, full_vis])
    header_h = 28
    canvas = np.zeros((side_by_side.shape[0] + header_h, side_by_side.shape[1], 3), dtype=np.uint8)
    canvas[:header_h] = (25, 25, 25)
    canvas[header_h:] = side_by_side
    diff_s = f"{comb_rec['cp_difference_px']:.2f} px" if comb_rec["cp_difference_px"] is not None else "NA"
    title = (
        f"SIDE-BY-SIDE COMPARISON | Frame {comb_rec['frame_idx']} | t={comb_rec['timestamp_s']:.2f}s | "
        f"Same-Frame CP_Difference={diff_s} {sampled_label}"
    ).strip()
    cv2.putText(canvas, title, (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (base_vis.shape[1], 0), (base_vis.shape[1], canvas.shape[0]), (200, 200, 200), 2)
    return canvas


def verify_video_readable(video_path: Path, expected_frames: int) -> Dict[str, Any]:
    """Reopens a generated MP4 and decodes all frames to verify integrity."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen generated video: {video_path}")
    decoded = 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
    finally:
        cap.release()
    if decoded != expected_frames:
        raise RuntimeError(f"Video {video_path.name} decoded {decoded} frames, expected {expected_frames}")
    return {"path": str(video_path), "width": w, "height": h, "fps": fps, "decoded_frames": decoded}


def select_representative_indices(
    combined_records: List[Dict[str, Any]],
    full_records: List[Dict[str, Any]],
) -> List[Tuple[int, str]]:
    """Selects balanced representative frames (agreement, disagreement, failures, fragmented, etc.)."""
    chosen: Dict[int, str] = {}
    if not combined_records:
        return []

    def add_idx(idx: int, tag: str) -> None:
        if idx not in chosen:
            chosen[idx] = tag

    # First, middle, last
    add_idx(0, "start_frame")
    add_idx(len(combined_records) // 2, "mid_frame")
    add_idx(len(combined_records) - 1, "end_frame")

    # Failed detections
    for i, r in enumerate(combined_records):
        if not r["baseline_detected"] or not r["full_detected"]:
            add_idx(i, "failed_detection")
            break

    # Largest & smallest disagreement
    with_diff = [(i, r["cp_difference_px"]) for i, r in enumerate(combined_records) if r["cp_difference_px"] is not None]
    if with_diff:
        max_i, _ = max(with_diff, key=lambda t: t[1])
        min_i, _ = min(with_diff, key=lambda t: t[1])
        add_idx(max_i, "max_disagreement")
        add_idx(min_i, "min_disagreement")

    # Lowest & highest centerline pixel count (fragmented vs dense)
    if full_records:
        min_cl_i = min(range(len(full_records)), key=lambda i: full_records[i]["centerline_pixel_count"])
        max_cl_i = max(range(len(full_records)), key=lambda i: full_records[i]["centerline_pixel_count"])
        add_idx(min_cl_i, "sparse_or_fragmented_cl")
        add_idx(max_cl_i, "dense_cl")

    # Lowest confidence frames
    min_b_conf = min(range(len(combined_records)), key=lambda i: combined_records[i]["baseline_confidence"])
    min_f_conf = min(range(len(combined_records)), key=lambda i: combined_records[i]["full_confidence"])
    add_idx(min_b_conf, "low_base_conf")
    add_idx(min_f_conf, "low_full_conf")

    return sorted(chosen.items(), key=lambda t: t[0])


def run_video_visualization(
    inference_dir: Path,
    agree_threshold_px: float = 5.0,
    disagree_threshold_px: float = 15.0,
    show_centerlines: bool = True,
    show_orientation: bool = True,
    show_tangents: bool = True,
    show_endpoints: bool = True,
    max_preview_frames: Optional[int] = None,
) -> Dict[str, Any]:
    log = setup_logger(inference_dir / "logs" / "visualization.log")

    meta_path = inference_dir / "input_video_metadata" / "video_metadata.json"
    base_json_path = inference_dir / "raw_predictions" / "baseline" / "baseline_predictions.json"
    full_json_path = inference_dir / "raw_predictions" / "full_multitask" / "full_multitask_predictions.json"
    comb_json_path = inference_dir / "raw_predictions" / "combined" / "combined_predictions.json"
    inf_report_path = inference_dir / "reports" / "inference_report.json"

    for p in (meta_path, base_json_path, full_json_path, comb_json_path, inf_report_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required Prompt 1 artifact missing: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base_records = json.loads(base_json_path.read_text(encoding="utf-8"))
    full_records = json.loads(full_json_path.read_text(encoding="utf-8"))
    comb_records = json.loads(comb_json_path.read_text(encoding="utf-8"))
    inf_report = json.loads(inf_report_path.read_text(encoding="utf-8"))

    # Verify class mapping loads cleanly (preserving exact names)
    load_project_class_mapping(PROJECT_ROOT / "model_class_mapping.json")

    if not (len(base_records) == len(full_records) == len(comb_records)):
        raise ValueError("Mismatch in prediction record counts across baseline, full_multitask, and combined.")

    if max_preview_frames is not None:
        base_records = base_records[:max_preview_frames]
        full_records = full_records[:max_preview_frames]
        comb_records = comb_records[:max_preview_frames]

    # Verify matching frame indices and timestamps
    for b, f, c in zip(base_records, full_records, comb_records):
        if not (b["frame_idx"] == f["frame_idx"] == c["frame_idx"]):
            raise ValueError(f"Frame index mismatch: {b['frame_idx']} vs {f['frame_idx']} vs {c['frame_idx']}")
        if not (b["timestamp_s"] == f["timestamp_s"] == c["timestamp_s"]):
            raise ValueError(f"Timestamp mismatch at frame {b['frame_idx']}")

    video_path = Path(meta["video_path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video not found: {video_path}")

    stride = int(meta.get("stride", 1))
    orig_fps = float(meta["fps"]) or 20.0
    out_fps = orig_fps / stride if stride > 1 else orig_fps
    sampled_label = f"[SAMPLED PREVIEW stride={stride}]" if stride > 1 else ""

    # Output directories
    base_vid_dir = inference_dir / "baseline" / "annotated_video"
    base_frm_dir = inference_dir / "baseline" / "frames"
    full_vid_dir = inference_dir / "full_multitask" / "annotated_video"
    full_frm_dir = inference_dir / "full_multitask" / "frames"
    comp_vid_dir = inference_dir / "comparison" / "annotated_video"
    comp_frm_dir = inference_dir / "comparison" / "frames"
    rep_dir = inference_dir / "reports"
    for d in (base_vid_dir, base_frm_dir, full_vid_dir, full_frm_dir, comp_vid_dir, comp_frm_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    base_mp4 = base_vid_dir / "baseline_inference.mp4"
    full_mp4 = full_vid_dir / "full_multitask_inference.mp4"
    comp_mp4 = comp_vid_dir / "model_comparison.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    orig_w, orig_h = int(meta["width"]), int(meta["height"])
    base_writer = cv2.VideoWriter(str(base_mp4), fourcc, out_fps, (orig_w, orig_h))
    full_writer = cv2.VideoWriter(str(full_mp4), fourcc, out_fps, (orig_w, orig_h))
    comp_writer = cv2.VideoWriter(str(comp_mp4), fourcc, out_fps, (orig_w * 2, orig_h + 28))

    rep_indices = dict(select_representative_indices(comb_records, full_records))
    saved_frames_info: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    target_by_idx = {
        c["frame_idx"]: (pos, b, f, c)
        for pos, (b, f, c) in enumerate(zip(base_records, full_records, comb_records))
    }
    max_target_idx = max(target_by_idx.keys())
    visualized = 0

    try:
        cur_idx = 0
        while cur_idx <= max_target_idx:
            ok, bgr_frame = cap.read()
            if not ok:
                raise RuntimeError(f"Video ended unexpectedly at frame_idx={cur_idx}")
            if cur_idx in target_by_idx:
                pos, b_rec, f_rec, c_rec = target_by_idx[cur_idx]
                base_npz = np.load(inference_dir / "raw_predictions" / "baseline" / f"frame_{cur_idx:06d}.npz")
                full_npz = np.load(inference_dir / "raw_predictions" / "full_multitask" / f"frame_{cur_idx:06d}.npz")

                base_vis = render_baseline_frame(bgr_frame, base_npz, b_rec, cur_idx, b_rec["timestamp_s"], sampled_label)
                full_vis = render_full_frame(
                    bgr_frame,
                    full_npz,
                    f_rec,
                    cur_idx,
                    f_rec["timestamp_s"],
                    sampled_label,
                    show_centerlines=show_centerlines,
                    show_orientation=show_orientation,
                    show_tangents=show_tangents,
                    show_endpoints=show_endpoints,
                )
                comp_vis = render_comparison_frame(base_vis, full_vis, c_rec, sampled_label)

                base_writer.write(base_vis)
                full_writer.write(full_vis)
                comp_writer.write(comp_vis)

                if pos in rep_indices:
                    tag = rep_indices[pos]
                    fname = f"frame_{cur_idx:06d}_{tag}.png"
                    cv2.imwrite(str(base_frm_dir / fname), base_vis)
                    cv2.imwrite(str(full_frm_dir / fname), full_vis)
                    cv2.imwrite(str(comp_frm_dir / fname), comp_vis)
                    saved_frames_info.append({"frame_idx": cur_idx, "tag": tag, "filename": fname})

                csv_rows.append({
                    "video_name": video_path.name,
                    "original_frame_index": cur_idx,
                    "timestamp_seconds": c_rec["timestamp_s"],
                    "baseline_detected": c_rec["baseline_detected"],
                    "baseline_x": "" if c_rec["baseline_x"] is None else c_rec["baseline_x"],
                    "baseline_y": "" if c_rec["baseline_y"] is None else c_rec["baseline_y"],
                    "baseline_confidence": c_rec["baseline_confidence"],
                    "baseline_inference_time_ms": b_rec["inference_time_ms"],
                    "full_detected": c_rec["full_detected"],
                    "full_x": "" if c_rec["full_x"] is None else c_rec["full_x"],
                    "full_y": "" if c_rec["full_y"] is None else c_rec["full_y"],
                    "full_confidence": c_rec["full_confidence"],
                    "full_inference_time_ms": f_rec["inference_time_ms"],
                    "cp_difference_px": "" if c_rec["cp_difference_px"] is None else c_rec["cp_difference_px"],
                    "frame_processing_status": "OK",
                })
                visualized += 1
            cur_idx += 1
    finally:
        cap.release()
        base_writer.release()
        full_writer.release()
        comp_writer.release()

    # Save CSV
    csv_cols = [
        "video_name",
        "original_frame_index",
        "timestamp_seconds",
        "baseline_detected",
        "baseline_x",
        "baseline_y",
        "baseline_confidence",
        "baseline_inference_time_ms",
        "full_detected",
        "full_x",
        "full_y",
        "full_confidence",
        "full_inference_time_ms",
        "cp_difference_px",
        "frame_processing_status",
    ]
    csv_path = rep_dir / "video_inference_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(csv_rows)

    # Verify all 3 generated videos reopen and decode cleanly
    v_base = verify_video_readable(base_mp4, visualized)
    v_full = verify_video_readable(full_mp4, visualized)
    v_comp = verify_video_readable(comp_mp4, visualized)

    base_det = sum(1 for r in comb_records if r["baseline_detected"])
    full_det = sum(1 for r in comb_records if r["full_detected"])
    only_one_det = sum(1 for r in comb_records if r["baseline_detected"] != r["full_detected"])
    diffs = [r["cp_difference_px"] for r in comb_records if r["cp_difference_px"] is not None]
    agree_cnt = sum(1 for d in diffs if d <= agree_threshold_px)
    disagree_cnt = sum(1 for d in diffs if d >= disagree_threshold_px)

    b_times = [r["inference_time_ms"] for r in base_records]
    f_times = [r["inference_time_ms"] for r in full_records]

    vis_report = {
        "input_video_metadata": meta,
        "checkpoints": {
            "baseline": inf_report["baseline_checkpoint"],
            "full_multitask": inf_report["full_checkpoint"],
        },
        "configurations": {
            "baseline": "configs/ohe_structural_baseline.yaml",
            "full_multitask": "configs/ohe_structural_full.yaml",
        },
        "frames_visualized": visualized,
        "baseline_detection": {
            "valid_detections": base_det,
            "failed_detections": visualized - base_det,
            "detection_rate": round(base_det / max(1, visualized), 4),
            "mean_inference_ms": round(float(np.mean(b_times)), 2),
            "median_inference_ms": round(float(np.median(b_times)), 2),
            "p95_inference_ms": round(float(np.percentile(b_times, 95)), 2),
        },
        "full_multitask_detection": {
            "valid_detections": full_det,
            "failed_detections": visualized - full_det,
            "detection_rate": round(full_det / max(1, visualized), 4),
            "mean_inference_ms": round(float(np.mean(f_times)), 2),
            "median_inference_ms": round(float(np.median(f_times)), 2),
            "p95_inference_ms": round(float(np.percentile(f_times, 95)), 2),
        },
        "model_disagreement": {
            "both_detected_frames": len(diffs),
            "only_one_model_detected": only_one_det,
            "agree_threshold_px": agree_threshold_px,
            "agree_within_threshold_count": agree_cnt,
            "disagree_threshold_px": disagree_threshold_px,
            "large_disagreement_count": disagree_cnt,
            "mean_cp_difference_px": round(float(np.mean(diffs)), 2) if diffs else None,
            "median_cp_difference_px": round(float(np.median(diffs)), 2) if diffs else None,
            "max_cp_difference_px": round(float(np.max(diffs)), 2) if diffs else None,
        },
        "outputs": {
            "baseline_video": v_base,
            "full_multitask_video": v_full,
            "comparison_video": v_comp,
            "representative_frames_count": len(saved_frames_info),
            "representative_frames": saved_frames_info,
            "metrics_csv": str(csv_path),
        },
        "errors": [],
        "warnings": [],
    }
    vis_report_path = rep_dir / "video_visualization_report.json"
    with open(vis_report_path, "w", encoding="utf-8") as f:
        json.dump(vis_report, f, indent=2)
    log.info(
        f"Visualization complete: {visualized} frames | Videos verified: "
        f"{base_mp4.name}, {full_mp4.name}, {comp_mp4.name}"
    )
    return vis_report


def main() -> None:
    parser = argparse.ArgumentParser(description="OHE Structural Phase 2 Video Visualization Pipeline.")
    parser.add_argument("--inference-dir", type=str, default="08_outputs/ohe_structural/video_inference")
    parser.add_argument("--agree-threshold-px", type=float, default=5.0)
    parser.add_argument("--disagree-threshold-px", type=float, default=15.0)
    parser.add_argument("--preview-frames", type=int, default=None)
    parser.add_argument("--no-centerlines", action="store_true")
    parser.add_argument("--no-orientation", action="store_true")
    parser.add_argument("--no-tangents", action="store_true")
    parser.add_argument("--no-endpoints", action="store_true")
    args = parser.parse_args()

    run_video_visualization(
        inference_dir=PROJECT_ROOT / args.inference_dir,
        agree_threshold_px=args.agree_threshold_px,
        disagree_threshold_px=args.disagree_threshold_px,
        show_centerlines=not args.no_centerlines,
        show_orientation=not args.no_orientation,
        show_tangents=not args.no_tangents,
        show_endpoints=not args.no_endpoints,
        max_preview_frames=args.preview_frames,
    )


if __name__ == "__main__":
    main()
