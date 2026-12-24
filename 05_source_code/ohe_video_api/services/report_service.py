"""Report generation (metadata JSON, detection+tracking CSV, summary JSON/TXT, ZIP)."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _summarize_tracker_rows(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    det_flags = [bool(r[f"{prefix}_detected"]) for r in rows]
    confs = [float(r[f"{prefix}_confidence"]) for r in rows if r[f"{prefix}_detected"]]
    cs_flags = [bool(r[f"{prefix}_has_carbon_strip"]) for r in rows]
    trk_ids = {r[f"{prefix}_track_id"] for r in rows if r[f"{prefix}_track_id"] is not None}
    missed_cnt = sum(1 for r in rows if not r[f"{prefix}_detected"])
    pred_only_cnt = sum(1 for r in rows if r[f"{prefix}_tracking_status"] == "PREDICTING")
    reset_cnt = sum(1 for r in rows if r[f"{prefix}_track_reset"])

    # Longest continuous non-LOST run
    longest = cur = 0
    for r in rows:
        if r[f"{prefix}_tracking_status"] in ("TRACKING", "PREDICTING"):
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0

    return {
        "total_valid_detections": sum(det_flags),
        "failed_detections": len(rows) - sum(det_flags),
        "detection_rate": round(sum(det_flags) / max(1, len(rows)), 4),
        "mean_confidence": round(float(np.mean(confs)), 4) if confs else None,
        "frames_with_carbon_strip": sum(cs_flags),
        "number_of_tracks": len(trk_ids),
        "missed_detection_count": missed_cnt,
        "track_reset_count": reset_cnt,
        "longest_continuous_track_frames": longest,
        "predicted_only_frames": pred_only_cnt,
    }


def generate_job_reports(
    out_dir: Path,
    video_metadata: Dict[str, Any],
    processing_metadata: Dict[str, Any],
    frame_rows: List[Dict[str, Any]],
    model_mode: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "video_metadata.json"
    meta_path.write_text(json.dumps(video_metadata, indent=2), encoding="utf-8")

    # Frame-level CSV
    csv_path = out_dir / "detection_tracking.csv"
    if frame_rows:
        fieldnames = list(frame_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in frame_rows:
                w.writerow({k: ("" if row[k] is None else row[k]) for k in fieldnames})

    detection_summary: Dict[str, Any] = {}
    tracking_summary: Dict[str, Any] = {}
    for key in ("baseline", "full_multitask"):
        if f"{key}_detected" in (frame_rows[0] if frame_rows else {}):
            stats = _summarize_tracker_rows(frame_rows, key)
            detection_summary[key] = {
                "total_valid_detections": stats["total_valid_detections"],
                "failed_detections": stats["failed_detections"],
                "detection_rate": stats["detection_rate"],
                "mean_confidence": stats["mean_confidence"],
                "frames_with_carbon_strip": stats["frames_with_carbon_strip"],
            }
            tracking_summary[key] = {
                "number_of_tracks": stats["number_of_tracks"],
                "missed_detection_count": stats["missed_detection_count"],
                "track_reset_count": stats["track_reset_count"],
                "longest_continuous_track_frames": stats["longest_continuous_track_frames"],
                "predicted_only_frames": stats["predicted_only_frames"],
            }

    summary_payload = {
        "video_metadata": video_metadata,
        "processing_metadata": processing_metadata,
        "detection_summary": detection_summary,
        "tracking_summary": tracking_summary,
        "note": "No ground-truth annotations exist for uploaded videos; localization accuracy is not claimed.",
    }
    summary_json_path = out_dir / "processing_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Human-readable TXT summary
    lines = [
        "=" * 72,
        "SOUTHERN RAILWAY OHE-MRI — VIDEO DETECTION & TRACKING SUMMARY",
        "=" * 72,
        f"Job ID            : {processing_metadata['job_id']}",
        f"Source Video      : {video_metadata['filename']} ({video_metadata['width']}x{video_metadata['height']} @ {video_metadata['fps']} FPS)",
        f"Model Mode        : {model_mode}",
        f"Frames Processed  : {processing_metadata['frames_processed']}",
        f"Avg Inference (ms): {processing_metadata['avg_inference_time_ms']}",
        f"Total Time (s)    : {processing_metadata['total_processing_time_s']}",
        "",
        "DETECTION & TRACKING SUMMARY",
        "-" * 72,
    ]
    for m_name in detection_summary:
        ds = detection_summary[m_name]
        ts = tracking_summary[m_name]
        lines.extend([
            f"[{m_name.upper()}]",
            f"  Valid Detections : {ds['total_valid_detections']} / {processing_metadata['frames_processed']} (rate={ds['detection_rate']})",
            f"  Mean Confidence  : {ds['mean_confidence']}",
            f"  Carbon Strip Fr. : {ds['frames_with_carbon_strip']}",
            f"  Tracks / Resets  : {ts['number_of_tracks']} / {ts['track_reset_count']} (longest={ts['longest_continuous_track_frames']} frames)",
            f"  Pred-Only Frames : {ts['predicted_only_frames']}",
        ])
    txt_path = out_dir / "summary_report.txt"
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    # ZIP bundle of all generated artifacts
    zip_path = out_dir / "artifacts.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p.name != "artifacts.zip":
                zf.write(p, arcname=p.name)

    return {
        "video_metadata": str(meta_path),
        "csv": str(csv_path),
        "summary_json": str(summary_json_path),
        "report": str(txt_path),
        "zip": str(zip_path),
        "detection_summary": detection_summary,
        "tracking_summary": tracking_summary,
    }
