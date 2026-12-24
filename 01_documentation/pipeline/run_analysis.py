"""Application-facing adapter around the complete OHE measurement pipeline."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Callable, Dict, Optional

from .config import Config
from .run_pipeline import Pipeline
from .video_processor import VideoReader

STAGES = [
    "Reading video",
    "Detecting carbon strip",
    "Detecting contact wire",
    "Finding contact point",
    "Detecting mast",
    "Tracking geometry",
    "Calculating stagger",
    "Calculating height",
    "Evaluating alerts",
    "Rendering overlay",
    "Writing CSV",
    "Building summary",
    "Finalizing outputs",
]


def run_analysis(video_path: str, video_name: str, output_dir: str,
                 progress_callback: Optional[Callable[[int, str], None]] = None,
                 start_frame: int = 0,
                 end_frame: Optional[int] = None,
                 frame_limit: Optional[int] = None) -> Dict:
    """Run the real pipeline and return the dictionary expected by Streamlit.

    `start_frame` and `end_frame` are inclusive and are applied to the original
    video frame numbering. `frame_limit` is retained only for compatibility
    with older callers; when supplied, it means process at most that many
    frames beginning at `start_frame`.
    """
    started = time.time()
    os.makedirs(output_dir, exist_ok=True)

    cfg = Config()
    start = max(0, int(start_frame or 0))
    if end_frame is None:
        end = -1
    else:
        end = max(start, int(end_frame))
    if frame_limit is not None:
        end = start + max(0, int(frame_limit)) - 1

    cfg.video.start_frame = start
    cfg.video.end_frame = end

    if progress_callback:
        progress_callback(0, STAGES[0])

    def cb(processed: int, total: int) -> None:
        if total and total > 0:
            pct = int(round(processed / max(1, total) * 100))
        else:
            pct = 0
        # Processing is the long-running stage; keep the UI stage meaningful.
        progress_callback(pct, "Processing frames") if progress_callback else None

    try:
        pipeline = Pipeline(cfg, video_path)
        pipeline.run(output_dir, progress_callback=cb)

        rows = [asdict(row) for row in pipeline.rows]
        outputs = {
            "processed_video": os.path.join(output_dir, cfg.output.annotated_video_name),
            "csv": os.path.join(output_dir, cfg.output.csv_name),
            "summary_txt": os.path.join(output_dir, cfg.output.summary_name),
            "summary": os.path.join(output_dir, cfg.output.summary_name),
            "run_config": os.path.join(output_dir, cfg.output.config_dump_name),
        }
        # Do not expose missing files as generated outputs.
        outputs = {k: v for k, v in outputs.items() if os.path.isfile(v)}

        valid_stagger = [r["stagger_mm"] for r in rows if r.get("stagger_mm") is not None]
        valid_height = [r["height_mm"] for r in rows if r.get("height_mm") is not None]
        confidences = [r["detection_confidence"] for r in rows if r.get("detection_confidence") is not None]
        alerts = []
        for r in rows:
            level = r.get("alert_level")
            if level in ("WARN", "ALERT"):
                alerts.append({
                    "alert_id": f"A-{len(alerts)+1:04d}",
                    "timestamp": r.get("timestamp", ""),
                    "frame": r.get("frame_number", 0),
                    "event_type": "Stagger" if r.get("stagger_mm") is not None else "Detection",
                    "severity": "Critical" if level == "ALERT" else "Warning",
                    "value": r.get("stagger_mm"),
                    "threshold": "configured limit",
                    "description": r.get("alert_message") or "Configured alert condition",
                    "status": level,
                })

        alert_events = []
        alert_summary = {
            "total": len(alert_events),
            "critical": sum(1 for a in alerts if a["severity"] == "Critical"),
            "warning": sum(1 for a in alerts if a["severity"] == "Warning"),
        }
        metrics = {
            "avg_height_mm": sum(valid_height) / len(valid_height) if valid_height else None,
            "max_abs_stagger_mm": max((abs(x) for x in valid_stagger), default=None),
            "avg_stagger_mm": sum(valid_stagger) / len(valid_stagger) if valid_stagger else None,
            "avg_confidence": sum(confidences) / len(confidences) if confidences else None,
        }

        reader = VideoReader(video_path, cfg)
        vi = {
            "width": reader.width,
            "height": reader.height,
            "fps": reader.fps,
            "frame_count": reader.total_frames,
            "duration": f"{reader.total_frames / reader.fps:.1f}s" if reader.fps else "--",
        }
        reader.release()

        if progress_callback:
            progress_callback(100, STAGES[-1])

        return {
            "status": "completed",
            "mode": "REAL",
            "video_name": video_name,
            "video_info": vi,
            "processing_duration_s": time.time() - started,
            "total_frames": len(rows),
            "contact_wire_detections": sum(1 for r in rows if r.get("wire_x") is not None),
            "contact_point_detections": sum(1 for r in rows if r.get("contact_x") is not None),
            "mast_detections": sum(1 for r in rows if r.get("mast_detected_current_frame") == "YES"),
            "metrics": metrics,
            "alerts": alerts,
            "alert_summary": alert_summary,
            "outputs": outputs,
            "frame_rows": rows,
        }
    except Exception as exc:
        return {
            "status": "failed", "mode": "REAL", "video_name": video_name,
            "error": str(exc), "video_info": {},
            "processing_duration_s": time.time() - started,
            "total_frames": 0, "contact_wire_detections": 0,
            "contact_point_detections": 0, "mast_detections": 0,
            "metrics": {}, "alerts": [],
            "alert_summary": {"total": 0, "critical": 0, "warning": 0},
            "outputs": {}, "frame_rows": [],
        }
