"""Phase 7 & 9: Every-frame A/B/C smoothness validation on Normal (25130-25270) and Bridge (26680-27000)."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(r"C:\AiSpry")
API_DIR = ROOT / "05_source_code" / "ohe_video_api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from config import settings  # noqa: E402
from services.display_filter import ConfidenceAdaptiveOneEuroFilter  # noqa: E402
from services.inference_service import run_batch_model_frames  # noqa: E402
from services.tracking_service import StrictContactPointLockTracker  # noqa: E402
from services.visualization_service import draw_tracking_and_cp  # noqa: E402
from utils.video_decoder import probe_and_validate_video, stream_video_frames  # noqa: E402

VIDEO_PATH = ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
OUT_ROOT = ROOT / "08_outputs" / "ohe_structural" / "visualization_smoothness"
COMP_DIR = OUT_ROOT / "before_after_comparison"


def _step_displacements(pts: List[Tuple[float, float]]) -> List[float]:
    out = []
    for i in range(1, len(pts)):
        if pts[i] is not None and pts[i - 1] is not None:
            out.append(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    return out


def run_sequence(seq_name: str, start_f: int, end_f: int, stride: int, write_comp_video: bool = True) -> Dict[str, Any]:
    vmeta = probe_and_validate_video(VIDEO_PATH)
    src_fps = float(vmeta["fps"])
    expected_frames = ((end_f - start_f) // stride) + 1

    trk_b = StrictContactPointLockTracker(
        max_jump_px=settings.lock_max_jump_px,
        recovery_frames=settings.lock_recovery_frames,
        max_hold_frames=settings.lock_max_hold_frames,
        bridge_max_hold_frames=settings.bridge_max_hold_frames,
        candidate_consistency_px=settings.lock_candidate_consistency_px,
        mast_side=settings.stagger_default_mast_side,
    )
    flt_off = ConfidenceAdaptiveOneEuroFilter(enabled=False)
    flt_on = ConfidenceAdaptiveOneEuroFilter(
        enabled=True,
        min_cutoff=settings.display_filter_min_cutoff,
        beta=settings.display_filter_beta,
        d_cutoff=settings.display_filter_d_cutoff,
        conf_threshold=settings.display_filter_conf_threshold,
        max_disp_px=settings.display_filter_max_disp_px,
    )

    writer = None
    if write_comp_video:
        COMP_DIR.mkdir(parents=True, exist_ok=True)
        out_vid = COMP_DIR / f"comparison_{seq_name}_stride{stride}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*settings.output_video_codec)
        writer = cv2.VideoWriter(str(out_vid), fourcc, src_fps / stride, (vmeta["width"] * 2, vmeta["height"]))

    raw_pts, acc_pts, disp_b_pts, disp_c_pts = [], [], [], []
    lags, lats = [], []
    holds = rej_jumps = reacq = 0
    prev_st = None
    csv_rows: List[Dict[str, Any]] = []
    frame_indices: List[int] = []
    timestamps: List[float] = []

    t0 = time.perf_counter()
    for frame_idx, ts, bgr, tensor, tfm in stream_video_frames(VIDEO_PATH, start_frame=start_f, end_frame=end_f, stride=stride, target_size=(480, 640)):
        det = run_batch_model_frames("mix_16ch", tensor, [tfm], runtime="openvino", model_variant="mix_16ch_head_ac", resolution="480x640")[0]
        lats.append(det["inference_time_ms"])
        trk = trk_b.update(
            det["detected"], det["raw_x"], det["raw_y"], det["confidence"],
            strip_geom=det.get("carbon_strip_geometry"), bgr_frame=bgr,
            bridge_seg_frac=det.get("bridge_seg_frac", 0.0),
            mast_detected=det.get("mast_detected", False), mast_side=det.get("mast_side"),
            contact_wire_near_cp=det.get("contact_wire_near_cp", True),
            wire_candidate_count=det.get("wire_candidate_count", 1), selected_wire_id=det.get("selected_wire_id"),
        )
        st = trk.get("measurement_status") or trk.get("tracking_status") or "UNAVAILABLE"
        if st in ("BRIDGE_HOLD", "MAST_HOLD"):
            holds += 1
        elif st == "LOCKED_JUMP":
            rej_jumps += 1
        if prev_st in ("LOCKED_JUMP", "BRIDGE_HOLD", "MAST_HOLD", "REACQUIRING", "UNAVAILABLE") and st == "ACCEPTED":
            reacq += 1
        prev_st = st

        bx, by = flt_off.update(trk["tracked_x"], trk["tracked_y"], det["confidence"], ts, st)
        cx, cy = flt_on.update(trk["tracked_x"], trk["tracked_y"], det["confidence"], ts, st)

        raw_pts.append((det["raw_x"], det["raw_y"]) if det["raw_x"] is not None else None)
        acc_pts.append((trk["tracked_x"], trk["tracked_y"]) if trk["tracked_x"] is not None else None)
        disp_b_pts.append((bx, by) if bx is not None else None)
        disp_c_pts.append((cx, cy) if cx is not None else None)
        if cx is not None and trk["tracked_x"] is not None:
            lags.append(math.hypot(cx - trk["tracked_x"], cy - trk["tracked_y"]))

        frame_indices.append(frame_idx)
        timestamps.append(ts)
        csv_rows.append({
            "sequence": seq_name,
            "stride": stride,
            "frame_idx": frame_idx,
            "timestamp_s": ts,
            "status": st,
            "raw_x": det["raw_x"],
            "raw_y": det["raw_y"],
            "accepted_x": trk["tracked_x"],
            "accepted_y": trk["tracked_y"],
            "display_filtered_x": cx,
            "display_filtered_y": cy,
            "confidence": det["confidence"],
            "stagger_mm": trk["stagger_mm"],
            "inference_ms": det["inference_time_ms"],
        })

        if writer is not None:
            trk_b_vis = dict(trk, display_x=bx, display_y=by)
            trk_c_vis = dict(trk, display_x=cx, display_y=cy)
            vis_b = draw_tracking_and_cp(bgr, det, trk_b_vis, (0, 255, 0), "B: EVERY-FRAME UNFILTERED", frame_idx, ts)
            vis_c = draw_tracking_and_cp(bgr, det, trk_c_vis, (0, 255, 0), "C: EVERY-FRAME + ONE EURO", frame_idx, ts)
            writer.write(np.hstack([vis_b, vis_c]))

    total_s = time.perf_counter() - t0
    if writer is not None:
        writer.release()

    raw_d = _step_displacements(raw_pts)
    acc_d = _step_displacements(acc_pts)
    disp_c_d = _step_displacements(disp_c_pts)

    return {
        "sequence": seq_name,
        "stride": stride,
        "source_frames_expected": expected_frames,
        "output_frames_written": len(frame_indices),
        "source_fps": src_fps,
        "output_fps": round(src_fps / stride, 3),
        "timestamps_monotonic": all(timestamps[i] > timestamps[i - 1] for i in range(1, len(timestamps))),
        "frame_order_preserved": all(frame_indices[i] > frame_indices[i - 1] for i in range(1, len(frame_indices))),
        "mean_raw_disp_px": round(float(np.mean(raw_d)), 3) if raw_d else 0.0,
        "max_raw_disp_px": round(float(np.max(raw_d)), 3) if raw_d else 0.0,
        "mean_accepted_disp_px": round(float(np.mean(acc_d)), 3) if acc_d else 0.0,
        "max_accepted_disp_px": round(float(np.max(acc_d)), 3) if acc_d else 0.0,
        "mean_display_disp_px": round(float(np.mean(disp_c_d)), 3) if disp_c_d else 0.0,
        "max_display_disp_px": round(float(np.max(disp_c_d)), 3) if disp_c_d else 0.0,
        "mean_filter_lag_px": round(float(np.mean(lags)), 3) if lags else 0.0,
        "max_filter_lag_px": round(float(np.max(lags)), 3) if lags else 0.0,
        "holds_count": holds,
        "rejected_jumps_count": rej_jumps,
        "reacquisition_count": reacq,
        "avg_inference_ms": round(float(np.mean(lats)), 2),
        "p95_inference_ms": round(float(np.percentile(lats, 95)), 2),
        "total_processing_s": round(total_s, 2),
        "csv_rows": csv_rows,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    res_a = run_sequence("normal_25130_25270_A_stride5", 25130, 25270, stride=5, write_comp_video=False)
    res_norm = run_sequence("normal_25130_25270", 25130, 25270, stride=1, write_comp_video=True)
    res_bridge = run_sequence("bridge_26680_27000", 26680, 27000, stride=1, write_comp_video=True)

    all_csv = res_a["csv_rows"] + res_norm["csv_rows"] + res_bridge["csv_rows"]
    with (OUT_ROOT / "smoothness_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_csv[0].keys()))
        w.writeheader()
        w.writerows(all_csv)

    summaries = [{k: v for k, v in r.items() if k != "csv_rows"} for r in (res_a, res_norm, res_bridge)]
    (OUT_ROOT / "tracking_state_report.json").write_text(json.dumps({"sequences": summaries}, indent=2), encoding="utf-8")
    (OUT_ROOT / "frame_integrity_report.json").write_text(json.dumps({
        "normal_stride1": {k: res_norm[k] for k in ("source_frames_expected", "output_frames_written", "source_fps", "output_fps", "timestamps_monotonic", "frame_order_preserved")},
        "bridge_stride1": {k: res_bridge[k] for k in ("source_frames_expected", "output_frames_written", "source_fps", "output_fps", "timestamps_monotonic", "frame_order_preserved")},
    }, indent=2), encoding="utf-8")
    print("[DONE] Smoothness validation complete:", json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
