"""Read-only Phases 1-3 & 5: Stagger Variation, Boundary Stability, and Representative Visuals."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

ROOT = Path(r"C:\AiSpry")
API_DIR = ROOT / "05_source_code" / "ohe_video_api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.inference_service import run_batch_model_frames  # noqa: E402
from services.tracking_service import StrictContactPointLockTracker  # noqa: E402
from services.visualization_service import draw_tracking_and_cp  # noqa: E402
from utils.video_decoder import stream_video_frames  # noqa: E402

V_AJJ = ROOT / "02_raw_data" / "raw_videos" / "8_AJJ-JTJ DN LINE-19_Dec_2025_05_09_34_PM.avi"
V_MAS = ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
OUT_DIR = ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "cantilever_carbon_audit" / "final_stability_audit"
VIS_DIR = OUT_DIR / "representative_visualizations"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    trk = StrictContactPointLockTracker()
    rows: List[Dict[str, Any]] = []
    prev_stagger = prev_lx = prev_rx = prev_cx = prev_cpx = prev_cpy = None

    for fidx, ts, bgr, tensor, tfm in stream_video_frames(V_AJJ, start_frame=10760, end_frame=10860, stride=1, target_size=(480, 640)):
        det = run_batch_model_frames("mix_16ch", tensor, [tfm], runtime="openvino", model_variant="mix_16ch_head_ac", resolution="480x640")[0]
        t = trk.update(
            det["detected"], det["raw_x"], det["raw_y"], det["confidence"],
            strip_geom=det.get("carbon_strip_geometry"), bgr_frame=bgr,
            bridge_seg_frac=det.get("bridge_seg_frac", 0.0),
            mast_detected=det.get("mast_detected", False), mast_side=det.get("mast_side"),
        )
        g = det.get("carbon_strip_geometry") or {}
        lx, rx, w_px, cx = g.get("left_x"), g.get("right_x"), g.get("width_px"), g.get("center_x")
        cpx, cpy = t.get("tracked_x"), t.get("tracked_y")
        smm = t.get("stagger_mm")
        scale = (t.get("last_valid_stagger") or {}).get("mm_per_px_x")

        d_stag = abs(smm - prev_stagger) if (smm is not None and prev_stagger is not None) else 0.0
        d_lx = abs(lx - prev_lx) if (lx is not None and prev_lx is not None) else 0.0
        d_rx = abs(rx - prev_rx) if (rx is not None and prev_rx is not None) else 0.0
        d_cx = abs(cx - prev_cx) if (cx is not None and prev_cx is not None) else 0.0
        d_cp = math.hypot(cpx - prev_cpx, cpy - prev_cpy) if (cpx is not None and prev_cpx is not None) else 0.0

        rows.append({
            "frame": fidx,
            "timestamp_s": ts,
            "raw_x": det["raw_x"],
            "raw_y": det["raw_y"],
            "accepted_x": cpx,
            "accepted_y": cpy,
            "strip_left_x": lx,
            "strip_right_x": rx,
            "strip_center_x": cx,
            "strip_width_px": w_px,
            "strip_carb_prob": g.get("carbon_strip_mean_prob"),
            "mm_per_px_x": scale,
            "stagger_mm": smm,
            "d_stagger_mm": round(d_stag, 2),
            "d_left_x": round(d_lx, 2),
            "d_right_x": round(d_rx, 2),
            "d_center_x": round(d_cx, 2),
            "d_cp_px": round(d_cp, 2),
            "tracker_status": t["measurement_status"],
            "geometry_status": det.get("strip_validation_status"),
            "mast_detected": det.get("mast_detected"),
        })
        prev_stagger, prev_lx, prev_rx, prev_cx, prev_cpx, prev_cpy = smm, lx, rx, cx, cpx, cpy

        if fidx in (10770, 10810):
            tag = "normal_ajj" if fidx == 10770 else "cantilever_10810"
            cv2.imwrite(str(VIS_DIR / f"{tag}_f{fidx}.png"), draw_tracking_and_cp(bgr, det, t, (0, 255, 0), "MIX 16-CH", fidx, ts))

    with (OUT_DIR / "frame_level_measurements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Rolling 30-frame stability metrics
    rolling_rows: List[Dict[str, Any]] = []
    for i in range(29, len(rows)):
        win = rows[i - 29 : i + 1]
        st_vals = [r["stagger_mm"] for r in win if r["stagger_mm"] is not None]
        w_vals = [r["strip_width_px"] for r in win if r["strip_width_px"] is not None]
        rolling_rows.append({
            "window_start_frame": win[0]["frame"],
            "window_end_frame": win[-1]["frame"],
            "rolling_stagger_mean_mm": round(float(np.mean(st_vals)), 2),
            "rolling_stagger_std_mm": round(float(np.std(st_vals)), 2),
            "rolling_width_std_px": round(float(np.std(w_vals)), 2),
            "max_d_stagger_mm": round(max(r["d_stagger_mm"] for r in win), 2),
        })
    with (OUT_DIR / "rolling_stability_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rolling_rows[0].keys()))
        w.writeheader()
        w.writerows(rolling_rows)

    # Also save mast, bridge, and partial/rejection visuals from 24_MAS-AJJ
    for vpath, sf, ef, label, fname in [
        (V_MAS, 25175, 25175, "MIX 16-CH", "mast_transition_f25175.png"),
        (V_MAS, 26730, 26730, "MIX 16-CH", "bridge_f26730.png"),
    ]:
        trk_v = StrictContactPointLockTracker()
        for fidx, ts, bgr, tensor, tfm in stream_video_frames(vpath, start_frame=sf, end_frame=ef, stride=1, target_size=(480, 640)):
            det = run_batch_model_frames("mix_16ch", tensor, [tfm], runtime="openvino", model_variant="mix_16ch_head_ac", resolution="480x640")[0]
            t = trk_v.update(det["detected"], det["raw_x"], det["raw_y"], det["confidence"], strip_geom=det.get("carbon_strip_geometry"), bgr_frame=bgr, bridge_seg_frac=det.get("bridge_seg_frac", 0.0), mast_detected=det.get("mast_detected", False), mast_side=det.get("mast_side"))
            cv2.imwrite(str(VIS_DIR / fname), draw_tracking_and_cp(bgr, det, t, (0, 255, 0), label, fidx, ts))

    # Summary stats for Phase 1-3
    stags = np.array([r["stagger_mm"] for r in rows if r["stagger_mm"] is not None], dtype=np.float64)
    med_s = float(np.median(stags))
    mad_s = float(np.median(np.abs(stags - med_s)))
    top_jumps = sorted(rows, key=lambda r: r["d_stagger_mm"], reverse=True)[:5]
    summary = {
        "stagger_mean_mm": round(float(np.mean(stags)), 2),
        "stagger_std_mm": round(float(np.std(stags)), 2),
        "stagger_mad_mm": round(mad_s, 2),
        "max_d_stagger_mm": round(max(r["d_stagger_mm"] for r in rows), 2),
        "width_mean_px": round(float(np.mean([r["strip_width_px"] for r in rows])), 2),
        "width_std_px": round(float(np.std([r["strip_width_px"] for r in rows])), 2),
        "top_5_jumps": [{"frame": r["frame"], "stagger_mm": r["stagger_mm"], "d_stagger_mm": r["d_stagger_mm"], "d_cp_px": r["d_cp_px"], "d_center_x": r["d_center_x"], "d_left_x": r["d_left_x"], "d_right_x": r["d_right_x"], "tracker_status": r["tracker_status"]} for r in top_jumps],
    }
    (OUT_DIR / "stability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
