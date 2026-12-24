"""Annotated video rendering using strictly accepted contact-point, ruler, stagger, and height state."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


RULER_REGION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "NORMAL": (0, 220, 0),         # Green: [-200, +200] mm
    "NEAR_ABNORMAL": (0, 215, 255),  # Yellow/Amber: (-300, -200) or (+200, +300) mm
    "ABNORMAL": (0, 0, 255),       # Red: <= -300 or >= +300 mm
}


def get_stagger_region_id(
    stagger_mm: Optional[float],
    safety_state: Optional[str] = None,
) -> str:
    """Returns canonical ruler region ID: NORMAL, NEAR_ABNORMAL, or ABNORMAL."""
    if stagger_mm is not None:
        abs_s = abs(float(stagger_mm))
        if abs_s <= 200.0:
            return "NORMAL"
        if abs_s <= 300.0:
            return "NEAR_ABNORMAL"
        return "ABNORMAL"
    if safety_state in RULER_REGION_COLORS:
        return str(safety_state)
    return "NORMAL"


def get_stagger_region_color(
    stagger_mm: Optional[float],
    safety_state: Optional[str] = None,
) -> Tuple[int, int, int]:
    """Centralized region-color mapping shared by the horizontal ruler and contact-point circle."""
    return RULER_REGION_COLORS[get_stagger_region_id(stagger_mm, safety_state)]


def overlay_carbon_strip(bgr_frame: np.ndarray, carbon_mask: Optional[np.ndarray], alpha: float = 0.35) -> np.ndarray:
    """Overlays the carbon_strip mask transparently using fast masked uint8 blending."""
    out = bgr_frame.copy()
    if carbon_mask is None:
        return out
    m = carbon_mask > 0
    if not np.any(m):
        return out
    color = np.array([230.0, 210.0, 0.0], dtype=np.float32)  # BGR teal-cyan
    out[m] = ((1.0 - alpha) * out[m].astype(np.float32) + alpha * color).astype(np.uint8)
    return out


def draw_accepted_ruler(
    img: np.ndarray,
    ruler_geom: Optional[Dict[str, Any]],
    accepted_x: Optional[float],
    safety_state: Optional[str],
) -> None:
    """
    Draws the 1000 mm carbon-strip reference ruler anchored strictly to `ruler_geom`
    along its PCA-fitted longitudinal axis with preserved labels:
    -500, -300, -200, 0, +200, +300, +500 mm.
    """
    if not ruler_geom:
        return

    top_y = float(ruler_geom["top_y"])
    cx = float(ruler_geom["center_x"])
    slope = float(ruler_geom.get("slope", 0.0))
    ticks = ruler_geom.get("ticks") or []
    if len(ticks) < 7:
        return

    def y_at(x_val: float) -> int:
        return int(round(top_y + slope * (x_val - cx)))

    xs = [float(t["x_px"]) for t in ticks]
    x_m500, x_m300, x_m200, x_0, x_p200, x_p300, x_p500 = xs

    col_abn = RULER_REGION_COLORS["ABNORMAL"]
    col_near = RULER_REGION_COLORS["NEAR_ABNORMAL"]
    col_norm = RULER_REGION_COLORS["NORMAL"]
    segments = [
        (x_m500, x_m300, col_abn),
        (x_m300, x_m200, col_near),
        (x_m200, x_p200, col_norm),
        (x_p200, x_p300, col_near),
        (x_p300, x_p500, col_abn),
    ]
    for x0, x1, col in segments:
        if x1 > x0:
            p0, p1 = (int(round(x0)), y_at(x0)), (int(round(x1)), y_at(x1))
            cv2.line(img, p0, p1, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.line(img, p0, p1, col, 2, cv2.LINE_AA)

    tick_colors = [col_abn, col_abn, col_near, (255, 255, 255), col_near, col_abn, col_abn]
    for tick, tcol in zip(ticks, tick_colors):
        tx_f = float(tick["x_px"])
        tx = int(round(tx_f))
        ty = y_at(tx_f)
        label = str(tick["label"])
        cv2.line(img, (tx, ty), (tx, ty - 8), tcol, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(img, label, (tx - tw // 2, ty - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, label, (tx - tw // 2, ty - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_measurement_panel(
    img: np.ndarray,
    stagger_mm: Optional[float],
    height_mm: Optional[float],
) -> None:
    """
    Renders ONE compact, clutter-free measurement panel displaying ONLY
    STAGGER and RELATIVE HEIGHT over the clean production video.
    """
    h, w = img.shape[:2]
    scale = max(1.0, h / 480.0)
    pad_x = int(round(10 * scale))
    pad_y = int(round(10 * scale))
    box_w = min(w - 2 * pad_x, int(round(230 * scale)))
    box_h = int(round(54 * scale))

    overlay = img.copy()
    cv2.rectangle(overlay, (pad_x, pad_y), (pad_x + box_w, pad_y + box_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.rectangle(img, (pad_x, pad_y), (pad_x + box_w, pad_y + box_h), (70, 80, 95), 1, cv2.LINE_AA)

    stag_txt = f"{float(stagger_mm):+.0f} mm" if stagger_mm is not None else "-- mm"
    height_txt = f"{float(height_mm):.0f} mm" if height_mm is not None else "-- mm"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44 * scale
    cv2.putText(img, f"STAGGER     : {stag_txt}", (pad_x + int(10 * scale), pad_y + int(21 * scale)), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"HEIGHT (REL): {height_txt}", (pad_x + int(10 * scale), pad_y + int(43 * scale)), font, font_scale, (215, 235, 255), 1, cv2.LINE_AA)


def draw_tracking_and_cp(
    bgr_frame: np.ndarray,
    det: Dict[str, Any],
    trk: Dict[str, Any],
    raw_color_bgr: Tuple[int, int, int],
    model_label: str,
    frame_idx: int,
    timestamp_s: float,
) -> np.ndarray:
    """
    Phase 3 clean production visualization:
    Draws ONLY:
      1. Accepted/smoothed carbon-strip horizontal indicator and -500..+500 mm ruler
      2. ONE medium-sized (~9-10 px diameter) solid circular contact-point marker colored by region
      3. ONE compact measurement panel showing ONLY STAGGER and RELATIVE HEIGHT
    Zero segmentation masks, mast/bridge/wire boxes, trails, crosshairs, or extra circles.
    """
    out = bgr_frame.copy()
    status = trk.get("measurement_status") or trk.get("tracking_status") or "UNAVAILABLE"

    if status != "UNAVAILABLE":
        stagger_info = trk.get("last_valid_stagger") or {}
        ruler_to_draw = (
            trk.get("display_ruler_geometry")
            if trk.get("display_ruler_geometry") is not None
            else trk.get("last_accepted_ruler_geometry")
        )
        draw_accepted_ruler(
            out,
            ruler_to_draw,
            trk.get("tracked_x"),
            stagger_info.get("safety_state"),
        )

        # Exactly ONE medium-sized (~10 px native diameter) solid circular marker colored by ruler region
        disp_x = trk.get("display_x") if trk.get("display_x") is not None else trk.get("tracked_x")
        disp_y = trk.get("display_y") if trk.get("display_y") is not None else trk.get("tracked_y")
        if disp_x is not None and disp_y is not None:
            tx, ty = int(round(disp_x)), int(round(disp_y))
            scale = max(1.0, out.shape[0] / 480.0)
            radius = max(4, int(round(5.0 * scale)))  # ~10 px diameter at 640x480
            cp_col = get_stagger_region_color(trk.get("stagger_mm"), stagger_info.get("safety_state"))
            cv2.circle(out, (tx, ty), radius, cp_col, -1, cv2.LINE_AA)
            cv2.circle(out, (tx, ty), radius, (0, 0, 0), 1, cv2.LINE_AA)

    _draw_measurement_panel(
        out,
        trk.get("stagger_mm") if status != "UNAVAILABLE" else None,
        trk.get("height_mm") if status != "UNAVAILABLE" else None,
    )
    return out


def render_side_by_side(
    base_frame: np.ndarray,
    full_frame: np.ndarray,
    frame_idx: int,
    timestamp_s: float,
    cp_diff_px: Optional[float],
) -> np.ndarray:
    hstack = np.hstack([base_frame, full_frame])
    header_h = 26
    canvas = np.zeros((hstack.shape[0] + header_h, hstack.shape[1], 3), dtype=np.uint8)
    canvas[:header_h] = (24, 24, 24)
    canvas[header_h:] = hstack
    diff_s = f"{cp_diff_px:.2f} px" if cp_diff_px is not None else "NA"
    title = f"COMPARISON | Frame {frame_idx} | t={timestamp_s:.2f}s | Accepted CP_Diff={diff_s}"
    cv2.putText(canvas, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (base_frame.shape[1], 0), (base_frame.shape[1], canvas.shape[0]), (200, 200, 200), 2)
    return canvas


def verify_output_video(video_path: Path, expected_frames: int) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen output video: {video_path}")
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
        raise RuntimeError(f"Output video decoded {decoded} frames, expected {expected_frames}")
    return {"path": str(video_path), "width": w, "height": h, "fps": fps, "decoded_frames": decoded}
