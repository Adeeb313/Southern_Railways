"""Phase 3 regression tests for minimal OHE-MRI visualization, ruler, single CP marker, and Phase 1->2->3 wiring."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.calibration_service import (
    HeightCalibrator,
    StaggerCalibrator,
    build_ruler_geometry,
    extract_carbon_strip_geometry,
)
from services.display_filter import CarbonStripDisplayFilter, ConfidenceAdaptiveOneEuroFilter
from services.tracking_service import StrictContactPointLockTracker
from services.visualization_service import (
    RULER_REGION_COLORS,
    draw_tracking_and_cp,
    get_stagger_region_color,
    get_stagger_region_id,
)


def _make_strip_and_det(lx: int = 190, rx: int = 450, y0: int = 140, y1: int = 160, cp_x: float = 280.0, cp_y: float = 148.0):
    strip_mask = np.zeros((480, 640), dtype=np.uint8)
    strip_mask[y0:y1, lx:rx] = 1
    geom = extract_carbon_strip_geometry(strip_mask)
    assert geom is not None
    det = {
        "carbon_strip_valid": True,
        "carbon_strip_mask": strip_mask,
        "carbon_strip_geometry": geom,
        "carbon_strip_bbox": (float(lx), float(y0), float(rx), float(y1)),
        "carbon_strip_confidence": 0.92,
        "carbon_strip_px": int(strip_mask.sum()),
        "carbon_strip_width_px": float(geom["width_px"]),
        "contact_point_valid": True,
        "contact_point_x": cp_x,
        "contact_point_y": cp_y,
        "contact_point_confidence": 0.91,
        "head_c_x": cp_x,
        "head_c_y": cp_y,
        "head_c_conf": 0.91,
        "ohe_mast_mask_orig": np.zeros((480, 640), dtype=np.uint8),
        "bridge_mask_orig": np.zeros((480, 640), dtype=np.uint8),
        "portal_gantry_mask_orig": np.zeros((480, 640), dtype=np.uint8),
        "wire_candidate_count": 1,
        "detected": True,
        "raw_x": cp_x,
        "raw_y": cp_y,
        "confidence": 0.91,
        "selected_wire_id": 14,
    }
    return strip_mask, geom, det


def test_clean_overlay_no_seg_mask_no_full_top_bar_no_second_circle() -> None:
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    strip_mask, geom, det = _make_strip_and_det(lx=190, rx=450, y0=140, y1=160, cp_x=370.0, cp_y=150.0)
    ruler = build_ruler_geometry(geom)
    assert ruler is not None
    ticks = ruler["ticks"]
    assert [t["label"] for t in ticks] == ["-500", "-300", "-200", "0", "+200", "+300", "+500"]

    stagger = StaggerCalibrator().compute(370.0, geom, "LEFT")
    trk = {
        "measurement_status": "ACCEPTED",
        "tracking_status": "TRACKING",
        "contact_point_locked": False,
        "tracked_x": 370.0,
        "tracked_y": 150.0,
        "display_x": 370.0,
        "display_y": 150.0,
        "last_accepted_ruler_geometry": ruler,
        "last_valid_stagger": stagger,
        "stagger_mm": stagger["stagger_mm"],
        "height_mm": 5498.0,
    }
    vis = draw_tracking_and_cp(frame, det, trk, (0, 255, 0), "FULL MULTI-TASK", 10, 0.5)

    # 1. Zero segmentation mask overlay: pixels inside carbon_strip mask below the ruler line (y=157, x=250) stay background gray
    b, g, r = [int(v) for v in vis[157, 250]]
    assert (b, g, r) == (180, 180, 180), f"Unexpected mask overlay pixel at strip body: {(b, g, r)}"

    # 2. Compact corner measurement panel only on top-left (x=10..240); top-right (x=420, y=20) stays unmodified background
    b_top, g_top, r_top = [int(v) for v in vis[20, 420]]
    assert (b_top, g_top, r_top) == (180, 180, 180), f"Full-width HUD bar should not exist, got {(b_top, g_top, r_top)}"

    # 3. No white center dot circle at 0 mm mark (pixel 3 px below center ruler line at cx=320, y=144 stays gray)
    cx = int(round(geom["center_x"]))
    cy_below = int(round(geom["top_y"])) + 4
    b_c, g_c, r_c = [int(v) for v in vis[cy_below, cx]]
    assert (b_c, g_c, r_c) == (180, 180, 180), f"Found extra circle/pixel below 0 mm mark: {(b_c, g_c, r_c)}"

    # 4. Single CP circle colored exactly by its stagger region
    expected_col = get_stagger_region_color(stagger["stagger_mm"], stagger["safety_state"])
    cp_bgr = tuple(int(v) for v in vis[150, 370])
    assert cp_bgr == expected_col


def test_cp_region_color_transitions_match_ruler() -> None:
    assert get_stagger_region_id(0.0) == "NORMAL"
    assert get_stagger_region_color(120.0) == RULER_REGION_COLORS["NORMAL"]
    assert get_stagger_region_id(250.0) == "NEAR_ABNORMAL"
    assert get_stagger_region_color(-250.0) == RULER_REGION_COLORS["NEAR_ABNORMAL"]
    assert get_stagger_region_id(-350.0) == "ABNORMAL"
    assert get_stagger_region_color(350.0) == RULER_REGION_COLORS["ABNORMAL"]


def test_unavailable_hides_ruler_and_cp_and_keeps_panel_clean() -> None:
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    _, _, det = _make_strip_and_det()
    trk = {
        "measurement_status": "UNAVAILABLE",
        "tracking_status": "LOST",
        "stagger_mm": None,
        "height_mm": None,
    }
    vis = draw_tracking_and_cp(frame, det, trk, (0, 255, 0), "FULL MULTI-TASK", 1, 0.05)
    # Strip & CP region stay unmodified background
    assert tuple(int(v) for v in vis[140, 320]) == (180, 180, 180)
    assert tuple(int(v) for v in vis[148, 280]) == (180, 180, 180)


def test_phase1_phase2_phase3_unified_pipeline_and_formulas_unchanged() -> None:
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    _, geom, det_live = _make_strip_and_det(cp_x=310.0, cp_y=148.0)
    ref_stag = StaggerCalibrator().compute(310.0, geom, "LEFT")
    ref_height = HeightCalibrator().compute(geom, ref_stag["mm_per_px_x"])

    tracker = StrictContactPointLockTracker(mast_side="LEFT")
    cp_filter = ConfidenceAdaptiveOneEuroFilter(enabled=True)
    strip_filter = CarbonStripDisplayFilter(enabled=True)

    # Frame 1: normal live detection
    trk1 = tracker.update(True, 310.0, 148.0, 0.91, strip_geom=geom, bgr_frame=frame, phase1_det=det_live)
    assert trk1["measurement_status"] == "ACCEPTED"
    assert trk1["stagger_mm"] == ref_stag["stagger_mm"]
    assert trk1["height_mm"] == ref_height["height_mm"]
    trk1["display_x"], trk1["display_y"] = cp_filter.update(trk1["tracked_x"], trk1["tracked_y"], 0.91, 0.0, "ACCEPTED")
    trk1["display_ruler_geometry"] = strip_filter.update(trk1["last_accepted_carbon_strip"], 0.91, 0.0, "ACCEPTED", detection_source=trk1["detection_source"], track_id=trk1["track_id"])
    vis1 = draw_tracking_and_cp(frame, det_live, trk1, (0, 255, 0), "FULL MULTI-TASK", 0, 0.0)
    assert tuple(int(v) for v in vis1[148, 310]) == get_stagger_region_color(trk1["stagger_mm"], trk1["stagger_zone"])

    # Frame 2: bridge occlusion holds last valid strip & CP cleanly without flicker
    det_bridge = dict(det_live)
    bmask = np.zeros((480, 640), dtype=np.uint8)
    bmask[50:250, 120:520] = 1
    det_bridge.update({
        "carbon_strip_valid": False,
        "carbon_strip_geometry": None,
        "carbon_strip_bbox": None,
        "contact_point_valid": False,
        "contact_point_x": None,
        "contact_point_y": None,
        "bridge_mask_orig": bmask,
        "detected": False,
        "raw_x": None,
        "raw_y": None,
    })
    trk2 = tracker.update(False, None, None, 0.0, strip_geom=None, bgr_frame=frame, phase1_det=det_bridge)
    assert trk2["measurement_status"] == "BRIDGE_HOLD"
    assert trk2["tracked_x"] == trk1["tracked_x"]
    assert trk2["stagger_mm"] == ref_stag["stagger_mm"]
