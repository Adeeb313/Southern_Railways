"""Phase 8: Unit tests for ConfidenceAdaptiveOneEuroFilter, strict separation, and rendering."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.calibration_service import (
    StaggerCalibrator,
    build_ruler_geometry,
    extract_carbon_strip_geometry,
    extract_carbon_strip_geometry_with_diagnostics,
)
from services.display_filter import CarbonStripDisplayFilter, ConfidenceAdaptiveOneEuroFilter
from services.tracking_service import StrictContactPointLockTracker
from services.visualization_service import draw_tracking_and_cp


def test_one_euro_reduces_jitter_and_tracks_ramp() -> None:
    flt = ConfidenceAdaptiveOneEuroFilter(enabled=True, min_cutoff=1.2, beta=0.08, d_cutoff=1.0)
    rng = np.random.default_rng(42)
    raw_pts, disp_pts = [], []
    # Stationary with +/- 1.5 px jitter
    for i in range(40):
        ax = 320.0 + float(rng.normal(0.0, 1.5))
        ay = 120.0 + float(rng.normal(0.0, 1.0))
        dx, dy = flt.update(ax, ay, 0.90, i * 0.05, "ACCEPTED")
        raw_pts.append((ax, ay))
        disp_pts.append((dx, dy))

    raw_step = [math.hypot(raw_pts[i][0] - raw_pts[i - 1][0], raw_pts[i][1] - raw_pts[i - 1][1]) for i in range(1, len(raw_pts))]
    disp_step = [math.hypot(disp_pts[i][0] - disp_pts[i - 1][0], disp_pts[i][1] - disp_pts[i - 1][1]) for i in range(1, len(disp_pts))]
    assert np.mean(disp_step) < np.mean(raw_step) * 0.65, "One Euro filter should significantly reduce jitter"

    # Genuine movement ramp (4 px/frame) should remain responsive
    for j in range(15):
        t = (40 + j) * 0.05
        ax = 320.0 + j * 4.0
        dx, _ = flt.update(ax, 120.0, 0.95, t, "ACCEPTED")
    assert abs(dx - (320.0 + 14 * 4.0)) < 10.0, "Filter should respond to genuine movement without excessive lag"


def test_holds_and_reacquisition_isolation() -> None:
    flt = ConfidenceAdaptiveOneEuroFilter(enabled=True)
    dx0, dy0 = flt.update(300.0, 115.0, 0.9, 0.0, "ACCEPTED")
    assert (dx0, dy0) == (300.0, 115.0)

    # LOCKED_JUMP, BRIDGE_HOLD, MAST_HOLD freeze display coordinate
    for st, t in [("LOCKED_JUMP", 0.05), ("BRIDGE_HOLD", 0.10), ("MAST_HOLD", 0.15)]:
        hx, hy = flt.update(340.0, 140.0, 0.9, t, st)
        assert (hx, hy) == (dx0, dy0), f"{st} must freeze display_cp"

    # REACQUIRING keeps held display_cp (or None if uninitialized)
    rx, ry = flt.update(340.0, 140.0, 0.9, 0.20, "REACQUIRING")
    assert (rx, ry) == (dx0, dy0)

    # Reacquisition to ACCEPTED initializes directly at newly accepted coord (no blending with 300.0)
    ax, ay = flt.update(340.0, 140.0, 0.9, 0.25, "ACCEPTED")
    assert (ax, ay) == (340.0, 140.0)

    # UNAVAILABLE resets filter
    ux, uy = flt.update(None, None, 0.0, 0.30, "UNAVAILABLE")
    assert (ux, uy) == (None, None)


def test_measurement_and_stagger_unchanged_by_display_filter() -> None:
    strip_mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.line(strip_mask, (180, 120), (460, 124), 1, thickness=12)
    geom = extract_carbon_strip_geometry(strip_mask)
    assert geom is not None

    trk_a = StrictContactPointLockTracker()
    trk_b = StrictContactPointLockTracker()
    flt = ConfidenceAdaptiveOneEuroFilter(enabled=True)

    res_a = trk_a.update(True, 330.0, 121.0, 0.92, strip_geom=geom)
    res_b = trk_b.update(True, 330.0, 121.0, 0.92, strip_geom=geom)
    dx, dy = flt.update(res_b["tracked_x"], res_b["tracked_y"], 0.92, 0.05, res_b["measurement_status"])
    res_b["display_x"], res_b["display_y"] = dx, dy

    assert res_a["tracked_x"] == res_b["tracked_x"]
    assert res_a["stagger_mm"] == res_b["stagger_mm"]
    assert res_a["height_mm"] == res_b["height_mm"]


def test_no_yellow_trail_and_aligned_ruler_rendering() -> None:
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)
    strip_mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.line(strip_mask, (180, 125), (460, 118), 1, thickness=12)  # slightly rotated strip
    geom = extract_carbon_strip_geometry(strip_mask)
    ruler = build_ruler_geometry(geom)
    stagger = StaggerCalibrator().compute(320.0, geom, "LEFT")

    det = {"carbon_strip_mask": strip_mask}
    trk = {
        "measurement_status": "ACCEPTED",
        "tracking_status": "ACCEPTED",
        "contact_point_locked": False,
        "tracked_x": 320.0,
        "tracked_y": 121.0,
        "display_x": 322.0,
        "display_y": 121.0,
        "last_accepted_ruler_geometry": ruler,
        "last_valid_stagger": stagger,
        "stagger_mm": stagger["stagger_mm"],
        "height_mm": 5500.0,
        # Even if trajectory is populated, yellow trail must NOT be drawn!
        "trajectory": [(100.0, 300.0), (200.0, 300.0), (280.0, 300.0)],
    }
    vis = draw_tracking_and_cp(frame, det, trk, (0, 255, 0), "MIX 16-CH", 10, 0.5)
    # Pixel at (150, 300) was on the fake trajectory at y=300; must remain background gray (180,180,180), NOT yellow (0,215,255)
    b, g, r = [int(v) for v in vis[300, 150]]
    assert (b, g, r) == (180, 180, 180), f"Yellow history trail should be removed, got BGR={(b, g, r)}"


def test_cantilever_fp_not_merged_and_rejected() -> None:
    mask = np.zeros((480, 640), dtype=np.uint8)
    # Real carbon strip (x=191..453, y=81..106, w=262, h=25)
    mask[81:106, 191:453] = 1
    # Upper-left cantilever FP 27px away (x=4..164, y=93..99, w=160, h=6)
    mask[93:99, 4:164] = 1
    # Lower-left cantilever FP (x=0..75, y=216..221, w=75, h=5)
    mask[216:221, 0:75] = 1

    geom, diag = extract_carbon_strip_geometry_with_diagnostics(mask, cp_hint=(277.0, 86.0))
    assert geom is not None
    assert diag["validation_status"] == "VALID"
    assert geom["left_x"] == 191.0 and geom["right_x"] == 453.0
    assert geom["width_px"] == 262.0

    # If ONLY thin cantilever tube exists, it must be REJECTED (never used for stagger)
    cant_only = np.zeros((480, 640), dtype=np.uint8)
    cant_only[93:99, 4:164] = 1
    geom_rej, diag_rej = extract_carbon_strip_geometry_with_diagnostics(cant_only, cp_hint=(100.0, 95.0))
    assert geom_rej is None
    assert diag_rej["validation_status"] == "REJECTED"
    assert diag_rej["rejection_reason"]


def _make_strip(lx: float, rx: float, top_y: float = 87.0) -> dict:
    w = rx - lx
    return {
        "left_x": lx,
        "right_x": rx,
        "center_x": lx + 0.5 * w,
        "width_px": w,
        "top_y": top_y,
        "bottom_y": top_y + 18.0,
        "slope": 0.0,
        "angle_deg": 0.0,
        "area_px": int(w * 18),
        "valid": True,
    }


def test_strip_continuity_frame10813_and_edge_cases() -> None:
    trk = StrictContactPointLockTracker(strip_max_width_diff_frac=0.20, strip_anchor_tol_px=5.0, strip_max_hold_frames=3)

    # 1. Missing previous geometry -> UNAVAILABLE, no fabricated stagger
    r0 = trk.update(True, 274.0, 86.0, 0.95, strip_geom=None)
    assert r0["measurement_status"] == "UNAVAILABLE"
    assert r0["strip_geometry_status"] == "UNAVAILABLE"
    assert r0["stagger_mm"] is None

    # 2. Normal 259-262 px strips
    r1 = trk.update(True, 274.0, 86.0, 0.95, strip_geom=_make_strip(193.0, 452.0))
    assert r1["strip_geometry_status"] == "VALID"
    assert r1["tracked_x"] == 274.0

    # 3. Frame 10813 in NORMAL scene (no obstacle) uses live model geometry; with obstacle + invalid candidate -> OBSTACLE_HOLD
    r_frag_obs = trk.update(True, 277.0, 86.0, 0.95, strip_geom=None, mast_detected=True)
    assert r_frag_obs["strip_geometry_status"] == "STRIP_GEOMETRY_HOLD"
    assert r_frag_obs["carbon_strip_state"] == "OBSTACLE_HOLD"
    assert r_frag_obs["last_accepted_carbon_strip"]["width_px"] == 259.0

    # 4. Reacquisition on next valid frame resets hold count
    r_rec = trk.update(True, 274.0, 86.0, 0.95, strip_geom=_make_strip(191.0, 453.0))
    assert r_rec["strip_geometry_status"] == "VALID"
    assert r_rec["carbon_strip_state"] == "REACQUIRED"
    assert r_rec["strip_geometry_hold_count"] == 0

    # 5. Both-edge movement (> 5px on both left and right) is accepted as genuine geometry change
    r_both = trk.update(True, 274.0, 86.0, 0.95, strip_geom=_make_strip(215.0, 425.0))
    assert r_both["strip_geometry_status"] == "VALID"
    assert r_both["last_accepted_carbon_strip"]["width_px"] == 210.0

    # 6. Repeated invalid candidate under obstacle exceeding max_hold_frames=15 expires to UNAVAILABLE
    trk_exp = StrictContactPointLockTracker(max_hold_frames=3, bridge_max_hold_frames=3)
    trk_exp.update(True, 274.0, 86.0, 0.95, strip_geom=_make_strip(193.0, 452.0))
    for _ in range(3):
        rh = trk_exp.update(True, 274.0, 86.0, 0.95, strip_geom=None, mast_detected=True)
        assert rh["strip_geometry_status"] == "STRIP_GEOMETRY_HOLD"
    r_exp = trk_exp.update(True, 274.0, 86.0, 0.95, strip_geom=None, mast_detected=True)
    assert r_exp["strip_geometry_status"] == "UNAVAILABLE"
    assert r_exp["measurement_status"] == "UNAVAILABLE"
    assert r_exp["stagger_mm"] is None


def test_mast_and_bridge_collinear_fragment_grouping() -> None:
    # Mast-split strip (cf. frame 10651): two collinear halves (163..276 and 313..450)
    mask_mast = np.zeros((480, 640), dtype=np.uint8)
    mask_mast[100:118, 163:276] = 1
    mask_mast[100:119, 313:450] = 1
    carb_prob = np.where(mask_mast > 0, 0.92, 0.05).astype(np.float32)
    cant_prob = np.full((480, 640), 0.02, dtype=np.float32)

    geom_mast, diag_mast = extract_carbon_strip_geometry_with_diagnostics(
        mask_mast,
        carbon_prob=carb_prob,
        cantilever_prob=cant_prob,
        cp_hint=(290.0, 108.0),
    )
    assert geom_mast is not None
    assert geom_mast["left_x"] == 163.0
    assert geom_mast["right_x"] == 450.0
    assert geom_mast["width_px"] == 287.0
    assert len(diag_mast.get("grouped_fragment_ids", [])) == 2

    # Bridge-split strip (cf. frame 3818): 3 collinear fragments including <80px side pieces
    mask_bridge = np.zeros((480, 640), dtype=np.uint8)
    mask_bridge[120:129, 219:242] = 1
    mask_bridge[120:133, 272:374] = 1
    mask_bridge[120:136, 371:446] = 1
    carb_prob_b = np.where(mask_bridge > 0, 0.90, 0.05).astype(np.float32)
    geom_bridge, diag_bridge = extract_carbon_strip_geometry_with_diagnostics(
        mask_bridge,
        carbon_prob=carb_prob_b,
        cantilever_prob=cant_prob,
        cp_hint=(320.0, 125.0),
    )
    assert geom_bridge is not None
    assert geom_bridge["left_x"] == 219.0
    assert geom_bridge["right_x"] == 446.0
    assert geom_bridge["width_px"] == 227.0
    assert len(diag_bridge.get("grouped_fragment_ids", [])) >= 2


def test_collinear_grouping_still_rejects_cantilever_fp() -> None:
    # Frame 10810 pattern: main strip (191..453, h=25) + thin upper-left cantilever (4..164, h=6)
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[81:106, 191:453] = 1
    mask[93:99, 4:164] = 1
    carb_prob = np.where(mask > 0, 0.88, 0.05).astype(np.float32)
    cant_prob = np.full((480, 640), 0.02, dtype=np.float32)

    geom, diag = extract_carbon_strip_geometry_with_diagnostics(
        mask,
        carbon_prob=carb_prob,
        cantilever_prob=cant_prob,
        cp_hint=(277.0, 86.0),
    )
    assert geom is not None
    assert geom["left_x"] == 191.0
    assert geom["right_x"] == 453.0
    assert geom["width_px"] == 262.0
    assert "grouped_fragment_ids" not in diag


def test_severe_partial_shrink_and_mast_bridge_hold_recovery() -> None:
    trk = StrictContactPointLockTracker(
        max_hold_frames=12,
        bridge_max_hold_frames=20,
        strip_max_hold_frames=5,
    )
    # Normal acquisition at 261 px
    r0 = trk.update(True, 300.0, 100.0, 0.95, strip_geom=_make_strip(191.0, 452.0))
    assert r0["measurement_status"] == "ACCEPTED"
    assert r0["last_accepted_carbon_strip"]["width_px"] == 261.0

    # Missing/invalid strip near mast holds via OBSTACLE_HOLD, then recovers
    for _ in range(7):
        rh = trk.update(
            True, 299.0, 100.0, 0.90,
            strip_geom=None,
            mast_detected=True,
        )
        assert rh["strip_geometry_status"] == "STRIP_GEOMETRY_HOLD"
        assert rh["carbon_strip_state"] == "OBSTACLE_HOLD"
        assert rh["last_accepted_carbon_strip"]["width_px"] == 261.0

    # Missing strip (EMPTY_CARBON_MASK) under bridge holds via BRIDGE_HOLD, then recovers
    rb = trk.update(True, 300.0, 100.0, 0.0, strip_geom=None, bridge_seg_frac=0.55)
    assert rb["measurement_status"] in ("BRIDGE_HOLD", "LOCKED_JUMP")
    assert rb["last_accepted_carbon_strip"]["width_px"] == 261.0

    r_rec = trk.update(True, 301.0, 100.0, 0.95, strip_geom=_make_strip(191.0, 452.0))
    assert r_rec["strip_geometry_status"] == "VALID"
    assert r_rec["measurement_status"] == "ACCEPTED"
    assert r_rec["last_accepted_carbon_strip"]["width_px"] == 261.0


def test_strip_recovery_growth_and_no_expiry_deadlock() -> None:
    trk = StrictContactPointLockTracker(
        max_hold_frames=3,
        bridge_max_hold_frames=3,
    )
    # 1. Partial strip (262 px, 136..398)
    r0 = trk.update(True, 300.0, 190.0, 0.95, strip_geom=_make_strip(136.0, 398.0, top_y=190.0))
    assert r0["measurement_status"] == "ACCEPTED"
    assert r0["diagnostic_code"] == "TRACKER_ACCEPTED"

    # 2. Full strip recovers (326 px, 136..462, left edge anchored at 136) -> must ACCEPT, not reject as fragmentation!
    r_grow = trk.update(True, 301.0, 190.0, 0.95, strip_geom=_make_strip(136.0, 462.0, top_y=190.0))
    assert r_grow["strip_geometry_status"] == "VALID"
    assert r_grow["measurement_status"] == "ACCEPTED"
    assert r_grow["last_accepted_carbon_strip"]["width_px"] == 326.0

    # 3. Sustained invalid candidate under mast triggers OBSTACLE_UNAVAILABLE, then next valid strip reacquires cleanly (no deadlock!)
    for _ in range(3):
        rh = trk.update(True, 301.0, 190.0, 0.95, strip_geom=None, mast_detected=True)
        assert rh["strip_geometry_status"] == "STRIP_GEOMETRY_HOLD"
        assert rh["carbon_strip_state"] == "OBSTACLE_HOLD"

    r_exp = trk.update(True, 301.0, 190.0, 0.95, strip_geom=None, mast_detected=True)
    assert r_exp["measurement_status"] == "UNAVAILABLE"
    assert r_exp["carbon_strip_state"] == "OBSTACLE_UNAVAILABLE"

    r_reacq = trk.update(True, 301.0, 190.0, 0.95, strip_geom=_make_strip(136.0, 464.0, top_y=190.0))
    assert r_reacq["strip_geometry_status"] == "VALID"
    assert r_reacq["carbon_strip_state"] == "REACQUIRED"
    assert r_reacq["measurement_status"] == "ACCEPTED"
    assert r_reacq["last_accepted_carbon_strip"]["width_px"] == 328.0


def test_carbon_strip_display_filter_smoothing_holds_resets_and_separation() -> None:
    flt = CarbonStripDisplayFilter(enabled=True, min_cutoff=1.2, beta=0.08, d_cutoff=1.0)
    rng = np.random.default_rng(7)
    raw_cx, disp_cx, raw_w, disp_w, raw_y, disp_y = [], [], [], [], [], []

    for i in range(40):
        cx = 320.0 + float(rng.normal(0.0, 1.8))
        ty = 120.0 + float(rng.normal(0.0, 1.2))
        w = 270.0 + float(rng.normal(0.0, 3.0))
        sl = float(rng.normal(0.0, 0.008))
        sg = {
            "left_x": cx - 0.5 * w,
            "right_x": cx + 0.5 * w,
            "center_x": cx,
            "width_px": w,
            "top_y": ty,
            "slope": sl,
            "angle_deg": math.degrees(math.atan(sl)),
            "valid": True,
        }
        r = flt.update(sg, 0.92, i * 0.05, "ACCEPTED", detection_source="MODEL_CURRENT", track_id=1)
        assert r is not None
        raw_cx.append(cx); disp_cx.append(r["center_x"])
        raw_w.append(w); disp_w.append(r["width_px"])
        raw_y.append(ty); disp_y.append(r["top_y"])

    raw_cx_step = np.mean([abs(raw_cx[i] - raw_cx[i - 1]) for i in range(1, len(raw_cx))])
    disp_cx_step = np.mean([abs(disp_cx[i] - disp_cx[i - 1]) for i in range(1, len(disp_cx))])
    raw_w_step = np.mean([abs(raw_w[i] - raw_w[i - 1]) for i in range(1, len(raw_w))])
    disp_w_step = np.mean([abs(disp_w[i] - disp_w[i - 1]) for i in range(1, len(disp_w))])
    raw_y_step = np.mean([abs(raw_y[i] - raw_y[i - 1]) for i in range(1, len(raw_y))])
    disp_y_step = np.mean([abs(disp_y[i] - disp_y[i - 1]) for i in range(1, len(disp_y))])
    assert disp_cx_step < raw_cx_step * 0.65
    assert disp_w_step < raw_w_step * 0.65
    assert disp_y_step < raw_y_step * 0.65

    # Freeze during hold without corrupting stored filter state
    held_prev = flt.update(
        {"center_x": 360.0, "top_y": 150.0, "width_px": 180.0, "slope": 0.0, "valid": True},
        0.20, 2.05, "BRIDGE_HOLD", detection_source="HELD_PREVIOUS", track_id=1,
    )
    assert held_prev is not None and abs(held_prev["center_x"] - disp_cx[-1]) < 1e-6

    # Reacquire snaps cleanly & track_id change resets
    r_reacq = flt.update(
        {"center_x": 335.0, "top_y": 122.0, "width_px": 272.0, "slope": 0.01, "valid": True},
        0.95, 2.10, "ACCEPTED", detection_source="MODEL_CURRENT", track_id=1,
    )
    assert r_reacq is not None and r_reacq["center_x"] == 335.0

    # UNAVAILABLE resets filter completely
    assert flt.update(None, 0.0, 2.15, "UNAVAILABLE") is None
    r_tc = flt.update(
        {"center_x": 310.0, "top_y": 118.0, "width_px": 265.0, "slope": 0.0, "valid": True},
        0.95, 2.20, "ACCEPTED", detection_source="MODEL_CURRENT", track_id=2,
    )
    assert r_tc is not None and r_tc["center_x"] == 310.0
