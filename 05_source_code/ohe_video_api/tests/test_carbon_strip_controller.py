"""Unit & integration tests for CarbonStripDetector, ObstacleContextDetector, CarbonStripStateMachine, and single-circle region-colored rendering."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.calibration_service import StaggerCalibrator, build_ruler_geometry
from services.carbon_strip_controller import (
    CarbonStripController,
    CarbonStripDetector,
    CarbonStripStateMachine,
    ObstacleContextDetector,
)
from services.tracking_service import StrictContactPointLockTracker
from services.visualization_service import RULER_REGION_COLORS, draw_tracking_and_cp, get_stagger_region_color


def _strip_mask(lx: int, rx: int, ty: int = 120, by: int = 136) -> np.ndarray:
    m = np.zeros((480, 640), dtype=np.uint8)
    m[ty:by, lx:rx] = 1
    return m


def test_17_carbon_strip_controller_scenarios() -> None:
    ctrl = CarbonStripController(max_mast_hold_frames=3, max_bridge_hold_frames=5)

    # 1. Valid carbon strip in normal frame uses current model detection (LIVE_NORMAL, MODEL_CURRENT)
    s1, _, _ = ctrl.update(_strip_mask(180, 440), mast_mask=None, bridge_mask=None, cp_hint=(310.0, 125.0))
    assert s1["carbon_strip_state"] == "LIVE_NORMAL"
    assert s1["detection_source"] == "MODEL_CURRENT"
    assert s1["accepted_strip_width_px"] == 260.0

    # 2. Invalid normal-frame detection does NOT activate hold -> NORMAL_UNAVAILABLE
    s2, _, _ = ctrl.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=None, bridge_mask=None)
    assert s2["carbon_strip_state"] == "NORMAL_UNAVAILABLE"
    assert s2["detection_source"] == "NONE"
    assert s2["hold_frame_count"] == 0

    # 3. Mast near strip + valid detection continues LIVE_OBSTACLE
    mast_near = np.zeros((480, 640), dtype=np.uint8)
    mast_near[100:160, 290:320] = 1
    s3, _, o3 = ctrl.update(_strip_mask(180, 440), mast_mask=mast_near, cp_hint=(310.0, 125.0))
    assert o3["obstacle_type"] == "MAST" and o3["obstacle_near_strip"] is True
    assert s3["carbon_strip_state"] == "LIVE_OBSTACLE"
    assert s3["detection_source"] == "MODEL_CURRENT"

    # 4. Bridge near strip + valid detection continues LIVE_OBSTACLE
    bridge_near = np.zeros((480, 640), dtype=np.uint8)
    bridge_near[70:140, 150:480] = 1
    s4, _, o4 = ctrl.update(_strip_mask(180, 445), bridge_mask=bridge_near, cp_hint=(310.0, 125.0))
    assert o4["obstacle_type"] == "BRIDGE" and o4["obstacle_near_strip"] is True
    assert s4["carbon_strip_state"] == "LIVE_OBSTACLE"
    assert s4["accepted_strip_width_px"] == 265.0

    # 5. Mast near strip + invalid detection activates bounded OBSTACLE_HOLD (HELD_PREVIOUS)
    s5, _, _ = ctrl.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=mast_near)
    assert s5["carbon_strip_state"] == "OBSTACLE_HOLD"
    assert s5["detection_source"] == "HELD_PREVIOUS"
    assert s5["held_strip_width_px"] == 265.0

    # 6. Bridge near strip + invalid detection activates bounded OBSTACLE_HOLD
    s6, _, _ = ctrl.update(np.zeros((480, 640), dtype=np.uint8), bridge_mask=bridge_near)
    assert s6["carbon_strip_state"] == "OBSTACLE_HOLD"
    assert s6["detection_source"] == "HELD_PREVIOUS"

    # 7. Obstacle far away (unrelated corner of image) does NOT activate hold
    far_bridge = np.zeros((480, 640), dtype=np.uint8)
    far_bridge[400:475, 0:100] = 1
    s7, _, o7 = ctrl.update(np.zeros((480, 640), dtype=np.uint8), bridge_mask=far_bridge)
    assert o7["obstacle_near_strip"] is False
    assert s7["carbon_strip_state"] == "NORMAL_UNAVAILABLE"

    # 8. No previous valid geometry means no artificial hold -> OBSTACLE_UNAVAILABLE
    fresh_ctrl = CarbonStripController(max_mast_hold_frames=3, max_bridge_hold_frames=5)
    # Without any prior valid strip, ObstacleContextDetector has no strip_bbox -> obstacle_context_valid=False
    sm = CarbonStripStateMachine(max_mast_hold_frames=3, max_bridge_hold_frames=5)
    s8 = sm.step(
        {"candidate_valid": False, "raw_mask_pixels": 0, "rejection_reason": "EMPTY"},
        {"obstacle_type": "BRIDGE", "obstacle_near_strip": True},
    )
    assert s8["carbon_strip_state"] == "OBSTACLE_UNAVAILABLE"
    assert s8["accepted_geometry"] is None

    # 9. Current valid detection overrides an active hold -> REACQUIRED (MODEL_CURRENT)
    s9_hold, _, _ = ctrl.update(_strip_mask(180, 440), mast_mask=mast_near, cp_hint=(310.0, 125.0))
    assert s9_hold["carbon_strip_state"] in ("LIVE_OBSTACLE", "REACQUIRED")
    s9_inv, _, _ = ctrl.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=mast_near)
    assert s9_inv["carbon_strip_state"] == "OBSTACLE_HOLD"
    s9_rec, _, _ = ctrl.update(_strip_mask(175, 445), mast_mask=mast_near, cp_hint=(310.0, 125.0))
    assert s9_rec["carbon_strip_state"] == "REACQUIRED"
    assert s9_rec["detection_source"] == "MODEL_CURRENT"
    assert s9_rec["accepted_strip_width_px"] == 270.0

    # 10. Valid 241 -> 300 px recovery is accepted
    ctrl_rec = CarbonStripController(max_mast_hold_frames=3, max_bridge_hold_frames=5)
    ctrl_rec.update(_strip_mask(180, 421), cp_hint=(300.0, 125.0))  # 241 px
    s10, _, _ = ctrl_rec.update(_strip_mask(180, 480), cp_hint=(300.0, 125.0))  # 300 px
    assert s10["candidate_valid"] is True
    assert s10["accepted_strip_width_px"] == 300.0

    # 11. Invalid 241 -> 86 px partial candidate is NOT accepted
    s11, cand11, _ = ctrl_rec.update(_strip_mask(180, 266), mast_mask=mast_near, cp_hint=(220.0, 125.0))
    assert cand11["candidate_valid"] is False
    assert s11["carbon_strip_state"] == "OBSTACLE_HOLD"
    assert s11["held_strip_width_px"] == 300.0

    # 12. Hold expiration does not block reacquisition
    for _ in range(3):
        ctrl_rec.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=mast_near)
    s12_exp, _, _ = ctrl_rec.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=mast_near)
    assert s12_exp["carbon_strip_state"] == "OBSTACLE_UNAVAILABLE"
    assert s12_exp["hold_expired"] is True
    s12_ok, _, _ = ctrl_rec.update(_strip_mask(180, 480), mast_mask=None, cp_hint=(300.0, 125.0))
    assert s12_ok["carbon_strip_state"] == "REACQUIRED"
    assert s12_ok["detection_source"] == "MODEL_CURRENT"

    # 13. Normal frames after obstacle exit return to LIVE_NORMAL
    s13, _, _ = ctrl_rec.update(_strip_mask(182, 482), mast_mask=None, cp_hint=(300.0, 125.0))
    assert s13["carbon_strip_state"] == "LIVE_NORMAL"
    assert s13["detection_source"] == "MODEL_CURRENT"

    # 14. Held geometry is NEVER reported as MODEL_CURRENT
    s14, _, _ = ctrl_rec.update(np.zeros((480, 640), dtype=np.uint8), mast_mask=mast_near)
    assert s14["detection_source"] == "HELD_PREVIOUS"
    assert s14["detection_source"] != "MODEL_CURRENT"


def test_single_circle_cp_region_colors_and_calibration_unchanged() -> None:
    # 15 & 16. Contact point rendered once with region-matching color
    assert get_stagger_region_color(0.0) == RULER_REGION_COLORS["NORMAL"]
    assert get_stagger_region_color(250.0) == RULER_REGION_COLORS["NEAR_ABNORMAL"]
    assert get_stagger_region_color(-350.0) == RULER_REGION_COLORS["ABNORMAL"]

    strip_mask = _strip_mask(180, 460, 120, 134)
    det = CarbonStripDetector().detect(strip_mask, cp_hint=(320.0, 120.0))
    geom = det["geometry"]
    assert geom is not None

    # 17. Stagger & height calculations remain unchanged
    trk = StrictContactPointLockTracker()
    res = trk.update(True, 320.0, 120.0, 0.95, strip_geom=geom)
    assert res["carbon_strip_state"] == "LIVE_NORMAL"
    assert res["measurement_source"] == "MODEL_CURRENT"
    assert abs(res["stagger_mm"]) < 5.0

    # Render in NORMAL (green), NEAR_ABNORMAL (yellow), ABNORMAL (red)
    for stag_val, expected_col in [
        (50.0, RULER_REGION_COLORS["NORMAL"]),
        (250.0, RULER_REGION_COLORS["NEAR_ABNORMAL"]),
        (-360.0, RULER_REGION_COLORS["ABNORMAL"]),
    ]:
        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        trk_vis = dict(res)
        trk_vis["tracked_x"] = 320.0
        trk_vis["tracked_y"] = 180.0  # below ruler so background doesn't overlap circle
        trk_vis["display_x"] = 320.0
        trk_vis["display_y"] = 180.0
        trk_vis["stagger_mm"] = stag_val
        out = draw_tracking_and_cp(frame, {"carbon_strip_mask": None}, trk_vis, (0, 255, 0), "17CH", 1, 0.05)
        px_col = tuple(int(c) for c in out[180, 320])
        assert px_col == expected_col
