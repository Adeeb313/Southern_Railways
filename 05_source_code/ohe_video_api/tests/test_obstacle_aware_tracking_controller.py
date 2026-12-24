"""Phase 2 tests: ObstacleAwareTrackingController covering all 11 required scenarios."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.obstacle_aware_tracking_controller import ObstacleAwareTrackingController


def _det(
    strip_valid: bool = True,
    width_px: float = 260.0,
    cx: float = 320.0,
    top_y: float = 120.0,
    cp_valid: bool = True,
    cp_x: Optional[float] = 320.0,
    cp_y: Optional[float] = 120.0,
    ohe_mast_mask: Optional[np.ndarray] = None,
    bridge_mask: Optional[np.ndarray] = None,
    portal_mask: Optional[np.ndarray] = None,
    wire_count: int = 1,
) -> Dict[str, Any]:
    half_w = width_px * 0.5
    sg = (
        {
            "left_x": cx - half_w,
            "right_x": cx + half_w,
            "center_x": cx,
            "width_px": width_px,
            "top_y": top_y,
            "bottom_y": top_y + 15.0,
            "slope": 0.0,
            "angle_deg": 0.0,
            "valid": True,
        }
        if strip_valid
        else None
    )
    return {
        "carbon_strip_valid": strip_valid,
        "carbon_strip_geometry": sg,
        "carbon_strip_bbox": (cx - half_w, top_y, cx + half_w, top_y + 15.0) if strip_valid else None,
        "strip_rejection_reason": None if strip_valid else "NO_VALID_CANDIDATE",
        "contact_point_valid": cp_valid,
        "contact_point_x": cp_x if cp_valid else None,
        "contact_point_y": cp_y if cp_valid else None,
        "contact_point_rejection_reason": None if cp_valid else "head_c_below_threshold",
        "ohe_mast_mask_orig": ohe_mast_mask,
        "bridge_mask_orig": bridge_mask,
        "portal_gantry_mask_orig": portal_mask,
        "wire_candidate_count": wire_count,
    }


def test_11_phase2_obstacle_aware_tracking_scenarios() -> None:
    ctrl = ObstacleAwareTrackingController(max_mast_hold_frames=3, max_bridge_hold_frames=5, max_jump_px=8.0, recovery_frames=3)

    # 1. Normal live detection -> LIVE_NORMAL, MODEL_CURRENT; portal_gantry alone does NOT trigger hold
    portal_only = np.zeros((480, 640), dtype=np.uint8)
    portal_only[60:200, 100:500] = 1
    r1 = ctrl.update(_det(portal_mask=portal_only))
    assert r1["tracker_state"] == "LIVE_NORMAL"
    assert r1["detection_source"] == "MODEL_CURRENT"
    assert r1["obstacle_relevant"] is False
    assert r1["portal_gantry_background_px"] > 0

    # Normal frame invalid detection -> NORMAL_UNAVAILABLE (NO hold!)
    r1_inv = ctrl.update(_det(strip_valid=False, cp_valid=False))
    assert r1_inv["tracker_state"] == "NORMAL_UNAVAILABLE"
    assert r1_inv["strip_detection_source"] == "UNAVAILABLE"
    assert r1_inv["cp_detection_source"] == "UNAVAILABLE"

    # Re-seed live normal frame
    ctrl.update(_det(width_px=260.0, cp_x=320.0))

    # 2. Mast proximity (nearby -> MAST relevant; far away corner -> NORMAL)
    mast_far = np.zeros((480, 640), dtype=np.uint8)
    mast_far[400:475, 0:80] = 1
    r2_far = ctrl.update(_det(ohe_mast_mask=mast_far))
    assert r2_far["obstacle_type"] == "NORMAL" and r2_far["obstacle_relevant"] is False

    mast_near = np.zeros((480, 640), dtype=np.uint8)
    mast_near[80:170, 290:340] = 1
    # 5. Valid detection during obstacle stays LIVE_OBSTACLE (and accepts growth 260 -> 285 px)
    r5 = ctrl.update(_det(width_px=285.0, ohe_mast_mask=mast_near))
    assert r5["obstacle_type"] == "MAST" and r5["obstacle_relevant"] is True
    assert r5["tracker_state"] == "LIVE_OBSTACLE"
    assert r5["strip_detection_source"] == "MODEL_CURRENT"
    assert r5["accepted_strip_geometry"]["width_px"] == 285.0

    # 3. Multiple-wire ambiguity: valid remains LIVE_OBSTACLE; invalid activates hold
    r3_valid = ctrl.update(_det(wire_count=3, cp_x=321.0))
    assert r3_valid["obstacle_type"] == "MULTI_WIRE"
    assert r3_valid["tracker_state"] == "LIVE_OBSTACLE"
    assert r3_valid["cp_detection_source"] == "MODEL_CURRENT"

    # 4 & 7. Separate holds:
    # (a) Missing CP near mast + VALID strip -> CP=HELD_PREVIOUS, Strip=MODEL_CURRENT!
    r7a = ctrl.update(_det(strip_valid=True, width_px=290.0, cp_valid=False, ohe_mast_mask=mast_near))
    assert r7a["strip_detection_source"] == "MODEL_CURRENT"
    assert r7a["accepted_strip_geometry"]["width_px"] == 290.0
    assert r7a["cp_detection_source"] == "HELD_PREVIOUS"
    assert r7a["accepted_cp_coords"] == (321.0, 120.0)

    # (b) Bridge obstruction: missing strip + VALID CP -> Strip=HELD_PREVIOUS, CP=MODEL_CURRENT!
    bridge_near = np.zeros((480, 640), dtype=np.uint8)
    bridge_near[70:150, 150:480] = 1
    r7b = ctrl.update(_det(strip_valid=False, cp_valid=True, cp_x=323.0, bridge_mask=bridge_near))
    assert r7b["obstacle_type"] == "BRIDGE"
    assert r7b["strip_detection_source"] == "HELD_PREVIOUS"
    assert r7b["held_strip_geometry"]["width_px"] == 290.0
    assert r7b["cp_detection_source"] == "MODEL_CURRENT"
    assert r7b["accepted_cp_coords"] == (323.0, 120.0)

    # 6. True missing detection on both during mast -> both OBSTACLE_HOLD
    r6 = ctrl.update(_det(strip_valid=False, cp_valid=False, ohe_mast_mask=mast_near))
    assert r6["tracker_state"] == "OBSTACLE_HOLD"
    assert r6["strip_detection_source"] == "HELD_PREVIOUS"
    assert r6["cp_detection_source"] == "HELD_PREVIOUS"

    # 8 & 9 & 10. Hold expiration -> OBSTACLE_UNAVAILABLE, then immediate REACQUIRED without deadlock!
    ctrl.reset()
    ctrl.update(_det(width_px=260.0, cp_x=320.0))
    for _ in range(3):
        rh = ctrl.update(_det(strip_valid=False, cp_valid=False, ohe_mast_mask=mast_near))
        assert rh["tracker_state"] == "OBSTACLE_HOLD"
    r8_exp = ctrl.update(_det(strip_valid=False, cp_valid=False, ohe_mast_mask=mast_near))
    assert r8_exp["tracker_state"] == "OBSTACLE_UNAVAILABLE"
    assert r8_exp["accepted_strip_geometry"] is None
    assert r8_exp["accepted_cp_coords"] is None

    # Immediate reacquisition (even after 15 px shift during hold!)
    r9_reacq = ctrl.update(_det(width_px=310.0, cp_x=335.0, ohe_mast_mask=None))
    assert r9_reacq["tracker_state"] == "REACQUIRED"
    assert r9_reacq["detection_source"] == "MODEL_CURRENT"
    assert r9_reacq["reacquired"] is True
    assert r9_reacq["accepted_strip_geometry"]["width_px"] == 310.0
    assert r9_reacq["accepted_cp_coords"] == (335.0, 120.0)

    # Next normal frame resumes LIVE_NORMAL
    r10_norm = ctrl.update(_det(width_px=312.0, cp_x=336.0))
    assert r10_norm["tracker_state"] == "LIVE_NORMAL"
    assert r10_norm["detection_source"] == "MODEL_CURRENT"

    # 11. New-job state reset
    ctrl.reset()
    assert ctrl.track_id == 0
    assert ctrl.last_valid_strip is None
    assert ctrl.last_valid_cp is None
