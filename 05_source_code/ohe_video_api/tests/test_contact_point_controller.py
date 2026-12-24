"""Unit & integration tests covering all 21 ContactPointDetector, ContactPointController, and 10 px marker requirements."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
OHE_SRC = API_DIR.parent / "ohe_structural"
for p in (API_DIR, OHE_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.calibration_service import StaggerCalibrator, extract_carbon_strip_geometry
from services.contact_point_controller import (
    ContactPointController,
    ContactPointDetector,
    ContactPointObstacleDetector,
)
from services.tracking_service import StrictContactPointLockTracker
from services.visualization_service import RULER_REGION_COLORS, draw_tracking_and_cp
from video_reader import LetterboxTransform


def _heatmap(h: int, w: int, px: int, py: int, peak: float = 0.92) -> np.ndarray:
    hm = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    hm = peak * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * 3.0 ** 2))
    return hm.astype(np.float32)


def _strip_geom(lx: float = 180.0, rx: float = 460.0, top_y: float = 120.0):
    m = np.zeros((480, 640), dtype=np.uint8)
    m[int(top_y) : int(top_y) + 14, int(lx) : int(rx)] = 1
    return extract_carbon_strip_geometry(m)


def test_21_contact_point_controller_and_marker() -> None:
    det = ContactPointDetector()
    obs_det = ContactPointObstacleDetector()
    ctrl = ContactPointController(max_jump_px=8.0, recovery_frames=3, max_mast_hold_frames=3, max_bridge_hold_frames=5)
    sg = _strip_geom()

    # 1. Valid Head C detection in normal frame -> LIVE_NORMAL, MODEL_CURRENT
    hm1 = _heatmap(480, 640, 320, 122, 0.92)
    c1 = det.detect(hm1, strip_geom=sg)
    o1 = obs_det.detect(None, None, (c1["candidate_x"], c1["candidate_y"]))
    s1 = ctrl.step(c1, o1)
    assert s1["contact_point_state"] == "LIVE_NORMAL"
    assert s1["contact_point_source"] == "MODEL_CURRENT"
    assert abs(s1["accepted_x"] - 320.0) < 0.5

    # 2. Invalid Head C detection in normal frame -> NORMAL_UNAVAILABLE (NO hold!)
    c2 = det.detect(np.zeros((480, 640), dtype=np.float32), strip_geom=sg)
    o2 = obs_det.detect(None, None, (320.0, 122.0))
    s2 = ctrl.step(c2, o2)
    assert s2["contact_point_state"] == "NORMAL_UNAVAILABLE"
    assert s2["contact_point_source"] == "UNAVAILABLE"
    assert s2["accepted_x"] is None

    # 3. Valid Head C detection near mast -> LIVE_OBSTACLE
    mast_m = np.zeros((480, 640), dtype=np.uint8)
    mast_m[80:170, 300:340] = 1
    c3 = det.detect(_heatmap(480, 640, 322, 122, 0.90), strip_geom=sg)
    o3 = obs_det.detect(mast_m, None, (c3["candidate_x"], c3["candidate_y"]))
    s3 = ctrl.step(c3, o3)
    assert o3["obstacle_type"] == "MAST" and o3["obstacle_near_contact_point"] is True
    assert s3["contact_point_state"] == "LIVE_OBSTACLE"

    # 4. Valid Head C detection near bridge -> LIVE_OBSTACLE
    bridge_m = np.zeros((480, 640), dtype=np.uint8)
    bridge_m[60:160, 240:400] = 1
    c4 = det.detect(_heatmap(480, 640, 324, 122, 0.91), strip_geom=sg)
    o4 = obs_det.detect(None, bridge_m, (c4["candidate_x"], c4["candidate_y"]))
    s4 = ctrl.step(c4, o4)
    assert o4["obstacle_type"] == "BRIDGE"
    assert s4["contact_point_state"] == "LIVE_OBSTACLE"

    # 5. Invalid Head C near mast -> OBSTACLE_HOLD (HELD_PREVIOUS)
    c5 = det.detect(np.zeros((480, 640), dtype=np.float32), strip_geom=sg)
    s5 = ctrl.step(c5, obs_det.detect(mast_m, None, (324.0, 122.0)))
    assert s5["contact_point_state"] == "OBSTACLE_HOLD"
    assert s5["contact_point_source"] == "HELD_PREVIOUS"
    assert s5["accepted_x"] == 324.0

    # 6. Invalid Head C near bridge -> OBSTACLE_HOLD
    s6 = ctrl.step(c5, obs_det.detect(None, bridge_m, (324.0, 122.0)))
    assert s6["contact_point_state"] == "OBSTACLE_HOLD"
    assert s6["contact_point_source"] == "HELD_PREVIOUS"

    # 7. Obstacle far from contact point does NOT activate hold
    far_m = np.zeros((480, 640), dtype=np.uint8)
    far_m[400:475, 0:90] = 1
    o7 = obs_det.detect(far_m, None, (324.0, 122.0))
    assert o7["obstacle_near_contact_point"] is False
    s7 = ctrl.step(c5, o7)
    assert s7["contact_point_state"] == "NORMAL_UNAVAILABLE"

    # 8. No prior valid point means no fabricated hold
    ctrl_fresh = ContactPointController(max_mast_hold_frames=3, max_bridge_hold_frames=5)
    s8 = ctrl_fresh.step(c5, {"obstacle_type": "BRIDGE", "obstacle_near_contact_point": True})
    assert s8["contact_point_state"] == "OBSTACLE_UNAVAILABLE"
    assert s8["accepted_x"] is None

    # 9 & 10. Current valid Head C overrides active hold & resets hold state (REACQUIRED)
    ctrl.step(det.detect(_heatmap(480, 640, 324, 122), strip_geom=sg), obs_det.detect(mast_m, None, (324.0, 122.0)))
    ctrl.step(c5, obs_det.detect(mast_m, None, (324.0, 122.0)))
    s9 = ctrl.step(det.detect(_heatmap(480, 640, 325, 122), strip_geom=sg), obs_det.detect(None, None, (325.0, 122.0)))
    assert s9["contact_point_state"] == "REACQUIRED"
    assert s9["contact_point_source"] == "MODEL_CURRENT"
    assert s9["hold_frame_count"] == 0

    # 11. Hold expiry cannot create a permanent deadlock
    for _ in range(3):
        ctrl.step(c5, obs_det.detect(mast_m, None, (325.0, 122.0)))
    s11_exp = ctrl.step(c5, obs_det.detect(mast_m, None, (325.0, 122.0)))
    assert s11_exp["contact_point_state"] == "OBSTACLE_UNAVAILABLE"
    assert s11_exp["hold_expired"] is True
    s11_rec = ctrl.step(det.detect(_heatmap(480, 640, 330, 122), strip_geom=sg), obs_det.detect(None, None, (330.0, 122.0)))
    assert s11_rec["contact_point_state"] == "REACQUIRED"
    assert s11_rec["accepted_x"] == 330.0

    # 12. Small prediction noise (<= 0.6 px) does not cause unnecessary flicker
    s12 = ctrl.step(
        {"candidate_valid": True, "candidate_x": 330.3, "candidate_y": 122.2, "candidate_confidence": 0.9},
        {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False},
    )
    assert s12["accepted_x"] == 330.0

    # 13 & 14. Large jump (> 8 px) rejected initially, genuine movement accepted after recovery_frames=3
    j_cand = {"candidate_valid": True, "candidate_x": 355.0, "candidate_y": 122.0, "candidate_confidence": 0.9}
    s13a = ctrl.step(j_cand, {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False})
    assert s13a["accepted_x"] == 330.0
    ctrl.step(j_cand, {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False})
    s14 = ctrl.step(j_cand, {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False})
    assert s14["contact_point_state"] == "REACQUIRED"
    assert s14["accepted_x"] == 355.0

    # 15. Held coordinates are never reported as MODEL_CURRENT
    s15 = ctrl.step(c5, obs_det.detect(mast_m, None, (355.0, 122.0)))
    assert s15["contact_point_source"] == "HELD_PREVIOUS"
    assert s15["contact_point_source"] != "MODEL_CURRENT"

    # 16. Correct heatmap-to-640x480 coordinate restoration via LetterboxTransform
    tfm = LetterboxTransform(orig_width=640, orig_height=480, target_width=512, target_height=384, scale=0.8, pad_x=0, pad_y=0)
    # 512/640 = 0.8 scale, pad_y = (384 - 480*0.8)/2 = 0 -> (320*0.8, 120*0.8) = (256, 96)
    hm_384 = _heatmap(384, 512, 256, 96, 0.95)
    c16 = det.detect(hm_384, tfm=tfm)
    assert c16["candidate_valid"] is True
    assert abs(c16["candidate_x"] - 320.0) < 1.0
    assert abs(c16["candidate_y"] - 120.0) < 1.0

    # 17, 18, 19, 20. Single ~10px circular marker rendered once, color matches ruler region, aligned with strip
    trk = StrictContactPointLockTracker()
    res = trk.update(True, 320.0, 120.0, 0.95, strip_geom=sg)
    assert res["ruler_region_id"] == "NORMAL"
    assert res["marker_color"] == list(RULER_REGION_COLORS["NORMAL"])

    for stag_val, expected_col in [
        (0.0, RULER_REGION_COLORS["NORMAL"]),
        (250.0, RULER_REGION_COLORS["NEAR_ABNORMAL"]),
        (-350.0, RULER_REGION_COLORS["ABNORMAL"]),
    ]:
        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        vis_trk = dict(res)
        vis_trk["tracked_x"] = 320.0
        vis_trk["tracked_y"] = 200.0
        vis_trk["display_x"] = 320.0
        vis_trk["display_y"] = 200.0
        vis_trk["stagger_mm"] = stag_val
        out = draw_tracking_and_cp(frame, {"carbon_strip_mask": None}, vis_trk, (0, 255, 0), "17CH", 1, 0.05)
        assert tuple(int(c) for c in out[200, 320]) == expected_col
        # Verify ~10 px diameter (radius 5): pixel at dx=3 is filled, dx=8 is unchanged background
        assert tuple(int(c) for c in out[200, 323]) == expected_col
        assert tuple(int(c) for c in out[200, 328]) == (210, 210, 210)

    # 21. Stagger and height calculations remain unchanged
    cal = StaggerCalibrator().compute(320.0, sg, "LEFT")
    assert cal["stagger_mm"] is not None and abs(cal["stagger_mm"]) < 5.0
