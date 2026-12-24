"""13-scenario validation suite for StrictContactPointLockTracker, bridge/mast holds, and calibration."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
API_ROOT = PROJECT_ROOT / "05_source_code" / "ohe_video_api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from services.tracking_service import StrictContactPointLockTracker  # noqa: E402


def _strip(cx: float = 320.0, top_y: float = 200.0, width: float = 200.0) -> Dict[str, Any]:
    return {
        "left_x": round(cx - width * 0.5, 2),
        "right_x": round(cx + width * 0.5, 2),
        "center_x": round(cx, 2),
        "width_px": round(width, 2),
        "top_y": round(top_y, 2),
        "bottom_y": round(top_y + 16.0, 2),
        "area_px": int(width * 16),
        "valid": True,
    }


def _sky_frame(mean_val: int = 220) -> np.ndarray:
    return np.full((480, 640, 3), mean_val, dtype=np.uint8)


def _rec(out: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "raw": out["raw_detected_contact_point"],
        "accepted": out["last_accepted_contact_point"],
        "displayed": (out["tracked_x"], out["tracked_y"]),
        "displacement_px": out["displacement_px"],
        "locked": out["contact_point_locked"],
        "pending_count": out["pending_candidate_count"],
        "bridge_hold": out["bridge_hold_active"],
        "mast_hold": out["mast_stability_active"],
        "status": out["measurement_status"],
        "stagger_mm": out["stagger_mm"],
        "height_mm": out["height_mm"],
        "ruler_center_x": (out["last_accepted_ruler_geometry"] or {}).get("center_x"),
    }


def test_all_13_strict_lock_and_calibration_scenarios():
    report: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Normal movement across consecutive frames (<= 8 px)
    t = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    s1 = []
    for dx in (0.0, 3.0, 6.0, 9.0):
        out = t.update(True, 320.0 + dx, 202.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
        s1.append(_rec(out))
        assert out["measurement_status"] == "ACCEPTED"
        assert not out["contact_point_locked"]
        assert out["tracked_x"] == 320.0 + dx
    report["1_normal_movement"] = s1

    # 2. Sudden 5 px displacement (accepted when max_jump_px=8, rejected when max_jump_px=5 with 4.9 -> wait >5)
    t_5 = StrictContactPointLockTracker(max_jump_px=5.0, recovery_frames=3, max_hold_frames=10)
    t_5.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    out_5_ok = t_5.update(True, 325.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    assert out_5_ok["measurement_status"] == "ACCEPTED"
    report["2_sudden_5px_displacement"] = [_rec(out_5_ok)]

    # 3. Sudden 8 px displacement (exact boundary <= 8.0 accepted; > 8.0 rejected)
    t_8 = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    t_8.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    out_8_eq = t_8.update(True, 328.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    assert out_8_eq["measurement_status"] == "ACCEPTED"
    report["3_sudden_8px_displacement"] = [_rec(out_8_eq)]

    # 4. Sudden 10 px displacement (rejected when max_jump_px=8.0 -> zero movement)
    t_10 = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    base_10 = t_10.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame())
    rej_10 = t_10.update(True, 330.0, 200.0, 0.95, strip_geom=_strip(cx=335.0), bgr_frame=_sky_frame())
    assert rej_10["contact_point_locked"] is True
    assert rej_10["tracked_x"] == 320.0 and rej_10["tracked_y"] == 200.0
    assert rej_10["stagger_mm"] == base_10["stagger_mm"]
    assert rej_10["last_accepted_ruler_geometry"]["center_x"] == 320.0
    report["4_sudden_10px_displacement"] = [_rec(base_10), _rec(rej_10)]

    # 5. Sudden displacement above 10 px (e.g. 45 px spike -> rejected, zero movement)
    rej_45 = t_10.update(True, 365.0, 200.0, 0.95, strip_geom=_strip(cx=350.0), bgr_frame=_sky_frame())
    assert rej_45["tracked_x"] == 320.0 and rej_45["tracked_y"] == 200.0
    assert rej_45["last_accepted_ruler_geometry"]["center_x"] == 320.0
    report["5_sudden_gt_10px_displacement"] = [_rec(rej_45)]

    # 6. Genuine sustained contact-point movement (confirmed after recovery_frames=3)
    t_gen = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    t_gen.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    s6 = []
    for step_i in range(3):
        out = t_gen.update(True, 342.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
        s6.append(_rec(out))
        if step_i < 2:
            assert out["tracked_x"] == 320.0 and out["contact_point_locked"] is True
        else:
            assert out["tracked_x"] == 342.0 and out["measurement_status"] == "ACCEPTED"
    report["6_genuine_sustained_movement"] = s6

    # 7. Bridge traversal:
    # (a) Valid model predictions under bridge MUST be accepted (never suppressed to UNAVAILABLE)
    t_br_valid = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10, bridge_max_hold_frames=30)
    t_br_valid.update(True, 325.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame(220))
    s7 = []
    for step_b in range(6):
        out = t_br_valid.update(
            True, 325.0 + step_b, 200.0, 0.95, strip_geom=_strip(cx=320.0),
            bgr_frame=_sky_frame(40), bridge_seg_frac=0.25,
        )
        s7.append(_rec(out))
        assert out["measurement_status"] == "ACCEPTED"
        assert out["tracked_x"] == 325.0 + step_b

    # (b) Genuinely invalid/missing detections under bridge -> BRIDGE_HOLD then UNAVAILABLE
    t_br = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=5, bridge_max_hold_frames=10)
    init_br = t_br.update(True, 325.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame(220))
    for _ in range(4):
        out = t_br.update(False, None, None, 0.10, strip_geom=None, bgr_frame=_sky_frame(40), bridge_seg_frac=0.25)
        s7.append(_rec(out))
        assert out["bridge_hold_active"] is True
        assert out["measurement_status"] == "BRIDGE_HOLD"
        assert out["tracked_x"] == 325.0 and out["tracked_y"] == 200.0
        assert out["stagger_mm"] == init_br["stagger_mm"]
        assert out["last_accepted_ruler_geometry"]["center_x"] == 320.0
    # Valid prediction returns -> immediately accepted again
    out_rec_br = t_br.update(True, 326.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame(40), bridge_seg_frac=0.25)
    assert out_rec_br["measurement_status"] == "ACCEPTED"
    report["7_bridge_entry_middle_exit"] = s7

    # 7b. Stagger sign consistency on both sides of ruler & mast_side stability
    t_stag = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    out_pos = t_stag.update(True, 400.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame(), mast_detected=True, mast_side="RIGHT")
    assert out_pos["stagger_mm"] > 0.0  # right side (+500 side) stays positive even when mast_side="RIGHT"
    t_stag2 = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    out_neg = t_stag2.update(True, 240.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame(), mast_detected=True, mast_side="LEFT")
    assert out_neg["stagger_mm"] < 0.0  # left side (-500 side) is negative

    # 8. Mast approach and departure
    t_mast = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    t_mast.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame(), selected_wire_id=16)
    out_m1 = t_mast.update(
        True, 355.0, 200.0, 0.85, strip_geom=_strip(), bgr_frame=_sky_frame(),
        mast_detected=True, mast_side="LEFT", wire_candidate_count=2, selected_wire_id=18,
    )
    assert out_m1["measurement_status"] == "MAST_HOLD" and out_m1["tracked_x"] == 320.0
    out_m2 = t_mast.update(
        True, 321.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame(),
        mast_detected=False, wire_candidate_count=1, selected_wire_id=16,
    )
    assert out_m2["measurement_status"] == "ACCEPTED" and out_m2["tracked_x"] == 321.0
    report["8_mast_approach_departure"] = [_rec(out_m1), _rec(out_m2)]

    # 9. Multiple nearby wire candidates
    t_mw = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    t_mw.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame(), selected_wire_id=16)
    out_mw = t_mw.update(
        True, 323.0, 200.0, 0.90, strip_geom=_strip(), bgr_frame=_sky_frame(),
        mast_detected=True, wire_candidate_count=3, selected_wire_id=19,
    )
    assert out_mw["tracked_x"] == 320.0 and out_mw["contact_point_locked"] is True
    report["9_multiple_nearby_wires"] = [_rec(out_mw)]

    # 10. Temporary contact-wire occlusion (normal frame -> NORMAL_UNAVAILABLE; near mast -> OBSTACLE_HOLD)
    t_occ = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=5)
    t_occ.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame(), contact_wire_near_cp=True)
    out_occ_norm = t_occ.update(True, 322.0, 200.0, 0.80, strip_geom=_strip(), bgr_frame=_sky_frame(), contact_wire_near_cp=False)
    assert out_occ_norm["contact_point_state"] == "NORMAL_UNAVAILABLE"
    t_occ.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame(), contact_wire_near_cp=True)
    out_occ = t_occ.update(True, 322.0, 200.0, 0.80, strip_geom=_strip(), bgr_frame=_sky_frame(), mast_detected=True, contact_wire_near_cp=False)
    assert out_occ["tracked_x"] == 320.0 and out_occ["contact_point_locked"] is True
    report["10_temporary_wire_occlusion"] = [_rec(out_occ)]

    # 11. Missing contact-point detection near mast -> hold then UNAVAILABLE
    t_miss = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=3)
    t_miss.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
    s11 = []
    for k in range(4):
        out = t_miss.update(False, None, None, 0.1, strip_geom=_strip(), bgr_frame=_sky_frame(), mast_detected=True)
        s11.append(_rec(out))
        if k < 3:
            assert out["tracked_x"] == 320.0 and out["measurement_status"] != "UNAVAILABLE"
        else:
            assert out["measurement_status"] == "UNAVAILABLE" and out["tracked_x"] is None
    report["11_missing_cp_detection"] = s11

    # 12. Carbon-strip detection failure near mast and recovery
    t_cs = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=5)
    t_cs.update(True, 320.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame())
    out_cs_fail = t_cs.update(True, 324.0, 200.0, 0.90, strip_geom=None, bgr_frame=_sky_frame(), mast_detected=True)
    assert out_cs_fail["tracked_x"] == 320.0 and out_cs_fail["last_accepted_ruler_geometry"]["center_x"] == 320.0
    out_cs_rec = t_cs.update(True, 324.0, 200.0, 0.95, strip_geom=_strip(cx=320.0), bgr_frame=_sky_frame())
    assert out_cs_rec["measurement_status"] == "ACCEPTED" and out_cs_rec["tracked_x"] == 324.0
    report["12_carbon_strip_fail_recover"] = [_rec(out_cs_fail), _rec(out_cs_rec)]

    # 13. New video/job state reset (fresh instance has clean initial state)
    t_new = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=5)
    assert t_new.last_accepted_contact_point is None
    assert t_new.hold_frame_count == 0
    assert t_new.measurement_status == "UNAVAILABLE"
    report["13_new_job_state_reset"] = [{"last_accepted": t_new.last_accepted_contact_point, "status": t_new.measurement_status}]

    # Before/after flicker comparison on synthetic jitter spike sequence
    raw_xs = [320.0, 322.0, 395.0, 323.0, 310.0, 324.0, 325.0]
    raw_flicker_max_px = max(abs(raw_xs[i] - raw_xs[i - 1]) for i in range(1, len(raw_xs)))
    t_flk = StrictContactPointLockTracker(max_jump_px=8.0, recovery_frames=3, max_hold_frames=10)
    acc_xs = []
    for rx in raw_xs:
        res = t_flk.update(True, rx, 200.0, 0.95, strip_geom=_strip(), bgr_frame=_sky_frame())
        acc_xs.append(res["tracked_x"])
    locked_flicker_max_px = max(abs(acc_xs[i] - acc_xs[i - 1]) for i in range(1, len(acc_xs)))
    assert locked_flicker_max_px <= 8.0 and raw_flicker_max_px > 70.0

    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "integration"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "strict_lock_13_scenarios.json").write_text(
        json.dumps(
            {
                "flicker_comparison": {
                    "raw_max_frame_jump_px": raw_flicker_max_px,
                    "locked_max_frame_jump_px": locked_flicker_max_px,
                },
                "scenarios": report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
