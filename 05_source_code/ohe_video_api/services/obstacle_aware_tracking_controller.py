"""Phase 2: Unified Obstacle-Aware Tracking, Reacquisition, and Bounded Hold Controller.

Consumes Phase 1 (`ModelDetectionService`) detections as the sole detection authority.
Maintains strictly independent tracking & bounded hold snapshots for:
  1. Carbon-strip geometry
  2. Contact-point coordinates

Normal unobstructed frames always use direct `MODEL_CURRENT` detections and never activate hold.
No final video visualization, display smoothing, or stagger/height math is performed here.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


class ObstacleContextAnalyzer:
    """
    Evaluates spatially relevant obstructions using Phase 1 background masks:
      - `ohe_mast` (`ohe_mast_mask_orig`)
      - `bridge_structure` (`bridge_mask_orig`)
      - Multiple nearby overlapping OHE wires (`wire_candidate_count > 1`)

    `ohe_portal_gantry` and other background classes are reported as context only and
    never independently trigger obstacle holding.
    """

    def __init__(
        self,
        strip_margin_x_px: int = 60,
        strip_margin_y_px: int = 80,
        cp_margin_x_px: int = 70,
        cp_margin_y_px: int = 85,
        min_local_pixels: int = 40,
    ) -> None:
        self.strip_margin_x_px = strip_margin_x_px
        self.strip_margin_y_px = strip_margin_y_px
        self.cp_margin_x_px = cp_margin_x_px
        self.cp_margin_y_px = cp_margin_y_px
        self.min_local_pixels = min_local_pixels

    def _roi_stats(
        self,
        mask: Optional[np.ndarray],
        bbox: Optional[Tuple[float, float, float, float]],
        mx: int,
        my: int,
        frame_hw: Tuple[int, int],
    ) -> Tuple[int, float]:
        if mask is None or bbox is None:
            return 0, 0.0
        h, w = frame_hw
        if mask.shape[:2] != (h, w):
            return 0, 0.0
        lx, ty, rx, by = bbox
        x0 = max(0, int(round(lx)) - mx)
        x1 = min(w, int(round(rx)) + mx)
        y0 = max(0, int(round(ty)) - my)
        y1 = min(h, int(round(by)) + my)
        if x1 <= x0 or y1 <= y0:
            return 0, 0.0
        roi = mask[y0:y1, x0:x1] > 0
        px = int(np.sum(roi))
        area = max(1, (x1 - x0) * (y1 - y0))
        return px, px / float(area)

    def analyze(
        self,
        det: Dict[str, Any],
        ref_strip_bbox: Optional[Tuple[float, float, float, float]],
        ref_cp_xy: Optional[Tuple[float, float]],
        frame_hw: Tuple[int, int] = (480, 640),
    ) -> Dict[str, Any]:
        ohe_mast_mask = det.get("ohe_mast_mask_orig")
        bridge_mask = det.get("bridge_mask_orig")
        portal_mask = det.get("portal_gantry_mask_orig")
        wire_count = int(det.get("wire_candidate_count", 0) or 0)

        s_bridge_px, s_bridge_frac = self._roi_stats(bridge_mask, ref_strip_bbox, self.strip_margin_x_px, self.strip_margin_y_px, frame_hw)
        s_mast_px, _ = self._roi_stats(ohe_mast_mask, ref_strip_bbox, self.strip_margin_x_px, self.strip_margin_y_px, frame_hw)

        cp_bbox = (
            (ref_cp_xy[0], ref_cp_xy[1], ref_cp_xy[0], ref_cp_xy[1])
            if ref_cp_xy is not None
            else None
        )
        c_bridge_px, c_bridge_frac = self._roi_stats(bridge_mask, cp_bbox, self.cp_margin_x_px, self.cp_margin_y_px, frame_hw)
        c_mast_px, _ = self._roi_stats(ohe_mast_mask, cp_bbox, self.cp_margin_x_px, self.cp_margin_y_px, frame_hw)
        portal_bg_px = int(np.sum(portal_mask > 0)) if portal_mask is not None else 0

        # Strip obstacle relevance (real bridge occupies >=12% of ROI & >=1500 px, ignoring sparse sky/wire noise)
        s_is_bridge = s_bridge_px >= 1500 and s_bridge_frac >= 0.12
        if s_is_bridge and s_bridge_px >= s_mast_px:
            strip_obs_type, strip_obs_rel = "BRIDGE", True
        elif s_mast_px >= self.min_local_pixels:
            strip_obs_type, strip_obs_rel = "MAST", True
        elif ref_strip_bbox is not None and wire_count > 1:
            strip_obs_type, strip_obs_rel = "MULTI_WIRE", True
        else:
            strip_obs_type, strip_obs_rel = "NORMAL", False

        # CP obstacle relevance
        c_is_bridge = c_bridge_px >= 1500 and c_bridge_frac >= 0.12
        if c_is_bridge and c_bridge_px >= c_mast_px:
            cp_obs_type, cp_obs_rel = "BRIDGE", True
        elif c_mast_px >= self.min_local_pixels:
            cp_obs_type, cp_obs_rel = "MAST", True
        elif ref_cp_xy is not None and wire_count > 1:
            cp_obs_type, cp_obs_rel = "MULTI_WIRE", True
        else:
            cp_obs_type, cp_obs_rel = "NORMAL", False

        if strip_obs_type == "BRIDGE" or cp_obs_type == "BRIDGE":
            obs_type = "BRIDGE"
        elif strip_obs_type == "MAST" or cp_obs_type == "MAST":
            obs_type = "MAST"
        elif strip_obs_type == "MULTI_WIRE" or cp_obs_type == "MULTI_WIRE":
            obs_type = "MULTI_WIRE"
        else:
            obs_type = "NORMAL"

        return {
            "obstacle_type": obs_type,
            "obstacle_relevant": bool(strip_obs_rel or cp_obs_rel),
            "strip_obstacle_type": strip_obs_type,
            "strip_obstacle_relevant": strip_obs_rel,
            "cp_obstacle_type": cp_obs_type,
            "cp_obstacle_relevant": cp_obs_rel,
            "bridge_local_px": max(s_bridge_px, c_bridge_px),
            "ohe_mast_local_px": max(s_mast_px, c_mast_px),
            "wire_candidate_count": wire_count,
            "portal_gantry_background_px": portal_bg_px,
        }


class ObstacleAwareTrackingController:
    """
    Unified Phase 2 controller managing independent carbon-strip and contact-point
    tracking state machines without duplicating detection or inventing geometry.
    """

    def __init__(
        self,
        max_mast_hold_frames: int = 15,
        max_bridge_hold_frames: int = 45,
        max_jump_px: float = 8.0,
        recovery_frames: int = 3,
        candidate_consistency_px: float = 8.0,
        noise_deadband_px: float = 0.6,
    ) -> None:
        self.max_mast_hold_frames = max(1, int(max_mast_hold_frames))
        self.max_bridge_hold_frames = max(1, int(max_bridge_hold_frames))
        self.max_jump_px = float(max_jump_px)
        self.recovery_frames = max(1, int(recovery_frames))
        self.candidate_consistency_px = float(candidate_consistency_px)
        self.noise_deadband_px = float(noise_deadband_px)
        self.obstacle_analyzer = ObstacleContextAnalyzer()
        self.reset()

    def reset(self) -> None:
        self.track_id: int = 0
        # Independent carbon-strip state
        self.last_valid_strip: Optional[Dict[str, Any]] = None
        self.last_valid_strip_bbox: Optional[Tuple[float, float, float, float]] = None
        self.strip_hold_count: int = 0
        self.strip_hold_expired: bool = False
        self.strip_was_holding: bool = False
        self.strip_state: str = "NORMAL_UNAVAILABLE"

        # Independent contact-point state
        self.last_valid_cp: Optional[Tuple[float, float]] = None
        self.cp_hold_count: int = 0
        self.cp_hold_expired: bool = False
        self.cp_was_holding: bool = False
        self.cp_pending: Optional[Tuple[float, float]] = None
        self.cp_pending_count: int = 0
        self.cp_state: str = "NORMAL_UNAVAILABLE"

    def _step_strip(
        self,
        det: Dict[str, Any],
        obs_type: str,
        obs_relevant: bool,
    ) -> Dict[str, Any]:
        valid = bool(det.get("carbon_strip_valid"))
        geom = det.get("carbon_strip_geometry")
        bbox = det.get("carbon_strip_bbox")
        if valid and geom is not None:
            cur_g = dict(geom)
            reacquired = self.strip_was_holding or self.strip_hold_expired
            self.last_valid_strip = cur_g
            self.last_valid_strip_bbox = bbox or (
                float(cur_g["left_x"]),
                float(cur_g["top_y"]),
                float(cur_g["right_x"]),
                float(cur_g.get("bottom_y", float(cur_g["top_y"]) + 15.0)),
            )
            self.strip_hold_count = 0
            self.strip_hold_expired = False
            self.strip_was_holding = False
            self.strip_state = "REACQUIRED" if reacquired else ("LIVE_OBSTACLE" if obs_relevant else "LIVE_NORMAL")
            return {
                "state": self.strip_state,
                "source": "MODEL_CURRENT",
                "accepted": cur_g,
                "held": None,
                "hold_count": 0,
                "hold_expired": False,
                "reacquired": reacquired,
                "reason": None,
            }

        # Current strip detection invalid
        rej = det.get("strip_rejection_reason") or "STRIP_DETECTION_INVALID"
        if obs_relevant:
            limit = self.max_bridge_hold_frames if obs_type == "BRIDGE" else self.max_mast_hold_frames
            if self.last_valid_strip is not None and self.strip_hold_count < limit:
                self.strip_hold_count += 1
                self.strip_was_holding = True
                self.strip_hold_expired = False
                self.strip_state = "OBSTACLE_HOLD"
                held_g = dict(self.last_valid_strip)
                return {
                    "state": "OBSTACLE_HOLD",
                    "source": "HELD_PREVIOUS",
                    "accepted": held_g,
                    "held": held_g,
                    "hold_count": self.strip_hold_count,
                    "hold_expired": False,
                    "reacquired": False,
                    "reason": rej,
                }
            self.strip_hold_expired = self.last_valid_strip is not None
            self.strip_was_holding = False
            self.strip_state = "OBSTACLE_UNAVAILABLE"
            return {
                "state": "OBSTACLE_UNAVAILABLE",
                "source": "UNAVAILABLE",
                "accepted": None,
                "held": None,
                "hold_count": self.strip_hold_count,
                "hold_expired": self.strip_hold_expired,
                "reacquired": False,
                "reason": rej if self.last_valid_strip is None else f"{rej};strip_hold_expired",
            }

        # Normal unobstructed frame: NEVER hold!
        self.strip_hold_count = 0
        self.strip_hold_expired = False
        self.strip_was_holding = False
        self.strip_state = "NORMAL_UNAVAILABLE"
        return {
            "state": "NORMAL_UNAVAILABLE",
            "source": "UNAVAILABLE",
            "accepted": None,
            "held": None,
            "hold_count": 0,
            "hold_expired": False,
            "reacquired": False,
            "reason": rej,
        }

    def _step_cp(
        self,
        det: Dict[str, Any],
        obs_type: str,
        obs_relevant: bool,
    ) -> Dict[str, Any]:
        valid = bool(det.get("contact_point_valid"))
        cx = det.get("contact_point_x")
        cy = det.get("contact_point_y")

        if valid and cx is not None and cy is not None:
            rx, ry = float(cx), float(cy)
            if self.last_valid_cp is None or self.cp_hold_expired:
                reacquired = self.cp_hold_expired or self.cp_was_holding
                if self.track_id == 0:
                    self.track_id = 1
                self.last_valid_cp = (rx, ry)
                self.cp_pending = None
                self.cp_pending_count = 0
                self.cp_hold_count = 0
                self.cp_hold_expired = False
                self.cp_was_holding = False
                self.cp_state = "REACQUIRED" if reacquired else ("LIVE_OBSTACLE" if obs_relevant else "LIVE_NORMAL")
                return {
                    "state": self.cp_state,
                    "source": "MODEL_CURRENT",
                    "accepted": (round(rx, 2), round(ry, 2)),
                    "held": None,
                    "hold_count": 0,
                    "hold_expired": False,
                    "reacquired": reacquired,
                    "reason": None,
                }

            disp = math.hypot(rx - self.last_valid_cp[0], ry - self.last_valid_cp[1])
            post_hold_valid_return = (self.cp_was_holding or self.cp_hold_expired) and disp <= 45.0
            if disp <= self.max_jump_px or post_hold_valid_return:
                ax, ay = self.last_valid_cp if (disp <= self.noise_deadband_px and not post_hold_valid_return) else (rx, ry)
                reacquired = self.cp_was_holding
                self.last_valid_cp = (ax, ay)
                self.cp_pending = None
                self.cp_pending_count = 0
                self.cp_hold_count = 0
                self.cp_hold_expired = False
                self.cp_was_holding = False
                self.cp_state = "REACQUIRED" if reacquired else ("LIVE_OBSTACLE" if obs_relevant else "LIVE_NORMAL")
                return {
                    "state": self.cp_state,
                    "source": "MODEL_CURRENT",
                    "accepted": (round(ax, 2), round(ay, 2)),
                    "held": None,
                    "hold_count": 0,
                    "hold_expired": False,
                    "reacquired": reacquired,
                    "reason": None,
                }

            # Large jump (> max_jump_px): require consecutive consistent confirmations
            if self.cp_pending is not None and math.hypot(rx - self.cp_pending[0], ry - self.cp_pending[1]) <= self.candidate_consistency_px:
                self.cp_pending_count += 1
            else:
                self.cp_pending_count = 1
            self.cp_pending = (rx, ry)

            if self.cp_pending_count >= self.recovery_frames:
                self.last_valid_cp = (rx, ry)
                self.cp_pending = None
                self.cp_pending_count = 0
                self.cp_hold_count = 0
                self.cp_hold_expired = False
                self.cp_was_holding = False
                self.cp_state = "REACQUIRED"
                return {
                    "state": "REACQUIRED",
                    "source": "MODEL_CURRENT",
                    "accepted": (round(rx, 2), round(ry, 2)),
                    "held": None,
                    "hold_count": 0,
                    "hold_expired": False,
                    "reacquired": True,
                    "reason": None,
                }

            limit = self.max_bridge_hold_frames if obs_type == "BRIDGE" else self.max_mast_hold_frames
            if obs_relevant and self.cp_hold_count < limit:
                self.cp_hold_count += 1
                self.cp_was_holding = True
                self.cp_state = "OBSTACLE_HOLD"
                held_pt = (round(self.last_valid_cp[0], 2), round(self.last_valid_cp[1], 2))
                return {
                    "state": "OBSTACLE_HOLD",
                    "source": "HELD_PREVIOUS",
                    "accepted": held_pt,
                    "held": held_pt,
                    "hold_count": self.cp_hold_count,
                    "hold_expired": False,
                    "reacquired": False,
                    "reason": f"jump_confirm({self.cp_pending_count}/{self.recovery_frames})",
                }
            # In normal frame, outlier jump is unconfirmed -> do NOT fabricate obstacle hold; wait up to recovery_frames or mark unavailable
            if not obs_relevant and self.cp_pending_count < self.recovery_frames:
                self.cp_state = "NORMAL_UNAVAILABLE"
                return {
                    "state": "NORMAL_UNAVAILABLE",
                    "source": "UNAVAILABLE",
                    "accepted": None,
                    "held": None,
                    "hold_count": 0,
                    "hold_expired": False,
                    "reacquired": False,
                    "reason": f"normal_jump_rejected({disp:.1f}px)",
                }
            self.cp_hold_expired = True
            self.cp_was_holding = False
            self.cp_state = "OBSTACLE_UNAVAILABLE" if obs_relevant else "NORMAL_UNAVAILABLE"
            return {
                "state": self.cp_state,
                "source": "UNAVAILABLE",
                "accepted": None,
                "held": None,
                "hold_count": self.cp_hold_count,
                "hold_expired": True,
                "reacquired": False,
                "reason": "cp_jump_hold_expired",
            }

        # Invalid Head C detection
        self.cp_pending = None
        self.cp_pending_count = 0
        rej = det.get("contact_point_rejection_reason") or "CP_DETECTION_INVALID"
        if obs_relevant:
            limit = self.max_bridge_hold_frames if obs_type == "BRIDGE" else self.max_mast_hold_frames
            if self.last_valid_cp is not None and self.cp_hold_count < limit:
                self.cp_hold_count += 1
                self.cp_was_holding = True
                self.cp_hold_expired = False
                self.cp_state = "OBSTACLE_HOLD"
                held_pt = (round(self.last_valid_cp[0], 2), round(self.last_valid_cp[1], 2))
                return {
                    "state": "OBSTACLE_HOLD",
                    "source": "HELD_PREVIOUS",
                    "accepted": held_pt,
                    "held": held_pt,
                    "hold_count": self.cp_hold_count,
                    "hold_expired": False,
                    "reacquired": False,
                    "reason": rej,
                }
            self.cp_hold_expired = self.last_valid_cp is not None
            self.cp_was_holding = False
            self.cp_state = "OBSTACLE_UNAVAILABLE"
            return {
                "state": "OBSTACLE_UNAVAILABLE",
                "source": "UNAVAILABLE",
                "accepted": None,
                "held": None,
                "hold_count": self.cp_hold_count,
                "hold_expired": self.cp_hold_expired,
                "reacquired": False,
                "reason": rej if self.last_valid_cp is None else f"{rej};cp_hold_expired",
            }

        # Normal unobstructed frame: NEVER hold!
        self.cp_hold_count = 0
        self.cp_hold_expired = False
        self.cp_was_holding = False
        self.cp_state = "NORMAL_UNAVAILABLE"
        return {
            "state": "NORMAL_UNAVAILABLE",
            "source": "UNAVAILABLE",
            "accepted": None,
            "held": None,
            "hold_count": 0,
            "hold_expired": False,
            "reacquired": False,
            "reason": rej,
        }

    def update(self, det: Dict[str, Any], frame_hw: Tuple[int, int] = (480, 640)) -> Dict[str, Any]:
        """Processes one Phase 1 detection dict and returns complete Phase 2 state + diagnostics."""
        ref_strip_bbox = det.get("carbon_strip_bbox") if det.get("carbon_strip_valid") else self.last_valid_strip_bbox
        ref_cp_xy = (
            (float(det["contact_point_x"]), float(det["contact_point_y"]))
            if (det.get("contact_point_valid") and det.get("contact_point_x") is not None)
            else self.last_valid_cp
        )
        obs = self.obstacle_analyzer.analyze(det, ref_strip_bbox, ref_cp_xy, frame_hw=frame_hw)

        s_out = self._step_strip(det, obs["strip_obstacle_type"], obs["strip_obstacle_relevant"])
        c_out = self._step_cp(det, obs["cp_obstacle_type"], obs["cp_obstacle_relevant"])

        if s_out["source"] == "MODEL_CURRENT" and c_out["source"] == "MODEL_CURRENT":
            overall_src = "MODEL_CURRENT"
        elif s_out["source"] == "HELD_PREVIOUS" or c_out["source"] == "HELD_PREVIOUS":
            overall_src = "HELD_PREVIOUS" if (s_out["source"] != "UNAVAILABLE" and c_out["source"] != "UNAVAILABLE") else (
                "PARTIAL_HELD"
            )
        else:
            overall_src = "UNAVAILABLE"

        if s_out["state"] == "REACQUIRED" or c_out["state"] == "REACQUIRED":
            overall_state = "REACQUIRED"
        elif s_out["state"] == "OBSTACLE_HOLD" or c_out["state"] == "OBSTACLE_HOLD":
            overall_state = "OBSTACLE_HOLD"
        elif "UNAVAILABLE" in s_out["state"] or "UNAVAILABLE" in c_out["state"]:
            overall_state = "OBSTACLE_UNAVAILABLE" if obs["obstacle_relevant"] else "NORMAL_UNAVAILABLE"
        elif obs["obstacle_relevant"]:
            overall_state = "LIVE_OBSTACLE"
        else:
            overall_state = "LIVE_NORMAL"

        reasons = [r for r in (s_out["reason"], c_out["reason"]) if r]
        return {
            "track_id": self.track_id if self.track_id > 0 else None,
            "current_strip_valid": bool(det.get("carbon_strip_valid")),
            "current_cp_valid": bool(det.get("contact_point_valid")),
            "obstacle_type": obs["obstacle_type"],
            "obstacle_relevant": obs["obstacle_relevant"],
            "strip_obstacle_relevant": obs["strip_obstacle_relevant"],
            "cp_obstacle_relevant": obs["cp_obstacle_relevant"],
            "portal_gantry_background_px": obs["portal_gantry_background_px"],
            "current_strip_geometry": det.get("carbon_strip_geometry"),
            "current_cp_coords": (
                (det.get("contact_point_x"), det.get("contact_point_y"))
                if det.get("contact_point_valid")
                else None
            ),
            "accepted_strip_geometry": s_out["accepted"],
            "accepted_cp_coords": c_out["accepted"],
            "held_strip_geometry": s_out["held"],
            "held_cp_coords": c_out["held"],
            "strip_detection_source": s_out["source"],
            "cp_detection_source": c_out["source"],
            "detection_source": overall_src,
            "tracker_state": overall_state,
            "strip_state": s_out["state"],
            "cp_state": c_out["state"],
            "strip_hold_frame_count": s_out["hold_count"],
            "cp_hold_frame_count": c_out["hold_count"],
            "hold_frame_count": max(s_out["hold_count"], c_out["hold_count"]),
            "strip_reacquired": s_out["reacquired"],
            "cp_reacquired": c_out["reacquired"],
            "reacquired": bool(s_out["reacquired"] or c_out["reacquired"]),
            "rejection_reason": ";".join(reasons) if reasons else None,
        }
