"""Model-authoritative Head C contact-point detector, obstacle context detector, and deterministic controller."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from config import settings


class ContactPointDetector:
    """Component A: Extracts and validates current-frame Head C contact-point candidates."""

    def __init__(
        self,
        conf_threshold: Optional[float] = None,
        min_dist_px: Optional[int] = None,
    ) -> None:
        self.conf_threshold = settings.cp_confidence_threshold if conf_threshold is None else float(conf_threshold)
        self.min_dist_px = settings.cp_min_dist_px if min_dist_px is None else int(min_dist_px)
        k = 2 * self.min_dist_px + 1
        self._nms_kernel = np.ones((k, k), dtype=np.uint8)

    def detect(
        self,
        prob_map: Optional[np.ndarray],
        tfm: Any = None,
        strip_geom: Optional[Dict[str, Any]] = None,
        wire_mask_m: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if prob_map is None or prob_map.size == 0:
            return {
                "candidate_valid": False,
                "candidate_x": None,
                "candidate_y": None,
                "candidate_confidence": 0.0,
                "heatmap_peak": 0.0,
                "heatmap_statistics": {"min": 0.0, "mean": 0.0, "p99": 0.0, "max": 0.0},
                "candidate_source": "NONE",
                "candidate_quality": "INVALID",
                "rejection_reason": "HEAD_C_HEATMAP_EMPTY",
                "raw_peak_model_xy": None,
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        stats = {
            "min": round(float(prob_map.min()), 5),
            "mean": round(float(prob_map.mean()), 5),
            "p99": round(float(np.percentile(prob_map, 99.0)), 5),
            "max": round(float(prob_map.max()), 5),
        }
        max_conf = float(stats["max"])
        if not math.isfinite(max_conf) or max_conf < self.conf_threshold:
            return {
                "candidate_valid": False,
                "candidate_x": None,
                "candidate_y": None,
                "candidate_confidence": round(max_conf, 4) if math.isfinite(max_conf) else 0.0,
                "heatmap_peak": round(max_conf, 4) if math.isfinite(max_conf) else 0.0,
                "heatmap_statistics": stats,
                "candidate_source": "NONE",
                "candidate_quality": "INVALID",
                "rejection_reason": f"head_c_below_threshold({max_conf:.3f}<{self.conf_threshold:.2f})",
                "raw_peak_model_xy": None,
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        dilated = cv2.dilate(prob_map, self._nms_kernel)
        peaks_mask = (prob_map == dilated) & (prob_map >= self.conf_threshold)
        ys, xs = np.where(peaks_mask)
        if ys.size == 0:
            py, px = np.unravel_index(int(np.argmax(prob_map)), prob_map.shape)
            conf = float(prob_map[py, px])
        else:
            probs_at_peaks = prob_map[ys, xs]
            best_idx = int(np.argmax(probs_at_peaks))
            px, py = int(xs[best_idx]), int(ys[best_idx])
            conf = float(probs_at_peaks[best_idx])

        # Subpixel 3x3 weighted centroid around peak (clamped within +/-0.5 px of integer peak)
        h_m, w_m = prob_map.shape[:2]
        y0, y1 = max(0, py - 1), min(h_m, py + 2)
        x0, x1 = max(0, px - 1), min(w_m, px + 2)
        patch = np.maximum(0.0, prob_map[y0:y1, x0:x1].astype(np.float64) - (self.conf_threshold * 0.5))
        w_sum = float(patch.sum())
        if w_sum > 1e-8:
            gy, gx = np.mgrid[y0:y1, x0:x1]
            sub_x = float(np.clip((gx * patch).sum() / w_sum, px - 0.5, px + 0.5))
            sub_y = float(np.clip((gy * patch).sum() / w_sum, py - 0.5, py + 0.5))
        else:
            sub_x, sub_y = float(px), float(py)

        if tfm is not None:
            x_orig, y_orig = tfm.map_point_to_original(sub_x, sub_y)
        else:
            x_orig, y_orig = sub_x, sub_y

        if not (math.isfinite(x_orig) and math.isfinite(y_orig) and math.isfinite(conf)):
            return {
                "candidate_valid": False,
                "candidate_x": None,
                "candidate_y": None,
                "candidate_confidence": 0.0,
                "heatmap_peak": round(max_conf, 4),
                "heatmap_statistics": stats,
                "candidate_source": "NONE",
                "candidate_quality": "INVALID",
                "rejection_reason": "non_finite_coordinates",
                "raw_peak_model_xy": None,
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        cx = round(float(x_orig), 2)
        cy = round(float(y_orig), 2)
        conf_r = round(conf, 4)

        contact_wire_near_cp = True
        wire_candidate_count = 0
        if wire_mask_m is not None and int(np.sum(wire_mask_m > 0)) > 0:
            r_m = 20
            wy0, wy1 = max(0, py - r_m), min(h_m, py + r_m + 1)
            wx0, wx1 = max(0, px - r_m), min(w_m, px + r_m + 1)
            contact_wire_near_cp = bool(np.any(wire_mask_m[wy0:wy1, wx0:wx1] > 0))
            band = (wire_mask_m[max(0, py - 45) : min(h_m, py + 5), :] > 0).astype(np.uint8)
            n_w, _, w_stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
            wire_candidate_count = sum(1 for c in range(1, n_w) if int(w_stats[c, cv2.CC_STAT_AREA]) >= 10)

        # Spatial plausibility check against carbon-strip geometry (never replaces Head C)
        if strip_geom is not None and strip_geom.get("valid"):
            lx = float(strip_geom["left_x"]) - 35.0
            rx = float(strip_geom["right_x"]) + 35.0
            scx = float(strip_geom["center_x"])
            slope = float(strip_geom.get("slope", 0.0))
            y_on_strip = float(strip_geom["top_y"]) + slope * (cx - scx)
            if not (lx <= cx <= rx) or abs(cy - y_on_strip) > 45.0:
                return {
                    "candidate_valid": False,
                    "candidate_x": cx,
                    "candidate_y": cy,
                    "candidate_confidence": conf_r,
                    "heatmap_peak": round(max_conf, 4),
                    "heatmap_statistics": stats,
                    "candidate_source": "HEAD_C",
                    "candidate_quality": "INVALID",
                    "rejection_reason": "outside_carbon_strip_plausibility_band",
                    "raw_peak_model_xy": (round(sub_x, 2), round(sub_y, 2)),
                    "contact_wire_near_cp": contact_wire_near_cp,
                    "wire_candidate_count": wire_candidate_count,
                    "selected_wire_id": int(round(cx / 20.0)),
                }

        quality = "STRONG" if conf_r >= 0.65 else "MODERATE"
        return {
            "candidate_valid": True,
            "candidate_x": cx,
            "candidate_y": cy,
            "candidate_confidence": conf_r,
            "heatmap_peak": round(max_conf, 4),
            "heatmap_statistics": stats,
            "candidate_source": "HEAD_C",
            "candidate_quality": quality,
            "rejection_reason": None,
            "raw_peak_model_xy": (round(sub_x, 2), round(sub_y, 2)),
            "contact_wire_near_cp": contact_wire_near_cp,
            "wire_candidate_count": wire_candidate_count,
            "selected_wire_id": int(round(cx / 20.0)),
        }


class ContactPointObstacleDetector:
    """Evaluates whether ohe_mast or bridge_structure is spatially near the contact-point region."""

    def __init__(self, roi_margin_x_px: int = 70, roi_margin_y_px: int = 85, min_local_pixels: int = 40) -> None:
        self.roi_margin_x_px = roi_margin_x_px
        self.roi_margin_y_px = roi_margin_y_px
        self.min_local_pixels = min_local_pixels

    def detect(
        self,
        mast_mask: Optional[np.ndarray],
        bridge_mask: Optional[np.ndarray],
        ref_xy: Optional[Tuple[float, float]],
        frame_shape: Tuple[int, int] = (480, 640),
    ) -> Dict[str, Any]:
        if ref_xy is None:
            return {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False, "obstacle_mask_pixels": 0}
        h, w = frame_shape
        cx, cy = float(ref_xy[0]), float(ref_xy[1])
        x0 = max(0, int(round(cx)) - self.roi_margin_x_px)
        x1 = min(w, int(round(cx)) + self.roi_margin_x_px)
        y0 = max(0, int(round(cy)) - self.roi_margin_y_px)
        y1 = min(h, int(round(cy)) + self.roi_margin_y_px)

        b_px = int(np.sum(bridge_mask[y0:y1, x0:x1] > 0)) if (bridge_mask is not None and bridge_mask.shape[:2] == (h, w)) else 0
        m_px = int(np.sum(mast_mask[y0:y1, x0:x1] > 0)) if (mast_mask is not None and mast_mask.shape[:2] == (h, w)) else 0

        if b_px >= self.min_local_pixels and b_px >= m_px:
            return {"obstacle_type": "BRIDGE", "obstacle_near_contact_point": True, "obstacle_mask_pixels": b_px}
        if m_px >= self.min_local_pixels:
            return {"obstacle_type": "MAST", "obstacle_near_contact_point": True, "obstacle_mask_pixels": m_px}
        return {"obstacle_type": "NORMAL", "obstacle_near_contact_point": False, "obstacle_mask_pixels": max(b_px, m_px)}


class ContactPointController:
    """Component B: Deterministic obstacle-aware contact-point state machine."""

    def __init__(
        self,
        max_jump_px: float = 8.0,
        recovery_frames: int = 3,
        max_mast_hold_frames: int = 15,
        max_bridge_hold_frames: int = 45,
        candidate_consistency_px: float = 8.0,
        noise_deadband_px: float = 0.6,
    ) -> None:
        self.max_jump_px = float(max_jump_px)
        self.recovery_frames = max(1, int(recovery_frames))
        self.max_mast_hold_frames = max(1, int(max_mast_hold_frames))
        self.max_bridge_hold_frames = max(1, int(max_bridge_hold_frames))
        self.candidate_consistency_px = float(candidate_consistency_px)
        self.noise_deadband_px = float(noise_deadband_px)

        self.last_accepted_cp: Optional[Tuple[float, float]] = None
        self.pending_candidate: Optional[Tuple[float, float]] = None
        self.pending_count: int = 0
        self.hold_frame_count: int = 0
        self.hold_expired: bool = False
        self.was_holding: bool = False
        self.state: str = "NORMAL_UNAVAILABLE"

    def step(self, candidate: Dict[str, Any], obstacle: Dict[str, Any]) -> Dict[str, Any]:
        cand_valid = bool(candidate.get("candidate_valid"))
        cx = candidate.get("candidate_x")
        cy = candidate.get("candidate_y")
        obs_near = bool(obstacle.get("obstacle_near_contact_point"))
        obs_type = str(obstacle.get("obstacle_type") or "NORMAL")
        hold_limit = self.max_bridge_hold_frames if obs_type == "BRIDGE" else self.max_mast_hold_frames

        if cand_valid and cx is not None and cy is not None:
            rx, ry = float(cx), float(cy)
            if self.last_accepted_cp is None or self.hold_expired:
                # Initial acquisition or clean post-expiry reacquisition (never deadlocked)
                reacq = self.hold_expired or self.was_holding
                self.last_accepted_cp = (rx, ry)
                self.pending_candidate = None
                self.pending_count = 0
                self.hold_frame_count = 0
                self.hold_expired = False
                self.was_holding = False
                self.state = "REACQUIRED" if reacq else ("LIVE_OBSTACLE" if obs_near else "LIVE_NORMAL")
                return self._pack(candidate, obstacle, "MODEL_CURRENT", rx, ry, None)

            disp = math.hypot(rx - self.last_accepted_cp[0], ry - self.last_accepted_cp[1])
            if disp <= self.max_jump_px:
                ax, ay = (
                    self.last_accepted_cp
                    if disp <= self.noise_deadband_px
                    else (rx, ry)
                )
                reacq = self.was_holding
                self.last_accepted_cp = (ax, ay)
                self.pending_candidate = None
                self.pending_count = 0
                self.hold_frame_count = 0
                self.hold_expired = False
                self.was_holding = False
                self.state = "REACQUIRED" if reacq else ("LIVE_OBSTACLE" if obs_near else "LIVE_NORMAL")
                return self._pack(candidate, obstacle, "MODEL_CURRENT", ax, ay, None)

            # Large jump (> max_jump_px): require consecutive consistent confirmations
            if self.pending_candidate is not None and math.hypot(rx - self.pending_candidate[0], ry - self.pending_candidate[1]) <= self.candidate_consistency_px:
                self.pending_count += 1
            else:
                self.pending_count = 1
            self.pending_candidate = (rx, ry)

            if self.pending_count >= self.recovery_frames:
                self.last_accepted_cp = (rx, ry)
                self.pending_candidate = None
                self.pending_count = 0
                self.hold_frame_count = 0
                self.hold_expired = False
                self.was_holding = False
                self.state = "REACQUIRED"
                return self._pack(candidate, obstacle, "MODEL_CURRENT", rx, ry, None)

            # Waiting for jump confirmation
            if obs_near and self.hold_frame_count < hold_limit:
                self.hold_frame_count += 1
                self.was_holding = True
                self.state = "OBSTACLE_HOLD"
                return self._pack(candidate, obstacle, "HELD_PREVIOUS", self.last_accepted_cp[0], self.last_accepted_cp[1], f"jump_confirm({self.pending_count}/{self.recovery_frames})")
            if not obs_near and self.hold_frame_count < self.recovery_frames:
                self.hold_frame_count += 1
                self.was_holding = True
                self.state = "OBSTACLE_HOLD" if obs_near else "LIVE_NORMAL"
                return self._pack(candidate, obstacle, "HELD_PREVIOUS", self.last_accepted_cp[0], self.last_accepted_cp[1], f"jump_confirm({self.pending_count}/{self.recovery_frames})")

            self.hold_expired = True
            self.was_holding = False
            self.state = "OBSTACLE_UNAVAILABLE" if obs_near else "NORMAL_UNAVAILABLE"
            return self._pack(candidate, obstacle, "UNAVAILABLE", None, None, "jump_rejected_hold_expired")

        # Invalid / missing Head C candidate
        self.pending_candidate = None
        self.pending_count = 0
        if obs_near:
            if self.last_accepted_cp is not None and self.hold_frame_count < hold_limit:
                self.hold_frame_count += 1
                self.hold_expired = False
                self.was_holding = True
                self.state = "OBSTACLE_HOLD"
                return self._pack(candidate, obstacle, "HELD_PREVIOUS", self.last_accepted_cp[0], self.last_accepted_cp[1], candidate.get("rejection_reason"))
            self.hold_expired = self.last_accepted_cp is not None
            self.was_holding = False
            self.state = "OBSTACLE_UNAVAILABLE"
            return self._pack(candidate, obstacle, "UNAVAILABLE", None, None, candidate.get("rejection_reason") or "obstacle_hold_expired")

        # NORMAL frame with invalid Head C -> NEVER hold!
        self.hold_frame_count = 0
        self.hold_expired = False
        self.was_holding = False
        self.state = "NORMAL_UNAVAILABLE"
        return self._pack(candidate, obstacle, "UNAVAILABLE", None, None, candidate.get("rejection_reason") or "normal_head_c_invalid")

    def _pack(
        self,
        candidate: Dict[str, Any],
        obstacle: Dict[str, Any],
        source: str,
        ax: Optional[float],
        ay: Optional[float],
        rej: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "contact_point_state": self.state,
            "contact_point_source": source,
            "head_c_confidence": candidate.get("candidate_confidence"),
            "head_c_raw_x": candidate.get("candidate_x"),
            "head_c_raw_y": candidate.get("candidate_y"),
            "candidate_valid": bool(candidate.get("candidate_valid")),
            "accepted_x": round(ax, 2) if ax is not None else None,
            "accepted_y": round(ay, 2) if ay is not None else None,
            "obstacle_type": obstacle.get("obstacle_type", "NORMAL"),
            "obstacle_near_contact_point": bool(obstacle.get("obstacle_near_contact_point")),
            "rejection_reason": rej,
            "hold_frame_count": self.hold_frame_count,
            "hold_expired": self.hold_expired,
        }
