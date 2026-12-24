"""Model-authoritative carbon-strip detector, obstacle context detector, and deterministic state machine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from config import settings
from services.calibration_service import extract_carbon_strip_geometry_with_diagnostics


def load_verified_class_ids() -> Dict[str, int]:
    """Loads and verifies active class IDs from model_class_mapping.json."""
    mapping_path = settings.class_mapping_path
    ids = {
        "bridge_structure": settings.bridge_class_id,
        "cantilever_assembly": settings.cantilever_class_id,
        "carbon_strip": settings.carbon_strip_class_id,
        "contact_wire": settings.contact_wire_class_id,
        "ohe_insulator": settings.insulator_class_id,
        "ohe_mast": settings.mast_class_id,
        "ohe_portal_gantry": settings.portal_gantry_class_id,
    }
    if mapping_path.is_file():
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        name_to_id = {v: int(k) for k, v in data.get("id_to_name", {}).items()}
        for name in list(ids.keys()):
            if name in name_to_id:
                ids[name] = name_to_id[name]
    return ids


@dataclass
class DetectorConfig:
    min_width_px: float = 80.0
    max_width_px: float = 360.0
    min_height_px: float = 7.0
    min_aspect_ratio: float = 4.0
    max_angle_deg: float = 12.0
    partial_stub_max_px: float = 105.0
    partial_stub_ref_min_px: float = 200.0


class CarbonStripDetector:
    """Component A: Model-authoritative current-frame carbon-strip candidate extractor."""

    def __init__(self, cfg: Optional[DetectorConfig] = None) -> None:
        self.cfg = cfg or DetectorConfig()

    def detect(
        self,
        carbon_mask: Optional[np.ndarray],
        carbon_prob: Optional[np.ndarray] = None,
        cantilever_prob: Optional[np.ndarray] = None,
        cp_hint: Optional[Tuple[Optional[float], Optional[float]]] = None,
        prev_strip: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raw_pixels = int(np.sum(carbon_mask > 0)) if carbon_mask is not None else 0
        if carbon_prob is not None and carbon_prob.size > 0:
            prob_stats = {
                "min": round(float(carbon_prob.min()), 5),
                "mean": round(float(carbon_prob.mean()), 5),
                "p99": round(float(np.percentile(carbon_prob, 99.0)), 5),
                "max": round(float(carbon_prob.max()), 5),
            }
        else:
            prob_stats = {"min": 0.0, "mean": 0.0, "p99": 0.0, "max": 0.0}

        geom, diag = extract_carbon_strip_geometry_with_diagnostics(
            carbon_mask,
            carbon_prob=carbon_prob,
            cantilever_prob=cantilever_prob,
            cp_hint=cp_hint,
            prev_strip=prev_strip,
            min_width_px=self.cfg.min_width_px,
            max_width_px=self.cfg.max_width_px,
            min_height_px=self.cfg.min_height_px,
            min_aspect_ratio=self.cfg.min_aspect_ratio,
            max_angle_deg=self.cfg.max_angle_deg,
        )
        comp_count = int(diag.get("candidate_count", 0))
        rejection_reason = diag.get("rejection_reason")

        if geom is None or not geom.get("valid"):
            return {
                "candidate_valid": False,
                "raw_probability_statistics": prob_stats,
                "raw_mask_pixels": raw_pixels,
                "component_count": comp_count,
                "candidate_mask": None,
                "candidate_bbox": None,
                "candidate_width_px": None,
                "candidate_height_px": None,
                "candidate_centerline": None,
                "candidate_endpoints": None,
                "candidate_confidence": prob_stats["max"],
                "candidate_quality": "INVALID",
                "rejection_reason": rejection_reason or ("CARBON_STRIP_MASK_EMPTY" if raw_pixels == 0 else "NO_VALID_CANDIDATE"),
                "geometry": None,
            }

        w_px = float(geom["width_px"])
        h_px = max(1.0, float(geom["bottom_y"]) - float(geom["top_y"]))
        # Guard against an obvious isolated partial stub (<105 px) when a full strip (>=200 px) was active
        if (
            prev_strip is not None
            and prev_strip.get("valid")
            and float(prev_strip.get("width_px", 0.0)) >= self.cfg.partial_stub_ref_min_px
            and w_px <= self.cfg.partial_stub_max_px
        ):
            return {
                "candidate_valid": False,
                "raw_probability_statistics": prob_stats,
                "raw_mask_pixels": raw_pixels,
                "component_count": comp_count,
                "candidate_mask": None,
                "candidate_bbox": (float(geom["left_x"]), float(geom["top_y"]), float(geom["right_x"]), float(geom["bottom_y"])),
                "candidate_width_px": w_px,
                "candidate_height_px": round(h_px, 2),
                "candidate_centerline": None,
                "candidate_endpoints": None,
                "candidate_confidence": geom.get("carbon_strip_mean_prob") or prob_stats["max"],
                "candidate_quality": "INVALID",
                "rejection_reason": f"partial_stub_rejected(w={w_px:.1f})",
                "geometry": None,
            }

        lx = float(geom["left_x"])
        rx = float(geom["right_x"])
        cx = float(geom["center_x"])
        ty = float(geom["top_y"])
        slope = float(geom.get("slope", 0.0))
        y_left = round(ty + slope * (lx - cx), 2)
        y_right = round(ty + slope * (rx - cx), 2)
        conf = geom.get("carbon_strip_mean_prob")
        if conf is None:
            conf = prob_stats["max"] if prob_stats["max"] > 0 else 0.85
        quality = "STRONG" if (w_px >= 180.0 and float(conf) >= 0.70) else "MODERATE"

        return {
            "candidate_valid": True,
            "raw_probability_statistics": prob_stats,
            "raw_mask_pixels": raw_pixels,
            "component_count": comp_count,
            "candidate_mask": diag.get("selected_component_mask"),
            "candidate_bbox": (lx, ty, rx, float(geom["bottom_y"])),
            "candidate_width_px": w_px,
            "candidate_height_px": round(h_px, 2),
            "candidate_centerline": {
                "center_x": cx,
                "top_y": ty,
                "slope": slope,
                "angle_deg": float(geom.get("angle_deg", 0.0)),
            },
            "candidate_endpoints": ((lx, y_left), (rx, y_right)),
            "candidate_confidence": round(float(conf), 4),
            "candidate_quality": quality,
            "rejection_reason": None,
            "geometry": geom,
        }


class ObstacleContextDetector:
    """Component B: Evaluates whether ohe_mast or bridge_structure is spatially near the strip."""

    def __init__(self, roi_margin_x_px: int = 60, roi_margin_y_px: int = 80, min_local_pixels: int = 40) -> None:
        self.roi_margin_x_px = roi_margin_x_px
        self.roi_margin_y_px = roi_margin_y_px
        self.min_local_pixels = min_local_pixels

    def detect(
        self,
        mast_mask: Optional[np.ndarray],
        bridge_mask: Optional[np.ndarray],
        strip_bbox: Optional[Tuple[float, float, float, float]],
        frame_shape: Tuple[int, int] = (480, 640),
    ) -> Dict[str, Any]:
        h, w = frame_shape
        if strip_bbox is not None:
            lx, ty, rx, by = strip_bbox
            x0 = max(0, int(round(lx)) - self.roi_margin_x_px)
            x1 = min(w, int(round(rx)) + self.roi_margin_x_px)
            y0 = max(0, int(round(ty)) - self.roi_margin_y_px)
            y1 = min(h, int(round(by)) + self.roi_margin_y_px)
            sx_c = 0.5 * (lx + rx)
            sy_c = 0.5 * (ty + by)
        else:
            # Without any strip reference, no local strip proximity can be established
            return {
                "obstacle_type": "NORMAL",
                "obstacle_near_strip": False,
                "obstacle_confidence": 0.0,
                "obstacle_mask_pixels": 0,
                "distance_to_strip_px": None,
                "obstacle_context_valid": False,
            }

        def _local_stats(mask: Optional[np.ndarray]) -> Tuple[int, Optional[float]]:
            if mask is None or mask.shape[:2] != (h, w):
                return 0, None
            roi = mask[y0:y1, x0:x1] > 0
            px = int(np.sum(roi))
            if px == 0:
                return 0, None
            ry_idx, rx_idx = np.nonzero(roi)
            gy = ry_idx.astype(np.float64) + y0
            gx = rx_idx.astype(np.float64) + x0
            dx = np.maximum(0.0, np.maximum(lx - gx, gx - rx))
            dy = np.maximum(0.0, np.maximum(ty - gy, gy - by))
            min_dist = float(np.min(np.hypot(dx, dy)))
            return px, round(min_dist, 2)

        bridge_px, bridge_dist = _local_stats(bridge_mask)
        mast_px, mast_dist = _local_stats(mast_mask)

        bridge_near = bridge_px >= self.min_local_pixels
        mast_near = mast_px >= self.min_local_pixels

        if bridge_near and (not mast_near or bridge_px >= mast_px):
            obs_type = "BRIDGE"
            obs_px = bridge_px
            obs_dist = bridge_dist
            near = True
            conf = min(1.0, round(bridge_px / 1500.0, 3))
        elif mast_near:
            obs_type = "MAST"
            obs_px = mast_px
            obs_dist = mast_dist
            near = True
            conf = min(1.0, round(mast_px / 600.0, 3))
        else:
            obs_type = "NORMAL"
            obs_px = max(bridge_px, mast_px)
            obs_dist = bridge_dist if bridge_px >= mast_px else mast_dist
            near = False
            conf = 0.0

        return {
            "obstacle_type": obs_type,
            "obstacle_near_strip": near,
            "obstacle_confidence": conf,
            "obstacle_mask_pixels": obs_px,
            "distance_to_strip_px": obs_dist,
            "obstacle_context_valid": True,
        }


class CarbonStripStateMachine:
    """Component C: 4-state deterministic carbon-strip controller (model-first, bounded obstacle hold)."""

    def __init__(self, max_mast_hold_frames: int = 15, max_bridge_hold_frames: int = 45) -> None:
        self.max_mast_hold_frames = max(1, int(max_mast_hold_frames))
        self.max_bridge_hold_frames = max(1, int(max_bridge_hold_frames))
        self.last_valid_geometry: Optional[Dict[str, Any]] = None
        self.last_valid_bbox: Optional[Tuple[float, float, float, float]] = None
        self.hold_frame_count: int = 0
        self.hold_expired: bool = False
        self.was_holding: bool = False
        self.state: str = "NORMAL_UNAVAILABLE"

    def step(self, candidate: Dict[str, Any], obstacle: Dict[str, Any]) -> Dict[str, Any]:
        cand_valid = bool(candidate.get("candidate_valid"))
        obs_near = bool(obstacle.get("obstacle_near_strip"))
        obs_type = str(obstacle.get("obstacle_type") or "NORMAL")

        if cand_valid and candidate.get("geometry") is not None:
            geom = dict(candidate["geometry"])
            self.last_valid_geometry = geom
            self.last_valid_bbox = candidate.get("candidate_bbox")
            reacquired = self.was_holding or self.hold_expired
            self.hold_frame_count = 0
            self.hold_expired = False
            self.was_holding = False
            if reacquired:
                self.state = "REACQUIRED"
                diag_code = "TRACKER_REACQUIRED"
            elif obs_near:
                self.state = "LIVE_OBSTACLE"
                diag_code = "MODEL_INFERENCE_OK"
            else:
                self.state = "LIVE_NORMAL"
                diag_code = "MODEL_INFERENCE_OK"

            return {
                "carbon_strip_state": self.state,
                "detection_source": "MODEL_CURRENT",
                "obstacle_type": obs_type,
                "obstacle_near_strip": obs_near,
                "candidate_valid": True,
                "candidate_confidence": candidate.get("candidate_confidence"),
                "raw_strip_pixels": candidate.get("raw_mask_pixels", 0),
                "current_candidate_width_px": candidate.get("candidate_width_px"),
                "accepted_strip_width_px": float(geom["width_px"]),
                "held_strip_width_px": None,
                "accepted_geometry": geom,
                "diagnostic_code": diag_code,
                "rejection_reason": None,
                "hold_frame_count": 0,
                "hold_expired": False,
            }

        # Current model candidate is invalid: check spatial obstacle context
        if obs_near:
            hold_limit = self.max_bridge_hold_frames if obs_type == "BRIDGE" else self.max_mast_hold_frames
            if self.last_valid_geometry is not None and self.hold_frame_count < hold_limit:
                self.hold_frame_count += 1
                self.hold_expired = False
                self.was_holding = True
                self.state = "OBSTACLE_HOLD"
                held_geom = dict(self.last_valid_geometry)
                return {
                    "carbon_strip_state": "OBSTACLE_HOLD",
                    "detection_source": "HELD_PREVIOUS",
                    "obstacle_type": obs_type,
                    "obstacle_near_strip": True,
                    "candidate_valid": False,
                    "candidate_confidence": candidate.get("candidate_confidence"),
                    "raw_strip_pixels": candidate.get("raw_mask_pixels", 0),
                    "current_candidate_width_px": candidate.get("candidate_width_px"),
                    "accepted_strip_width_px": float(held_geom["width_px"]),
                    "held_strip_width_px": float(held_geom["width_px"]),
                    "accepted_geometry": held_geom,
                    "diagnostic_code": "TRACKER_HOLD",
                    "rejection_reason": candidate.get("rejection_reason"),
                    "hold_frame_count": self.hold_frame_count,
                    "hold_expired": False,
                }

            self.hold_expired = self.last_valid_geometry is not None
            self.was_holding = False
            self.state = "OBSTACLE_UNAVAILABLE"
            return {
                "carbon_strip_state": "OBSTACLE_UNAVAILABLE",
                "detection_source": "NONE",
                "obstacle_type": obs_type,
                "obstacle_near_strip": True,
                "candidate_valid": False,
                "candidate_confidence": candidate.get("candidate_confidence"),
                "raw_strip_pixels": candidate.get("raw_mask_pixels", 0),
                "current_candidate_width_px": candidate.get("candidate_width_px"),
                "accepted_strip_width_px": None,
                "held_strip_width_px": None,
                "accepted_geometry": None,
                "diagnostic_code": "TRACKER_UNAVAILABLE",
                "rejection_reason": candidate.get("rejection_reason") or "obstacle_hold_expired",
                "hold_frame_count": self.hold_frame_count,
                "hold_expired": self.hold_expired,
            }

        # NORMAL scene with invalid current model detection: NEVER hold!
        self.hold_frame_count = 0
        self.hold_expired = False
        self.was_holding = False
        self.state = "NORMAL_UNAVAILABLE"
        raw_px = int(candidate.get("raw_mask_pixels", 0))
        diag_code = "CARBON_STRIP_MASK_EMPTY" if raw_px == 0 else "GEOMETRY_INVALID"
        return {
            "carbon_strip_state": "NORMAL_UNAVAILABLE",
            "detection_source": "NONE",
            "obstacle_type": obs_type,
            "obstacle_near_strip": False,
            "candidate_valid": False,
            "candidate_confidence": candidate.get("candidate_confidence"),
            "raw_strip_pixels": raw_px,
            "current_candidate_width_px": candidate.get("candidate_width_px"),
            "accepted_strip_width_px": None,
            "held_strip_width_px": None,
            "accepted_geometry": None,
            "diagnostic_code": diag_code,
            "rejection_reason": candidate.get("rejection_reason") or "normal_detection_invalid",
            "hold_frame_count": 0,
            "hold_expired": False,
        }


class CarbonStripController:
    """Unified owner of carbon-strip detection, obstacle context, and deterministic state machine."""

    def __init__(
        self,
        detector_cfg: Optional[DetectorConfig] = None,
        max_mast_hold_frames: int = 15,
        max_bridge_hold_frames: int = 45,
    ) -> None:
        self.detector = CarbonStripDetector(detector_cfg)
        self.obstacle_detector = ObstacleContextDetector()
        self.state_machine = CarbonStripStateMachine(
            max_mast_hold_frames=max_mast_hold_frames,
            max_bridge_hold_frames=max_bridge_hold_frames,
        )

    def update(
        self,
        carbon_mask: Optional[np.ndarray],
        mast_mask: Optional[np.ndarray] = None,
        bridge_mask: Optional[np.ndarray] = None,
        carbon_prob: Optional[np.ndarray] = None,
        cantilever_prob: Optional[np.ndarray] = None,
        cp_hint: Optional[Tuple[Optional[float], Optional[float]]] = None,
        frame_shape: Tuple[int, int] = (480, 640),
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        candidate = self.detector.detect(
            carbon_mask=carbon_mask,
            carbon_prob=carbon_prob,
            cantilever_prob=cantilever_prob,
            cp_hint=cp_hint,
            prev_strip=self.state_machine.last_valid_geometry,
        )
        ref_bbox = candidate.get("candidate_bbox") or self.state_machine.last_valid_bbox
        obstacle = self.obstacle_detector.detect(
            mast_mask=mast_mask,
            bridge_mask=bridge_mask,
            strip_bbox=ref_bbox,
            frame_shape=frame_shape,
        )
        state_out = self.state_machine.step(candidate, obstacle)
        return state_out, candidate, obstacle
