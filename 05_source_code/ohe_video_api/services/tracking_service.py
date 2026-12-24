"""Single contact-point Kalman tracker with confidence-aware distance gating."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings
from services.calibration_service import (
    HeightCalibrator,
    StaggerCalibrator,
    build_ruler_geometry,
)
from services.carbon_strip_controller import CarbonStripController
from services.contact_point_controller import ContactPointController, ContactPointObstacleDetector
from services.obstacle_aware_tracking_controller import ObstacleAwareTrackingController
from services.visualization_service import get_stagger_region_color, get_stagger_region_id


class ContactPointTracker:
    """
    Lightweight constant-velocity Kalman filter for single contact-point tracking.
    Maintains strict separation between raw detections and tracked estimates.
    """

    def __init__(
        self,
        max_missed_frames: int = 5,
        max_jump_px: float = 80.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
    ) -> None:
        self.max_missed_frames = max_missed_frames
        self.max_jump_px = max_jump_px
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        self.track_id: int = 0
        self.active: bool = False
        self.missed_frames: int = 0
        self.tracks_created: int = 0
        self.track_resets: int = 0
        self.current_track_length: int = 0
        self.longest_track_length: int = 0
        self.trajectory: List[Tuple[float, float]] = []

        # State [x, y, vx, vy]
        self._x = np.zeros((4, 1), dtype=np.float64)
        self._P = np.eye(4, dtype=np.float64) * 100.0
        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._Q = np.eye(4, dtype=np.float64) * process_noise
        self._R = np.eye(2, dtype=np.float64) * measurement_noise

    def _init_track(self, x: float, y: float, is_reset: bool) -> None:
        self.track_id += 1
        self.tracks_created += 1
        if is_reset:
            self.track_resets += 1
        self.active = True
        self.missed_frames = 0
        self.current_track_length = 1
        self.longest_track_length = max(self.longest_track_length, self.current_track_length)
        self._x = np.array([[x], [y], [0.0], [0.0]], dtype=np.float64)
        self._P = np.eye(4, dtype=np.float64) * 10.0
        self.trajectory = [(x, y)]

    def _predict_step(self) -> Tuple[float, float]:
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        return float(self._x[0, 0]), float(self._x[1, 0])

    def _update_step(self, x: float, y: float, confidence: float) -> Tuple[float, float]:
        z = np.array([[x], [y]], dtype=np.float64)
        # Confidence-aware measurement noise scaling
        r_scale = 1.0 / max(0.25, float(confidence))
        R = self._R * r_scale
        y_res = z - (self._H @ self._x)
        S = self._H @ self._P @ self._H.T + R
        K = self._P @ self._H.T @ np.linalg.inv(S)
        self._x = self._x + (K @ y_res)
        I = np.eye(4, dtype=np.float64)
        self._P = (I - K @ self._H) @ self._P
        return float(self._x[0, 0]), float(self._x[1, 0])

    def update(
        self,
        detected: bool,
        raw_x: Optional[float],
        raw_y: Optional[float],
        confidence: float,
    ) -> Dict[str, Any]:
        """Updates tracker with a single frame's raw detection and returns separated fields."""
        track_reset = False

        if detected and raw_x is not None and raw_y is not None:
            if not self.active:
                self._init_track(raw_x, raw_y, is_reset=(self.tracks_created > 0))
                track_reset = self.tracks_created > 1
                tx, ty = raw_x, raw_y
            else:
                pred_x, pred_y = self._predict_step()
                jump_dist = math.hypot(raw_x - pred_x, raw_y - pred_y)
                if jump_dist > self.max_jump_px:
                    # Sudden jump beyond gate -> terminate previous track & start new track
                    self._init_track(raw_x, raw_y, is_reset=True)
                    track_reset = True
                    tx, ty = raw_x, raw_y
                else:
                    tx, ty = self._update_step(raw_x, raw_y, confidence)
                    self.missed_frames = 0
                    self.current_track_length += 1
                    self.longest_track_length = max(self.longest_track_length, self.current_track_length)
                    self.trajectory.append((tx, ty))
            status = "TRACKING"
        else:
            if self.active and self.missed_frames < self.max_missed_frames:
                self.missed_frames += 1
                tx, ty = self._predict_step()
                self.current_track_length += 1
                self.longest_track_length = max(self.longest_track_length, self.current_track_length)
                self.trajectory.append((tx, ty))
                status = "PREDICTING"
            else:
                if self.active:
                    self.active = False
                    self.missed_frames += 1
                    self.trajectory = []
                tx, ty = None, None
                status = "LOST"

        if len(self.trajectory) > 40:
            self.trajectory = self.trajectory[-40:]

        return {
            "track_id": self.track_id if status != "LOST" else None,
            "tracked_x": round(tx, 2) if tx is not None else None,
            "tracked_y": round(ty, 2) if ty is not None else None,
            "tracking_status": status,
            "missed_frames": self.missed_frames,
            "track_reset": track_reset,
            "trajectory": list(self.trajectory),
        }


class BridgeSceneClassifier:
    """Detects bridge entry, under-bridge darkness, and exit using sky luminance + segmentation."""

    def __init__(
        self,
        sky_region_frac: float = settings.bridge_sky_region_frac,
        dark_threshold: int = settings.bridge_dark_threshold,
        min_dark_frac: float = settings.bridge_min_dark_frac,
        enter_debounce_frames: int = settings.bridge_enter_debounce_frames,
        exit_clear_frames: int = settings.bridge_exit_clear_frames,
        seg_min_frac: float = settings.bridge_seg_min_frac,
    ) -> None:
        self.sky_region_frac = sky_region_frac
        self.dark_threshold = dark_threshold
        self.min_dark_frac = min_dark_frac
        self.enter_debounce_frames = enter_debounce_frames
        self.exit_clear_frames = exit_clear_frames
        self.seg_min_frac = seg_min_frac

        self._consecutive_dark = 0
        self._consecutive_clear = 0
        self._under_bridge = False

    def update(self, bgr_frame: Optional[np.ndarray], bridge_seg_frac: float = 0.0) -> Tuple[str, float, float]:
        dark_frac = 0.0
        mean_sky = 255.0
        is_dark = bridge_seg_frac >= self.seg_min_frac

        if bgr_frame is not None and bgr_frame.size > 0:
            gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY) if bgr_frame.ndim == 3 else bgr_frame
            sky_h = max(1, int(gray.shape[0] * self.sky_region_frac))
            sky = gray[:sky_h, :]
            dark_frac = float(np.sum(sky < self.dark_threshold)) / float(max(1, sky.size))
            mean_sky = float(np.mean(sky))
            if dark_frac >= self.min_dark_frac or mean_sky < 115.0:
                is_dark = True

        if is_dark:
            self._consecutive_dark += 1
            self._consecutive_clear = 0
        else:
            self._consecutive_clear += 1
            self._consecutive_dark = 0

        if not self._under_bridge and self._consecutive_dark >= self.enter_debounce_frames:
            self._under_bridge = True
        elif self._under_bridge and self._consecutive_clear >= self.exit_clear_frames:
            self._under_bridge = False

        if self._under_bridge:
            scene = "BRIDGE"
        elif self._consecutive_dark > 0:
            scene = "BRIDGE_ENTRY"
        else:
            scene = "OPEN_SKY"
        return scene, round(dark_frac, 4), round(mean_sky, 2)


class StrictContactPointLockTracker:
    """
    Hard temporal contact-point locking, bridge-hold, mast-hold, and calibrated
    stagger/relative-height state machine.

    Never interpolates, averages, or moves the accepted contact point toward a
    rejected jump. Only updates accepted coordinates, carbon-strip geometry,
    ruler geometry, stagger, and height together upon full confirmation.
    """

    def __init__(
        self,
        max_jump_px: float = settings.lock_max_jump_px,
        recovery_frames: int = settings.lock_recovery_frames,
        max_hold_frames: int = settings.lock_max_hold_frames,
        bridge_max_hold_frames: int = settings.bridge_max_hold_frames,
        candidate_consistency_px: float = settings.lock_candidate_consistency_px,
        mast_side: str = settings.stagger_default_mast_side,
        strip_max_width_diff_frac: float = settings.strip_continuity_max_width_diff_frac,
        strip_anchor_tol_px: float = settings.strip_continuity_anchor_tol_px,
        strip_max_hold_frames: int = settings.strip_continuity_max_hold_frames,
    ) -> None:
        if not (5.0 <= float(max_jump_px) <= 10.0):
            raise ValueError(f"max_jump_px must be within [5.0, 10.0], got {max_jump_px}")
        self.max_jump_px = float(max_jump_px)
        self.recovery_frames = max(1, int(recovery_frames))
        self.max_hold_frames = max(1, int(max_hold_frames))
        self.bridge_max_hold_frames = max(self.max_hold_frames, int(bridge_max_hold_frames))
        self.candidate_consistency_px = float(candidate_consistency_px)
        self.strip_max_width_diff_frac = float(strip_max_width_diff_frac)
        self.strip_anchor_tol_px = float(strip_anchor_tol_px)
        self.strip_max_hold_frames = max(1, int(strip_max_hold_frames))

        self.bridge_classifier = BridgeSceneClassifier()
        self.stagger_calibrator = StaggerCalibrator()
        self.height_calibrator = HeightCalibrator()

        # Explicit state fields required by specification
        self.last_accepted_contact_point: Optional[Tuple[float, float]] = None
        self.raw_detected_contact_point: Optional[Tuple[float, float]] = None
        self.pending_candidate: Optional[Tuple[float, float]] = None
        self.pending_candidate_count: int = 0
        self.contact_point_locked: bool = False
        self.bridge_hold_active: bool = False
        self.mast_stability_active: bool = False
        self.active_contact_wire_id: Optional[int] = None
        self.last_accepted_carbon_strip: Optional[Dict[str, Any]] = None
        self.last_accepted_ruler_geometry: Optional[Dict[str, Any]] = None
        self.last_valid_stagger: Optional[Dict[str, Any]] = None
        self.last_valid_height: Optional[Dict[str, Any]] = None
        self.hold_frame_count: int = 0
        self.measurement_status: str = "UNAVAILABLE"
        self.strip_geometry_hold_count: int = 0
        self.strip_geometry_status: str = "UNAVAILABLE"
        self.strip_rejection_reason: Optional[str] = None
        self.strip_controller = CarbonStripController(
            max_mast_hold_frames=self.max_hold_frames,
            max_bridge_hold_frames=self.bridge_max_hold_frames,
        )
        self.cp_obstacle_detector = ContactPointObstacleDetector()
        self.cp_controller = ContactPointController(
            max_jump_px=self.max_jump_px,
            recovery_frames=self.recovery_frames,
            max_mast_hold_frames=self.max_hold_frames,
            max_bridge_hold_frames=self.bridge_max_hold_frames,
            candidate_consistency_px=self.candidate_consistency_px,
        )
        self.obstacle_tracker = ObstacleAwareTrackingController(
            max_jump_px=self.max_jump_px,
            recovery_frames=self.recovery_frames,
            max_mast_hold_frames=self.max_hold_frames,
            max_bridge_hold_frames=self.bridge_max_hold_frames,
            candidate_consistency_px=self.candidate_consistency_px,
        )

        self.mast_side: str = mast_side
        self.track_id: int = 0
        self.tracks_created: int = 0
        self.track_resets: int = 0
        self.trajectory: List[Tuple[float, float]] = []
        self.rejected_jump_count: int = 0
        self.bridge_hold_frames_total: int = 0
        self.mast_hold_frames_total: int = 0

    @staticmethod
    def _is_geometrically_valid(
        rx: float,
        ry: float,
        strip_geom: Optional[Dict[str, Any]],
        contact_wire_near_cp: bool,
    ) -> bool:
        if not strip_geom or not strip_geom.get("valid"):
            return False
        if not contact_wire_near_cp:
            return False
        left_x = float(strip_geom["left_x"]) - 35.0
        right_x = float(strip_geom["right_x"]) + 35.0
        top_y = float(strip_geom["top_y"])
        if not (left_x <= rx <= right_x):
            return False
        if abs(ry - top_y) > 45.0:
            return False
        return True

    def _accept_new_state(
        self,
        rx: float,
        ry: float,
        strip_geom: Dict[str, Any],
        wire_id: Optional[int],
        is_reacquired: bool,
    ) -> None:
        if self.track_id == 0:
            self.track_id = 1
            self.tracks_created = 1
        elif is_reacquired:
            self.track_id += 1
            self.tracks_created += 1
            self.track_resets += 1

        self.last_accepted_contact_point = (round(rx, 2), round(ry, 2))
        self.last_accepted_carbon_strip = dict(strip_geom)
        self.last_accepted_ruler_geometry = build_ruler_geometry(strip_geom)
        if wire_id is not None:
            self.active_contact_wire_id = wire_id

        stagger = self.stagger_calibrator.compute(rx, strip_geom, self.mast_side)
        height = self.height_calibrator.compute(strip_geom, stagger.get("mm_per_px_x"))
        self.last_valid_stagger = stagger
        self.last_valid_height = height

        self.pending_candidate = None
        self.pending_candidate_count = 0
        self.contact_point_locked = False
        self.bridge_hold_active = False
        self.hold_frame_count = 0
        self.measurement_status = "ACCEPTED"
        self.trajectory.append(self.last_accepted_contact_point)
        if len(self.trajectory) > 40:
            self.trajectory = self.trajectory[-40:]

    def _advance_candidate(
        self,
        rx: float,
        ry: float,
        geom_valid: bool,
    ) -> bool:
        if not geom_valid:
            self.pending_candidate = None
            self.pending_candidate_count = 0
            return False
        if self.pending_candidate is not None:
            cand_dist = math.hypot(rx - self.pending_candidate[0], ry - self.pending_candidate[1])
            if cand_dist <= self.candidate_consistency_px:
                self.pending_candidate = (round(rx, 2), round(ry, 2))
                self.pending_candidate_count += 1
            else:
                self.pending_candidate = (round(rx, 2), round(ry, 2))
                self.pending_candidate_count = 1
        else:
            self.pending_candidate = (round(rx, 2), round(ry, 2))
            self.pending_candidate_count = 1
        return self.pending_candidate_count >= self.recovery_frames

    def update(
        self,
        detected: bool,
        raw_x: Optional[float],
        raw_y: Optional[float],
        confidence: float,
        strip_geom: Optional[Dict[str, Any]] = None,
        bgr_frame: Optional[np.ndarray] = None,
        bridge_seg_frac: float = 0.0,
        mast_detected: bool = False,
        mast_side: Optional[str] = None,
        contact_wire_near_cp: bool = True,
        wire_candidate_count: int = 1,
        selected_wire_id: Optional[int] = None,
        strip_candidate: Optional[Dict[str, Any]] = None,
        mast_mask_orig: Optional[np.ndarray] = None,
        bridge_mask_orig: Optional[np.ndarray] = None,
        cp_source: Optional[str] = None,
        cp_candidate: Optional[Dict[str, Any]] = None,
        phase1_det: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.raw_detected_contact_point = (
            (round(float(raw_x), 2), round(float(raw_y), 2))
            if (detected and raw_x is not None and raw_y is not None)
            else None
        )

        scene, sky_dark_frac, sky_mean = self.bridge_classifier.update(bgr_frame, bridge_seg_frac)
        # Preserve fixed ruler-consistent mast_side so noisy per-frame mast detections never flip stagger sign
        self.mast_stability_active = bool(mast_detected)
        is_bridge_scene = scene in ("BRIDGE_ENTRY", "BRIDGE")

        has_raw = detected and raw_x is not None and raw_y is not None
        rx = float(raw_x) if has_raw else 0.0
        ry = float(raw_y) if has_raw else 0.0

        if phase1_det is not None:
            frame_hw = bgr_frame.shape[:2] if bgr_frame is not None else (480, 640)
            obs_out = self.obstacle_tracker.update(phase1_det, frame_hw=frame_hw)
            ctrl_state = obs_out["strip_state"]
            cp_state = obs_out["cp_state"]
            det_source = obs_out["detection_source"]
            cp_src_label = obs_out["cp_detection_source"]
            eff_strip_geom = obs_out["accepted_strip_geometry"]
            acc_cp = obs_out["accepted_cp_coords"]
            strip_hold_expired = "strip_hold_expired" in str(obs_out.get("rejection_reason") or "")
            self.strip_geometry_hold_count = int(obs_out["strip_hold_frame_count"])
            self.strip_rejection_reason = obs_out["rejection_reason"]
            self.pending_candidate = self.obstacle_tracker.cp_pending
            self.pending_candidate_count = self.obstacle_tracker.cp_pending_count
            if ctrl_state == "OBSTACLE_HOLD":
                self.strip_geometry_status = "STRIP_GEOMETRY_HOLD"
            elif ctrl_state in ("LIVE_NORMAL", "LIVE_OBSTACLE", "REACQUIRED"):
                self.strip_geometry_status = "VALID"
            else:
                self.strip_geometry_status = "UNAVAILABLE"

            displacement = (
                round(
                    math.hypot(rx - self.last_accepted_contact_point[0], ry - self.last_accepted_contact_point[1]),
                    2,
                )
                if (has_raw and self.last_accepted_contact_point is not None)
                else None
            )

            overall_state = obs_out["tracker_state"]
            if overall_state in ("NORMAL_UNAVAILABLE", "OBSTACLE_UNAVAILABLE") or eff_strip_geom is None or acc_cp is None:
                self.contact_point_locked = False
                self.bridge_hold_active = False
                self.measurement_status = "UNAVAILABLE"
                self.hold_frame_count = int(obs_out["hold_frame_count"])
            elif det_source in ("HELD_PREVIOUS", "PARTIAL_HELD"):
                self.hold_frame_count = int(obs_out["hold_frame_count"])
                self.contact_point_locked = True
                if obs_out["obstacle_type"] == "BRIDGE":
                    self.bridge_hold_active = True
                    self.bridge_hold_frames_total += 1
                    self.measurement_status = "BRIDGE_HOLD"
                else:
                    self.bridge_hold_active = False
                    self.mast_hold_frames_total += 1
                    self.measurement_status = "MAST_HOLD"
                # Recompute calibration using independent accepted strip + CP snapshot (never overwrite strip/CP math)
                self.last_accepted_contact_point = (round(float(acc_cp[0]), 2), round(float(acc_cp[1]), 2))
                self.last_accepted_carbon_strip = dict(eff_strip_geom)
                self.last_accepted_ruler_geometry = build_ruler_geometry(eff_strip_geom)
                stag_snap = self.stagger_calibrator.compute(float(acc_cp[0]), eff_strip_geom, self.mast_side)
                h_snap = self.height_calibrator.compute(eff_strip_geom, stag_snap.get("mm_per_px_x"))
                self.last_valid_stagger = stag_snap
                self.last_valid_height = h_snap
            else:
                self._accept_new_state(
                    float(acc_cp[0]),
                    float(acc_cp[1]),
                    eff_strip_geom,
                    selected_wire_id,
                    is_reacquired=bool(obs_out["reacquired"]),
                )

            ctrl_out = {
                "diagnostic_code": (
                    "TRACKER_UNAVAILABLE"
                    if self.measurement_status == "UNAVAILABLE"
                    else ("TRACKER_HOLD" if self.contact_point_locked else ("TRACKER_REACQUIRED" if obs_out["reacquired"] else "TRACKER_ACCEPTED"))
                ),
                "obstacle_type": obs_out["obstacle_type"],
                "obstacle_near_strip": obs_out["strip_obstacle_relevant"],
                "candidate_valid": bool(obs_out["current_strip_valid"]),
                "candidate_confidence": float(phase1_det.get("carbon_strip_confidence", 0.0) or 0.0),
                "raw_strip_pixels": int(phase1_det.get("carbon_strip_px", 0) or 0),
                "current_candidate_width_px": phase1_det.get("carbon_strip_width_px"),
                "accepted_strip_width_px": float(eff_strip_geom["width_px"]) if eff_strip_geom else None,
                "held_strip_width_px": float(obs_out["held_strip_geometry"]["width_px"]) if obs_out["held_strip_geometry"] else None,
                "rejection_reason": obs_out["rejection_reason"],
            }
            cp_out = {
                "head_c_confidence": float(phase1_det.get("contact_point_confidence", confidence) or 0.0),
                "head_c_raw_x": phase1_det.get("head_c_x"),
                "head_c_raw_y": phase1_det.get("head_c_y"),
                "obstacle_near_contact_point": obs_out["cp_obstacle_relevant"],
            }
        else:
            # Legacy path for unit tests invoking StrictContactPointLockTracker directly
            if strip_candidate is not None:
                cand = strip_candidate
            elif strip_geom is not None and bool(strip_geom.get("valid", True)):
                w_g = float(strip_geom["width_px"])
                cand = {
                    "candidate_valid": True,
                    "raw_mask_pixels": int(strip_geom.get("area_px", 0)),
                    "candidate_bbox": (
                        float(strip_geom["left_x"]),
                        float(strip_geom["top_y"]),
                        float(strip_geom["right_x"]),
                        float(strip_geom.get("bottom_y", float(strip_geom["top_y"]) + 15.0)),
                    ),
                    "candidate_width_px": w_g,
                    "candidate_confidence": strip_geom.get("carbon_strip_mean_prob") or confidence,
                    "rejection_reason": None,
                    "geometry": strip_geom,
                }
            else:
                cand = {
                    "candidate_valid": False,
                    "raw_mask_pixels": 0,
                    "candidate_bbox": None,
                    "candidate_width_px": None,
                    "candidate_confidence": 0.0,
                    "rejection_reason": "NO_VALID_CANDIDATE",
                    "geometry": None,
                }

            ref_bbox = cand.get("candidate_bbox") or self.strip_controller.state_machine.last_valid_bbox
            if mast_mask_orig is not None or bridge_mask_orig is not None or strip_candidate is not None:
                frame_hw = bgr_frame.shape[:2] if bgr_frame is not None else (480, 640)
                obstacle = self.strip_controller.obstacle_detector.detect(
                    mast_mask=mast_mask_orig,
                    bridge_mask=bridge_mask_orig,
                    strip_bbox=ref_bbox,
                    frame_shape=frame_hw,
                )
            else:
                obs_near = bool(mast_detected or is_bridge_scene)
                obs_type = "BRIDGE" if is_bridge_scene else ("MAST" if mast_detected else "NORMAL")
                obstacle = {
                    "obstacle_type": obs_type,
                    "obstacle_near_strip": obs_near,
                    "obstacle_confidence": 1.0 if obs_near else 0.0,
                    "obstacle_mask_pixels": 0,
                    "distance_to_strip_px": 0.0 if obs_near else None,
                    "obstacle_context_valid": True,
                }

            ctrl_out = self.strip_controller.state_machine.step(cand, obstacle)
            ctrl_state = ctrl_out["carbon_strip_state"]
            eff_strip_geom = ctrl_out["accepted_geometry"]
            det_source = ctrl_out["detection_source"]
            strip_hold_expired = bool(ctrl_out["hold_expired"])
            self.strip_geometry_hold_count = int(ctrl_out["hold_frame_count"])
            self.strip_rejection_reason = ctrl_out["rejection_reason"]
            if ctrl_state == "OBSTACLE_HOLD":
                self.strip_geometry_status = "STRIP_GEOMETRY_HOLD"
            elif ctrl_state in ("LIVE_NORMAL", "LIVE_OBSTACLE", "REACQUIRED"):
                self.strip_geometry_status = "VALID"
            else:
                self.strip_geometry_status = "UNAVAILABLE"

            strip_geom = eff_strip_geom

            displacement = None
            if has_raw and self.last_accepted_contact_point is not None:
                displacement = round(
                    math.hypot(rx - self.last_accepted_contact_point[0], ry - self.last_accepted_contact_point[1]),
                    2,
                )

            if cp_candidate is not None:
                cp_cand = dict(cp_candidate)
                if not contact_wire_near_cp and cp_cand.get("candidate_valid"):
                    cp_cand["candidate_valid"] = False
                    cp_cand["rejection_reason"] = "no_contact_wire_near_cp"
            elif has_raw and eff_strip_geom is not None and self._is_geometrically_valid(rx, ry, eff_strip_geom, contact_wire_near_cp):
                cp_cand = {
                    "candidate_valid": True,
                    "candidate_x": rx,
                    "candidate_y": ry,
                    "candidate_confidence": confidence,
                    "candidate_source": cp_source or "HEAD_C",
                    "rejection_reason": None,
                }
            else:
                cp_cand = {
                    "candidate_valid": False,
                    "candidate_x": rx if has_raw else None,
                    "candidate_y": ry if has_raw else None,
                    "candidate_confidence": confidence if has_raw else 0.0,
                    "candidate_source": "NONE",
                    "rejection_reason": "no_valid_head_c_candidate",
                }

            cp_ref_xy = (
                (cp_cand["candidate_x"], cp_cand["candidate_y"])
                if cp_cand.get("candidate_valid")
                else self.cp_controller.last_accepted_cp
            )
            if mast_mask_orig is not None or bridge_mask_orig is not None or cp_candidate is not None:
                frame_hw = bgr_frame.shape[:2] if bgr_frame is not None else (480, 640)
                cp_obs = self.cp_obstacle_detector.detect(mast_mask_orig, bridge_mask_orig, cp_ref_xy, frame_hw)
            else:
                cp_obs = {
                    "obstacle_type": "BRIDGE" if is_bridge_scene else ("MAST" if mast_detected else "NORMAL"),
                    "obstacle_near_contact_point": bool(mast_detected or is_bridge_scene),
                    "obstacle_mask_pixels": 0,
                }

            wire_id_switch = (
                self.active_contact_wire_id is not None
                and selected_wire_id is not None
                and abs(selected_wire_id - self.active_contact_wire_id) > 1
            )
            if (
                self.last_accepted_contact_point is not None
                and cp_obs["obstacle_type"] == "MAST"
                and cp_obs["obstacle_near_contact_point"]
                and (wire_candidate_count > 1 or wire_id_switch)
            ):
                cp_cand["candidate_valid"] = False
                cp_cand["rejection_reason"] = "mast_wire_ambiguity"

            cp_out = self.cp_controller.step(cp_cand, cp_obs)
            cp_state = cp_out["contact_point_state"]
            cp_src_label = cp_out["contact_point_source"]
            self.pending_candidate = self.cp_controller.pending_candidate
            self.pending_candidate_count = self.cp_controller.pending_count

            if ctrl_state in ("NORMAL_UNAVAILABLE", "OBSTACLE_UNAVAILABLE") or cp_state in ("NORMAL_UNAVAILABLE", "OBSTACLE_UNAVAILABLE") or eff_strip_geom is None:
                self.contact_point_locked = False
                self.bridge_hold_active = False
                self.measurement_status = "UNAVAILABLE"
                self.hold_frame_count = max(int(ctrl_out["hold_frame_count"]), int(cp_out["hold_frame_count"]))
            elif (ctrl_state == "OBSTACLE_HOLD" or cp_state == "OBSTACLE_HOLD" or cp_src_label == "HELD_PREVIOUS") and self.last_accepted_contact_point is not None:
                self.hold_frame_count = max(int(ctrl_out["hold_frame_count"]), int(cp_out["hold_frame_count"]))
                self.contact_point_locked = True
                obs_t = cp_out["obstacle_type"] if cp_state == "OBSTACLE_HOLD" else ctrl_out["obstacle_type"]
                if cp_src_label == "HELD_PREVIOUS" and cp_state != "OBSTACLE_HOLD":
                    self.bridge_hold_active = False
                    self.measurement_status = "LOCKED_JUMP"
                elif obs_t == "BRIDGE":
                    self.bridge_hold_active = True
                    self.bridge_hold_frames_total += 1
                    self.measurement_status = "BRIDGE_HOLD"
                else:
                    self.bridge_hold_active = False
                    self.mast_hold_frames_total += 1
                    self.measurement_status = "MAST_HOLD"
            elif cp_out["accepted_x"] is not None and cp_out["accepted_y"] is not None:
                self._accept_new_state(
                    float(cp_out["accepted_x"]),
                    float(cp_out["accepted_y"]),
                    eff_strip_geom,
                    selected_wire_id,
                    is_reacquired=(cp_state == "REACQUIRED" or ctrl_state == "REACQUIRED"),
                )
            else:
                self.contact_point_locked = False
                self.bridge_hold_active = False
                self.measurement_status = "UNAVAILABLE"

        # Determine displayed/output coordinates & measurements (UNAVAILABLE => None)
        is_unavailable = self.measurement_status == "UNAVAILABLE"
        disp_pt = None if is_unavailable else self.last_accepted_contact_point
        disp_strip = None if is_unavailable else self.last_accepted_carbon_strip
        disp_ruler = None if is_unavailable else self.last_accepted_ruler_geometry
        disp_stagger = None if is_unavailable else self.last_valid_stagger
        disp_height = None if is_unavailable else self.last_valid_height

        # Legacy tracking_status compatibility
        if is_unavailable:
            legacy_status = "LOST"
        elif self.contact_point_locked:
            legacy_status = "PREDICTING"
        else:
            legacy_status = "TRACKING"

        if is_unavailable:
            tracker_diag_code = str(ctrl_out.get("diagnostic_code") or "TRACKER_UNAVAILABLE")
        elif ctrl_state == "OBSTACLE_HOLD":
            tracker_diag_code = "TRACKER_HOLD"
        elif ctrl_state == "REACQUIRED":
            tracker_diag_code = "TRACKER_REACQUIRED"
        elif self.measurement_status in ("BRIDGE_HOLD", "MAST_HOLD", "LOCKED_JUMP", "REACQUIRING"):
            tracker_diag_code = "TRACKER_HOLD"
        else:
            tracker_diag_code = "TRACKER_ACCEPTED"

        meas_source = (
            "NONE"
            if is_unavailable
            else ("HELD_PREVIOUS" if (det_source == "HELD_PREVIOUS" or self.contact_point_locked) else "MODEL_CURRENT")
        )

        stag_val = disp_stagger["stagger_mm"] if disp_stagger else None
        safety_val = disp_stagger["safety_state"] if disp_stagger else None
        region_id = get_stagger_region_id(stag_val, safety_val) if not is_unavailable else None
        marker_col = list(get_stagger_region_color(stag_val, safety_val)) if not is_unavailable else None

        return {
            "carbon_strip_state": ctrl_state,
            "detection_source": det_source,
            "measurement_source": meas_source,
            "contact_point_state": cp_state,
            "contact_point_source": cp_src_label,
            "head_c_confidence": cp_out["head_c_confidence"],
            "head_c_raw_x": cp_out["head_c_raw_x"],
            "head_c_raw_y": cp_out["head_c_raw_y"],
            "accepted_x": disp_pt[0] if disp_pt else None,
            "accepted_y": disp_pt[1] if disp_pt else None,
            "obstacle_near_contact_point": cp_out["obstacle_near_contact_point"],
            "ruler_region_id": region_id,
            "marker_color": marker_col,
            "obstacle_type": ctrl_out["obstacle_type"],
            "obstacle_near_strip": ctrl_out["obstacle_near_strip"],
            "candidate_valid": ctrl_out["candidate_valid"],
            "candidate_confidence": ctrl_out["candidate_confidence"],
            "raw_strip_pixels": ctrl_out["raw_strip_pixels"],
            "current_candidate_width_px": ctrl_out["current_candidate_width_px"],
            "accepted_strip_width_px": ctrl_out["accepted_strip_width_px"],
            "held_strip_width_px": ctrl_out["held_strip_width_px"],
            "diagnostic_code": tracker_diag_code,
            "rejection_reason": ctrl_out["rejection_reason"],
            "hold_expired": strip_hold_expired,
            "track_id": self.track_id if not is_unavailable and self.track_id > 0 else None,
            "tracked_x": disp_pt[0] if disp_pt else None,
            "tracked_y": disp_pt[1] if disp_pt else None,
            "tracking_status": legacy_status,
            "missed_frames": self.hold_frame_count,
            "track_reset": False,
            "trajectory": list(self.trajectory),
            # Strict lock & calibration state
            "last_accepted_contact_point": self.last_accepted_contact_point,
            "raw_detected_contact_point": self.raw_detected_contact_point,
            "displacement_px": displacement,
            "pending_candidate": self.pending_candidate,
            "pending_candidate_count": self.pending_candidate_count,
            "contact_point_locked": self.contact_point_locked,
            "bridge_hold_active": self.bridge_hold_active,
            "mast_stability_active": self.mast_stability_active,
            "active_contact_wire_id": self.active_contact_wire_id,
            "last_accepted_carbon_strip": disp_strip,
            "last_accepted_ruler_geometry": disp_ruler,
            "last_valid_stagger": disp_stagger,
            "last_valid_height": disp_height,
            "hold_frame_count": self.hold_frame_count,
            "measurement_status": self.measurement_status,
            "strip_geometry_status": self.strip_geometry_status,
            "strip_rejection_reason": self.strip_rejection_reason,
            "strip_geometry_hold_count": self.strip_geometry_hold_count,
            "scene_classification": scene,
            "sky_dark_frac": sky_dark_frac,
            "sky_mean": sky_mean,
            "stagger_mm": disp_stagger["stagger_mm"] if disp_stagger else None,
            "stagger_zone": disp_stagger["safety_state"] if disp_stagger else None,
            "height_mm": disp_height["height_mm"] if disp_height else None,
            "height_relative_change_mm": disp_height["relative_change_mm"] if disp_height else None,
            "height_valid": disp_height["valid"] if disp_height else False,
        }

