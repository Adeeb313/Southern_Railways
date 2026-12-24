"""Confidence-adaptive One Euro filter for display-only contact-point coordinates.

Strictly separated from measurement (`accepted_cp`), tracking, stagger, and height.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from services.calibration_service import build_ruler_geometry


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-4)
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, prev_x: float) -> float:
    return alpha * x + (1.0 - alpha) * prev_x


class ConfidenceAdaptiveOneEuroFilter:
    """2D One Euro Filter for smooth display-only CP rendering (`display_cp`)."""

    def __init__(
        self,
        enabled: bool = True,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
        conf_threshold: float = 0.45,
        max_disp_px: float = 12.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.conf_threshold = float(conf_threshold)
        self.max_disp_px = float(max_disp_px)

        self._initialized: bool = False
        self._x: Optional[float] = None
        self._y: Optional[float] = None
        self._dx: float = 0.0
        self._dy: float = 0.0
        self._prev_t: Optional[float] = None
        self._prev_status: Optional[str] = None

    def reset(self) -> None:
        self._initialized = False
        self._x = None
        self._y = None
        self._dx = 0.0
        self._dy = 0.0
        self._prev_t = None
        self._prev_status = None

    def update(
        self,
        accepted_x: Optional[float],
        accepted_y: Optional[float],
        confidence: float,
        timestamp_s: float,
        status: str,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute display-only `(display_x, display_y)` from `accepted_cp` and tracker state.
        Never modifies `accepted_cp`.
        """
        if status == "UNAVAILABLE" or accepted_x is None or accepted_y is None:
            self.reset()
            self._prev_status = status
            return None, None

        if status in ("LOCKED_JUMP", "BRIDGE_HOLD", "MAST_HOLD"):
            self._prev_status = status
            if self._initialized and self._x is not None and self._y is not None:
                return round(self._x, 2), round(self._y, 2)
            return round(float(accepted_x), 2), round(float(accepted_y), 2)

        if status == "REACQUIRING":
            self._prev_status = status
            if self._initialized and self._x is not None and self._y is not None:
                return round(self._x, 2), round(self._y, 2)
            return None, None

        # status == "ACCEPTED" (or initial acquisition)
        ax = float(accepted_x)
        ay = float(accepted_y)
        if not self.enabled:
            self._initialized = True
            self._x, self._y = ax, ay
            self._prev_t = float(timestamp_s)
            self._prev_status = status
            return round(ax, 2), round(ay, 2)

        # Re-initialize directly on reacquisition from hold/unavailable so we never blend stale state
        reacquired = self._prev_status in ("LOCKED_JUMP", "BRIDGE_HOLD", "MAST_HOLD", "REACQUIRING", "UNAVAILABLE")
        if not self._initialized or self._prev_t is None or reacquired:
            self._initialized = True
            self._x, self._y = ax, ay
            self._dx, self._dy = 0.0, 0.0
            self._prev_t = float(timestamp_s)
            self._prev_status = status
            return round(ax, 2), round(ay, 2)

        dt = max(1e-3, float(timestamp_s) - self._prev_t)
        raw_dx = (ax - self._x) / dt
        raw_dy = (ay - self._y) / dt

        a_d = _smoothing_factor(dt, self.d_cutoff)
        self._dx = _exponential_smoothing(a_d, raw_dx, self._dx)
        self._dy = _exponential_smoothing(a_d, raw_dy, self._dy)

        speed = math.hypot(self._dx, self._dy)
        cutoff = self.min_cutoff + self.beta * speed
        alpha = _smoothing_factor(dt, cutoff)

        # Confidence-adaptive responsiveness scaling
        if confidence < self.conf_threshold:
            conf_scale = max(0.15, min(1.0, (confidence - 0.30) / max(1e-4, self.conf_threshold - 0.30)))
            alpha *= conf_scale

        nx = _exponential_smoothing(alpha, ax, self._x)
        ny = _exponential_smoothing(alpha, ay, self._y)

        # Clamp maximum single-frame visual jump
        disp = math.hypot(nx - self._x, ny - self._y)
        if disp > self.max_disp_px and disp > 1e-6:
            scale = self.max_disp_px / disp
            nx = self._x + (nx - self._x) * scale
            ny = self._y + (ny - self._y) * scale

        self._x, self._y = nx, ny
        self._prev_t = float(timestamp_s)
        self._prev_status = status
        return round(nx, 2), round(ny, 2)


class CarbonStripDisplayFilter:
    """
    Confidence-adaptive One Euro filter for display-only carbon-strip horizontal indicator geometry.

    Smooths (center_x, top_y, slope, width_px) -> left/right endpoints & ruler ticks strictly for
    rendering, keeping raw detections, accepted tracking geometry, stagger, and height untouched.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
        conf_threshold: float = 0.45,
        max_center_disp_px: float = 12.0,
        max_width_step_px: float = 18.0,
        discontinuity_jump_px: float = 65.0,
        discontinuity_width_px: float = 90.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.conf_threshold = float(conf_threshold)
        self.max_center_disp_px = float(max_center_disp_px)
        self.max_width_step_px = float(max_width_step_px)
        self.discontinuity_jump_px = float(discontinuity_jump_px)
        self.discontinuity_width_px = float(discontinuity_width_px)

        self._initialized: bool = False
        self._cx: Optional[float] = None
        self._cy: Optional[float] = None
        self._slope: float = 0.0
        self._width: Optional[float] = None
        self._dcx: float = 0.0
        self._dcy: float = 0.0
        self._dslope: float = 0.0
        self._dwidth: float = 0.0
        self._prev_t: Optional[float] = None
        self._prev_status: Optional[str] = None
        self._prev_source: Optional[str] = None
        self._prev_track_id: Optional[int] = None
        self._last_ruler: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        self._initialized = False
        self._cx = None
        self._cy = None
        self._slope = 0.0
        self._width = None
        self._dcx = 0.0
        self._dcy = 0.0
        self._dslope = 0.0
        self._dwidth = 0.0
        self._prev_t = None
        self._prev_status = None
        self._prev_source = None
        self._prev_track_id = None
        self._last_ruler = None

    @staticmethod
    def _build_smoothed_strip(cx: float, cy: float, slope: float, width_px: float) -> Dict[str, Any]:
        half_w = width_px * 0.5
        s_clamped = max(-0.25, min(0.25, slope))
        return {
            "left_x": round(cx - half_w, 2),
            "right_x": round(cx + half_w, 2),
            "center_x": round(cx, 2),
            "width_px": round(width_px, 2),
            "top_y": round(cy, 2),
            "slope": round(s_clamped, 6),
            "angle_deg": round(float(math.degrees(math.atan(s_clamped))), 3),
            "valid": True,
        }

    def update(
        self,
        accepted_strip_geom: Optional[Dict[str, Any]],
        confidence: float,
        timestamp_s: float,
        status: str,
        detection_source: Optional[str] = None,
        track_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if status == "UNAVAILABLE" or not accepted_strip_geom or not accepted_strip_geom.get("valid"):
            self.reset()
            self._prev_status = status
            self._prev_source = detection_source
            return None

        # Freeze smoothed display ruler during holds/reacquisition without corrupting filter state
        if status in ("LOCKED_JUMP", "BRIDGE_HOLD", "MAST_HOLD", "REACQUIRING") or detection_source == "HELD_PREVIOUS":
            self._prev_status = status
            self._prev_source = detection_source
            if self._initialized and self._last_ruler is not None:
                return dict(self._last_ruler)
            return build_ruler_geometry(accepted_strip_geom)

        cx = float(accepted_strip_geom["center_x"])
        cy = float(accepted_strip_geom["top_y"])
        slope = float(accepted_strip_geom.get("slope", 0.0))
        width_px = max(1.0, float(accepted_strip_geom["width_px"]))

        if not self.enabled:
            self._initialized = True
            self._cx, self._cy, self._slope, self._width = cx, cy, slope, width_px
            self._prev_t = float(timestamp_s)
            self._prev_status = status
            self._prev_source = detection_source
            self._prev_track_id = track_id
            self._last_ruler = build_ruler_geometry(self._build_smoothed_strip(cx, cy, slope, width_px))
            return dict(self._last_ruler) if self._last_ruler else None

        track_changed = (
            self._prev_track_id is not None
            and track_id is not None
            and track_id != self._prev_track_id
        )
        reacquired = (
            self._prev_status in ("LOCKED_JUMP", "BRIDGE_HOLD", "MAST_HOLD", "REACQUIRING", "UNAVAILABLE")
            or self._prev_source == "HELD_PREVIOUS"
        )
        discontinuous = (
            self._initialized
            and self._cx is not None
            and self._cy is not None
            and self._width is not None
            and (
                math.hypot(cx - self._cx, cy - self._cy) > self.discontinuity_jump_px
                or abs(width_px - self._width) > self.discontinuity_width_px
            )
        )

        if not self._initialized or self._prev_t is None or track_changed or reacquired or discontinuous:
            self._initialized = True
            self._cx, self._cy, self._slope, self._width = cx, cy, slope, width_px
            self._dcx = self._dcy = self._dslope = self._dwidth = 0.0
            self._prev_t = float(timestamp_s)
            self._prev_status = status
            self._prev_source = detection_source
            self._prev_track_id = track_id
            self._last_ruler = build_ruler_geometry(self._build_smoothed_strip(cx, cy, slope, width_px))
            return dict(self._last_ruler) if self._last_ruler else None

        dt = max(1e-3, float(timestamp_s) - self._prev_t)
        a_d = _smoothing_factor(dt, self.d_cutoff)

        raw_dcx = (cx - self._cx) / dt
        raw_dcy = (cy - self._cy) / dt
        raw_dslope = (slope - self._slope) / dt
        raw_dwidth = (width_px - self._width) / dt

        self._dcx = _exponential_smoothing(a_d, raw_dcx, self._dcx)
        self._dcy = _exponential_smoothing(a_d, raw_dcy, self._dcy)
        self._dslope = _exponential_smoothing(a_d, raw_dslope, self._dslope)
        self._dwidth = _exponential_smoothing(a_d, raw_dwidth, self._dwidth)

        conf_scale = 1.0
        if confidence < self.conf_threshold:
            conf_scale = max(0.15, min(1.0, (confidence - 0.30) / max(1e-4, self.conf_threshold - 0.30)))

        pos_speed = math.hypot(self._dcx, self._dcy)
        pos_alpha = _smoothing_factor(dt, self.min_cutoff + self.beta * pos_speed) * conf_scale
        width_alpha = _smoothing_factor(dt, self.min_cutoff + self.beta * abs(self._dwidth)) * conf_scale
        slope_alpha = _smoothing_factor(dt, max(0.8, self.min_cutoff * 0.8) + (self.beta * 5.0) * abs(self._dslope)) * conf_scale

        ncx = _exponential_smoothing(pos_alpha, cx, self._cx)
        ncy = _exponential_smoothing(pos_alpha, cy, self._cy)
        nwidth = _exponential_smoothing(width_alpha, width_px, self._width)
        nslope = _exponential_smoothing(slope_alpha, slope, self._slope)

        disp = math.hypot(ncx - self._cx, ncy - self._cy)
        if disp > self.max_center_disp_px and disp > 1e-6:
            scale = self.max_center_disp_px / disp
            ncx = self._cx + (ncx - self._cx) * scale
            ncy = self._cy + (ncy - self._cy) * scale

        dw = nwidth - self._width
        if abs(dw) > self.max_width_step_px:
            nwidth = self._width + math.copysign(self.max_width_step_px, dw)

        self._cx, self._cy, self._slope, self._width = ncx, ncy, nslope, nwidth
        self._prev_t = float(timestamp_s)
        self._prev_status = status
        self._prev_source = detection_source
        self._prev_track_id = track_id
        self._last_ruler = build_ruler_geometry(self._build_smoothed_strip(ncx, ncy, nslope, nwidth))
        return dict(self._last_ruler) if self._last_ruler else None
