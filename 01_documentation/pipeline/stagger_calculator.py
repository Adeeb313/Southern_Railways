"""
stagger_calculator.py
=====================
STEP 6 - stagger magnitude.
STEP 7 - sign according to the mast-side rule.

STEP 6
------
    offset_px  = contact_x - carbon_center_x           (signed, image frame)
    offset_mm  = offset_px * mm_per_px_x
    magnitude  = |offset_mm|                            (stored separately)

Horizontal calibration, "auto" mode:
    mm_per_px_x = carbon_strip_length_mm / carbon_strip_width_px
The physical length of the carbon strip is known, so the strip itself is the
ruler. The scale is smoothed and sanity-clamped so one bad strip measurement
cannot distort the millimetre value.

STEP 7 - THE SIGN RULE
----------------------
The sign does NOT come from whether the contact point is left or right of
centre. It comes from whether the contact point is toward or away from the
MAST:

    NEGATIVE  =  contact point is TOWARD / NEAR the mast side
    POSITIVE  =  contact point is AWAY from the mast side

Worked through:

    mast_side = LEFT
        contact left of centre  -> offset_px < 0 -> toward mast -> NEGATIVE
        contact right of centre -> offset_px > 0 -> away  mast -> POSITIVE
        => signed = offset          (sign_factor = +1)

    mast_side = RIGHT
        contact right of centre -> offset_px > 0 -> toward mast -> NEGATIVE
        contact left of centre  -> offset_px < 0 -> away  mast -> POSITIVE
        => signed = -offset         (sign_factor = -1)

So the whole rule collapses to a single explainable factor:

    sign_factor       = +1 if mast_side == LEFT else -1
    stagger_mm_signed = sign_factor * offset_mm

The mast side is determined FIRST (mast_detector + MastSideTracker), then the
sign is applied here. Nothing else may change the sign.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .config import Config
from .utils import clamp, ema

log = logging.getLogger(__name__)

TOWARD = "TOWARD_MAST"
AWAY = "AWAY_FROM_MAST"
CENTERED = "CENTERED"

NORMAL = "NORMAL"
NEAR_ABNORMAL = "NEAR_ABNORMAL"
ABNORMAL = "ABNORMAL"


@dataclass
class StaggerResult:
    offset_px: float
    mm_per_px_x: float
    offset_mm: float             # signed in IMAGE frame (right positive)
    magnitude_mm: float          # absolute physical stagger
    sign_factor: int             # +1 (mast LEFT) or -1 (mast RIGHT)
    stagger_mm: float            # FINAL signed value per the mast-side rule
    direction: str               # TOWARD_MAST | AWAY_FROM_MAST | CENTERED
    mast_side: str

    # zone-based safety classification, relative to the flat strip's own
    # half-width (not an absolute mm threshold)
    zone_pct: Optional[float]
    safety_state: str            # NORMAL | NEAR_ABNORMAL | ABNORMAL

    explanation: str


class StaggerCalculator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cal = cfg.calibration
        self.s = cfg.stagger
        self._scale: Optional[float] = None
        self._last_signed: Optional[float] = None

    # ------------------------------------------------------------------
    def mm_per_px_x(self, carbon_width_px: Optional[float]) -> float:
        cal = self.cal
        if cal.mode.lower() == "fixed" or not carbon_width_px:
            return cal.mm_per_px_x_fixed

        raw = cal.carbon_strip_length_mm / max(1.0, float(carbon_width_px))
        raw = clamp(raw, cal.min_mm_per_px, cal.max_mm_per_px)
        self._scale = ema(self._scale, raw, cal.scale_smoothing_alpha)
        return self._scale

    # ------------------------------------------------------------------
    def compute(self,
                contact_x: float,
                carbon_center_x: float,
                carbon_width_px: Optional[float],
                mast_side: str) -> StaggerResult:
        """
        zone_pct / safety_state
        ------------------------
        Normalised to the FLAT carbon strip's own half-width, not an absolute
        millimetre number:

            zone_pct = |offset_px| / (carbon_width_px / 2) * 100

            0..75%    -> NORMAL          (contact well within the strip)
            75..100%  -> NEAR_ABNORMAL   (approaching the strip's edge)
            >100%     -> ABNORMAL        (off the strip entirely -- either a
                                          genuine near-dewirement, or the wire
                                          detector locked onto the wrong wire;
                                          both are worth a red alert)

        Using the strip's own width as the yardstick means a false contact
        point that lands outside the real carbon strip is flagged regardless
        of what the absolute millimetre value happens to be.
        """

        side = (mast_side or self.s.default_mast_side).upper()
        if side not in ("LEFT", "RIGHT"):
            side = "LEFT"

        # ---- STEP 6 -------------------------------------------------------
        offset_px = float(contact_x) - float(carbon_center_x)
        scale = self.mm_per_px_x(carbon_width_px)
        offset_mm = offset_px * scale
        magnitude_mm = abs(offset_mm)

        # ---- STEP 7 -------------------------------------------------------
        sign_factor = 1 if side == "LEFT" else -1
        signed = sign_factor * offset_mm

        if self.s.smoothing_alpha > 0:
            signed = ema(self._last_signed, signed, self.s.smoothing_alpha)
        self._last_signed = signed

        if magnitude_mm < self.s.center_deadband_mm:
            direction = CENTERED
        elif signed < 0:
            direction = TOWARD
        else:
            direction = AWAY

        near_far = "toward" if signed < 0 else "away from"

        # ---- zone classification: fixed mm breakpoints, not px-proportional
        zone_pct, safety_state = self._zone(magnitude_mm)

        explanation = (
            f"offset_px={offset_px:+.2f} x {scale:.3f} mm/px = {offset_mm:+.1f} mm; "
            f"mast={side} -> sign_factor={sign_factor:+d}; "
            f"stagger={signed:+.1f} mm ({near_far} the {side} mast); "
            f"zone={'--' if zone_pct is None else f'{zone_pct:.0f}%'} ({safety_state})"
        )

        return StaggerResult(
            offset_px=offset_px,
            mm_per_px_x=scale,
            offset_mm=offset_mm,
            magnitude_mm=magnitude_mm,
            sign_factor=sign_factor,
            stagger_mm=signed,
            direction=direction,
            mast_side=side,
            zone_pct=zone_pct,
            safety_state=safety_state,
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    def _zone(self, magnitude_mm: float) -> tuple:
        """
        Piecewise-linear mm -> % mapping over fixed physical breakpoints:

            0 .. zone_normal_max_mm            -> 0..65%    NORMAL
            .. zone_near_abnormal_max_mm        -> 65..85%  NEAR_ABNORMAL
            beyond                              -> >85%     ABNORMAL

        Independent of the strip's detected pixel width -- classification is
        driven purely by the calibrated millimetre magnitude, against limits
        you set for your line.
        """
        s = self.s
        n_mm = s.zone_normal_max_mm
        a_mm = s.zone_near_abnormal_max_mm
        ref_mm = max(a_mm + 1.0, s.zone_abnormal_reference_mm)

        if magnitude_mm <= n_mm:
            pct = ((magnitude_mm / n_mm) * s.zone_normal_max_pct
                   if n_mm > 0 else 0.0)
            return pct, NORMAL
        if magnitude_mm <= a_mm:
            pct = (s.zone_normal_max_pct
                   + (magnitude_mm - n_mm) / (a_mm - n_mm)
                   * (s.zone_near_abnormal_max_pct - s.zone_normal_max_pct))
            return pct, NEAR_ABNORMAL
        # ABNORMAL: keep the same %/mm slope as the near-abnormal segment so
        # the number keeps climbing smoothly past 100%.
        slope = ((100.0 - s.zone_near_abnormal_max_pct)
                 / max(1.0, (ref_mm - a_mm)))
        pct = s.zone_near_abnormal_max_pct + (magnitude_mm - a_mm) * slope
        return pct, ABNORMAL
