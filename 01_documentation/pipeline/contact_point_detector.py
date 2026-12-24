"""
contact_point_detector.py
=========================
STEP 4 - contact point.

The contact point is the ACTUAL geometric intersection of the OHE/contact wire
with the pantograph carbon strip. It is NEVER the centre of a tracking
bounding box.

Two stages:

  (a) Geometric intersection
        contact_y = strip.top_y + contact_y_offset_px
        contact_x = wire_line.x_at(contact_y)

  (b) Photometric refinement
        In a narrow window around contact_x, average a few rows of the strip's
        upper surface and find the darkest column -- that is the wire's
        footprint on the carbon. A parabola fit gives sub-pixel accuracy.
        If the refinement disagrees with the geometry by more than
        max_refine_shift_px it is rejected and the geometric value stands.

The returned object records which stage produced the final value, so the CSV
can explain every number.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .carbon_strip_detector import CarbonStrip
from .config import Config
from .utils import clamp, parabola_vertex, to_gray
from .wire_detector import Wire

log = logging.getLogger(__name__)


@dataclass
class ContactPoint:
    x: float
    y: float
    geometric_x: float
    refined: bool
    refine_shift_px: float
    clamped: bool
    confidence: float
    method: str          # GEOMETRIC | GEOMETRIC+REFINED


class ContactPointDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.c = cfg.contact

    # ------------------------------------------------------------------
    def detect(self,
               frame: np.ndarray,
               strip: CarbonStrip,
               wire: Optional[Wire]) -> Optional[ContactPoint]:
        if wire is None or strip is None:
            return None

        h, w = frame.shape[:2]
        c = self.c

        contact_y = clamp(strip.top_y + c.contact_y_offset_px,
                          0.0, float(h - 1))
        geometric_x = wire.x_at(contact_y)
        if not strip.contains_x(geometric_x):
            log.debug("Rejecting wire contact outside carbon strip: x=%.1f "
                      "range=%.1f..%.1f",
                      geometric_x, strip.left_x, strip.right_x)
            return None

        final_x = geometric_x
        refined = False
        shift = 0.0

        if c.refine_window_px > 0:
            cand = self._refine(frame, strip, geometric_x, contact_y)
            if cand is not None:
                shift = abs(cand - geometric_x)
                if shift <= c.max_refine_shift_px:
                    final_x = cand
                    refined = True

        clamped = False
        if c.clamp_to_strip:
            lo, hi = strip.left_x, strip.right_x
            if final_x < lo or final_x > hi:
                final_x = clamp(final_x, lo, hi)
                clamped = True

        if not strip.contains_x(final_x):
            log.debug("Rejecting refined contact outside carbon strip: x=%.1f "
                      "range=%.1f..%.1f",
                      final_x, strip.left_x, strip.right_x)
            return None

        # Confidence: wire confidence, reduced when we had to clamp.
        conf = wire.confidence * (0.6 if clamped else 1.0)

        return ContactPoint(
            x=float(final_x),
            y=float(contact_y),
            geometric_x=float(geometric_x),
            refined=refined,
            refine_shift_px=float(shift),
            clamped=clamped,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            method="GEOMETRIC+REFINED" if refined else "GEOMETRIC",
        )

    # ------------------------------------------------------------------
    def _refine(self,
                frame: np.ndarray,
                strip: CarbonStrip,
                x_guess: float,
                contact_y: float) -> Optional[float]:
        """Darkest-column search on the strip's upper surface."""
        c = self.c
        gray = to_gray(frame)
        h, w = gray.shape[:2]

        r0 = int(clamp(contact_y, 0, h - 1))
        r1 = int(clamp(contact_y + c.profile_rows, 0, h))
        if r1 - r0 < 2:
            return None

        x0 = int(clamp(x_guess - c.refine_window_px, 0, w - 2))
        x1 = int(clamp(x_guess + c.refine_window_px, x0 + 3, w))

        band = gray[r0:r1, x0:x1].astype(np.float32)
        if band.size == 0:
            return None

        profile = band.mean(axis=0)
        # Flatten slow illumination changes across the window.
        profile = profile - np.convolve(
            profile, np.ones(9) / 9.0, mode="same")

        idx = int(np.argmin(profile))
        if idx <= 0 or idx >= len(profile) - 1:
            return float(x0 + idx)

        if c.subpixel:
            delta = parabola_vertex(float(profile[idx - 1]),
                                    float(profile[idx]),
                                    float(profile[idx + 1]))
            return float(x0 + idx + delta)
        return float(x0 + idx)
