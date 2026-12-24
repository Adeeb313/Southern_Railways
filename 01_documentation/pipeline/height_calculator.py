"""
height_calculator.py
====================
Contact-wire height estimate.   [v2]

Why this was rewritten
----------------------
v1 measured `strip.top_y - contact_y`. By construction the contact point lies
ON the strip's upper edge, so that difference is always ~0 and the reported
height never moved off the reference value.

What it does now
----------------
The pantograph follows the wire. When the contact wire is higher, the pantograph
rises and the carbon strip moves UP the picture; when the wire drops, the strip
moves down. So the strip's absolute row in the frame is the height signal:

    height_mm = reference_height_mm + (reference_row_y - strip_top_y) * mm_per_px_y

`reference_row_y` is learned from the median strip row over the first
`reference_learn_frames` frames (or pinned in config if you have a surveyed
value), and `mm_per_px_y` defaults to the horizontal auto-scale.

This is an ESTIMATE of RELATIVE change about a datum, not an absolute survey
measurement -- a single camera cannot give absolute height without extra
geometry. The report labels it that way. Set `calibration.enable_height = False`
to leave the column empty instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .carbon_strip_detector import CarbonStrip
from .config import Config
from .utils import ema
from .wire_detector import Wire

log = logging.getLogger(__name__)


@dataclass
class HeightResult:
    height_mm: Optional[float]
    relative_change_mm: Optional[float]
    reference_row_y: Optional[float]
    pixel_delta: float
    mm_per_px_y: float
    method: str
    valid: bool


class HeightCalculator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cal = cfg.calibration
        self._smoothed: Optional[float] = None
        self._learn: List[float] = []
        self._reference: Optional[float] = (
            None if self.cal.reference_row_y < 0 else self.cal.reference_row_y)

    # ------------------------------------------------------------------
    def compute(self,
                strip: Optional[CarbonStrip],
                wire: Optional[Wire],
                contact_y: Optional[float],
                mm_per_px_x: Optional[float] = None) -> HeightResult:

        if not self.cal.enable_height or strip is None:
            return HeightResult(None, None, self._reference, 0.0, 0.0,
                                "DISABLED", False)

        strip_row = float(strip.top_y)

        # ---- learn the datum row from the opening frames -------------------
        if self._reference is None:
            self._learn.append(strip_row)
            if len(self._learn) < self.cal.reference_learn_frames:
                return HeightResult(None, None, None, 0.0, 0.0,
                                    "LEARNING_REFERENCE_ROW", False)
            self._reference = float(np.median(self._learn))
            log.info("Height datum learned: strip row %.1f = %.0f mm",
                     self._reference, self.cal.reference_height_mm)

        mm_per_px_y = self.cal.mm_per_px_y_fixed
        if mm_per_px_y is None or mm_per_px_y <= 0:
            mm_per_px_y = mm_per_px_x if mm_per_px_x else 0.0
        if mm_per_px_y <= 0:
            return HeightResult(None, None, self._reference, 0.0, 0.0,
                                "NO_VERTICAL_SCALE", False)

        delta_px = self._reference - strip_row       # + = strip is higher
        relative = delta_px * mm_per_px_y
        height = self.cal.reference_height_mm + relative

        self._smoothed = ema(self._smoothed, height,
                             self.cal.height_smoothing_alpha)

        return HeightResult(
            height_mm=float(self._smoothed),
            relative_change_mm=float(self._smoothed -
                                     self.cal.reference_height_mm),
            reference_row_y=self._reference,
            pixel_delta=float(delta_px),
            mm_per_px_y=float(mm_per_px_y),
            method="STRIP_ROW_VS_LEARNED_DATUM",
            valid=True,
        )
