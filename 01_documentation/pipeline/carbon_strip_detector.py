"""
carbon_strip_detector.py
========================
STEP 2 - pantograph carbon strip.   [v2 - silhouette method]

Why this was rewritten
----------------------
v1 used a morphological black-hat with a WIDE, SHORT kernel to find the strip.
That is backwards. Black-hat only responds to dark features NARROWER than the
structuring element along that axis. The carbon strip is ~1080 px wide and
~40 px thick, so a 260x5 kernel produced almost no response inside the bar and
the detector silently returned nothing on most frames. That is why the first
annotated run showed `CONF 0.00  src -/-/-` for the first 20 seconds and
`src P/P/P` (everything carried forward) afterwards.

What it does now
----------------
In this camera geometry the pantograph is a near-black silhouette against a
bright sky, so a single inverse-Otsu threshold segments it exactly.

 1. Find the real picture area (the source is pillarboxed; the black bars would
    otherwise dominate Otsu and the connected-component search).
 2. Inverse-Otsu -> silhouette mask.
 3. Take the largest component that reaches the bottom of the picture: that is
    the pantograph assembly (masts enter from the side, wires from the top).
 4. Per-row horizontal extent of that component:
        top row      = topmost row whose width > top_width_frac * max width
                       -> the UPPER EDGE of the carbon strip (contact row)
        widest row   = horn tip to horn tip
                       -> carbon_left_x / carbon_right_x
 5. The horn-to-horn width in pixels is physically constant, so a running
    median guards it: if a mast merges into the silhouette and inflates the
    extent, the frame's width is rejected and the centre is rebuilt from the
    median width instead.

carbon_center_x = (carbon_left_x + carbon_right_x) / 2, as specified.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .utils import (RunningMedian, active_region, normalise, row_extents,
                   silhouette_mask, to_gray)

log = logging.getLogger(__name__)


@dataclass
class CarbonStrip:
    left_x: float
    right_x: float
    top_y: float
    bottom_y: float
    confidence: float
    widest_row_y: float = 0.0
    width_from_median: bool = False
    assembly_left_x: float = 0.0     # horn-to-horn span, reference only
    assembly_right_x: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)

    @property
    def center_x(self) -> float:
        return (self.left_x + self.right_x) / 2.0

    @property
    def center_y(self) -> float:
        return (self.top_y + self.bottom_y) / 2.0

    @property
    def width(self) -> float:
        return max(1.0, self.right_x - self.left_x)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom_y - self.top_y)

    def contains_x(self, x: float, margin: float = 0.0) -> bool:
        return (self.left_x - margin) <= x <= (self.right_x + margin)


class CarbonStripDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.c = cfg.carbon
        self.width_median = RunningMedian(self.c.width_median_frames)
        self.center_median = RunningMedian(self.c.width_median_frames)
        self.topy_median = RunningMedian(self.c.width_median_frames)
        self._consecutive_gap_frames: int = 0
        self._consecutive_row_divergence: int = 0
        self.debug: Dict[str, np.ndarray] = {}
        self.last_active: Optional[Tuple[int, int, int, int]] = None

    # ------------------------------------------------------------------
    def detect(self,
               frame: np.ndarray,
               previous: Optional[CarbonStrip]) -> Optional[CarbonStrip]:
        c = self.c
        gray = to_gray(frame)
        h, w = gray.shape[:2]

        x0, x1, y0, y1 = active_region(gray, c.black_level, c.active_inset_px)
        self.last_active = (x0, x1, y0, y1)
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return None

        mask, thr = silhouette_mask(roi, c.open_kernel_px)
        self.debug["silhouette"] = mask
        rh, rw = mask.shape[:2]

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None

        # ---- the pantograph: largest centered component reaching the bottom --------
        # The camera looks directly at the pantograph mounted symmetrically on the roof,
        # so its assembly is centered horizontally in the picture (excluding side pillarbox/masts).
        best_idx, best_area = None, 0
        for i in range(1, n):
            top = stats[i, cv2.CC_STAT_TOP]
            hh = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            cx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0
            if (top + hh) < rh - c.bottom_touch_tolerance_px:
                continue
            if not (0.20 * rw <= cx <= 0.80 * rw):
                continue
            if area > best_area:
                best_area, best_idx = area, i
        # Fallback if strict central gate caught nothing
        if best_idx is None:
            for i in range(1, n):
                top = stats[i, cv2.CC_STAT_TOP]
                hh = stats[i, cv2.CC_STAT_HEIGHT]
                area = stats[i, cv2.CC_STAT_AREA]
                if (top + hh) < rh - c.bottom_touch_tolerance_px:
                    continue
                if area > best_area:
                    best_area, best_idx = area, i
        if best_idx is None:
            return None

        comp = (labels == best_idx).astype(np.uint8)
        left, right, width, fill = row_extents(comp)
        if width.max() <= 0:
            return None

        # Only SOLID rows may define the strip. A mast cantilever or a wire
        # crossing overhead gives a wide extent with a low fill ratio.
        solid = fill >= c.min_row_fill
        eff_width = np.where(solid, width, 0)
        if eff_width.max() <= 0:
            return None
        max_w = int(eff_width.max())

        # ---- upper edge of the strip = contact row ------------------------
        candidate_rows = np.flatnonzero(eff_width > c.top_width_frac * max_w)
        if candidate_rows.size == 0:
            return None

        # Temporal gate: the upper edge cannot teleport between frames.
        held_top_y = False
        if previous is not None:
            prev_row = previous.top_y - y0
            max_jump = float(c.max_row_jump_px)
            near = candidate_rows[
                (candidate_rows >= prev_row - max_jump) &
                (candidate_rows <= prev_row + max_jump)
            ]
            if near.size:
                target_row = float(candidate_rows[np.argmin(np.abs(candidate_rows - prev_row))])
                self._consecutive_gap_frames = 0
            else:
                self._consecutive_gap_frames += 1
                # If near window misses for >= 4 consecutive frames and valid candidate rows exist,
                # adapt to the true new row (genuine pantograph height change)
                if self._consecutive_gap_frames >= 4 and candidate_rows.size > 0:
                    target_row = float(candidate_rows.min())
                    self._consecutive_gap_frames = 0
                else:
                    target_row = float(prev_row)
                    held_top_y = True

            # Physical rate limiting: the pantograph is a massive physical structure and cannot jump vertically
            max_rate = getattr(c, "max_top_y_rate_px", 4.0)
            clamped_row = np.clip(target_row, prev_row - max_rate, prev_row + max_rate)
            # Smooth EMA to eliminate vibration noise
            top_row_f = 0.35 * clamped_row + 0.65 * prev_row
            top_row = int(round(top_row_f))
        else:
            top_row = int(candidate_rows.min())

        # The horn row must sit within a plausible distance below the top edge.
        limit = min(rh - 1, top_row + int(c.horn_search_depth_frac * rh))
        window = eff_width[top_row:limit + 1]
        if window.size and window.max() > 0:
            widest_row = top_row + int(np.argmax(window))
            max_w = int(eff_width[widest_row])
        else:
            widest_row = top_row

        # ---- The straight horizontal carbon strip bar -----
        # Measure left and right extent across the straight top bar (excluding downward-curved horns)
        # so the visual ruler covers exactly the carbon strip without extending into the sky.
        bar_rows = range(top_row + 4, min(rh, top_row + 14))
        bar_lefts = [left[r] + x0 for r in bar_rows if left[r] >= 0]
        bar_rights = [right[r] + x0 for r in bar_rows if right[r] >= 0]
        if bar_lefts and bar_rights:
            raw_left = float(np.median(bar_lefts))
            raw_right = float(np.median(bar_rights))
        else:
            raw_left = float(left[top_row] + x0)
            raw_right = float(right[top_row] + x0)

        raw_width = raw_right - raw_left
        raw_center = (raw_left + raw_right) / 2.0

        # Assembly span (horn to horn, for reference)
        assembly_left = float(left[widest_row] + x0)
        assembly_right = float(right[widest_row] + x0)

        # ---- guard center_x and width with running medians -------
        median_c = self.center_median.median
        median_w = self.width_median.median

        from_median = held_top_y
        if median_c is not None and self.center_median.ready:
            # Check center deviation (cantilever mast pulling left/right)
            if abs(raw_center - median_c) > 12.0:
                raw_center = median_c
                from_median = True

            # Check width deviation (mast merging with silhouette)
            if abs(raw_width - median_w) / max(1.0, median_w) > c.max_width_deviation:
                raw_width = median_w
                from_median = True

        if not from_median:
            self.center_median.push(raw_center)
            self.width_median.push(raw_width)
            self.topy_median.push(float(top_row + y0))

        # Stabilized physical length: the physical carbon collector strip has constant width
        # so once initialized, its pixel width stays consistent across all ups and downs
        if median_w is not None and self.width_median.ready:
            final_width = median_w
        else:
            final_width = raw_width

        raw_left = raw_center - final_width / 2.0
        raw_right = raw_center + final_width / 2.0

        # ---- strip thickness ------------------------------------------------
        thickness = self._strip_thickness(comp, top_row, widest_row)
        bottom_row = top_row + thickness

        # ---- confidence -------------------------------------------------------
        s_width = normalise(raw_width, c.min_width_frac * w, 0.95 * w)
        s_area = normalise(best_area / float(rh * rw), 0.02, 0.30)
        s_stable = 1.0
        if median_w:
            s_stable = float(np.clip(
                1.0 - abs(raw_width - median_w) / max(1.0, median_w) * 3.0,
                0.0, 1.0))
        conf = 0.35 * s_width + 0.20 * s_area + 0.45 * s_stable
        if from_median:
            conf *= 0.75

        return CarbonStrip(
            left_x=raw_left,
            right_x=raw_right,
            top_y=float(top_row + y0),
            bottom_y=float(bottom_row + y0),
            widest_row_y=float(widest_row + y0),
            width_from_median=from_median,
            assembly_left_x=assembly_left,
            assembly_right_x=assembly_right,
            confidence=float(np.clip(conf, 0.0, 1.0)),
            score_breakdown={
                "width": round(s_width, 3),
                "area": round(s_area, 3),
                "stability": round(s_stable, 3),
                "otsu": round(thr, 1),
                "total": round(conf, 3),
            },
        )

    # ------------------------------------------------------------------
    def _strip_thickness(self, comp: np.ndarray,
                         top_row: int, widest_row: int) -> int:
        """
        Thickness of the upper bar: walk down from the top edge while the row
        stays mostly filled between the bar's own end points.
        """
        c = self.c
        rh = comp.shape[0]
        limit = min(rh - 1, top_row + int(c.max_thickness_frac * rh))
        row = top_row
        while row < limit:
            xs = np.flatnonzero(comp[row])
            if xs.size == 0:
                break
            fill = xs.size / float(max(1, xs[-1] - xs[0] + 1))
            if fill < c.thickness_fill_frac:
                break
            row += 1
        return max(c.min_thickness_px, row - top_row)

    def _flat_depth(self, width: np.ndarray, fill: np.ndarray,
                    top_row: int, rh: int, c) -> int:
        """
        How many rows below top_row still belong to the flat plateau: the run
        of near-solid rows before the silhouette starts flaring outward into
        the horns (width increasing, fill dropping). Bounded by
        max_flat_depth_frac so a gradual horn taper cannot slowly drag the
        boundary down.
        """
        limit = min(rh - 1, top_row + int(c.max_flat_depth_frac * rh))
        base_w = max(1, width[top_row])
        row = top_row
        while row < limit:
            w = width[row]
            f = fill[row]
            if f < c.flat_fill_frac or w > base_w * c.flat_width_growth:
                break
            row += 1
        return max(2, row - top_row)
