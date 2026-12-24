"""
mast_detector.py
================
STEP 5 - railway mast / pole.   [v2 - outside-the-span density method]

Why this was rewritten
----------------------
v1 looked for long thick Hough lines anywhere in the frame. On this footage the
mast is a lattice/cantilever structure, not a clean single line, and it often
MERGES with the pantograph silhouette near the horn -- so Hough found nothing
and `mast_side` stayed `DEFAULT_LEFT` for the entire video even on frames where
a mast is plainly visible.

What it does now
----------------
The pantograph occupies a stable, known horizontal span (carbon_left_x ..
carbon_right_x). Anything substantial and dark OUTSIDE that span, extending
vertically, is railway infrastructure entering the view.

 1. Dark silhouette mask of the picture area.
 2. Remove the pantograph's own span plus a margin.
 3. Column density profile of what remains, restricted to rows at and below the
    strip (masts rise from the ground; wires arrive from the top).
 4. The densest contiguous column block on each side is a mast candidate,
    accepted when it is thick enough, tall enough, and dense enough.
 5. mast_x is reported at the strip row so the LEFT / RIGHT decision is made in
    the same coordinate frame as carbon_center_x:

        side = LEFT if mast_x < carbon_center_x else RIGHT

No X coordinate is hard-coded; the side comes only from that comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .carbon_strip_detector import CarbonStrip
from .config import Config
from .utils import active_region, normalise, silhouette_mask, to_gray

log = logging.getLogger(__name__)


@dataclass
class Mast:
    x: float
    top_y: float
    bottom_y: float
    thickness_px: float
    length_px: float
    angle_deg: float
    side: str
    confidence: float
    breakdown: Dict[str, float] = field(default_factory=dict)


class MastDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.m = cfg.mast
        self.debug: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    def detect(self,
               frame: np.ndarray,
               strip: Optional[CarbonStrip]) -> Optional[Mast]:
        m = self.m
        gray = to_gray(frame)
        h, w = gray.shape[:2]

        ax0, ax1, ay0, ay1 = active_region(gray, self.cfg.carbon.black_level,
                                           self.cfg.carbon.active_inset_px)

        # Rows searched: from a little above the strip down to the bottom.
        strip_row = strip.top_y if strip is not None else h * 0.35
        r0 = int(max(ay0, strip_row - m.rows_above_strip_px))
        r1 = int(ay1)
        if r1 - r0 < 40:
            return None

        roi = gray[r0:r1, ax0:ax1]
        mask, _ = silhouette_mask(roi, m.open_kernel_px)
        # A mast is often a lattice/cantilever, not a solid pole, so its own
        # silhouette has gaps between members. Close vertically to bridge them
        # before measuring column density -- otherwise a real mast scores as
        # sparse and never clears min_column_density.
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            np.ones((m.vertical_close_px, 1), np.uint8))
        rh, rw = mask.shape[:2]
        self.debug["mast_mask"] = mask

        # ---- blank out the pantograph's own span ---------------------------
        # Use the FULL horn-to-horn assembly span here, not the narrow flat
        # strip -- otherwise the exclusion zone shrinks with the strip
        # redefinition and the pantograph's own horns/centre post start
        # getting mistaken for a mast.
        if strip is not None:
            margin = m.exclusion_margin_frac * w
            excl_left = strip.assembly_left_x or strip.left_x
            excl_right = strip.assembly_right_x or strip.right_x
            lo = int(max(0, excl_left - margin - ax0))
            hi = int(min(rw, excl_right + margin - ax0))
            if hi > lo:
                mask[:, lo:hi] = 0

        density = mask.sum(axis=0) / 255.0 / float(rh)
        hits = np.flatnonzero(density >= m.min_column_density)
        if hits.size == 0:
            return None

        # ---- contiguous blocks ------------------------------------------------
        blocks: List[List[int]] = []
        for x in hits:
            if blocks and x - blocks[-1][-1] <= m.group_gap_px:
                blocks[-1].append(int(x))
            else:
                blocks.append([int(x)])

        centre_x = strip.center_x if strip is not None else w * 0.5

        best: Optional[Mast] = None
        best_score = -1.0

        for b in blocks:
            thickness = b[-1] - b[0] + 1
            if thickness < m.min_thickness_px:
                continue

            cols = mask[:, b[0]:b[-1] + 1]
            rows_present = np.flatnonzero(cols.any(axis=1))
            if rows_present.size == 0:
                continue
            top_y = float(rows_present.min() + r0)
            bot_y = float(rows_present.max() + r0)
            length = bot_y - top_y
            if length < m.min_length_frac * h:
                continue

            mean_density = float(np.mean(density[b[0]:b[-1] + 1]))
            x_abs = float(np.mean(b) + ax0)

            s_thick = normalise(thickness, m.min_thickness_px,
                                m.min_thickness_px * 8.0)
            s_length = normalise(length, m.min_length_frac * h, 0.9 * h)
            s_density = normalise(mean_density, m.min_column_density, 0.9)
            # Prefer structures that reach the bottom of the picture.
            s_grounded = 1.0 if bot_y >= ay1 - m.bottom_touch_tolerance_px else 0.4

            score = (m.w_thickness * s_thick +
                     m.w_length * s_length +
                     m.w_density * s_density +
                     m.w_grounded * s_grounded)
            if score < m.min_score:
                continue

            if score > best_score:
                best_score = score
                best = Mast(
                    x=x_abs,
                    top_y=top_y,
                    bottom_y=bot_y,
                    thickness_px=float(thickness),
                    length_px=float(length),
                    angle_deg=0.0,
                    side="LEFT" if x_abs < centre_x else "RIGHT",
                    confidence=float(np.clip(score, 0.0, 1.0)),
                    breakdown={
                        "thickness": round(s_thick, 3),
                        "length": round(s_length, 3),
                        "density": round(s_density, 3),
                        "grounded": round(s_grounded, 3),
                        "total": round(score, 3),
                    },
                )

        return best
