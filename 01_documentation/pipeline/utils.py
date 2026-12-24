"""
utils.py
========
Small shared helpers. Kept deliberately tiny and side-effect free so every
calculation elsewhere stays readable.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------- numbers
def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalise(value: float, low: float, high: float) -> float:
    """Map value into 0..1 given an expected range; saturating."""
    if high <= low:
        return 0.0
    return clamp((value - low) / (high - low), 0.0, 1.0)


def ema(previous: Optional[float], current: float, alpha: float) -> float:
    """Exponential moving average. alpha = weight of the PREVIOUS value."""
    if previous is None or alpha <= 0.0:
        return current
    a = clamp(alpha, 0.0, 0.99)
    return a * previous + (1.0 - a) * current


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if abs(b) > 1e-9 else default


# ---------------------------------------------------------------- geometry
def angle_from_vertical_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """0 deg = perfectly vertical, 90 deg = perfectly horizontal."""
    dx, dy = x2 - x1, y2 - y1
    if abs(dy) < 1e-9:
        return 90.0
    return abs(math.degrees(math.atan2(dx, dy)))


def angle_from_horizontal_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) < 1e-9:
        return 90.0
    return abs(math.degrees(math.atan2(dy, dx)))


def line_x_at_y(x1: float, y1: float, x2: float, y2: float, y: float) -> float:
    """
    Extrapolate a segment to a given row.

    This is the core of STEP 4: the contact point is the intersection of the
    wire LINE with the carbon-strip ROW -- not any bounding-box centre.
    """
    if abs(y2 - y1) < 1e-9:
        return (x1 + x2) / 2.0
    t = (y - y1) / (y2 - y1)
    return x1 + t * (x2 - x1)


def segment_length(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


# ---------------------------------------------------------------- imaging
def to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def enhance(gray: np.ndarray, clip: float = 2.5, tiles: int = 8) -> np.ndarray:
    """
    CLAHE + mild blur. Tunnels, glare and overcast sky all change global
    contrast; local equalisation keeps the wire visible in all of them.
    """
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    out = clahe.apply(gray)
    return cv2.GaussianBlur(out, (3, 3), 0)


def blackhat(gray: np.ndarray, kw: int, kh: int) -> np.ndarray:
    """Black-hat: bright response where DARK structures of the kernel shape sit."""
    kw = max(1, int(kw) | 1)
    kh = max(1, int(kh) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)


def binarise(img: np.ndarray, use_otsu: bool, manual: int) -> np.ndarray:
    if use_otsu:
        _, out = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, out = cv2.threshold(img, manual, 255, cv2.THRESH_BINARY)
    return out


def mean_intensity_along_line(gray: np.ndarray,
                              x1: float, y1: float,
                              x2: float, y2: float,
                              samples: int = 24) -> float:
    """Average grey level sampled along a segment (used as a darkness cue)."""
    h, w = gray.shape[:2]
    vals: List[float] = []
    for i in range(samples):
        t = i / max(1, samples - 1)
        x = int(round(x1 + t * (x2 - x1)))
        y = int(round(y1 + t * (y2 - y1)))
        if 0 <= x < w and 0 <= y < h:
            vals.append(float(gray[y, x]))
    return float(np.mean(vals)) if vals else 255.0


def cluster_values(values: Sequence[float], tolerance: float) -> List[List[int]]:
    """
    Group 1-D values (e.g. x-at-strip of Hough segments) that are within
    `tolerance` of each other. Returns lists of indices into `values`.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters: List[List[int]] = []
    for idx in order:
        if clusters and abs(values[idx] - values[clusters[-1][-1]]) <= tolerance:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return clusters


def parabola_vertex(y_left: float, y_center: float, y_right: float) -> float:
    """
    Sub-pixel offset (-0.5..0.5) of the extremum of a parabola through three
    equally spaced samples. Used to refine the darkest column.
    """
    denom = (y_left - 2.0 * y_center + y_right)
    if abs(denom) < 1e-9:
        return 0.0
    return clamp(0.5 * (y_left - y_right) / denom, -1.0, 1.0)


def estimate_thickness(binary: np.ndarray, x: int, rows: Sequence[int]) -> float:
    """
    Horizontal run length of foreground pixels through (x, row), averaged over
    several rows. This is how a thick mast is told apart from a thin wire.
    """
    h, w = binary.shape[:2]
    widths: List[int] = []
    for row in rows:
        if not (0 <= row < h) or not (0 <= x < w):
            continue
        if binary[row, x] == 0:
            continue
        left = x
        while left - 1 >= 0 and binary[row, left - 1] > 0:
            left -= 1
        right = x
        while right + 1 < w and binary[row, right + 1] > 0:
            right += 1
        widths.append(right - left + 1)
    return float(np.median(widths)) if widths else 0.0


# ------------------------------------------------- silhouette helpers (v2)
def active_region(gray: np.ndarray, black_level: int = 40,
                  inset: int = 16) -> Tuple[int, int, int, int]:
    """
    Find the real picture area, ignoring letterbox / pillarbox black bars.

    Sample_2.mp4 is 1920x1080 but the picture only occupies columns ~240..1679;
    the black bars are darker than anything in the scene and would otherwise
    dominate Otsu thresholding and connected-component analysis.

    Returns (x0, x1, y0, y1) with a small inset so the bar edge itself is not
    mistaken for a vertical structure.
    """
    cols = np.where(gray.max(axis=0) > black_level)[0]
    rows = np.where(gray.max(axis=1) > black_level)[0]
    if len(cols) == 0 or len(rows) == 0:
        h, w = gray.shape[:2]
        return 0, w, 0, h
    x0 = int(cols.min()) + inset
    x1 = int(cols.max()) + 1 - inset
    y0 = int(rows.min())
    y1 = int(rows.max()) + 1
    if x1 - x0 < 50:
        x0, x1 = int(cols.min()), int(cols.max()) + 1
    return x0, x1, y0, y1


def silhouette_mask(gray: np.ndarray, open_px: int = 3) -> Tuple[np.ndarray, float]:
    """
    Dark-object mask. The pantograph, the wires and the masts are near-black
    silhouettes against the sky.

    If the sky background has a wide luminance gradient (e.g. overcast sky
    with bright cloud peaks), standard global Otsu splits between the two
    bright sky modes instead of the dark silhouette.
    We detect this condition by checking if Otsu threshold exceeds the sky
    level (top 15% rows), and if so, perform Otsu on the darker distribution
    (pixels <= mean) to isolate the genuine dark foreground structure.
    """
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sky_h = max(1, int(gray.shape[0] * 0.15))
    sky_level = float(np.median(gray[:sky_h]))
    if thr >= sky_level:
        sub = gray[gray <= np.mean(gray)]
        if len(sub) > 100:
            thr, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            thr = min(thr, 75.0)

    mask = (gray <= thr).astype(np.uint8) * 255
    if open_px > 1:
        k = np.ones((open_px, open_px), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask, float(thr)


def row_extents(mask: np.ndarray):
    """
    Per-row leftmost / rightmost foreground column, the resulting width, and the
    FILL ratio (foreground pixels / extent).

    Fill is what separates a solid structural bar from a thin wire crossing the
    frame diagonally: both give a wide extent, but only the bar fills it.
    Rows with no foreground get (-1, -1, 0, 0.0).
    """
    h, w = mask.shape[:2]
    left = np.full(h, -1, dtype=np.int32)
    right = np.full(h, -1, dtype=np.int32)
    width = np.zeros(h, dtype=np.int32)
    fill = np.zeros(h, dtype=np.float32)
    for r in range(h):
        xs = np.flatnonzero(mask[r])
        if xs.size:
            left[r] = xs[0]
            right[r] = xs[-1]
            width[r] = xs[-1] - xs[0]
            fill[r] = xs.size / float(max(1, width[r] + 1))
    return left, right, width, fill


class RunningMedian:
    """Bounded-history median, used to keep a physical size stable over time."""

    def __init__(self, size: int = 45):
        self.size = size
        self.values: List[float] = []

    def push(self, value: float) -> float:
        self.values.append(float(value))
        if len(self.values) > self.size:
            self.values.pop(0)
        return self.median

    @property
    def median(self) -> Optional[float]:
        if not self.values:
            return None
        return float(np.median(self.values))

    @property
    def ready(self) -> bool:
        return len(self.values) >= 5
