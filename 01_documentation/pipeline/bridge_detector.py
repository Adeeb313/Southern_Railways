"""
bridge_detector.py
==================
Scene classifier: detect when the train is under a bridge / overpass.

The entire pipeline assumes dark objects against a bright sky. Under a bridge
the sky is replaced by dark structure, causing the silhouette-based detectors
to produce garbage. This module classifies each frame as:
    OPEN_SKY     - normal open sky
    BRIDGE_ENTRY - dark structure entering the sky zone, entering debounce
    BRIDGE       - under bridge, hold measurements
    BRIDGE_EXIT  - just exited, still holding while detectors stabilise
so the pipeline can protect and hold measurements during the transit instead
of corrupting them.

Detection method
----------------
The "sky zone" is the top `sky_region_frac` of the active picture area. In
normal running it is bright sky. Under a bridge it becomes predominantly dark.

    dark_frac = (pixels < dark_threshold) / total_pixels_in_sky_zone

When dark_frac exceeds `min_dark_frac` for `enter_debounce_frames` consecutive
frames, the scene is classified as BRIDGE. After the bridge exits (sustained clear
sky for `exit_clear_frames`), measurements remain held for `exit_hold_frames` more
frames while the detectors stabilise and smoothly recover.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

from .config import Config
from .utils import to_gray

log = logging.getLogger(__name__)

SCENE_OPEN_SKY = "OPEN_SKY"
SCENE_BRIDGE_ENTRY = "BRIDGE_ENTRY"
SCENE_BRIDGE = "BRIDGE"
SCENE_BRIDGE_EXIT = "BRIDGE_EXIT"


class BridgeDetector:
    """Detect when the camera is under a bridge/overpass."""

    def __init__(self, cfg: Config):
        self.b = cfg.bridge
        self.c_black_level = cfg.carbon.black_level
        self.c_inset = cfg.carbon.active_inset_px
        self._consecutive_dark = 0
        self._consecutive_clear = 0
        self._under_bridge = False
        self._exit_hold = 0
        self.last_dark_frac = 0.0
        self.last_mean_sky = 255.0

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray,
               active_region: Tuple[int, int, int, int]) -> str:
        """
        Classify the current frame and return one of:
            OPEN_SKY     - normal detection should proceed
            BRIDGE_ENTRY - debounce period before confirming bridge entry
            BRIDGE       - under bridge, hold measurements
            BRIDGE_EXIT  - just exited, holding and recovering
        """
        if not self.b.enabled:
            return SCENE_OPEN_SKY

        ax0, ax1, ay0, ay1 = active_region
        gray = to_gray(frame)

        # Sky zone: top portion of the active area
        sky_h = max(1, int((ay1 - ay0) * self.b.sky_region_frac))
        sky = gray[ay0:ay0 + sky_h, ax0:ax1]
        if sky.size == 0:
            return self._current_scene()

        dark_count = int(np.sum(sky < self.b.dark_threshold))
        dark_frac = dark_count / float(sky.size)
        mean_sky = float(np.mean(sky))
        self.last_dark_frac = dark_frac
        self.last_mean_sky = mean_sky

        # Under bridge: high dark fraction OR low overall sky luminance
        is_dark = (dark_frac >= self.b.min_dark_frac) or (mean_sky < 115.0)

        if is_dark:
            self._consecutive_dark += 1
            self._consecutive_clear = 0
        else:
            self._consecutive_clear += 1
            self._consecutive_dark = 0

        # Enter bridge debounce check
        if not self._under_bridge:
            if self._consecutive_dark >= self.b.enter_debounce_frames:
                self._under_bridge = True
                self._exit_hold = 0
                log.info("Bridge ENTERED (dark_frac=%.2f, mean=%.1f for %d frames)",
                         dark_frac, mean_sky, self._consecutive_dark)

        # Exit bridge: require sustained clear open sky
        exit_clear_req = getattr(self.b, "exit_clear_frames", 8)
        if self._under_bridge and self._consecutive_clear >= exit_clear_req:
            self._under_bridge = False
            self._exit_hold = self.b.exit_hold_frames
            log.info("Bridge EXITED, holding for %d frames", self._exit_hold)

        # Countdown exit hold
        if self._exit_hold > 0 and not self._under_bridge:
            self._exit_hold -= 1

        return self._current_scene()

    # ------------------------------------------------------------------
    def _current_scene(self) -> str:
        if self._under_bridge:
            return SCENE_BRIDGE
        if self._exit_hold > 0:
            return SCENE_BRIDGE_EXIT
        if self._consecutive_dark > 0:
            return SCENE_BRIDGE_ENTRY
        return SCENE_OPEN_SKY

    @property
    def should_hold(self) -> bool:
        """True if measurements should be frozen or held."""
        return self._under_bridge or self._exit_hold > 0

    @property
    def exit_hold_remaining(self) -> int:
        """Frames remaining in bridge exit hold."""
        return self._exit_hold
