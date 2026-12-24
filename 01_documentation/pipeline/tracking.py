"""
tracking.py
===========
STEP 8, STEP 10, STEP 11 - temporal stabilisation and carry-forward.

Two pieces:

1. `TrackedValue`  - a gated, smoothed, hold-capable scalar/object tracker.
   * gating   : a detection that jumps further than `max_jump` in one frame is
                treated as an outlier (the previous value is held) -- this is
                what stops the contact point from snapping onto a pantograph
                horn or an unrelated wire just because it has darker pixels.
   * smoothing: exponential, so the trace is physically plausible.
   * hold     : when nothing is detected, the last good value is carried
                forward for up to `hold_frames`, and flagged as carried.

2. `MastSideTracker` - the LEFT/RIGHT state machine:
        current frame has a mast  -> CURRENT_FRAME
        no mast, we saw one before -> PREVIOUS_FRAME (carry forward)
        no mast ever seen          -> DEFAULT_LEFT

   The side is never blank, and a frame is never rejected for lack of a mast.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Generic, Optional, TypeVar

from .config import Config
from .utils import ema

log = logging.getLogger(__name__)

T = TypeVar("T")

SOURCE_CURRENT = "CURRENT_FRAME"
SOURCE_PREVIOUS = "PREVIOUS_FRAME"
SOURCE_DEFAULT_LEFT = "DEFAULT_LEFT"


@dataclass
class TrackResult(Generic[T]):
    value: Optional[T]
    source: str            # CURRENT_FRAME | PREVIOUS_FRAME | NONE
    carried_frames: int    # how many consecutive frames this was carried
    rejected_outlier: bool
    displacement: Optional[float] = None
    state: str = "NORMAL"

    @property
    def rejected(self) -> bool:
        return self.rejected_outlier


class TrackedValue(Generic[T]):
    """
    Gate + smooth + hold. `key` extracts the scalar used for gating/smoothing;
    `apply` writes the smoothed scalar back onto a copy of the object.
    Supports tracking states: NORMAL, HELD, REACQUIRED, LOW_CONFIDENCE, NO_DETECTION.
    """

    def __init__(self,
                 name: str,
                 max_jump: float,
                 alpha: float,
                 hold_frames: int,
                 key=None,
                 apply=None):
        self.name = name
        self.max_jump = max_jump
        self.alpha = alpha
        self.hold_frames = hold_frames
        self.key = key
        self.apply = apply

        self.value: Optional[T] = None
        self.scalar: Optional[float] = None
        self.carried = 0
        self.last_seen_frame: Optional[int] = None

    # ------------------------------------------------------------------
    def update(self,
               detection: Optional[T],
               frame_number: int,
               is_low_confidence: bool = False,
               candidate_scalar: Optional[float] = None,
               max_hold: Optional[int] = None) -> TrackResult:
        rejected = False
        displacement: Optional[float] = None
        state = "NORMAL"
        effective_hold = max_hold if max_hold is not None else self.hold_frames

        if is_low_confidence:
            state = "LOW_CONFIDENCE"
            if candidate_scalar is not None and self.scalar is not None:
                displacement = abs(candidate_scalar - self.scalar)
            detection = None

        elif detection is not None and self.key is not None:
            new_scalar = float(self.key(detection))
            if self.scalar is not None:
                displacement = abs(new_scalar - self.scalar)

            if self.scalar is not None and self.max_jump > 0:
                if displacement is not None and displacement > self.max_jump:
                    is_handover = getattr(detection, "is_handover", False)
                    if self.carried >= min(5, effective_hold) or is_handover:
                        state = "REACQUIRED"
                    else:
                        rejected = True
                        detection = None
                        state = "HELD"

            if detection is not None:
                state = "REACQUIRED" if self.carried > 0 else "NORMAL"
                smooth = ema(self.scalar, new_scalar, self.alpha)
                self.scalar = smooth
                if self.apply is not None:
                    detection = self.apply(detection, smooth)
                self.value = detection
                self.carried = 0
                self.last_seen_frame = frame_number
                return TrackResult(self.value, SOURCE_CURRENT, 0, rejected, displacement, state)

        elif detection is not None:
            self.value = detection
            self.carried = 0
            self.last_seen_frame = frame_number
            return TrackResult(self.value, SOURCE_CURRENT, 0, False, displacement, "NORMAL")

        # ---- nothing usable this frame: carry forward --------------------
        if self.value is not None and self.carried < effective_hold:
            self.carried += 1
            return TrackResult(self.value, SOURCE_PREVIOUS, self.carried, rejected, displacement, "HELD")

        if self.value is not None:
            # Held for too long -> stop trusting it.
            log.debug("%s: hold expired after %d frames", self.name, self.carried)
        self.value = None
        self.scalar = None
        self.carried = 0
        return TrackResult(None, "NONE", 0, rejected, displacement, "NO_DETECTION")

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.value = None
        self.scalar = None
        self.carried = 0


class MastSideTracker:
    """STEP 5 / 8 / 10 - the mast-side state machine."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.default_side = cfg.stagger.default_mast_side.upper()
        if self.default_side not in ("LEFT", "RIGHT"):
            self.default_side = "LEFT"
        self.debounce = max(0, cfg.mast.side_switch_debounce_frames)
        # How many consecutive NO-MAST frames are tolerated before a pending
        # side switch is abandoned. Keep generous: a real mast sighting is a
        # cluster with gaps, not an unbroken run.
        self.pending_gap_tolerance = max(5, cfg.mast.side_switch_debounce_frames * 4)

        self.side: Optional[str] = None       # None = never seen a mast
        self.last_mast_x: Optional[float] = None
        self.frames_since_mast = 0
        self.pending_side: Optional[str] = None
        self.pending_count = 0
        self.switch_count = 0

    # ------------------------------------------------------------------
    def update(self, mast_side: Optional[str], mast_x: Optional[float]):
        """
        Returns (side, source, mast_detected_current_frame).

        source is one of CURRENT_FRAME / PREVIOUS_FRAME / DEFAULT_LEFT.
        """
        if mast_side is not None:
            self.frames_since_mast = 0
            self.last_mast_x = mast_x

            if self.side is None:
                # First ever mast: adopt immediately.
                self.side = mast_side
                self.pending_side, self.pending_count = None, 0
                return self.side, SOURCE_CURRENT, True

            if mast_side == self.side:
                self.pending_side, self.pending_count = None, 0
                return self.side, SOURCE_CURRENT, True

            # A different side was seen -> debounce before switching.
            if self.pending_side == mast_side:
                self.pending_count += 1
            else:
                self.pending_side, self.pending_count = mast_side, 1

            if self.pending_count > self.debounce:
                log.info("Mast side changed %s -> %s", self.side, mast_side)
                self.side = mast_side
                self.switch_count += 1
                self.pending_side, self.pending_count = None, 0
                return self.side, SOURCE_CURRENT, True

            # Not yet confirmed: keep the established side, but the mast WAS
            # detected in this frame.
            return self.side, SOURCE_CURRENT, True

        # ---- no mast in this frame ---------------------------------------
        self.frames_since_mast += 1
        # BUGFIX: a real mast sighting is a CLUSTER of frames with occasional
        # gaps (occlusion, a weak detection score on one frame, etc). Wiping
        # the pending-switch counter on every single gap frame meant a mast
        # clearly on the other side could be seen for 10+ frames and still
        # never accumulate enough consecutive confirmations to switch, so the
        # tracker silently stayed on the old side. Only give up on a pending
        # switch after a real gap (no mast at all for several frames), not on
        # every isolated miss.
        if self.pending_count > 0 and self.frames_since_mast > self.pending_gap_tolerance:
            self.pending_side, self.pending_count = None, 0

        if self.side is not None:
            return self.side, SOURCE_PREVIOUS, False

        # STEP 10 - no mast has EVER been seen.
        source = (SOURCE_DEFAULT_LEFT if self.default_side == "LEFT"
                  else f"DEFAULT_{self.default_side}")
        return self.default_side, source, False
