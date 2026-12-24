"""
alerts.py
=========
Threshold checks applied to every frame. Alerts never reject a frame -- they
are annotations on the measurement, exactly like confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .config import Config

LEVEL_OK = "OK"
LEVEL_WARN = "WARN"
LEVEL_ALERT = "ALERT"


@dataclass
class AlertResult:
    level: str = LEVEL_OK
    messages: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "; ".join(self.messages) if self.messages else ""

    def _raise(self, level: str, message: str) -> None:
        order = {LEVEL_OK: 0, LEVEL_WARN: 1, LEVEL_ALERT: 2}
        if order[level] > order[self.level]:
            self.level = level
        self.messages.append(message)


class AlertEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.a = cfg.alerts
        self.counts = {LEVEL_OK: 0, LEVEL_WARN: 0, LEVEL_ALERT: 0}

    def evaluate(self,
                 stagger_mm: Optional[float],
                 height_mm: Optional[float],
                 confidence: float,
                 carried_frames: int,
                 safety_state: Optional[str] = None,
                 zone_pct: Optional[float] = None) -> AlertResult:
        res = AlertResult()
        a = self.a

        # ---- zone-based classification (primary driver for stagger) -------
        if safety_state == "ABNORMAL":
            res._raise(LEVEL_ALERT,
                       f"contact point off the carbon strip "
                       f"(zone {zone_pct:.0f}% > "
                       f"{self.cfg.stagger.zone_near_abnormal_max_pct:.0f}%)")
        elif safety_state == "NEAR_ABNORMAL":
            res._raise(LEVEL_WARN,
                       f"contact point near the strip edge "
                       f"(zone {zone_pct:.0f}%)")

        if stagger_mm is not None:
            mag = abs(stagger_mm)
            if mag > a.max_abs_stagger_mm:
                res._raise(LEVEL_ALERT,
                           f"stagger {stagger_mm:+.0f}mm exceeds "
                           f"{a.max_abs_stagger_mm:.0f}mm")
            elif mag > a.warn_abs_stagger_mm:
                res._raise(LEVEL_WARN,
                           f"stagger {stagger_mm:+.0f}mm near limit")

        if height_mm is not None:
            if height_mm < a.min_height_mm:
                res._raise(LEVEL_ALERT, f"height {height_mm:.0f}mm below limit")
            elif height_mm > a.max_height_mm:
                res._raise(LEVEL_ALERT, f"height {height_mm:.0f}mm above limit")

        if confidence < a.low_confidence_threshold:
            res._raise(LEVEL_WARN, f"low confidence {confidence:.2f}")

        if carried_frames > a.max_carry_forward_frames:
            res._raise(LEVEL_WARN,
                       f"values carried forward for {carried_frames} frames")

        self.counts[res.level] += 1
        return res
