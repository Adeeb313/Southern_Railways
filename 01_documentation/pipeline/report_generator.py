"""
report_generator.py
===================
STEP 14 - file outputs.

  * measurements.csv   - one row per processed frame (never filtered)
  * summary_report.txt - run statistics, distributions and validation notes
  * run_config.json    - the exact configuration used for the run
"""

from __future__ import annotations

import csv
import logging
import os
import statistics
from typing import List, Optional, TextIO

import numpy as np

from .config import Config
from .measurement import CSV_COLUMNS, FrameMeasurement

log = logging.getLogger(__name__)


class CsvWriter:
    def __init__(self, path: str, flush_interval: int = 50):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.flush_interval = max(1, flush_interval)
        self._fh: TextIO = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        self._count = 0
        log.info("Writing per-frame CSV -> %s", path)

    def write(self, m: FrameMeasurement) -> None:
        self._writer.writerow(m.to_row())
        self._count += 1
        if self._count % self.flush_interval == 0:
            self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()


class SummaryReport:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ------------------------------------------------------------------
    def generate(self,
                 rows: List[FrameMeasurement],
                 video_path: str,
                 fps: float,
                 elapsed_s: float,
                 output_path: str) -> str:
        n = len(rows)
        lines: List[str] = []
        add = lines.append

        add("=" * 74)
        add("PANTOGRAPH / OHE STAGGER MEASUREMENT - SUMMARY REPORT")
        add("=" * 74)
        add(f"Source video        : {video_path}")
        add(f"Frames processed    : {n}")
        add(f"Source fps          : {fps:.3f}")
        add(f"Processing time     : {elapsed_s:.1f} s"
            + (f"  ({n / elapsed_s:.1f} fps)" if elapsed_s > 0 else ""))
        add("")

        if n == 0:
            add("No frames were processed.")
            text = "\n".join(lines)
            _write(output_path, text)
            return text

        stag = [r.stagger_mm for r in rows if r.stagger_mm is not None]
        mag = [r.stagger_magnitude_mm for r in rows
               if r.stagger_magnitude_mm is not None]
        conf = [r.detection_confidence for r in rows]

        add("-" * 74)
        add("MEASUREMENT COVERAGE  (STEP 9: no frame is ever rejected)")
        add("-" * 74)
        add(f"Frames with a stagger value        : {len(stag)} / {n} "
            f"({_pct(len(stag), n)})")
        add(f"Carbon strip detected in frame     : "
            f"{_count(rows, 'carbon_source', 'CURRENT_FRAME')} "
            f"({_pct(_count(rows, 'carbon_source', 'CURRENT_FRAME'), n)})")
        add(f"Carbon strip carried forward       : "
            f"{_count(rows, 'carbon_source', 'PREVIOUS_FRAME')}")
        add(f"Wire detected in frame             : "
            f"{_count(rows, 'wire_source', 'CURRENT_FRAME')} "
            f"({_pct(_count(rows, 'wire_source', 'CURRENT_FRAME'), n)})")
        add(f"Wire carried forward               : "
            f"{sum(1 for r in rows if r.wire_source in ('PREVIOUS_FRAME', 'BRIDGE_HOLD', 'LAST_HOLD'))}")
        add("")

        add("-" * 74)
        add("STAGGER (signed, mast-side rule)")
        add("-" * 74)
        if stag:
            add(f"min / max            : {min(stag):+.1f} / {max(stag):+.1f} mm")
            add(f"mean                 : {statistics.fmean(stag):+.1f} mm")
            add(f"median               : {statistics.median(stag):+.1f} mm")
            if len(stag) > 1:
                add(f"std deviation        : {statistics.stdev(stag):.1f} mm")
            add(f"mean |stagger|       : {statistics.fmean(mag):.1f} mm")
            add(f"p95 |stagger|        : {np.percentile(mag, 95):.1f} mm")
            add(f"NEGATIVE (toward mast): "
                f"{sum(1 for v in stag if v < 0)} frames")
            add(f"POSITIVE (away mast)  : "
                f"{sum(1 for v in stag if v > 0)} frames")
        else:
            add("No stagger values were produced.")
        add("")

        add("-" * 74)
        add("ZONE-BASED SAFETY CLASSIFICATION")
        add("-" * 74)
        add(f"  0-{self.cfg.stagger.zone_normal_max_mm:.0f}mm    "
            f"-> NORMAL         (shown as 0-"
            f"{self.cfg.stagger.zone_normal_max_pct:.0f}%)")
        add(f"  {self.cfg.stagger.zone_normal_max_mm:.0f}-"
            f"{self.cfg.stagger.zone_near_abnormal_max_mm:.0f}mm  "
            f"-> NEAR_ABNORMAL  (shown as "
            f"{self.cfg.stagger.zone_normal_max_pct:.0f}-"
            f"{self.cfg.stagger.zone_near_abnormal_max_pct:.0f}%)")
        add(f"  >{self.cfg.stagger.zone_near_abnormal_max_mm:.0f}mm    "
            f"-> ABNORMAL       (fixed physical limits, not strip-width-relative)")
        zpct = [r.zone_pct for r in rows if r.zone_pct is not None]
        if zpct:
            add(f"frames classified                  : {len(zpct)}")
            add(f"NORMAL                              : "
                f"{_count(rows, 'safety_state', 'NORMAL')}")
            add(f"NEAR_ABNORMAL                       : "
                f"{_count(rows, 'safety_state', 'NEAR_ABNORMAL')}")
            add(f"ABNORMAL                            : "
                f"{_count(rows, 'safety_state', 'ABNORMAL')}")
            add(f"max zone reached                    : {max(zpct):.1f}%")
        add("")

        add("-" * 74)
        add("MAST SIDE  (STEP 7 / 8 / 10)")
        add("-" * 74)
        add(f"mast_side = LEFT                   : "
            f"{_count(rows, 'mast_side', 'LEFT')} frames")
        add(f"mast_side = RIGHT                  : "
            f"{_count(rows, 'mast_side', 'RIGHT')} frames")
        add(f"mast detected in current frame     : "
            f"{_count(rows, 'mast_detected_current_frame', 'YES')} frames")
        add(f"side from CURRENT_FRAME            : "
            f"{_count(rows, 'mast_side_source', 'CURRENT_FRAME')}")
        add(f"side from PREVIOUS_FRAME (carried) : "
            f"{_count(rows, 'mast_side_source', 'PREVIOUS_FRAME')}")
        add(f"side from DEFAULT_LEFT             : "
            f"{_count(rows, 'mast_side_source', 'DEFAULT_LEFT')}")

        switches = _side_switches(rows)
        add(f"LEFT <-> RIGHT transitions         : {len(switches)}")
        for frame_no, old, new in switches[:20]:
            add(f"    frame {frame_no:>7}: {old} -> {new}")
        if len(switches) > 20:
            add(f"    ... and {len(switches) - 20} more")
        add("")

        add("-" * 74)
        add("CALIBRATION")
        add("-" * 74)
        scales = [r.mm_per_px_x for r in rows if r.mm_per_px_x]
        add(f"mode                 : {self.cfg.calibration.mode}")
        add(f"carbon strip length  : "
            f"{self.cfg.calibration.carbon_strip_length_mm:.0f} mm")
        if scales:
            add(f"mm per pixel (x)     : mean {statistics.fmean(scales):.4f}, "
                f"min {min(scales):.4f}, max {max(scales):.4f}")
        add("")

        add("-" * 74)
        add("CONFIDENCE AND ALERTS")
        add("-" * 74)
        add(f"mean detection confidence          : {statistics.fmean(conf):.3f}")
        add(f"frames below low-confidence limit  : "
            f"{sum(1 for c in conf if c < self.cfg.alerts.low_confidence_threshold)}")
        add(f"ALERT frames                       : "
            f"{_count(rows, 'alert_level', 'ALERT')}")
        add(f"WARN frames                        : "
            f"{_count(rows, 'alert_level', 'WARN')}")
        add("")

        heights = [r.height_mm for r in rows if r.height_mm is not None]
        if heights:
            add("-" * 74)
            add("HEIGHT (estimate, relative to configured strip datum)")
            add("-" * 74)
            add(f"frames with height   : {len(heights)}")
            add(f"min / mean / max     : {min(heights):.0f} / "
                f"{statistics.fmean(heights):.0f} / {max(heights):.0f} mm")
            add("")

        add("-" * 74)
        add("SIGN RULE APPLIED")
        add("-" * 74)
        add("  mast LEFT  : contact toward LEFT  -> NEGATIVE, away -> POSITIVE")
        add("  mast RIGHT : contact toward RIGHT -> NEGATIVE, away -> POSITIVE")
        add("  sign_factor = +1 when mast is LEFT, -1 when mast is RIGHT")
        add("  stagger_mm  = sign_factor * (contact_x - carbon_center_x) * mm_per_px")
        add("")
        add("Worked example from this run:")
        example = next((r for r in rows if r.explanation), None)
        if example:
            add(f"  frame {example.frame_number}: {example.explanation}")
        add("=" * 74)

        text = "\n".join(lines)
        _write(output_path, text)
        log.info("Summary report -> %s", output_path)
        return text


# ---------------------------------------------------------------- helpers
def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def _count(rows: List[FrameMeasurement], attr: str, value: str) -> int:
    return sum(1 for r in rows if getattr(r, attr) == value)


def _pct(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def _side_switches(rows: List[FrameMeasurement]):
    out = []
    prev: Optional[str] = None
    for r in rows:
        if prev is not None and r.mast_side != prev:
            out.append((r.frame_number, prev, r.mast_side))
        prev = r.mast_side
    return out
