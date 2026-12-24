"""
run_pipeline.py
===============
Entry point. Wires STEP 1 .. STEP 14 together.

Per-frame order of operations (this order matters):

    1. read frame, keep its original number + timestamp     (STEP 1)
    2. detect the pantograph carbon strip -> centre          (STEP 2)
    3. detect the OHE / contact wire that reaches the strip  (STEP 3)
    4. intersect wire x strip -> CONTACT POINT               (STEP 4)
    5. detect the mast, decide LEFT / RIGHT, carry forward   (STEP 5, 8, 10)
    6. offset_px -> mm                                       (STEP 6)
    7. apply the mast-side SIGN rule                         (STEP 7)
    8. height (optional), alerts
    9. overlay + CSV row for EVERY frame                     (STEP 12, 13)

Usage
-----
    python run_pipeline.py --input Sample_2.mp4
    python run_pipeline.py --input Sample_2.mp4 --output-dir outputs/run01
    python run_pipeline.py --input Sample_2.mp4 --no-video --end-frame 300
    python run_pipeline.py --input Sample_2.mp4 --set calibration.carbon_strip_length_mm=1030
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
import time
from typing import List, Optional

import cv2
import numpy as np

from .alerts import AlertEngine
from .bridge_detector import (BridgeDetector, SCENE_OPEN_SKY,
                             SCENE_BRIDGE_ENTRY, SCENE_BRIDGE, SCENE_BRIDGE_EXIT)
from .carbon_strip_detector import CarbonStrip, CarbonStripDetector
from .config import Config
from .contact_point_detector import ContactPointDetector
from .height_calculator import HeightCalculator
from .mast_detector import Mast, MastDetector
from .measurement import FrameMeasurement
from .overlay import OverlayRenderer
from .report_generator import CsvWriter, SummaryReport
from .stagger_calculator import StaggerCalculator
from .tracking import MastSideTracker, TrackedValue
from .utils import active_region, clamp, to_gray
from .video_processor import FramePacket, VideoReader, VideoWriter
from .wire_detector import Wire, WireDetector

log = logging.getLogger("pipeline")


# ---------------------------------------------------------------- logging
def setup_logging(log_dir: str, verbose: bool) -> None:
    os.makedirs(log_dir, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(fmt))
    root.addHandler(console)

    fh = logging.FileHandler(os.path.join(log_dir, "pipeline.log"),
                             mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt))
    root.addHandler(fh)


# ------------------------------------------------------- coordinate scaling
def _scale_strip(s: CarbonStrip, k: float) -> CarbonStrip:
    if abs(k - 1.0) < 1e-6:
        return s
    return dataclasses.replace(s,
                               left_x=s.left_x * k, right_x=s.right_x * k,
                               top_y=s.top_y * k, bottom_y=s.bottom_y * k,
                               widest_row_y=s.widest_row_y * k)


def _scale_wire(w: Wire, k: float) -> Wire:
    if abs(k - 1.0) < 1e-6:
        return w
    return dataclasses.replace(w,
                               x_at_strip=w.x_at_strip * k,
                               top_x=w.top_x * k, top_y=w.top_y * k,
                               bottom_x=w.bottom_x * k, bottom_y=w.bottom_y * k)


def _scale_mast(m: Mast, k: float) -> Mast:
    if abs(k - 1.0) < 1e-6:
        return m
    return dataclasses.replace(m, x=m.x * k,
                               top_y=m.top_y * k, bottom_y=m.bottom_y * k,
                               thickness_px=m.thickness_px * k,
                               length_px=m.length_px * k)


# ---------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cfg: Config, input_path: str):
        self.cfg = cfg
        self.input_path = input_path

        self.carbon_detector = CarbonStripDetector(cfg)
        self.wire_detector = WireDetector(cfg)
        self.contact_detector = ContactPointDetector(cfg)
        self.mast_detector = MastDetector(cfg)
        self.stagger = StaggerCalculator(cfg)
        self.height = HeightCalculator(cfg)
        self.alerts = AlertEngine(cfg)
        self.renderer = OverlayRenderer(cfg)
        self.mast_side_tracker = MastSideTracker(cfg)
        self.bridge_detector = BridgeDetector(cfg)

        self.rows: List[FrameMeasurement] = []
        self._trackers_ready = False

        # Top-Y stabilization state
        self._last_trusted_final_strip: Optional[CarbonStrip] = None
        self._last_trusted_final_top_y: Optional[float] = None
        self._frozen_top_y: Optional[float] = None
        self._mast_exit_countdown: int = 0
        self._bridge_held_strip: Optional[CarbonStrip] = None

        # Wire stabilization and last/bridge hold state
        self._last_confirmed_wire: Optional[Wire] = None
        self._wire_dropout_count: int = 0

    # ------------------------------------------------------------------
    def _build_trackers(self, width: int, height: int) -> None:
        c, w = self.cfg.carbon, self.cfg.wire

        self.t_carbon = TrackedValue[CarbonStrip](
            name="carbon_strip",
            max_jump=c.max_center_jump_frac * width,
            alpha=c.smoothing_alpha,
            hold_frames=c.hold_frames,
            key=lambda s: s.top_y,
            apply=lambda s, y: dataclasses.replace(
                s,
                top_y=y,
                bottom_y=y + s.height,
                widest_row_y=y + (s.widest_row_y - s.top_y)
            ),
        )

        self.t_wire = TrackedValue[Wire](
            name="contact_wire",
            max_jump=w.max_x_jump_frac * width,
            alpha=w.smoothing_alpha,
            hold_frames=w.hold_frames,
            key=lambda wr: wr.x_at_strip,
            apply=lambda wr, x: dataclasses.replace(
                wr,
                top_x=wr.top_x + (x - wr.x_at_strip),
                bottom_x=wr.bottom_x + (x - wr.x_at_strip),
                x_at_strip=x),
        )
        self._trackers_ready = True

    # ------------------------------------------------------------------
    def run(self, output_dir: str, progress_callback=None) -> None:
        """
        progress_callback, if given, is called as
            progress_callback(frames_processed: int, total_frames: int | None)
        every frame. total_frames may be 0/unknown for some containers.
        """
        cfg = self.cfg
        os.makedirs(output_dir, exist_ok=True)

        cfg_path = os.path.join(output_dir, cfg.output.config_dump_name)
        cfg.save(cfg_path)
        log.info("Configuration written -> %s", cfg_path)

        csv_path = os.path.join(output_dir, cfg.output.csv_name)
        video_path = os.path.join(output_dir, cfg.output.annotated_video_name)

        reader = VideoReader(self.input_path, cfg)
        writer: Optional[VideoWriter] = None
        if cfg.output.write_video:
            writer = VideoWriter(video_path, reader.fps, cfg.output.fourcc)

        csv_writer = CsvWriter(csv_path, cfg.output.csv_flush_interval)
        self._build_trackers(reader.width, reader.height)

        started = time.time()
        processed = 0

        try:
            for packet in reader:
                m = self._process_frame(packet, reader.width, reader.height,
                                        writer)
                self.rows.append(m)
                csv_writer.write(m)
                processed += 1

                if progress_callback is not None:
                    try:
                        progress_callback(processed, reader.total_frames)
                    except Exception:
                        log.debug("progress_callback raised; ignoring", exc_info=True)

                if processed % 100 == 0:
                    log.info("… %d frames  (frame_number=%d, t=%s, "
                             "stagger=%s, mast=%s)",
                             processed, m.frame_number, m.timestamp,
                             "--" if m.stagger_mm is None
                             else f"{m.stagger_mm:+.0f}mm",
                             m.mast_side)
        except KeyboardInterrupt:
            log.warning("Interrupted by user - flushing partial results.")
        finally:
            csv_writer.close()
            if writer is not None:
                writer.release()
            reader.release()

        elapsed = time.time() - started
        summary_path = os.path.join(output_dir, cfg.output.summary_name)
        text = SummaryReport(cfg).generate(
            self.rows, self.input_path, reader.fps, elapsed, summary_path)

        print()
        print(text)
        print()
        log.info("Done. Outputs in: %s", os.path.abspath(output_dir))

    # ------------------------------------------------------------------
    def _process_frame(self,
                       packet: FramePacket,
                       width: int,
                       height: int,
                       writer: Optional[VideoWriter]) -> FrameMeasurement:
        cfg = self.cfg
        k = packet.scale
        proc = packet.proc_frame

        m = FrameMeasurement(
            frame_number=packet.frame_number,
            timestamp=packet.timestamp_str,
            timestamp_s=packet.timestamp_s,
        )

        # 1 & 2: Active region & image preprocessing
        gray_proc = to_gray(proc)
        ar = active_region(gray_proc, cfg.carbon.black_level,
                           cfg.carbon.active_inset_px)

        # 3: Scene / bridge state
        scene = self.bridge_detector.update(proc, ar)
        m.scene_type = scene

        # 4: Raw carbon-strip detection (only carbon_strip_detector.py detects raw strip)
        prev_ref_strip = self._last_trusted_final_strip
        raw_strip = self.carbon_detector.detect(
            proc, None if prev_ref_strip is None
            else _scale_strip(prev_ref_strip, 1.0 / k))
        strip_det = _scale_strip(raw_strip, k) if raw_strip else None
        if strip_det is not None:
            m.raw_carbon_top_y = strip_det.top_y

        # 5: Mast detection using available raw/tracked strip geometry (BEFORE wire detection)
        strip_for_mast = self._last_trusted_final_strip or strip_det
        raw_mast = self.mast_detector.detect(
            proc, None if strip_for_mast is None
            else _scale_strip(strip_for_mast, 1.0 / k))
        mast = _scale_mast(raw_mast, k) if raw_mast else None

        # 6: Mast side determination
        if mast is not None and strip_for_mast is not None:
            mast = dataclasses.replace(
                mast, side="LEFT" if mast.x < strip_for_mast.center_x else "RIGHT")

        side, side_source, seen = self.mast_side_tracker.update(
            mast.side if mast else None, mast.x if mast else None)

        m.mast_side = side
        m.mast_side_source = side_source
        m.mast_detected_current_frame = "YES" if seen else "NO"
        if mast is not None:
            m.mast_x = mast.x
            m.mast_confidence = mast.confidence
        elif self.mast_side_tracker.last_mast_x is not None:
            m.mast_x = self.mast_side_tracker.last_mast_x

        # 7 & 8: Carbon strip stabilization -> produce final stabilized strip
        final_strip: Optional[CarbonStrip] = None
        b_hold = cfg.wire.bridge_hold_frames

        # --- SCENE: BRIDGE ---
        if scene == SCENE_BRIDGE:
            # Under bridge: hold measurements with extended hold
            r_strip = self.t_carbon.update(None, packet.frame_number, max_hold=b_hold)
            if self._bridge_held_strip is None:
                self._bridge_held_strip = self._last_trusted_final_strip or r_strip.value
            final_strip = self._bridge_held_strip or r_strip.value
            m.carbon_source = "BRIDGE_HOLD"
            m.carbon_stabilization_status = "BRIDGE_HELD"

        # --- SCENE: BRIDGE_EXIT ---
        elif scene == SCENE_BRIDGE_EXIT:
            rem = self.bridge_detector.exit_hold_remaining
            rec_frames = getattr(cfg.bridge, "bridge_exit_recovery_frames", 10)
            if rem > rec_frames or strip_det is None:
                # Still in bridge hold portion of exit
                r_strip = self.t_carbon.update(None, packet.frame_number, max_hold=b_hold)
                final_strip = self._bridge_held_strip or self._last_trusted_final_strip or r_strip.value
                m.carbon_source = "BRIDGE_HOLD"
                m.carbon_stabilization_status = "BRIDGE_HELD"
            else:
                # Gradual recovery period
                r_strip = self.t_carbon.update(strip_det, packet.frame_number)
                cand = r_strip.value or strip_det
                if cand is not None and self._bridge_held_strip is not None:
                    prog = float(rec_frames - rem + 1) / float(rec_frames + 1)
                    target_y = (1.0 - prog) * self._bridge_held_strip.top_y + prog * cand.top_y
                    if self._last_trusted_final_top_y is not None:
                        max_r = cfg.carbon.max_top_y_rate_px
                        target_y = float(np.clip(target_y,
                                                 self._last_trusted_final_top_y - max_r,
                                                 self._last_trusted_final_top_y + max_r))
                    delta = cand.top_y - target_y
                    final_strip = dataclasses.replace(
                        cand,
                        top_y=target_y,
                        bottom_y=cand.bottom_y - delta,
                        widest_row_y=cand.widest_row_y - delta,
                    )
                    m.carbon_source = "BRIDGE_EXIT_RECOVERY"
                    m.carbon_stabilization_status = "BRIDGE_EXIT_RECOVERY"
                else:
                    final_strip = self._bridge_held_strip or self._last_trusted_final_strip or cand
                    m.carbon_source = "BRIDGE_HOLD"
                    m.carbon_stabilization_status = "BRIDGE_HELD"

        # --- SCENE: BRIDGE_ENTRY ---
        elif scene == SCENE_BRIDGE_ENTRY:
            # Transition window: protect top-Y from overhead dark structure pull
            self._bridge_held_strip = None
            r_strip = self.t_carbon.update(strip_det, packet.frame_number)
            cand = r_strip.value or strip_det or self._last_trusted_final_strip
            if cand is not None and self._last_trusted_final_top_y is not None:
                max_r = cfg.carbon.max_top_y_rate_px
                gated_y = float(np.clip(cand.top_y,
                                        self._last_trusted_final_top_y - max_r,
                                        self._last_trusted_final_top_y + max_r))
                delta = cand.top_y - gated_y
                final_strip = dataclasses.replace(
                    cand,
                    top_y=gated_y,
                    bottom_y=cand.bottom_y - delta,
                    widest_row_y=cand.widest_row_y - delta,
                )
                m.carbon_source = "CURRENT_FRAME" if r_strip.source == "CURRENT_FRAME" else "PREVIOUS_FRAME"
                m.carbon_stabilization_status = "TEMPORAL_GATED"
            else:
                final_strip = cand
                m.carbon_source = r_strip.source
                m.carbon_stabilization_status = "TEMPORAL_GATED"

        # --- SCENE: OPEN_SKY ---
        else:
            self._bridge_held_strip = None
            mast_visible = (mast is not None)
            # Mast persistence: one missing frame does NOT immediately release the freeze
            mast_present = mast_visible or (self._frozen_top_y is not None and self.mast_side_tracker.frames_since_mast <= 1)

            if cfg.carbon.freeze_top_y_on_mast and mast_present:
                # Mast is visible / present:
                # RULE 5: Freeze MUST come from the LAST TRUSTED FINAL top_y!
                if self._frozen_top_y is None:
                    self._frozen_top_y = (self._last_trusted_final_top_y
                                          if self._last_trusted_final_top_y is not None
                                          else (strip_det.top_y if strip_det else 300.0))
                r_strip = self.t_carbon.update(strip_det, packet.frame_number)
                cand = r_strip.value or strip_det or self._last_trusted_final_strip
                if cand is not None:
                    delta = cand.top_y - self._frozen_top_y
                    final_strip = dataclasses.replace(
                        cand,
                        top_y=self._frozen_top_y,
                        bottom_y=cand.bottom_y - delta,
                        widest_row_y=cand.widest_row_y - delta,
                    )
                else:
                    final_strip = self._last_trusted_final_strip
                self._mast_exit_countdown = cfg.carbon.post_mast_recovery_frames
                m.carbon_source = "MAST_HOLD"
                m.carbon_stabilization_status = "MAST_FROZEN"

            elif self._mast_exit_countdown > 0:
                # Mast genuinely left: recovery frames
                r_strip = self.t_carbon.update(strip_det, packet.frame_number)
                cand = r_strip.value or strip_det or self._last_trusted_final_strip
                if cand is not None and self._frozen_top_y is not None:
                    alpha = self._mast_exit_countdown / float(max(1, cfg.carbon.post_mast_recovery_frames))
                    target_y = alpha * self._frozen_top_y + (1.0 - alpha) * cand.top_y
                    if self._last_trusted_final_top_y is not None:
                        max_r = cfg.carbon.max_top_y_rate_px
                        target_y = float(np.clip(target_y,
                                                 self._last_trusted_final_top_y - max_r,
                                                 self._last_trusted_final_top_y + max_r))
                    delta = cand.top_y - target_y
                    final_strip = dataclasses.replace(
                        cand,
                        top_y=target_y,
                        bottom_y=cand.bottom_y - delta,
                        widest_row_y=cand.widest_row_y - delta,
                    )
                else:
                    final_strip = cand
                m.carbon_source = "PREVIOUS_FRAME" if r_strip.source == "PREVIOUS_FRAME" else "CURRENT_FRAME"
                m.carbon_stabilization_status = "TEMPORAL_GATED"
                self._mast_exit_countdown -= 1
                if self._mast_exit_countdown <= 0:
                    self._frozen_top_y = None

            else:
                # Normal live detection outside mast/bridge
                self._frozen_top_y = None
                r_strip = self.t_carbon.update(strip_det, packet.frame_number)
                cand = r_strip.value or strip_det
                if cand is not None and self._last_trusted_final_top_y is not None:
                    max_r = cfg.carbon.max_top_y_rate_px
                    clamped_y = float(np.clip(cand.top_y,
                                              self._last_trusted_final_top_y - max_r,
                                              self._last_trusted_final_top_y + max_r))
                    is_gated = (abs(cand.top_y - clamped_y) > 0.1
                                or r_strip.rejected
                                or (raw_strip is not None and getattr(raw_strip, "width_from_median", False)))
                    delta = cand.top_y - clamped_y
                    final_strip = dataclasses.replace(
                        cand,
                        top_y=clamped_y,
                        bottom_y=cand.bottom_y - delta,
                        widest_row_y=cand.widest_row_y - delta,
                    )
                    m.carbon_source = r_strip.source
                    m.carbon_stabilization_status = "TEMPORAL_GATED" if is_gated else "LIVE"
                else:
                    final_strip = cand
                    m.carbon_source = r_strip.source if r_strip.source != "NONE" else "NONE"
                    m.carbon_stabilization_status = "LIVE"

        # Update last trusted strip and measurement fields
        if final_strip is not None:
            self._last_trusted_final_strip = final_strip
            self._last_trusted_final_top_y = final_strip.top_y
            m.carbon_left_x = final_strip.left_x
            m.carbon_right_x = final_strip.right_x
            m.carbon_center_x = final_strip.center_x
            m.reference_contact_x = final_strip.center_x
            m.contact_reference_x = final_strip.center_x
            m.carbon_width_px = final_strip.width
            m.carbon_top_y = final_strip.top_y
            m.carbon_confidence = final_strip.confidence
        else:
            m.carbon_source = "NONE"

        # 9 & 10: Contact wire detection using ONLY final_strip
        wire: Optional[Wire] = None
        is_under_bridge = (scene in (SCENE_BRIDGE, SCENE_BRIDGE_EXIT))
        eff_wire_hold = b_hold if is_under_bridge else getattr(cfg.wire, "last_hold_frames", 90)

        if final_strip is not None:
            prev_wire_x = self.t_wire.scalar
            raw_wire = self.wire_detector.detect(
                proc,
                _scale_strip(final_strip, 1.0 / k),
                None if prev_wire_x is None else prev_wire_x / k)
            wire_det = _scale_wire(raw_wire, k) if raw_wire else None

            # 11: Wire temporal tracking
            r_wire = self.t_wire.update(wire_det, packet.frame_number, max_hold=eff_wire_hold)
            wire = r_wire.value

            # If wire is slightly outside landing inset margin, clamp gently rather than resetting the entire tracker
            if wire is not None:
                wx_at_top = wire.x_at(final_strip.top_y)
                landing_margin = -cfg.wire.landing_inset_frac * final_strip.width
                if not final_strip.contains_x(wx_at_top, margin=landing_margin):
                    clamped_x = float(np.clip(wx_at_top, final_strip.left_x, final_strip.right_x))
                    wire = dataclasses.replace(wire, x_at_strip=clamped_x)

            if wire is not None and r_wire.source == "CURRENT_FRAME":
                # Confirmed live contact wire detection
                self._last_confirmed_wire = wire
                self._wire_dropout_count = 0
                m.wire_source = "CURRENT_FRAME"
            elif wire is not None:
                # Carried forward by tracker
                if is_under_bridge:
                    m.wire_source = "BRIDGE_HOLD"
                else:
                    self._wire_dropout_count += 1
                    m.wire_source = "PREVIOUS_FRAME"
            else:
                # Tracker did not produce wire: apply Last or Bridge Hold Strategy to prevent blanking
                max_last_hold = b_hold if is_under_bridge else getattr(cfg.wire, "last_hold_frames", 90)
                if self._last_confirmed_wire is not None and self._wire_dropout_count < max_last_hold:
                    self._wire_dropout_count += 1
                    # Adapt last confirmed wire to current carbon strip top_y
                    decay = 1.0 / (1.0 + 0.02 * self._wire_dropout_count)
                    wire = dataclasses.replace(
                        self._last_confirmed_wire,
                        bottom_y=final_strip.top_y,
                        confidence=max(0.20, float(self._last_confirmed_wire.confidence * decay))
                    )
                    m.wire_source = "BRIDGE_HOLD" if is_under_bridge else "PREVIOUS_FRAME"
                    log.debug("Wire held via %s strategy (dropout_count=%d)", m.wire_source, self._wire_dropout_count)
                else:
                    m.wire_source = "NONE"

            if wire is not None:
                m.wire_x = wire.x_at_strip
                m.wire_confidence = wire.confidence
        else:
            max_last_hold = b_hold if is_under_bridge else getattr(cfg.wire, "last_hold_frames", 90)
            r_wire = self.t_wire.update(None, packet.frame_number, max_hold=max_last_hold)
            wire = r_wire.value or self._last_confirmed_wire
            if wire is not None:
                m.wire_source = "BRIDGE_HOLD" if is_under_bridge else "PREVIOUS_FRAME"
                m.wire_x = wire.x_at_strip
                m.wire_confidence = wire.confidence
            else:
                m.wire_source = "NONE"

        # 12: Contact point using final_strip + wire
        contact = None
        if final_strip is not None and wire is not None:
            contact = self.contact_detector.detect(packet.frame, final_strip, wire)
        if contact is not None:
            m.contact_x = contact.x
            m.contact_y = contact.y
            m.contact_method = contact.method

        # 13: Stagger calculation using final_strip center & width
        if m.contact_x is not None and m.carbon_center_x is not None:
            res = self.stagger.compute(
                contact_x=m.contact_x,
                carbon_center_x=m.carbon_center_x,
                carbon_width_px=m.carbon_width_px,
                mast_side=side)
            m.offset_px = res.offset_px
            m.mm_per_px_x = res.mm_per_px_x
            m.offset_mm = res.offset_mm
            m.stagger_magnitude_mm = res.magnitude_mm
            m.sign_factor = res.sign_factor
            m.stagger_mm = res.stagger_mm
            m.stagger_direction = res.direction
            m.zone_pct = res.zone_pct
            m.safety_state = res.safety_state
            m.contact_side = ("C" if abs(res.offset_px) < 1.0
                              else ("R" if res.offset_px > 0 else "L"))
            m.explanation = res.explanation

        # 14: Height calculation using final_strip
        hres = self.height.compute(final_strip, wire, m.contact_y, m.mm_per_px_x)
        if hres.valid:
            m.height_mm = hres.height_mm
            m.relative_height_mm = hres.relative_change_mm

        # 15: Alerts & confidence
        carried = max(self.t_carbon.carried, self.t_wire.carried)
        m.carried_forward_frames = carried
        base = (0.45 * m.carbon_confidence +
                0.45 * m.wire_confidence +
                0.10 * (m.mast_confidence if mast else 0.5))
        decay = 1.0 / (1.0 + 0.04 * carried)
        m.detection_confidence = float(clamp(base * decay, 0.0, 1.0))

        alert = self.alerts.evaluate(m.stagger_mm, m.height_mm,
                                     m.detection_confidence, carried,
                                     m.safety_state, m.zone_pct)
        m.alert_level = alert.level
        m.alert_message = alert.text

        # 16: Render overlay using final_strip
        if writer is not None:
            cands = self.wire_detector.last_candidates
            if abs(k - 1.0) > 1e-4 and cands:
                scaled_cands = [
                    dataclasses.replace(
                        c,
                        top_x=c.top_x * k,
                        top_y=c.top_y * k,
                        bottom_x=c.bottom_x * k,
                        bottom_y=c.bottom_y * k,
                        x_at_strip=c.x_at_strip * k,
                        bottom_gap=c.bottom_gap * k,
                    )
                    for c in cands
                ]
            else:
                scaled_cands = cands

            annotated = self.renderer.render(
                packet.frame, m, final_strip, wire, mast,
                scaled_cands)
            writer.write(annotated)

        return m


# ---------------------------------------------------------------- CLI
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pantograph / OHE contact-wire stagger measurement pipeline")
    p.add_argument("--input", "-i", required=True, help="input video file")
    p.add_argument("--output-dir", "-o", default=None,
                   help="output directory (default: outputs/)")
    p.add_argument("--config", "-c", default=None,
                   help="JSON configuration file to load")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="section.key=value",
                   help="override a config value (repeatable)")
    p.add_argument("--start-frame", type=int, default=None)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--scale", type=float, default=None,
                   help="processing downscale factor, e.g. 0.5 (output stays native)")
    p.add_argument("--no-video", action="store_true",
                   help="skip the annotated MP4 (CSV + report only)")
    p.add_argument("--calibration-mode", action="store_true",
                   help="enable full diagnostic calibration overlay with candidate inspection")
    p.add_argument("--debug-candidates", action="store_true",
                   help="draw all rejected wire candidates in grey")
    p.add_argument("--debug-overlay", action="store_true",
                   help="display diagnostic stabilization info on video overlay banner")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    cfg = Config.load(args.config) if args.config else Config()
    for override in args.overrides:
        cfg.apply_override(override)

    if args.start_frame is not None:
        cfg.video.start_frame = args.start_frame
    if args.end_frame is not None:
        cfg.video.end_frame = args.end_frame
    if args.scale is not None:
        cfg.video.process_scale = args.scale
    if args.no_video:
        cfg.output.write_video = False
    if args.calibration_mode:
        cfg.overlay.calibration_mode = True
    if args.debug_candidates:
        cfg.overlay.draw_candidates_debug = True
    if args.debug_overlay:
        cfg.overlay.debug_mode = True

    output_dir = args.output_dir or cfg.output.output_dir
    setup_logging(cfg.output.log_dir, args.verbose)

    log.info("OpenCV version: %s", cv2.__version__)
    log.info("Input : %s", args.input)
    log.info("Output: %s", os.path.abspath(output_dir))

    try:
        Pipeline(cfg, args.input).run(output_dir)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 2
    except Exception:
        log.exception("Pipeline failed")
        return 1
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
