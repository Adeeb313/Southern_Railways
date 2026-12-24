"""
overlay.py
==========
STEP 13 - annotated output video.

Two operational modes:
1. Production Mode (default, clean presentation):
   - Left-side measurement panel: Stagger & Height
   - Horizontal reference ruler with 0 mm center indicator
   - Contact-point needle marker on the ruler
   - No debug boxes, no internal tracker information, no candidate lines.

2. Calibration / Debug Mode:
   - Full diagnostic candidate inspection panel:
     Candidate ID, Candidate type, x_at_strip, darkness, contact-region support,
     verticality, continuity, raw score, adjusted score, STATUS (SELECTED/REJECTED), reason.
   - Wire candidate trajectory lines and labels.
   - Diagnostic banner with top-Y delta, mast info, scene type.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .carbon_strip_detector import CarbonStrip
from .config import Config
from .mast_detector import Mast
from .measurement import FrameMeasurement
from .wire_detector import Wire, WireCandidate

FONT = cv2.FONT_HERSHEY_SIMPLEX


class OverlayRenderer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.o = cfg.overlay

    # ------------------------------------------------------------------
    def _state_color(self, state: str) -> Tuple[int, int, int]:
        o = self.o
        if state == "ABNORMAL":
            return o.color_abnormal
        if state == "NEAR_ABNORMAL":
            return o.color_near_abnormal
        return o.color_normal

    # ------------------------------------------------------------------
    def render(self,
               frame: np.ndarray,
               m: FrameMeasurement,
               strip: Optional[CarbonStrip],
               wire: Optional[Wire],
               mast: Optional[Mast],
               candidates: Optional[List[WireCandidate]] = None) -> np.ndarray:
        if not self.o.enabled:
            return frame

        is_calib = (getattr(self.o, "calibration_mode", False) or
                    getattr(self.o, "debug_overlay", False) or
                    getattr(self.o, "debug_mode", False))

        if is_calib:
            return self.render_calibration(frame, m, strip, wire, mast, candidates)
        else:
            return self.render_production(frame, m, strip)

    # ------------------------------------------------------------------
    def render_production(self,
                          frame: np.ndarray,
                          m: FrameMeasurement,
                          strip: Optional[CarbonStrip]) -> np.ndarray:
        """
        Production mode output:
        Show strictly and ONLY:
          1. Left-side measurement panel: Stagger & Height
          2. Contact-point marker / needle
          3. Horizontal carbon-strip reference ruler
        """
        out = frame.copy()
        # 1. Left-side measurement panel
        self._measurement_panel(out, m)
        # 2 & 3. Horizontal reference ruler with contact-point marker
        if strip is not None:
            self._zone_ruler(out, strip, m, calibration=False)
        return out

    # ------------------------------------------------------------------
    def render_calibration(self,
                           frame: np.ndarray,
                           m: FrameMeasurement,
                           strip: Optional[CarbonStrip],
                           wire: Optional[Wire],
                           mast: Optional[Mast],
                           candidates: Optional[List[WireCandidate]] = None) -> np.ndarray:
        """
        Calibration & diagnostic mode:
        Displays all plausible wire candidates, candidate/track IDs,
        active contact wire, carbon strip bounding box, mast boxes,
        candidate inspection panel (Req. 8), and diagnostic HUD banner.
        """
        out = frame.copy()
        h, w = out.shape[:2]
        o = self.o
        visual_state_col = self._visual_state_color(m, strip)

        # 1. Wire candidates (all candidates drawn as lines)
        if candidates:
            for c in candidates:
                is_active = (wire is not None and abs(c.bottom_x - wire.x_at_strip) < 5.0)
                col = (0, 255, 255) if is_active else ((0, 200, 0) if c.status == "SELECTED" else (140, 140, 140))
                th = 2 if is_active else 1
                cv2.line(out, (int(round(c.top_x)), int(round(c.top_y))),
                         (int(round(c.bottom_x)), int(round(c.bottom_y))), col, th, cv2.LINE_AA)
                cid = getattr(c, "candidate_id", "?")
                ctype = getattr(c, "candidate_type", "WIRE")[:4]
                gap = f"g={c.bottom_gap:.0f}" if hasattr(c, "bottom_gap") else ""
                thk = f"t={c.thickness_px:.1f}" if hasattr(c, "thickness_px") else ""
                lbl = f"#{cid} {ctype} {thk} {gap}"
                cv2.putText(out, lbl, (int(round(c.top_x)) - 15, int(round(c.top_y)) - 5),
                            FONT, 0.34, col, 1, cv2.LINE_AA)

        # 2. Reference ruler with calibration details
        if strip is not None:
            self._zone_ruler(out, strip, m, calibration=True)

        # 3. Carbon strip outline
        if strip is not None:
            cv2.rectangle(out,
                          (int(strip.left_x), int(strip.top_y)),
                          (int(strip.right_x), int(strip.widest_row_y or strip.bottom_y)),
                          (0, 220, 255), 1)

        # 4. Mast box
        if mast is not None:
            x = int(mast.x)
            t = max(2, int(mast.thickness_px / 2))
            cv2.rectangle(out, (x - t, int(mast.top_y)),
                          (x + t, int(mast.bottom_y)), o.color_mast, 2)
            cv2.putText(out, f"MAST ({mast.confidence:.2f})", (x - t, int(mast.top_y) - 6),
                        FONT, 0.36, o.color_mast, 1, cv2.LINE_AA)

        # 5. Diagnostic panel (top-left)
        self._banner(out, m, visual_state_col, strip)

        # 6. Candidate inspection HUD panel (right side, Requirement 8)
        if candidates:
            self._candidate_inspection_panel(out, candidates)

        return out

    # ------------------------------------------------------------------
    def _zone_ruler(self, img: np.ndarray, strip: CarbonStrip,
                    m: Optional[FrameMeasurement] = None,
                    calibration: bool = False) -> None:
        """
        The horizontal reference ruler spans the configured physical range
        (±500 mm) around the stabilized carbon-strip centre.
        Aligned using the stabilized carbon-strip geometry:
            cx: m.reference_contact_x -> m.contact_reference_x -> m.carbon_center_x -> strip.center_x
            y : strip.top_y - ruler_offset_px
            tilt: reference_line_tilt_deg = 1.35°
        """
        o = self.o
        s = self.cfg.stagger
        h, w = img.shape[:2]

        # Resolution-aware sizing scale
        res_scale = max(0.85, min(2.5, h / 480.0))

        # Center / 0 mm: reference center source chain
        ref_x = None
        if m is not None:
            if getattr(m, "reference_contact_x", None) is not None:
                ref_x = m.reference_contact_x
            elif getattr(m, "contact_reference_x", None) is not None:
                ref_x = m.contact_reference_x
            elif getattr(m, "carbon_center_x", None) is not None:
                ref_x = m.carbon_center_x
        if ref_x is None and strip is not None:
            ref_x = strip.center_x
        cx = int(round(ref_x if ref_x is not None else (w / 2.0)))

        # Ruler Y position: stick directly to stabilized carbon strip top edge in all scenarios
        ruler_offset = getattr(o, "ruler_offset_px", 0)
        y = int(round(strip.top_y - ruler_offset))

        # Anchor ruler strictly to stabilized carbon strip geometry:
        # The physical carbon strip represents the full reference span (±500 mm = 1000 mm).
        # To maintain the exact same length as the carbon strip and never shrink or extend
        # during vertical ups and downs, the ruler span is anchored directly to strip.width.
        norm_mm = getattr(s, "normal_limit_mm", 200.0)
        near_mm = getattr(s, "near_abnormal_limit_mm", 300.0)
        max_mm = getattr(s, "reference_half_range_mm", 500.0)

        strip_w = float(strip.width)
        half_w = strip_w / 2.0
        px_per_mm = half_w / max(1.0, max_mm)

        visual_left = cx - half_w
        visual_right = cx + half_w

        x_a_left = cx - (near_mm * px_per_mm)
        x_a_right = cx + (near_mm * px_per_mm)
        x_n_left = cx - (norm_mm * px_per_mm)
        x_n_right = cx + (norm_mm * px_per_mm)

        tilt_deg = getattr(o, "reference_line_tilt_deg", 1.35)
        tan_tilt = float(np.tan(np.radians(tilt_deg))) if abs(tilt_deg) > 1e-4 else 0.0

        def y_at(x_val: float) -> int:
            return int(round(y + tan_tilt * (x_val - cx)))

        ruler_thickness = max(2, int(round(o.ruler_thickness * res_scale)))

        # 5 Symmetrical visual zones:
        segments = [
            (visual_left, max(visual_left, x_a_left), o.color_abnormal),
            (max(visual_left, x_a_left), max(visual_left, x_n_left), o.color_near_abnormal),
            (max(visual_left, x_n_left), min(visual_right, x_n_right), o.color_normal),
            (min(visual_right, x_n_right), min(visual_right, x_a_right), o.color_near_abnormal),
            (min(visual_right, x_a_right), visual_right, o.color_abnormal),
        ]
        for x0, x1, col in segments:
            if x1 > x0:
                cv2.line(img, (int(round(x0)), y_at(x0)), (int(round(x1)), y_at(x1)), col, ruler_thickness, cv2.LINE_AA)

        # Endpoint brackets at physical max range (drawn upwards only)
        th = max(7, int(round(o.ruler_tick_height_px * res_scale)))
        yl = y_at(visual_left)
        yr = y_at(visual_right)
        bracket_th = max(2, int(round(3 * res_scale)))
        cv2.line(img, (int(round(visual_left)), yl - th), (int(round(visual_left)), yl), o.color_abnormal, bracket_th, cv2.LINE_AA)
        cv2.line(img, (int(round(visual_right)), yr - th), (int(round(visual_right)), yr), o.color_abnormal, bracket_th, cv2.LINE_AA)

        # Boundary tick marks and scale numbers strictly on TOP of the carbon strip
        # Requirement 6 & 11: Display 500 | 300 | 200 | 0 | 200 | 300 | 500 without '+' or '-'
        max_str = f"{int(round(max_mm))}"
        near_str = f"{int(round(near_mm))}"
        norm_str = f"{int(round(norm_mm))}"
        ticks = [
            (visual_left, max_str, o.color_abnormal),
            (x_a_left, near_str, o.color_abnormal),
            (x_n_left, norm_str, o.color_near_abnormal),
            (cx, "0", (255, 255, 255)),
            (x_n_right, norm_str, o.color_near_abnormal),
            (x_a_right, near_str, o.color_abnormal),
            (visual_right, max_str, o.color_abnormal),
        ]

        tick_thickness = max(1, int(round(2 * res_scale)))

        # Resolution-aware font scaling with collision avoidance between adjacent ticks
        min_tick_sep_px = min(abs(x_a_left - x_n_left), abs(x_a_right - x_n_right))
        base_font_scale = 0.38 * res_scale
        if min_tick_sep_px > 5:
            max_font_scale = (min_tick_sep_px - 4.0) / 55.0
            font_scale = max(0.28, min(base_font_scale, max_font_scale))
        else:
            font_scale = base_font_scale

        prev_label_right_x = -9999
        for tx, label, tick_color in ticks:
            itx = int(round(tx))
            ty = y_at(tx)
            # Ticks drawn upward from ruler line
            cv2.line(img, (itx, ty), (itx, ty - th), tick_color, tick_thickness, cv2.LINE_AA)
            (tw, tbh), _ = cv2.getTextSize(label, FONT, font_scale, 1)

            # Center text over tick; if tight spacing causes horizontal overlap, stagger vertically
            txt_x = itx - tw // 2
            txt_y = ty - th - 3
            if txt_x < prev_label_right_x + 3:
                txt_y = ty - th - 3 - (tbh + 4)

            outline_th = max(2, int(round(3 * res_scale)))
            cv2.putText(img, label, (txt_x, txt_y), FONT, font_scale, (0, 0, 0), outline_th, cv2.LINE_AA)
            cv2.putText(img, label, (txt_x, txt_y), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
            prev_label_right_x = max(prev_label_right_x, txt_x + tw)

        # 0 mm center indicator (Circle around cx)
        c_r = max(3, int(round(4 * res_scale)))
        cv2.circle(img, (cx, y_at(cx)), c_r + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, y_at(cx)), c_r, (255, 255, 255), -1, cv2.LINE_AA)

        # Draw contact position needle on ruler
        if m is not None and m.contact_x is not None:
            wx = int(round(m.contact_x))
            wy = y_at(m.contact_x)
            strip_y = int(round(strip.top_y))
            state_col = self._state_color(m.safety_state)
            needle_th = max(2, int(round(2.5 * res_scale)))
            cv2.line(img, (wx, wy - th), (wx, strip_y), (0, 0, 0), needle_th + 2, cv2.LINE_AA)
            cv2.line(img, (wx, wy - th), (wx, strip_y), (255, 255, 255), needle_th, cv2.LINE_AA)
            # Contact marker size: 8 * res_scale outer / 5 * res_scale inner
            c_outer = max(6, int(round(8 * res_scale)))
            c_inner = max(3, int(round(5 * res_scale)))
            cv2.circle(img, (wx, wy), c_outer + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (wx, wy), c_outer, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (wx, wy), c_inner, state_col, -1, cv2.LINE_AA)

            if calibration and m.stagger_mm is not None:
                tag = f"{m.stagger_mm:+.0f}mm"
                cv2.putText(img, tag, (wx + 8, wy - 4), FONT, 0.36 * res_scale, (0, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _candidate_inspection_panel(self,
                                   img: np.ndarray,
                                   candidates: List[WireCandidate]) -> None:
        """
        Debug / Calibration Mode Candidate Inspection Panel (Requirement 8):
        Shows:
          Candidate ID
          Candidate type
          x_at_strip
          darkness
          contact-region support
          verticality
          continuity
          raw score
          adjusted score
          STATUS: SELECTED / REJECTED
          reason
        """
        h, w = img.shape[:2]
        res_scale = max(0.85, min(2.0, h / 480.0))
        panel_w = int(round(260 * res_scale))

        font_scale = 0.34 * res_scale
        font_th = 1
        line_gap = int(round(13 * res_scale))

        lines: List[Tuple[str, Tuple[int, int, int]]] = [
            ("--- WIRE CANDIDATES (DEBUG) ---", (0, 255, 255))
        ]

        for c in candidates:
            cid = getattr(c, "candidate_id", 1)
            ctype = getattr(c, "candidate_type", "WIRE")
            status = getattr(c, "status", "REJECTED")
            stat_col = (0, 255, 0) if status == "SELECTED" else (0, 165, 255)

            lines.append((f"Wire {cid} [Type: {ctype}]", (255, 255, 255)))
            lines.append((f"  x@strip: {c.x_at_strip:.1f}  gap: {getattr(c, 'bottom_gap', 0.0):.1f}px", (200, 200, 200)))
            lines.append((f"  Thick: {getattr(c, 'thickness_px', 0.0):.1f}px  Dark: {c.darkness:.2f}", (200, 200, 200)))
            lines.append((f"  Supp: {getattr(c, 'contact_region_support', 0.0):.2f}  Vert: {getattr(c, 'verticality', 1.0):.2f}", (200, 200, 200)))
            raw_s = getattr(c, "raw_score", c.score)
            adj_s = getattr(c, "adjusted_score", c.score)
            lines.append((f"  Raw: {raw_s:.2f}  Adj: {adj_s:.2f}", (200, 200, 200)))
            lines.append((f"  STATUS: {status}", stat_col))
            reason = getattr(c, "reason", "")
            if reason:
                # Wrap reason text if long
                if len(reason) > 28:
                    lines.append((f"  Reason: {reason[:26]}..", (180, 180, 180)))
                else:
                    lines.append((f"  Reason: {reason}", (180, 180, 180)))
            lines.append(("", (0, 0, 0)))

        pad_x = int(round(8 * res_scale))
        pad_y = int(round(8 * res_scale))
        panel_h = min(h - 20, len(lines) * line_gap + 2 * pad_y)

        x0 = w - panel_w - int(round(10 * res_scale))
        y0 = int(round(10 * res_scale))

        # Translucent dark panel
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + panel_w, y0 + panel_h), (12, 12, 12), -1)
        cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 200, 255), 1, cv2.LINE_AA)

        curr_y = y0 + pad_y + int(round(10 * res_scale))
        for txt, col in lines:
            if curr_y > y0 + panel_h - 4:
                break
            if txt:
                cv2.putText(img, txt, (x0 + pad_x, curr_y), FONT, font_scale, (0, 0, 0), font_th + 1, cv2.LINE_AA)
                cv2.putText(img, txt, (x0 + pad_x, curr_y), FONT, font_scale, col, font_th, cv2.LINE_AA)
            curr_y += line_gap

    # ------------------------------------------------------------------
    def _visual_state_color(self,
                            m: FrameMeasurement,
                            strip: Optional[CarbonStrip]
                            ) -> Tuple[int, int, int]:
        """Match the stagger text color to the authoritative classification."""
        if m.stagger_mm is not None:
            mag = abs(m.stagger_mm)
            s = self.cfg.stagger
            norm_mm = getattr(s, "normal_limit_mm", 200.0)
            near_mm = getattr(s, "near_abnormal_limit_mm", 300.0)
            if mag <= norm_mm:
                return self.o.color_normal
            elif mag <= near_mm:
                return self.o.color_near_abnormal
            else:
                return self.o.color_abnormal
        return self._state_color(m.safety_state)

    # ------------------------------------------------------------------
    def _zone_reference_line(self, img: np.ndarray,
                             strip: CarbonStrip, y: int,
                             m: Optional[FrameMeasurement] = None) -> None:
        """Draw the contact row using symmetrical ±500mm zone boundaries on a tilted reference line."""
        o = self.o
        s = self.cfg.stagger
        cx = int(round(strip.center_x))

        scale = m.mm_per_px_x if (m is not None and m.mm_per_px_x and m.mm_per_px_x > 0) else None
        if scale is None or scale <= 0:
            return

        px_per_mm = 1.0 / scale
        n_px = int(round(getattr(s, "normal_limit_mm", 200.0) * px_per_mm))
        a_px = int(round(getattr(s, "near_abnormal_limit_mm", 300.0) * px_per_mm))
        r_px = int(round(getattr(s, "reference_half_range_mm", 500.0) * px_per_mm))

        tilt_deg = getattr(o, "reference_line_tilt_deg", 1.35)
        tan_tilt = float(np.tan(np.radians(tilt_deg))) if abs(tilt_deg) > 1e-4 else 0.0

        segments = (
            (cx - r_px, cx - a_px, o.color_abnormal),
            (cx - a_px, cx - n_px, o.color_near_abnormal),
            (cx - n_px, cx + n_px, o.color_normal),
            (cx + n_px, cx + a_px, o.color_near_abnormal),
            (cx + a_px, cx + r_px,  o.color_abnormal),
        )
        for x0, x1, color in segments:
            x0 = max(0, min(img.shape[1], x0))
            x1 = max(0, min(img.shape[1], x1))
            if x1 > x0:
                y0 = int(round(y + tan_tilt * (x0 - cx)))
                y1 = int(round(y + tan_tilt * (x1 - cx)))
                cv2.line(img, (x0, y0), (x1, y1), color, 4, cv2.LINE_AA)

    # ------------------------------------------------------------------
    def _measurement_panel(self, img: np.ndarray, m: FrameMeasurement) -> None:
        """
        Left-side measurement panel:
        Enlarged, resolution-aware status panel positioned on the LEFT side,
        displaying strictly and ONLY the primary measurement results:
            Stagger: +XXX mm
            Height: XXXX mm
        """
        h, w = img.shape[:2]
        res_scale = max(0.95, min(2.5, h / 480.0))

        stagger_str = "--" if m.stagger_mm is None else f"{m.stagger_mm:+.0f} mm"
        height_str = "--" if m.height_mm is None else f"{m.height_mm:,.0f} mm"

        lines = [
            f"Stagger: {stagger_str}",
            f"Height: {height_str}",
        ]

        font_scale = 0.50 * res_scale
        font_thickness = max(1, int(round(1.5 * res_scale)))
        pad_x = int(round(10 * res_scale))
        pad_y = int(round(8 * res_scale))
        line_gap = int(round(6 * res_scale))

        sizes = [cv2.getTextSize(txt, FONT, font_scale, font_thickness)[0] for txt in lines]
        panel_w = max(s[0] for s in sizes) + 2 * pad_x
        panel_h = sum(s[1] for s in sizes) + line_gap * (len(lines) - 1) + 2 * pad_y

        x0 = int(round(10 * res_scale))
        y0 = int(round(10 * res_scale))

        # Translucent dark background overlay
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + panel_w, y0 + panel_h), (16, 16, 16), -1)
        cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)

        # Border colored by safety classification
        state_col = self._state_color(m.safety_state)
        border_th = max(2, int(round(2.5 * res_scale)))
        cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), state_col, border_th, cv2.LINE_AA)

        # Draw lines with dark halo outline
        outline_th = font_thickness + max(2, int(round(2.2 * res_scale)))
        y = y0 + pad_y
        for txt, (tw, th) in zip(lines, sizes):
            y += th
            pos = (x0 + pad_x, y)
            cv2.putText(img, txt, pos, FONT, font_scale, (0, 0, 0), outline_th, cv2.LINE_AA)
            cv2.putText(img, txt, pos, FONT, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
            y += line_gap

    # ------------------------------------------------------------------
    def _banner(self, img: np.ndarray, m: FrameMeasurement,
               state_col: Tuple[int, int, int],
               strip: Optional[CarbonStrip] = None) -> None:
        o = self.o

        stagger = "--" if m.stagger_mm is None else f"{m.stagger_mm:+.0f} mm"
        height = "--" if m.height_mm is None else f"{m.height_mm:,.0f} mm"
        relative = (
            "--"
            if m.relative_height_mm is None
            else f"{m.relative_height_mm:+.0f} mm"
        )

        lines = [
            (f"Stagger: {stagger}", state_col),
            (f"Zone: {m.safety_state}" + (" [OUT OF RANGE]" if getattr(m, "is_out_of_range", False) else ""), state_col),
            (f"Estimated height: {height}", o.color_text),
            (f"Relative change: {relative}", o.color_text),
        ]

        if getattr(o, "debug_mode", False):
            v_status = getattr(m, "validation_status", "VALID")
            v_col = o.color_normal if v_status == "VALID" else (o.color_near_abnormal if v_status == "UNCERTAIN" else o.color_abnormal)
            lines.append((f"Validation: {v_status} ({getattr(m, 'validation_reason', 'OK')})", v_col))
            track_id_str = f"#{m.wire_track_id}" if getattr(m, "wire_track_id", None) is not None else "NONE"
            raw_y_str = f"{m.raw_carbon_top_y:.0f}" if m.raw_carbon_top_y is not None else "--"
            final_y_str = f"{m.carbon_top_y:.0f}" if m.carbon_top_y is not None else "--"
            ref_x_val = (getattr(m, "reference_contact_x", None)
                         or getattr(m, "contact_reference_x", None)
                         or (m.carbon_center_x if m is not None and m.carbon_center_x is not None else None)
                         or (strip.center_x if strip else None))
            ref_x_str = f"{ref_x_val:.0f}" if ref_x_val is not None else "--"
            scale_str = f"{m.mm_per_px_x:.3f} mm/px" if (m.mm_per_px_x and m.mm_per_px_x > 0) else "UNCERTAIN"
            if m.mm_per_px_x and m.mm_per_px_x > 0:
                px_per_mm = 1.0 / m.mm_per_px_x
                n_px = int(round(200.0 * px_per_mm))
                a_px = int(round(300.0 * px_per_mm))
                r_px = int(round(500.0 * px_per_mm))
                b_str = f"+/-{n_px}px, +/-{a_px}px, +/-{r_px}px"
            else:
                b_str = "UNCERTAIN"

            lines.extend([
                (f"Wire Track: {track_id_str} conf {getattr(m, 'wire_identity_confidence', m.wire_confidence):.2f}", o.color_text),
                (f"Ref Center X: {ref_x_str}", o.color_text),
                (f"Scale: {scale_str}", o.color_text),
                (f"Bounds px: {b_str}", o.color_text),
                (f"Raw Strip Y: {raw_y_str}", o.color_text),
                (f"Final Strip Y: {final_y_str}", o.color_text),
                (f"Mast: {m.mast_detected_current_frame}", o.color_text),
                (f"Scene: {m.scene_type}", o.color_text),
                (f"Stabilization: {m.carbon_stabilization_status}", o.color_text),
            ])

        pad_x, pad_y, line_gap = 6, 4, 3
        scale = min(0.44, o.font_scale)
        sizes = [cv2.getTextSize(text, FONT, scale, 1)[0]
                 for text, _ in lines]
        banner_w = max(s[0] for s in sizes) + 2 * pad_x
        banner_h = sum(s[1] for s in sizes) + line_gap * (len(lines) - 1) + 2 * pad_y

        x0, y0 = 10, 8
        ov = img.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + banner_w, y0 + banner_h),
                     (15, 15, 15), -1)
        cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)
        cv2.rectangle(img, (x0, y0), (x0 + banner_w, y0 + banner_h),
                     state_col, 2)

        y = y0 + pad_y
        for (text, color), (tw, th) in zip(lines, sizes):
            y += th
            cv2.putText(img, text, (x0 + pad_x, y), FONT, scale,
                        color, 1, cv2.LINE_AA)
            y += line_gap
