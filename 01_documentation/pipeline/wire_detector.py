"""
wire_detector.py
================
STEP 3 - OHE / contact wire.   [v2 - column-profile method with targeted catenary discrimination]

Preserves existing ~85% baseline detector while fixing problematic cases:
1. Dark wire comparison (dark_1 vs dark_2) around contact region when ambiguous.
2. Physical preference for true contact wire (strip reach, bottom gap, contact-region support).
3. Temporal protection and handover hysteresis to prevent premature switches to catenary wires.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .carbon_strip_detector import CarbonStrip
from .config import Config
from .utils import active_region, normalise, to_gray

log = logging.getLogger(__name__)


@dataclass
class WireCandidate:
    x_at_strip: float
    top_x: float
    top_y: float
    bottom_x: float
    bottom_y: float
    thickness_px: float
    occupancy: float          # 0..1 fraction of band rows that were dark
    continuity: float         # 0..1 how far down toward the strip it persists
    angle_deg: float
    darkness: float           # overall average darkness
    # Extended physical & diagnostic metrics:
    candidate_id: int = 1
    candidate_type: str = "CONTACT"       # CONTACT | CATENARY
    bottom_gap: float = 0.0               # vertical distance from lowest dark pixel to contact row (px)
    contact_region_support: float = 0.0   # fraction of rows with dark pixels in bottom contact region
    contact_darkness: float = 0.0         # darkness specifically in contact region (dark_1 / dark_2)
    verticality: float = 1.0              # vertical alignment score (0..1)
    raw_score: float = 0.0                # baseline detector score
    adjusted_score: float = 0.0           # score after targeted ambiguity/temporal correction
    status: str = "REJECTED"              # SELECTED | REJECTED
    reason: str = ""                      # explanation for status
    score: float = 0.0                    # compatibility alias for adjusted_score / raw_score
    breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class Wire:
    x_at_strip: float
    top_x: float
    top_y: float
    bottom_x: float
    bottom_y: float
    confidence: float
    n_candidates: int
    thickness_px: float = 0.0
    candidate_id: int = 1
    candidate_type: str = "CONTACT"
    breakdown: Dict[str, float] = field(default_factory=dict)

    def x_at(self, y: float) -> float:
        if abs(self.bottom_y - self.top_y) < 1e-6:
            return self.x_at_strip
        t = (y - self.top_y) / (self.bottom_y - self.top_y)
        return self.top_x + t * (self.bottom_x - self.top_x)


class WireDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.w = cfg.wire
        self.last_candidates: List[WireCandidate] = []
        self.debug: Dict[str, np.ndarray] = {}

        # Temporal identity tracker state for hysteresis
        self.active_track_x: Optional[float] = None
        self.active_frames: int = 0
        self.pending_challenger_x: Optional[float] = None
        self.pending_challenger_frames: int = 0

    # ------------------------------------------------------------------
    def detect(self,
               frame: np.ndarray,
               strip: CarbonStrip,
               previous_x: Optional[float]) -> Optional[Wire]:
        cw = self.w
        gray = to_gray(frame)
        h, w = gray.shape[:2]
        self.last_candidates = []

        ax0, ax1, ay0, ay1 = active_region(gray, self.cfg.carbon.black_level,
                                           self.cfg.carbon.active_inset_px)

        contact_row = int(strip.top_y)
        b1 = max(ay0 + 5, contact_row - cw.gap_above_strip_px)
        b0 = max(ay0, b1 - int(cw.search_height_above_strip_frac * h))
        if b1 - b0 < 20:
            return None

        band = gray[b0:b1, ax0:ax1]
        bh, bw = band.shape[:2]

        # ---- dark mask of the band -----------------------------------------
        level = np.percentile(band, cw.dark_percentile)
        thr = float(np.clip(level, cw.dark_min_level, cw.dark_max_level))
        dark = (band <= thr).astype(np.uint8)
        dark = cv2.morphologyEx(
            dark, cv2.MORPH_CLOSE,
            np.ones((cw.close_vertical_px, 1), np.uint8))
        self.debug["wire_dark"] = dark * 255

        # ---- column occupancy -----------------------------------------------
        occupancy = dark.sum(axis=0) / float(bh)
        hits = np.flatnonzero(occupancy >= cw.min_occupancy)
        if hits.size == 0:
            return None

        # ---- group adjacent columns ------------------------------------------
        groups: List[List[int]] = []
        for x in hits:
            if groups and x - groups[-1][-1] <= cw.group_gap_px:
                groups[-1].append(int(x))
            else:
                groups.append([int(x)])

        tol = cw.landing_tolerance_frac * strip.width

        cand_id = 1
        for g in groups:
            thickness = g[-1] - g[0] + 1
            if thickness > cw.max_wire_thickness_px:
                # Check if this is a composite crossover cluster of multiple wires running close together
                # (e.g. crossover or parallel contact + catenary wire) separated by internal gaps
                sub_groups: List[List[int]] = []
                for x in g:
                    if sub_groups and x - sub_groups[-1][-1] <= 2:
                        sub_groups[-1].append(x)
                    else:
                        sub_groups.append([x])
                if len(sub_groups) >= 2:
                    for sg in sub_groups:
                        sg_th = sg[-1] - sg[0] + 1
                        if cw.min_wire_thickness_px <= sg_th <= cw.max_wire_thickness_px:
                            c_sub = self._fit(band, dark, sg, b0, ax0, contact_row, strip, cand_id)
                            if c_sub is not None:
                                inner_margin = -cw.landing_inset_frac * strip.width
                                if strip.contains_x(c_sub.x_at_strip, margin=tol) and strip.contains_x(c_sub.x_at_strip, margin=inner_margin):
                                    self.last_candidates.append(c_sub)
                                    cand_id += 1
                    continue
                continue                      # genuinely a wide mast or structural member
            if thickness < cw.min_wire_thickness_px:
                continue

            cand = self._fit(band, dark, g, b0, ax0, contact_row, strip, cand_id)
            if cand is None:
                continue
            inner_margin = -cw.landing_inset_frac * strip.width
            if not strip.contains_x(cand.x_at_strip, margin=tol):
                continue                      # never reaches the carbon strip
            if not strip.contains_x(cand.x_at_strip, margin=inner_margin):
                continue                      # horn/edge landing, not flat carbon
            self.last_candidates.append(cand)
            cand_id += 1

        if not self.last_candidates:
            return None

        # ---- 1. Compute baseline raw score for every candidate -------------
        for c in self.last_candidates:
            if strip.contains_x(c.x_at_strip, 0.0):
                s_landing = 1.0
            else:
                over = min(abs(c.x_at_strip - strip.left_x),
                           abs(c.x_at_strip - strip.right_x))
                s_landing = float(np.clip(1.0 - over / max(1.0, tol), 0.0, 1.0))

            s_occupancy = normalise(c.occupancy, cw.min_occupancy, 0.98)
            s_continuity = c.continuity
            s_vertical = c.verticality
            s_dark = normalise(c.darkness, 0.2, 0.9)
            # Thickness score: contact wire has higher thickness than catenary
            s_thickness = normalise(c.thickness_px, cw.min_wire_thickness_px, 5.0)

            if previous_x is not None:
                jump = abs(c.x_at_strip - previous_x) / max(
                    1.0, cw.max_x_jump_frac * w)
                s_temporal = float(np.clip(1.0 - jump, 0.0, 1.0))
            else:
                s_temporal = 0.5

            raw_score = (cw.w_landing * s_landing +
                         cw.w_occupancy * s_occupancy +
                         cw.w_continuity * s_continuity +
                         cw.w_verticality * s_vertical +
                         cw.w_thickness * s_thickness +
                         cw.w_darkness * s_dark +
                         cw.w_temporal * s_temporal)

            c.raw_score = float(np.clip(raw_score, 0.0, 1.0))
            c.adjusted_score = c.raw_score
            c.score = c.raw_score
            c.breakdown = {
                "landing": round(s_landing, 3),
                "occupancy": round(s_occupancy, 3),
                "continuity": round(s_continuity, 3),
                "verticality": round(s_vertical, 3),
                "thickness": round(s_thickness, 3),
                "thickness_px": round(c.thickness_px, 1),
                "darkness": round(s_dark, 3),
                "temporal": round(s_temporal, 3),
                "contact_supp": round(c.contact_region_support, 3),
                "bottom_gap": round(c.bottom_gap, 1),
                "total": round(c.raw_score, 3),
            }

        # ---- 2. Detect ambiguity, catenary or thickness conflict ----------
        sorted_by_raw = sorted(self.last_candidates, key=lambda c: c.raw_score, reverse=True)
        raw_winner = sorted_by_raw[0]

        has_multiple = len(self.last_candidates) >= 2
        score_margin = (sorted_by_raw[0].raw_score - sorted_by_raw[1].raw_score) if has_multiple else 1.0
        is_ambiguous = has_multiple and (score_margin <= cw.identity_ambiguity_threshold)

        max_thickness = max((c.thickness_px for c in self.last_candidates), default=0.0)
        has_thin_conflict = has_multiple and any(
            c.thickness_px <= max_thickness - cw.thickness_preference_threshold_px
            for c in self.last_candidates
        )

        # Physical suspicion: raw winner lacks bottom contact support or is thinner catenary
        winner_suspicious = (
            raw_winner.candidate_type == "CATENARY"
            or raw_winner.bottom_gap > cw.catenary_bottom_gap_threshold_px
            or raw_winner.contact_region_support < cw.min_contact_region_support
            or (has_multiple and raw_winner.thickness_px < max_thickness - cw.thickness_preference_threshold_px)
        )

        # Competing wires: both a contact candidate and a catenary candidate exist
        has_contact_cand = any(c.candidate_type == "CONTACT" for c in self.last_candidates)
        has_catenary_cand = any(c.candidate_type == "CATENARY" for c in self.last_candidates)
        competing_catenary = has_contact_cand and has_catenary_cand

        # Temporal switch to catenary: about to jump from known contact wire to a catenary candidate
        temporal_switch_to_catenary = False
        if previous_x is not None and has_multiple:
            incumbent = min(self.last_candidates, key=lambda c: abs(c.x_at_strip - previous_x))
            incumbent_close = abs(incumbent.x_at_strip - previous_x) <= max(20.0, cw.max_x_jump_frac * w * 0.4)
            if incumbent_close and raw_winner != incumbent and (
                raw_winner.candidate_type == "CATENARY" or raw_winner.thickness_px < incumbent.thickness_px - cw.thickness_preference_threshold_px
            ):
                temporal_switch_to_catenary = True

        correction_triggered = (
            (has_multiple and is_ambiguous)
            or (winner_suspicious and has_contact_cand)
            or (competing_catenary and is_ambiguous)
            or has_thin_conflict
            or temporal_switch_to_catenary
        )

        # ---- 3. Targeted Resolution (Applied ONLY when triggered) ----------
        if correction_triggered:
            log.debug("Targeted ambiguity correction activated (ambiguous=%s, winner_susp=%s, switch_cat=%s, thin_conflict=%s)",
                      is_ambiguous, winner_suspicious, temporal_switch_to_catenary, has_thin_conflict)
            self._apply_targeted_correction(strip, previous_x, w)
        else:
            # Baseline behavior completely preserved for normal, unambiguous frames!
            raw_winner.status = "SELECTED"
            raw_winner.reason = "best raw score (normal detection)"
            for c in self.last_candidates:
                if c != raw_winner:
                    c.status = "REJECTED"
                    c.reason = "lower raw score"

        # ---- 4. Temporal Protection & Handover Hysteresis -------------------
        selected = self._apply_temporal_protection(previous_x, w)

        if selected is None:
            return None

        # Update tracker identity
        self.active_track_x = selected.x_at_strip
        self.active_frames += 1

        selected.status = "SELECTED"
        if not selected.reason or selected.reason.startswith("lower"):
            selected.reason = "contact wire confirmed"

        return Wire(
            x_at_strip=selected.x_at_strip,
            top_x=selected.top_x, top_y=selected.top_y,
            bottom_x=selected.bottom_x, bottom_y=selected.bottom_y,
            confidence=float(np.clip(selected.adjusted_score, 0.0, 1.0)),
            n_candidates=len(self.last_candidates),
            thickness_px=selected.thickness_px,
            candidate_id=selected.candidate_id,
            candidate_type=selected.candidate_type,
            breakdown=selected.breakdown,
        )

    # ------------------------------------------------------------------
    def _apply_targeted_correction(self,
                                  strip: CarbonStrip,
                                  previous_x: Optional[float],
                                  frame_width: int) -> None:
        """
        Targeted ambiguity correction using physical signals together:
          1. Darkness in contact region (dark_1 vs dark_2 comparison)
          2. Vertical position & distance from stabilized strip (bottom_gap)
          3. Contact-region support (actual detected pixels in bottom band)
          4. Wire slope / verticality
          5. Continuity and previous wire consistency
        """
        cw = self.w

        # Physical scoring for all candidates
        for c in self.last_candidates:
            # Distance from strip evidence:
            s_bottom_prox = float(np.clip(
                1.0 - c.bottom_gap / max(1.0, cw.catenary_bottom_gap_threshold_px),
                0.0, 1.0))
            # Support in contact region:
            s_contact_supp = float(np.clip(
                c.contact_region_support / max(0.01, cw.min_contact_region_support),
                0.0, 1.0))
            # Contact-region darkness:
            s_contact_dark = normalise(c.contact_darkness, 0.20, 0.90)
            # Thickness evidence: contact wire is thicker than catenary
            s_thickness = normalise(c.thickness_px, cw.min_wire_thickness_px, 5.0)

            # Contact-weighted score combines raw score with physical contact and thickness evidence
            phys_adjustment = (
                cw.w_bottom_proximity * s_bottom_prox +
                cw.w_contact_region * s_contact_supp +
                cw.w_thickness * s_thickness +
                cw.w_darkness * s_contact_dark
            )

            c.adjusted_score = 0.50 * c.raw_score + 0.50 * phys_adjustment

            # Catenary penalty: catenary wires are thinner and do NOT touch strip
            if (c.candidate_type == "CATENARY"
                    or c.bottom_gap > cw.catenary_bottom_gap_threshold_px
                    or c.thickness_px < cw.min_contact_wire_thickness_px):
                c.adjusted_score -= 0.35
                if not c.reason:
                    c.reason = f"catenary penalty (thin {c.thickness_px:.1f}px or bottom gap {c.bottom_gap:.1f}px)"

        # Pairwise Dark Wire & Thickness Comparison (Thicker wire selected over thinner catenary)
        for i in range(len(self.last_candidates)):
            for j in range(i + 1, len(self.last_candidates)):
                c1 = self.last_candidates[i]
                c2 = self.last_candidates[j]

                # Competing if within spatial window or both plausible
                is_competing = (
                    abs(c1.x_at_strip - c2.x_at_strip) <= cw.overlap_spatial_window_px
                    or (c1.candidate_type == "CONTACT" and c2.candidate_type == "CONTACT")
                    or (c1.candidate_type != c2.candidate_type and abs(c1.raw_score - c2.raw_score) < 0.25)
                )

                if not is_competing:
                    continue

                # 1. Thickness comparison: Contact wire is noticeably thicker than catenary wire
                thick_1 = c1.thickness_px
                thick_2 = c2.thickness_px
                thick_delta = thick_2 - thick_1

                if abs(thick_delta) >= cw.thickness_preference_threshold_px:
                    # Prominent thickness difference: select the thicker wire!
                    th_advantage = float(np.clip(abs(thick_delta) / max(1.0, max(thick_1, thick_2)), 0.15, 0.45))
                    if thick_2 > thick_1:
                        c2.adjusted_score += th_advantage
                        c1.adjusted_score -= th_advantage
                        c1.candidate_type = "CATENARY"
                        c2.reason = f"selected thicker contact wire ({thick_2:.1f}px > {thick_1:.1f}px catenary)"
                        c1.reason = f"rejected thinner wire ({thick_1:.1f}px < {thick_2:.1f}px catenary wire)"
                    else:
                        c1.adjusted_score += th_advantage
                        c2.adjusted_score -= th_advantage
                        c2.candidate_type = "CATENARY"
                        c1.reason = f"selected thicker contact wire ({thick_1:.1f}px > {thick_2:.1f}px catenary)"
                        c2.reason = f"rejected thinner wire ({thick_2:.1f}px < {thick_1:.1f}px catenary wire)"
                else:
                    # Thickness is similar (e.g. overlap with two true contact wires):
                    # dark_1 vs dark_2: darkness and support around actual contact region
                    dark_1 = c1.contact_darkness * (c1.contact_region_support if c1.contact_region_support > 0 else 0.4)
                    dark_2 = c2.contact_darkness * (c2.contact_region_support if c2.contact_region_support > 0 else 0.4)
                    dark_delta = dark_2 - dark_1
                    if abs(dark_delta) > 0.05:
                        c2.adjusted_score += cw.w_darkness * dark_delta
                        c1.adjusted_score -= cw.w_darkness * dark_delta
                        if dark_1 < dark_2 and c1.candidate_type == c2.candidate_type and not c2.reason:
                            c2.reason = f"darkness advantage ({dark_2:.2f} > {dark_1:.2f}) with similar thickness"
                        elif dark_2 < dark_1 and c1.candidate_type == c2.candidate_type and not c1.reason:
                            c1.reason = f"darkness advantage ({dark_1:.2f} > {dark_2:.2f}) with similar thickness"

        for c in self.last_candidates:
            c.score = float(np.clip(c.adjusted_score, 0.0, 1.0))

    # ------------------------------------------------------------------
    def _apply_temporal_protection(self,
                                  previous_x: Optional[float],
                                  frame_width: int) -> Optional[WireCandidate]:
        """
        Identity persistence: do not switch from incumbent contact wire A
        to challenger B merely because B has a slightly higher score on one frame.
        Require meaningful confidence advantage and persistence before switching.
        Reject thinner catenary challengers.
        """
        cw = self.w
        if not self.last_candidates:
            return None

        # Find best candidate by adjusted score
        top_cand = max(self.last_candidates, key=lambda c: c.adjusted_score)

        if previous_x is None:
            # First frame: take best contact candidate if available
            contact_cands = [c for c in self.last_candidates if c.candidate_type == "CONTACT"]
            winner = max(contact_cands, key=lambda c: c.adjusted_score) if contact_cands else top_cand
            winner.status = "SELECTED"
            winner.reason = "initial contact wire acquisition"
            for c in self.last_candidates:
                if c != winner:
                    c.status = "REJECTED"
                    c.reason = "lower score"
            return winner

        # Identify incumbent candidate matching previous contact wire
        max_jump_px = cw.max_x_jump_frac * frame_width
        incumbent_cands = [
            c for c in self.last_candidates
            if abs(c.x_at_strip - previous_x) <= max(20.0, max_jump_px * 0.45)
        ]
        incumbent = min(incumbent_cands, key=lambda c: abs(c.x_at_strip - previous_x)) if incumbent_cands else None

        if incumbent is not None and incumbent.candidate_type == "CONTACT":
            # Incumbent is present and physically valid as contact wire
            if top_cand == incumbent:
                # Incumbent clearly has best score: retain smoothly
                incumbent.status = "SELECTED"
                incumbent.reason = "active contact wire tracked"
                self.pending_challenger_x = None
                self.pending_challenger_frames = 0
                for c in self.last_candidates:
                    if c != incumbent:
                        c.status = "REJECTED"
                        c.reason = "challenger lower score"
                return incumbent

            # Challenger is trying to take over: validate challenger
            challenger = top_cand

            # Rule: Catenary / thinner challenger cannot take over contact wire!
            if (challenger.candidate_type == "CATENARY"
                    or challenger.bottom_gap > cw.handover_max_bottom_gap_px
                    or challenger.thickness_px < incumbent.thickness_px - cw.thickness_preference_threshold_px):
                challenger.status = "REJECTED"
                challenger.reason = (
                    f"thinner catenary challenger ({challenger.thickness_px:.1f}px < {incumbent.thickness_px:.1f}px)"
                    if challenger.thickness_px < incumbent.thickness_px - cw.thickness_preference_threshold_px
                    else "catenary + temporal conflict"
                )
                incumbent.status = "SELECTED"
                incumbent.reason = "incumbent held (challenger is catenary/thinner)"
                self.pending_challenger_x = None
                self.pending_challenger_frames = 0
                for c in self.last_candidates:
                    if c not in (incumbent, challenger):
                        c.status = "REJECTED"
                        c.reason = "lower score"
                return incumbent

            # Score margin check: require meaningful advantage before switching
            score_advantage = challenger.adjusted_score - incumbent.adjusted_score
            if score_advantage < cw.identity_switch_min_advantage:
                challenger.status = "REJECTED"
                challenger.reason = f"insufficient advantage over incumbent (+{score_advantage:.2f} < {cw.identity_switch_min_advantage:.2f})"
                incumbent.status = "SELECTED"
                incumbent.reason = "incumbent held (hysteresis protection)"
                self.pending_challenger_x = None
                self.pending_challenger_frames = 0
                for c in self.last_candidates:
                    if c not in (incumbent, challenger):
                        c.status = "REJECTED"
                        c.reason = "lower score"
                return incumbent

            # Challenger has genuine advantage and touches strip: check temporal persistence
            if (self.pending_challenger_x is not None
                    and abs(challenger.x_at_strip - self.pending_challenger_x) < 25.0):
                self.pending_challenger_frames += 1
            else:
                self.pending_challenger_x = challenger.x_at_strip
                self.pending_challenger_frames = 1

            if self.pending_challenger_frames < cw.identity_min_track_frames:
                # Handover not yet persistent across enough frames: hold incumbent
                challenger.status = "REJECTED"
                challenger.reason = f"handover pending ({self.pending_challenger_frames}/{cw.identity_min_track_frames} frames)"
                incumbent.status = "SELECTED"
                incumbent.reason = "incumbent held during handover evaluation"
                for c in self.last_candidates:
                    if c not in (incumbent, challenger):
                        c.status = "REJECTED"
                        c.reason = "lower score"
                return incumbent
            else:
                # Persistent confirmed challenger: handover complete!
                challenger.status = "SELECTED"
                challenger.reason = f"handover confirmed (+{score_advantage:.2f} margin, persistent {self.pending_challenger_frames}f)"
                incumbent.status = "REJECTED"
                incumbent.reason = "displaced by confirmed contact wire handover"
                self.pending_challenger_x = None
                self.pending_challenger_frames = 0
                for c in self.last_candidates:
                    if c not in (incumbent, challenger):
                        c.status = "REJECTED"
                        c.reason = "lower score"
                return challenger

        # Incumbent not directly visible in candidates (e.g. crossing or momentary dropout)
        # Check if top candidate is a catenary wire or too thin
        if (top_cand.candidate_type == "CATENARY"
                or top_cand.bottom_gap > cw.catenary_bottom_gap_threshold_px
                or top_cand.thickness_px < cw.min_contact_wire_thickness_px):
            # Do NOT switch to a catenary wire when contact wire is temporarily absent!
            top_cand.status = "REJECTED"
            top_cand.reason = f"rejected: catenary wire ({top_cand.thickness_px:.1f}px or gap {top_cand.bottom_gap:.1f}px)"
            for c in self.last_candidates:
                if c != top_cand:
                    c.status = "REJECTED"
                    c.reason = "catenary or low score"
            return None

        # Top candidate is a valid contact wire
        top_cand.status = "SELECTED"
        top_cand.reason = "contact wire reacquired"
        for c in self.last_candidates:
            if c != top_cand:
                c.status = "REJECTED"
                c.reason = "lower score"
        return top_cand

    # ------------------------------------------------------------------
    def _fit(self, band, dark, group, b0, ax0, contact_row, strip, cand_id: int) -> Optional[WireCandidate]:
        """Least-squares line through the per-row dark centroids of a column group."""
        cw = self.w
        g0, g1 = group[0], group[-1] + 1
        pad = cw.centroid_pad_px
        c0 = max(0, g0 - pad)
        c1 = min(dark.shape[1], g1 + pad)
        sub = dark[:, c0:c1]
        bh = sub.shape[0]

        ys: List[float] = []
        xs: List[float] = []
        row_widths: List[int] = []
        for r in range(bh):
            cols = np.flatnonzero(sub[r])
            if cols.size == 0:
                continue
            ys.append(float(r))
            xs.append(float(cols.mean() + c0))
            row_widths.append(int(len(cols)))
        if len(ys) < max(8, int(cw.min_fit_rows_frac * bh)):
            return None

        ys_a = np.asarray(ys)
        xs_a = np.asarray(xs)
        # x = m*y + c
        m, c = np.polyfit(ys_a, xs_a, 1)

        top_y = b0 + float(ys_a.min())
        bot_y = b0 + float(ys_a.max())
        top_x = ax0 + float(m * ys_a.min() + c)
        bot_x = ax0 + float(m * ys_a.max() + c)
        x_at_strip = ax0 + float(m * (contact_row - b0) + c)

        # continuity: how close to the strip the lowest evidence reaches
        reach = (ys_a.max() + 1) / float(bh)
        angle = float(np.degrees(np.arctan(abs(m))))
        vert = float(np.clip(1.0 - angle / max(1.0, cw.max_angle_from_vertical_deg), 0.0, 1.0))

        # bottom_gap: physical distance from lowest detected pixel row to strip
        bottom_gap = float(max(0.0, contact_row - bot_y))

        # Measured wire thickness: median and mean width of dark pixels across rows
        med_th = float(np.median(row_widths)) if row_widths else float(g1 - g0)
        effective_th = max(1.0, float(round(med_th, 2)))

        # contact-region support & local darkness (bottom 20% of search band)
        contact_depth = max(3, int(cw.contact_region_depth_frac * bh))
        contact_start_row = bh - contact_depth
        contact_indices = [i for i, y in enumerate(ys) if y >= contact_start_row]
        contact_supp = float(len(contact_indices)) / float(contact_depth)
        contact_supp = float(np.clip(contact_supp, 0.0, 1.0))

        contact_widths = [row_widths[i] for i in contact_indices]
        contact_th = float(np.median(contact_widths)) if contact_widths else effective_th

        # Overall darkness
        sub_band = band[:, c0:c1]
        vals = sub_band[sub.astype(bool)] if sub.any() else np.array([255.0])
        darkness = 1.0 - float(np.mean(vals)) / 255.0

        # Local darkness specifically around contact region (dark_1 / dark_2)
        sub_contact = sub[contact_start_row:]
        band_contact = sub_band[contact_start_row:]
        mask_contact = sub_contact.astype(bool)
        if mask_contact.any():
            contact_vals = band_contact[mask_contact]
            contact_darkness = 1.0 - float(np.mean(contact_vals)) / 255.0
        else:
            contact_darkness = 0.0

        # Physical candidate classification:
        # True contact wire must reach the strip AND have contact wire thickness.
        # Catenary wires and droppers are thinner and/or stop above the strip.
        is_contact = (
            bottom_gap <= cw.catenary_bottom_gap_threshold_px
            and (contact_supp >= 0.15 or reach >= 0.88)
            and (effective_th >= cw.min_contact_wire_thickness_px or contact_th >= cw.min_contact_wire_thickness_px)
        )
        cand_type = "CONTACT" if is_contact else "CATENARY"

        return WireCandidate(
            x_at_strip=x_at_strip,
            top_x=top_x, top_y=top_y,
            bottom_x=bot_x, bottom_y=bot_y,
            thickness_px=effective_th,
            occupancy=float(len(ys) / float(bh)),
            continuity=float(np.clip(reach, 0.0, 1.0)),
            angle_deg=angle,
            darkness=darkness,
            candidate_id=cand_id,
            candidate_type=cand_type,
            bottom_gap=bottom_gap,
            contact_region_support=contact_supp,
            contact_darkness=contact_darkness,
            verticality=vert,
            score=0.0,
        )
