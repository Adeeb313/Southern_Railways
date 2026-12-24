"""Carbon-strip geometry, ruler geometry, stagger, and relative height calibration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings


def _softmax_2d_probs(seg_logits_chw: np.ndarray, class_ids: Tuple[int, ...]) -> Dict[int, np.ndarray]:
    shifted = seg_logits_chw - np.max(seg_logits_chw, axis=0, keepdims=True)
    exp = np.exp(np.clip(shifted, -40.0, 40.0))
    denom = np.sum(exp, axis=0, keepdims=True) + 1e-8
    return {cid: (exp[cid] / denom[0]).astype(np.float32) for cid in class_ids}


def extract_carbon_strip_geometry_with_diagnostics(
    carbon_mask: Optional[np.ndarray],
    min_width_px: float = 80.0,
    max_width_px: float = 360.0,
    min_height_px: float = 7.0,
    min_aspect_ratio: float = 4.0,
    max_angle_deg: float = 12.0,
    carbon_prob: Optional[np.ndarray] = None,
    cantilever_prob: Optional[np.ndarray] = None,
    cp_hint: Optional[Tuple[Optional[float], Optional[float]]] = None,
    prev_strip: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Extracts and validates the working pantograph carbon-strip geometry from a binary mask.
    Never uses aggressive (5x65) closing that merges disconnected cantilever tubes.
    Returns (validated_strip_geom_or_None, diagnostics_dict).
    """
    diag: Dict[str, Any] = {
        "selected_component_id": None,
        "selected_component_area_px": 0,
        "carbon_strip_mean_prob": None,
        "cantilever_mean_prob": None,
        "cp_to_component_dist_px": None,
        "validation_status": "REJECTED",
        "rejection_reason": None,
        "candidate_count": 0,
        "selected_component_mask": None,
    }
    if carbon_mask is None:
        diag["rejection_reason"] = "NO_CARBON_MASK"
        return None, diag
    m = (carbon_mask > 0).astype(np.uint8)
    if not np.any(m):
        diag["rejection_reason"] = "EMPTY_CARBON_MASK"
        return None, diag

    # Use a minimal (3, 9) closing kernel ONLY to bridge thin 4-8 px contact-wire gaps,
    # never wide enough to merge separate horizontal cantilever tubes (20+ px away).
    m_closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 9), dtype=np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_closed, connectivity=8)
    diag["candidate_count"] = max(0, num_labels - 1)
    if num_labels <= 1:
        diag["rejection_reason"] = "NO_CONNECTED_COMPONENTS"
        return None, diag

    cp_x = cp_hint[0] if (cp_hint and cp_hint[0] is not None) else None
    cp_y = cp_hint[1] if (cp_hint and cp_hint[1] is not None) else None

    best_score = -1e9
    best_geom: Optional[Dict[str, Any]] = None
    best_diag: Optional[Dict[str, Any]] = None
    rejection_reasons: List[str] = []

    # Collect fragment candidates for optional collinear multi-fragment grouping
    # (prevents mast/bridge occlusion from splitting one strip into two half-strips).
    fragments: List[Dict[str, Any]] = []
    for cid in range(1, num_labels):
        x0 = float(stats[cid, cv2.CC_STAT_LEFT])
        y0 = float(stats[cid, cv2.CC_STAT_TOP])
        w_px = float(stats[cid, cv2.CC_STAT_WIDTH])
        h_px = float(stats[cid, cv2.CC_STAT_HEIGHT])
        area_c = int(stats[cid, cv2.CC_STAT_AREA])
        if w_px < 15.0 or w_px > max_width_px or h_px < min_height_px:
            continue
        comp_mask_f = (labels == cid) & (m > 0)
        raw_area_f = int(comp_mask_f.sum())
        if raw_area_f < 60:
            continue
        mean_carb_f = float(carbon_prob[comp_mask_f].mean()) if carbon_prob is not None else None
        if mean_carb_f is not None and mean_carb_f < 0.50:
            continue
        mean_cant_f = float(cantilever_prob[comp_mask_f].mean()) if cantilever_prob is not None else None
        if mean_cant_f is not None:
            if mean_cant_f > 0.25 or (mean_carb_f is not None and mean_carb_f <= 2.0 * mean_cant_f):
                continue
        fragments.append({
            "cid": cid,
            "x0": x0,
            "x1": x0 + w_px,
            "y0": y0,
            "y1": y0 + h_px,
            "y_mid": y0 + 0.5 * h_px,
            "w_px": w_px,
            "h_px": h_px,
            "area_c": area_c,
            "raw_area": raw_area_f,
            "mask": comp_mask_f,
        })

    def _evaluate_candidate_mask(
        cand_mask: np.ndarray,
        cand_id_label: str,
        x0: float,
        y0: float,
        w_px: float,
        h_px: float,
        area_c: int,
        cid_int: int,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], float]:
        if w_px < min_width_px:
            rejection_reasons.append(f"{cand_id_label}:width_lt_{min_width_px:.0f}({w_px:.0f})")
            return None, None, -1e9
        if w_px > max_width_px:
            rejection_reasons.append(f"{cand_id_label}:width_gt_{max_width_px:.0f}({w_px:.0f})")
            return None, None, -1e9
        if h_px < min_height_px:
            rejection_reasons.append(f"{cand_id_label}:thin_tube_h_lt_{min_height_px:.0f}({h_px:.0f})")
            return None, None, -1e9
        if (w_px / max(1.0, h_px)) < min_aspect_ratio:
            rejection_reasons.append(f"{cand_id_label}:low_aspect({w_px/max(1.0,h_px):.1f})")
            return None, None, -1e9
        if area_c < 400:
            rejection_reasons.append(f"{cand_id_label}:area_lt_400({area_c})")
            return None, None, -1e9

        raw_area = int(cand_mask.sum())
        if raw_area < 250:
            rejection_reasons.append(f"{cand_id_label}:raw_area_lt_250({raw_area})")
            return None, None, -1e9

        mean_carb_p: Optional[float] = None
        mean_cant_p: Optional[float] = None
        if carbon_prob is not None:
            mean_carb_p = float(carbon_prob[cand_mask].mean())
            if mean_carb_p < 0.55:
                rejection_reasons.append(f"{cand_id_label}:low_carb_prob({mean_carb_p:.3f})")
                return None, None, -1e9
        if cantilever_prob is not None:
            mean_cant_p = float(cantilever_prob[cand_mask].mean())
            if mean_cant_p > 0.25 or (mean_carb_p is not None and mean_carb_p <= 2.0 * mean_cant_p):
                rejection_reasons.append(f"{cand_id_label}:cantilever_confusion({mean_cant_p:.3f})")
                return None, None, -1e9

        # Upper-edge & PCA longitudinal orientation
        edge_pts: List[Tuple[float, float]] = []
        for col in range(int(x0), int(x0 + w_px)):
            col_ys = np.flatnonzero(cand_mask[:, col])
            if col_ys.size > 0:
                edge_pts.append((float(col), float(col_ys[0])))

        center_x = x0 + (w_px * 0.5)
        if len(edge_pts) >= 8:
            pts_arr = np.asarray(edge_pts, dtype=np.float64)
            ys_only = pts_arr[:, 1]
            med_y = float(np.median(ys_only))
            mad_y = float(np.median(np.abs(ys_only - med_y)))
            inliers = pts_arr[np.abs(ys_only - med_y) <= max(4.0, 2.5 * mad_y)]
            if len(inliers) < 6:
                inliers = pts_arr
            mean_xy = inliers.mean(axis=0)
            centered = inliers - mean_xy
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            principal = eigvecs[:, int(np.argmax(eigvals))]
            if principal[0] < 0:
                principal = -principal
            slope = float(principal[1] / max(1e-6, principal[0]))
            slope = max(-0.25, min(0.25, slope))
            top_y = float(mean_xy[1] + slope * (center_x - mean_xy[0]))
        else:
            slope = 0.0
            top_y = float(np.median([p[1] for p in edge_pts])) if edge_pts else y0

        angle_deg = float(np.degrees(np.arctan(slope)))
        if abs(angle_deg) > max_angle_deg:
            rejection_reasons.append(f"{cand_id_label}:steep_angle({angle_deg:.1f})")
            return None, None, -1e9

        # Contact-point geometric consistency
        cp_dist: Optional[float] = None
        if cp_x is not None and cp_y is not None:
            if not (x0 - 25.0 <= cp_x <= x0 + w_px + 25.0):
                rejection_reasons.append(f"{cand_id_label}:cp_x_outside({cp_x:.1f} not in [{x0:.0f},{x0+w_px:.0f}])")
                return None, None, -1e9
            y_at_cp = top_y + slope * (cp_x - center_x)
            cp_dist = abs(cp_y - y_at_cp)
            if cp_dist > 35.0:
                rejection_reasons.append(f"{cand_id_label}:cp_y_far({cp_dist:.1f}px)")
                return None, None, -1e9

        # Temporal consistency with previous valid strip
        if prev_strip is not None and prev_strip.get("valid"):
            if abs(center_x - float(prev_strip["center_x"])) > 85.0 or abs(top_y - float(prev_strip["top_y"])) > 40.0:
                rejection_reasons.append(f"{cand_id_label}:temporal_jump")
                return None, None, -1e9

        # Multi-factor score (semantic confidence + CP proximity + area)
        prob_score = (mean_carb_p if mean_carb_p is not None else 0.85) * 100.0
        cp_score = max(0.0, 35.0 - (cp_dist if cp_dist is not None else 0.0)) * 2.0
        area_score = min(raw_area, 5000) / 100.0
        total_score = prob_score + cp_score + area_score

        geom = {
            "left_x": round(x0, 2),
            "right_x": round(x0 + w_px, 2),
            "center_x": round(center_x, 2),
            "width_px": round(w_px, 2),
            "top_y": round(top_y, 2),
            "bottom_y": round(y0 + h_px, 2),
            "slope": round(slope, 6),
            "angle_deg": round(angle_deg, 3),
            "area_px": int(raw_area),
            "selected_component_id": int(cid_int),
            "carbon_strip_mean_prob": round(mean_carb_p, 4) if mean_carb_p is not None else None,
            "cantilever_mean_prob": round(mean_cant_p, 4) if mean_cant_p is not None else None,
            "cp_to_component_dist_px": round(cp_dist, 2) if cp_dist is not None else None,
            "valid": True,
        }
        diag_out = {
            "selected_component_id": int(cid_int),
            "selected_component_area_px": int(raw_area),
            "carbon_strip_mean_prob": round(mean_carb_p, 4) if mean_carb_p is not None else None,
            "cantilever_mean_prob": round(mean_cant_p, 4) if mean_cant_p is not None else None,
            "cp_to_component_dist_px": round(cp_dist, 2) if cp_dist is not None else None,
            "validation_status": "VALID",
            "rejection_reason": None,
            "candidate_count": diag["candidate_count"],
            "selected_component_mask": cand_mask.astype(np.uint8),
        }
        return geom, diag_out, total_score

    for cid in range(1, num_labels):
        x0 = float(stats[cid, cv2.CC_STAT_LEFT])
        y0 = float(stats[cid, cv2.CC_STAT_TOP])
        w_px = float(stats[cid, cv2.CC_STAT_WIDTH])
        h_px = float(stats[cid, cv2.CC_STAT_HEIGHT])
        area_c = int(stats[cid, cv2.CC_STAT_AREA])
        comp_mask = (labels == cid) & (m > 0)
        geom, diag_out, total_score = _evaluate_candidate_mask(
            comp_mask, f"c{cid}", x0, y0, w_px, h_px, area_c, cid
        )
        if geom is not None and total_score > best_score:
            best_score = total_score
            best_geom = geom
            best_diag = diag_out

    # Collinear multi-fragment grouping:
    # If a mast or bridge splits the true carbon strip into >=2 collinear fragments
    # (gap > 9 px), expand from the best seed fragment to reconstruct the full strip
    # while strictly rejecting thin cantilever tubes (h < 7) and spans > 340 px.
    if fragments:
        seed_frag = None
        if best_geom is not None:
            seed_cid = int(best_geom["selected_component_id"])
            seed_frag = next((f for f in fragments if f["cid"] == seed_cid), None)
        elif cp_x is not None and cp_y is not None:
            near_cp = [
                f for f in fragments
                if (f["x0"] - 45.0 <= cp_x <= f["x1"] + 45.0) and abs(f["y_mid"] - cp_y) <= 35.0
            ]
            if near_cp:
                seed_frag = max(near_cp, key=lambda f: f["raw_area"])
        if seed_frag is None and prev_strip is not None and prev_strip.get("valid"):
            py = float(prev_strip["top_y"])
            px0 = float(prev_strip["left_x"])
            px1 = float(prev_strip["right_x"])
            in_band = [
                f for f in fragments
                if abs(f["y0"] - py) <= 25.0 and f["x1"] >= px0 - 30.0 and f["x0"] <= px1 + 30.0
            ]
            if in_band:
                seed_frag = max(in_band, key=lambda f: f["raw_area"])

        if seed_frag is not None:
            group = [seed_frag]
            g_x0, g_x1 = seed_frag["x0"], seed_frag["x1"]
            g_y_mid = seed_frag["y_mid"]
            changed = True
            while changed:
                changed = False
                for frag in fragments:
                    if any(g["cid"] == frag["cid"] for g in group):
                        continue
                    if abs(frag["y_mid"] - g_y_mid) > 14.0:
                        continue
                    h_gap = max(0.0, max(frag["x0"] - g_x1, g_x0 - frag["x1"]))
                    if h_gap > 65.0:
                        continue
                    new_x0 = min(g_x0, frag["x0"])
                    new_x1 = max(g_x1, frag["x1"])
                    if (new_x1 - new_x0) > min(max_width_px, 340.0):
                        continue
                    group.append(frag)
                    g_x0, g_x1 = new_x0, new_x1
                    g_y_mid = float(np.mean([g["y_mid"] for g in group]))
                    changed = True

            if len(group) > 1:
                merged_mask = np.zeros_like(m, dtype=bool)
                for g in group:
                    merged_mask |= g["mask"]
                ys_m, xs_m = np.nonzero(merged_mask)
                if xs_m.size > 0:
                    mx0 = float(xs_m.min())
                    mx1 = float(xs_m.max() + 1)
                    my0 = float(ys_m.min())
                    my1 = float(ys_m.max() + 1)
                    mw = mx1 - mx0
                    mh = my1 - my0
                    m_area = int(sum(g["area_c"] for g in group))
                    m_geom, m_diag, m_score = _evaluate_candidate_mask(
                        merged_mask,
                        "merged(" + "+".join(str(g["cid"]) for g in group) + ")",
                        mx0, my0, mw, mh, m_area, int(group[0]["cid"]),
                    )
                    if m_geom is not None and (best_geom is None or mw > float(best_geom["width_px"]) + 10.0):
                        m_geom["grouped_fragment_ids"] = [int(g["cid"]) for g in group]
                        m_diag["grouped_fragment_ids"] = [int(g["cid"]) for g in group]
                        best_geom = m_geom
                        best_diag = m_diag
                        best_score = m_score

    if best_geom is None or best_diag is None:
        diag["rejection_reason"] = ";".join(rejection_reasons[:4]) if rejection_reasons else "NO_VALID_CANDIDATE"
        return None, diag
    return best_geom, best_diag


def extract_carbon_strip_geometry(
    carbon_mask: Optional[np.ndarray],
    min_width_px: float = 80.0,
) -> Optional[Dict[str, Any]]:
    """Backward-compatible wrapper returning only the validated strip geometry dict (or None)."""
    geom, _ = extract_carbon_strip_geometry_with_diagnostics(carbon_mask, min_width_px=min_width_px)
    return geom


def build_ruler_geometry(strip_geom: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Builds the 1000 mm carbon-strip reference ruler geometry anchored to `strip_geom`
    along its PCA-fitted longitudinal axis (`slope`).
    Labels: -500, -300, -200, 0, +200, +300, +500 mm.
    """
    if not strip_geom or not strip_geom.get("valid"):
        return None
    cx = float(strip_geom["center_x"])
    top_y = float(strip_geom["top_y"])
    slope = float(strip_geom.get("slope", 0.0))
    width_px = max(1.0, float(strip_geom["width_px"]))
    half_w = width_px * 0.5
    half_mm = settings.stagger_half_range_mm  # 500.0 mm (total 1000 mm)
    px_per_mm = half_w / max(1.0, half_mm)

    ticks_mm = [-500, -300, -200, 0, 200, 300, 500]
    ticks = []
    for mm in ticks_mm:
        tx = cx + (mm * px_per_mm)
        ty = top_y + slope * (tx - cx)
        ticks.append(
            {
                "mm": mm,
                "label": f"{mm:+d}" if mm != 0 else "0",
                "x_px": round(tx, 2),
                "y_px": round(ty, 2),
            }
        )
    return {
        "center_x": round(cx, 2),
        "top_y": round(top_y, 2),
        "slope": round(slope, 6),
        "angle_deg": round(float(strip_geom.get("angle_deg", 0.0)), 3),
        "width_px": round(width_px, 2),
        "left_x": round(cx - half_w, 2),
        "right_x": round(cx + half_w, 2),
        "px_per_mm": round(px_per_mm, 5),
        "reference_span_mm": settings.carbon_strip_length_mm,
        "ticks": ticks,
    }


class StaggerCalibrator:
    """Preserves exact `stagger_calculator.py` formula, mast-side sign rule, and zones."""

    def __init__(self) -> None:
        self._scale: Optional[float] = None

    def compute(
        self,
        contact_x: float,
        strip_geom: Dict[str, Any],
        mast_side: str = "LEFT",
    ) -> Dict[str, Any]:
        side = (mast_side or settings.stagger_default_mast_side).upper()
        if side not in ("LEFT", "RIGHT"):
            side = "LEFT"

        width_px = max(1.0, float(strip_geom["width_px"]))
        raw_scale = settings.carbon_strip_length_mm / width_px
        raw_scale = max(settings.calibration_min_mm_per_px, min(settings.calibration_max_mm_per_px, raw_scale))
        if self._scale is None:
            self._scale = raw_scale
        else:
            a = settings.calibration_scale_smoothing_alpha
            self._scale = (a * raw_scale) + ((1.0 - a) * self._scale)

        offset_px = float(contact_x) - float(strip_geom["center_x"])
        offset_mm = offset_px * self._scale
        magnitude_mm = abs(offset_mm)
        sign_factor = 1 if side == "LEFT" else -1
        signed_mm = sign_factor * offset_mm

        if magnitude_mm < settings.stagger_center_deadband_mm:
            direction = "CENTERED"
        elif signed_mm < 0:
            direction = "TOWARD_MAST"
        else:
            direction = "AWAY_FROM_MAST"

        if magnitude_mm <= settings.stagger_normal_limit_mm:
            safety_state = "NORMAL"
            zone_pct = (magnitude_mm / max(1.0, settings.stagger_normal_limit_mm)) * 40.0
        elif magnitude_mm <= settings.stagger_near_abnormal_limit_mm:
            safety_state = "NEAR_ABNORMAL"
            zone_pct = 40.0 + (
                (magnitude_mm - settings.stagger_normal_limit_mm)
                / max(1.0, settings.stagger_near_abnormal_limit_mm - settings.stagger_normal_limit_mm)
            ) * 20.0
        else:
            safety_state = "ABNORMAL"
            zone_pct = 60.0 + (
                (magnitude_mm - settings.stagger_near_abnormal_limit_mm)
                / max(1.0, settings.stagger_half_range_mm - settings.stagger_near_abnormal_limit_mm)
            ) * 40.0

        return {
            "offset_px": round(offset_px, 2),
            "mm_per_px_x": round(self._scale, 4),
            "offset_mm": round(offset_mm, 2),
            "magnitude_mm": round(magnitude_mm, 2),
            "sign_factor": sign_factor,
            "stagger_mm": round(signed_mm, 2),
            "direction": direction,
            "mast_side": side,
            "zone_pct": round(zone_pct, 1),
            "safety_state": safety_state,
        }


class HeightCalibrator:
    """
    Preserves exact `height_calculator.py` v2 relative-datum formula:
        height_mm = reference_height_mm + (reference_row_y - strip_top_y) * mm_per_px_y

    Physical limitation:
    The camera is roof-mounted, the rail is not visible, and surveyed track
    elevation/chainage is unavailable. Horizontal 1000 mm carbon-strip scale
    is NOT a valid absolute vertical rail-level calibration; therefore this
    module reports relative height change about the learned opening-frame datum.
    """

    PHYSICAL_LIMITATION = (
        "Relative estimate only: roof-mounted camera, rail not visible, and surveyed "
        "track elevation/chainage unavailable. Not an absolute height above rail level."
    )

    def __init__(self) -> None:
        self._learn: List[float] = []
        self._reference_row_y: Optional[float] = None
        self._smoothed_height_mm: Optional[float] = None

    def compute(
        self,
        strip_geom: Dict[str, Any],
        mm_per_px_x: Optional[float],
    ) -> Dict[str, Any]:
        strip_row = float(strip_geom["top_y"])
        if self._reference_row_y is None:
            self._learn.append(strip_row)
            if len(self._learn) < settings.height_reference_learn_frames:
                return {
                    "height_mm": None,
                    "relative_change_mm": None,
                    "reference_row_y": None,
                    "pixel_delta": 0.0,
                    "mm_per_px_y": 0.0,
                    "method": "LEARNING_REFERENCE_ROW",
                    "valid": False,
                    "is_relative_only": True,
                    "physical_limitation": self.PHYSICAL_LIMITATION,
                }
            self._reference_row_y = float(np.median(self._learn))

        mm_per_px_y = float(mm_per_px_x) if mm_per_px_x and mm_per_px_x > 0 else 0.0
        if mm_per_px_y <= 0.0:
            return {
                "height_mm": None,
                "relative_change_mm": None,
                "reference_row_y": round(self._reference_row_y, 2),
                "pixel_delta": 0.0,
                "mm_per_px_y": 0.0,
                "method": "NO_VERTICAL_SCALE",
                "valid": False,
                "is_relative_only": True,
                "physical_limitation": self.PHYSICAL_LIMITATION,
            }

        delta_px = self._reference_row_y - strip_row
        raw_height = settings.height_reference_mm + (delta_px * mm_per_px_y)
        if self._smoothed_height_mm is None:
            self._smoothed_height_mm = raw_height
        else:
            a = settings.height_smoothing_alpha
            self._smoothed_height_mm = (a * raw_height) + ((1.0 - a) * self._smoothed_height_mm)

        rel_mm = self._smoothed_height_mm - settings.height_reference_mm
        return {
            "height_mm": round(float(self._smoothed_height_mm), 2),
            "relative_change_mm": round(float(rel_mm), 2),
            "reference_row_y": round(float(self._reference_row_y), 2),
            "pixel_delta": round(float(delta_px), 2),
            "mm_per_px_y": round(float(mm_per_px_y), 4),
            "method": "STRIP_ROW_VS_LEARNED_DATUM_RELATIVE",
            "valid": True,
            "is_relative_only": True,
            "physical_limitation": self.PHYSICAL_LIMITATION,
        }
