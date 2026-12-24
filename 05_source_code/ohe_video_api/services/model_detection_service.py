"""Phase 1: Single authoritative stateless model-first detection service.

Owns all raw model output decoding and candidate extraction for:
  1. Carbon-strip geometry (from Head A segmentation class `carbon_strip`)
  2. Contact-point coordinates (from Head C heatmap logits)

Strictly stateless per-frame: NO tracking, NO temporal smoothing, NO obstacle holding,
NO stagger/height calculation, and NO visualization overlay rendering.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import settings


def load_active_class_mapping() -> Dict[str, int]:
    """Reads verified active class IDs from model_class_mapping.json and active config."""
    mapping_path = settings.class_mapping_path
    class_ids: Dict[str, int] = {
        "bridge_structure": settings.bridge_class_id,
        "cantilever_assembly": settings.cantilever_class_id,
        "carbon_strip": settings.carbon_strip_class_id,
        "contact_wire": settings.contact_wire_class_id,
        "ohe_insulator": settings.insulator_class_id,
        "ohe_mast": settings.mast_class_id,
        "ohe_portal_gantry": settings.portal_gantry_class_id,
    }
    if mapping_path.is_file():
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        # torchvision_id_to_name matches 1..15 in the 17-channel Head A model (0=background, 16=pantograph_body)
        tv_map = data.get("torchvision_id_to_name", {})
        name_to_id = {v: int(k) for k, v in tv_map.items()}
        for name in list(class_ids.keys()):
            if name in name_to_id:
                class_ids[name] = name_to_id[name]
    return class_ids


def softmax_channels_2d(logits: np.ndarray, class_ids: Tuple[int, ...]) -> Dict[int, np.ndarray]:
    """Computes exact 2D softmax probabilities over channels for selected class IDs."""
    max_l = np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(np.clip(logits - max_l, -40.0, 20.0))
    denom = np.sum(exp_l, axis=0) + 1e-8
    return {cid: (exp_l[cid] / denom).astype(np.float32) for cid in class_ids}


def unletterbox_prob(prob_model: np.ndarray, tfm: Any) -> np.ndarray:
    """Restores a model-space probability map to original (orig_height, orig_width)."""
    if tfm is None or (tfm.orig_height, tfm.orig_width) == (tfm.target_height, tfm.target_width):
        return prob_model
    crop_w = int(round(tfm.orig_width * tfm.scale))
    crop_h = int(round(tfm.orig_height * tfm.scale))
    cropped = prob_model[tfm.pad_y : tfm.pad_y + crop_h, tfm.pad_x : tfm.pad_x + crop_w]
    return cv2.resize(cropped, (tfm.orig_width, tfm.orig_height), interpolation=cv2.INTER_LINEAR)


def unletterbox_mask(mask_model: np.ndarray, tfm: Any) -> np.ndarray:
    """Restores a model-space binary/class mask to original (orig_height, orig_width) via nearest-neighbor."""
    if tfm is None or (tfm.orig_height, tfm.orig_width) == (tfm.target_height, tfm.target_width):
        return mask_model
    crop_w = int(round(tfm.orig_width * tfm.scale))
    crop_h = int(round(tfm.orig_height * tfm.scale))
    cropped = mask_model[tfm.pad_y : tfm.pad_y + crop_h, tfm.pad_x : tfm.pad_x + crop_w]
    return cv2.resize(cropped, (tfm.orig_width, tfm.orig_height), interpolation=cv2.INTER_NEAREST)


@dataclass
class DetectionThresholds:
    cp_conf_threshold: float = settings.cp_confidence_threshold
    cp_min_dist_px: int = settings.cp_min_dist_px
    strip_min_width_px: float = 80.0
    strip_max_width_px: float = 360.0
    strip_min_height_px: float = 7.0
    strip_min_aspect_ratio: float = 4.0
    strip_max_angle_deg: float = 12.0
    strip_min_area_px: int = 250
    strip_min_prob: float = 0.55
    cantilever_max_prob: float = 0.25


class ModelDetectionService:
    """
    Single authoritative Phase 1 detector converting raw model outputs into
    640x480 carbon-strip geometry and Head C contact-point detections.
    """

    def __init__(self, thresholds: Optional[DetectionThresholds] = None) -> None:
        self.thresholds = thresholds or DetectionThresholds()
        self.class_ids = load_active_class_mapping()
        k = 2 * self.thresholds.cp_min_dist_px + 1
        self._cp_nms_kernel = np.ones((k, k), dtype=np.uint8)
        self._strip_close_kernel = np.ones((3, 9), dtype=np.uint8)

    def _extract_head_c_contact_point(
        self,
        cp_prob_map: Optional[np.ndarray],
        tfm: Any,
        strip_geom: Optional[Dict[str, Any]] = None,
        wire_mask_m: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if cp_prob_map is None or cp_prob_map.size == 0:
            return {
                "valid": False,
                "x": None,
                "y": None,
                "confidence": 0.0,
                "peak_confidence": 0.0,
                "heatmap_stats": {"min": 0.0, "mean": 0.0, "p99": 0.0, "max": 0.0},
                "raw_peak_model_xy": None,
                "quality": "INVALID",
                "rejection_reason": "HEAD_C_HEATMAP_EMPTY",
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        stats = {
            "min": round(float(cp_prob_map.min()), 5),
            "mean": round(float(cp_prob_map.mean()), 5),
            "p99": round(float(np.percentile(cp_prob_map, 99.0)), 5),
            "max": round(float(cp_prob_map.max()), 5),
        }
        max_conf = float(stats["max"])
        if not math.isfinite(max_conf) or max_conf < self.thresholds.cp_conf_threshold:
            return {
                "valid": False,
                "x": None,
                "y": None,
                "confidence": round(max_conf, 4) if math.isfinite(max_conf) else 0.0,
                "peak_confidence": round(max_conf, 4) if math.isfinite(max_conf) else 0.0,
                "heatmap_stats": stats,
                "raw_peak_model_xy": None,
                "quality": "INVALID",
                "rejection_reason": f"head_c_below_threshold({max_conf:.3f}<{self.thresholds.cp_conf_threshold:.2f})",
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        dilated = cv2.dilate(cp_prob_map, self._cp_nms_kernel)
        peaks_mask = (cp_prob_map == dilated) & (cp_prob_map >= self.thresholds.cp_conf_threshold)
        ys, xs = np.where(peaks_mask)
        if ys.size == 0:
            py, px = np.unravel_index(int(np.argmax(cp_prob_map)), cp_prob_map.shape)
            conf = float(cp_prob_map[py, px])
        else:
            probs_at_peaks = cp_prob_map[ys, xs]
            best_idx = int(np.argmax(probs_at_peaks))
            px, py = int(xs[best_idx]), int(ys[best_idx])
            conf = float(probs_at_peaks[best_idx])

        h_m, w_m = cp_prob_map.shape[:2]
        y0, y1 = max(0, py - 1), min(h_m, py + 2)
        x0, x1 = max(0, px - 1), min(w_m, px + 2)
        patch = np.maximum(0.0, cp_prob_map[y0:y1, x0:x1].astype(np.float64) - (self.thresholds.cp_conf_threshold * 0.5))
        w_sum = float(patch.sum())
        if w_sum > 1e-8:
            gy, gx = np.mgrid[y0:y1, x0:x1]
            sub_x = float(np.clip((gx * patch).sum() / w_sum, px - 0.5, px + 0.5))
            sub_y = float(np.clip((gy * patch).sum() / w_sum, py - 0.5, py + 0.5))
        else:
            sub_x, sub_y = float(px), float(py)

        x_orig, y_orig = tfm.map_point_to_original(sub_x, sub_y) if tfm is not None else (sub_x, sub_y)
        if not (math.isfinite(x_orig) and math.isfinite(y_orig) and math.isfinite(conf)):
            return {
                "valid": False,
                "x": None,
                "y": None,
                "confidence": 0.0,
                "peak_confidence": round(max_conf, 4),
                "heatmap_stats": stats,
                "raw_peak_model_xy": None,
                "quality": "INVALID",
                "rejection_reason": "non_finite_coordinates",
                "contact_wire_near_cp": False,
                "wire_candidate_count": 0,
                "selected_wire_id": None,
            }

        cx = round(float(x_orig), 2)
        cy = round(float(y_orig), 2)
        conf_r = round(conf, 4)

        contact_wire_near_cp = True
        wire_candidate_count = 0
        if wire_mask_m is not None and int(np.sum(wire_mask_m > 0)) > 0:
            r_m = 20
            wy0, wy1 = max(0, py - r_m), min(h_m, py + r_m + 1)
            wx0, wx1 = max(0, px - r_m), min(w_m, px + r_m + 1)
            contact_wire_near_cp = bool(np.any(wire_mask_m[wy0:wy1, wx0:wx1] > 0))
            band = (wire_mask_m[max(0, py - 45) : min(h_m, py + 5), max(0, px - 60) : min(w_m, px + 60)] > 0).astype(np.uint8)
            n_w, _, w_stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
            wire_candidate_count = sum(1 for c in range(1, n_w) if int(w_stats[c, cv2.CC_STAT_AREA]) >= 20)

        # Optional spatial plausibility validation using carbon-strip geometry (never alters/replaces Head C)
        if strip_geom is not None and strip_geom.get("valid"):
            lx = float(strip_geom["left_x"]) - 35.0
            rx = float(strip_geom["right_x"]) + 35.0
            scx = float(strip_geom["center_x"])
            slope = float(strip_geom.get("slope", 0.0))
            y_on_strip = float(strip_geom["top_y"]) + slope * (cx - scx)
            if not (lx <= cx <= rx) or abs(cy - y_on_strip) > 45.0:
                return {
                    "valid": False,
                    "x": cx,
                    "y": cy,
                    "confidence": conf_r,
                    "peak_confidence": round(max_conf, 4),
                    "heatmap_stats": stats,
                    "raw_peak_model_xy": (round(sub_x, 2), round(sub_y, 2)),
                    "quality": "INVALID",
                    "rejection_reason": "outside_carbon_strip_plausibility_band",
                    "contact_wire_near_cp": contact_wire_near_cp,
                    "wire_candidate_count": wire_candidate_count,
                    "selected_wire_id": int(round(cx / 20.0)),
                }

        return {
            "valid": True,
            "x": cx,
            "y": cy,
            "confidence": conf_r,
            "peak_confidence": round(max_conf, 4),
            "heatmap_stats": stats,
            "raw_peak_model_xy": (round(sub_x, 2), round(sub_y, 2)),
            "quality": "STRONG" if conf_r >= 0.65 else "MODERATE",
            "rejection_reason": None,
            "contact_wire_near_cp": contact_wire_near_cp,
            "wire_candidate_count": wire_candidate_count,
            "selected_wire_id": int(round(cx / 20.0)),
        }

    def _extract_carbon_strip(
        self,
        carbon_mask_orig: Optional[np.ndarray],
        carbon_prob_orig: Optional[np.ndarray],
        cantilever_prob_orig: Optional[np.ndarray],
        cp_hint: Optional[Tuple[Optional[float], Optional[float]]],
    ) -> Dict[str, Any]:
        if carbon_mask_orig is None or not np.any(carbon_mask_orig):
            h_f, w_f = (480, 640) if carbon_mask_orig is None else carbon_mask_orig.shape[:2]
            return {
                "valid": False,
                "mask": np.zeros((h_f, w_f), dtype=np.uint8),
                "raw_pixels": 0,
                "component_count": 0,
                "geometry": None,
                "endpoints": None,
                "centerline": None,
                "orientation": None,
                "width_px": None,
                "height_px": None,
                "bbox": None,
                "confidence": 0.0,
                "quality": "INVALID",
                "rejection_reason": "CARBON_STRIP_MASK_EMPTY",
            }

        m = (carbon_mask_orig > 0).astype(np.uint8)
        raw_total_px = int(m.sum())
        m_closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._strip_close_kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_closed, connectivity=8)
        cand_count = max(0, num_labels - 1)

        cp_x = cp_hint[0] if (cp_hint and cp_hint[0] is not None) else None
        cp_y = cp_hint[1] if (cp_hint and cp_hint[1] is not None) else None
        th = self.thresholds
        rejection_reasons: List[str] = []

        fragments: List[Dict[str, Any]] = []
        for cid in range(1, num_labels):
            x0 = float(stats[cid, cv2.CC_STAT_LEFT])
            y0 = float(stats[cid, cv2.CC_STAT_TOP])
            w_px = float(stats[cid, cv2.CC_STAT_WIDTH])
            h_px = float(stats[cid, cv2.CC_STAT_HEIGHT])
            area_c = int(stats[cid, cv2.CC_STAT_AREA])
            if w_px < 15.0 or w_px > th.strip_max_width_px or h_px < th.strip_min_height_px:
                continue
            comp_mask_f = (labels == cid) & (m > 0)
            raw_area_f = int(comp_mask_f.sum())
            if raw_area_f < 60:
                continue
            mean_carb_f = float(carbon_prob_orig[comp_mask_f].mean()) if carbon_prob_orig is not None else None
            if mean_carb_f is not None and mean_carb_f < 0.50:
                continue
            mean_cant_f = float(cantilever_prob_orig[comp_mask_f].mean()) if cantilever_prob_orig is not None else None
            if mean_cant_f is not None:
                if mean_cant_f > th.cantilever_max_prob or (mean_carb_f is not None and mean_carb_f <= 2.0 * mean_cant_f):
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

        def _eval_mask(
            cand_mask: np.ndarray,
            label_s: str,
            x0: float,
            y0: float,
            w_px: float,
            h_px: float,
            area_c: int,
            cid_int: int,
        ) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray], float]:
            if w_px < th.strip_min_width_px:
                rejection_reasons.append(f"{label_s}:width_lt_{th.strip_min_width_px:.0f}({w_px:.0f})")
                return None, None, -1e9
            if w_px > th.strip_max_width_px:
                rejection_reasons.append(f"{label_s}:width_gt_{th.strip_max_width_px:.0f}({w_px:.0f})")
                return None, None, -1e9
            if h_px < th.strip_min_height_px:
                rejection_reasons.append(f"{label_s}:thin_tube_h_lt_{th.strip_min_height_px:.0f}({h_px:.0f})")
                return None, None, -1e9
            if (w_px / max(1.0, h_px)) < th.strip_min_aspect_ratio:
                rejection_reasons.append(f"{label_s}:low_aspect({w_px/max(1.0,h_px):.1f})")
                return None, None, -1e9
            if area_c < 400:
                rejection_reasons.append(f"{label_s}:area_lt_400({area_c})")
                return None, None, -1e9

            raw_area = int(cand_mask.sum())
            if raw_area < th.strip_min_area_px:
                rejection_reasons.append(f"{label_s}:raw_area_lt_{th.strip_min_area_px}({raw_area})")
                return None, None, -1e9

            mean_carb_p: Optional[float] = None
            mean_cant_p: Optional[float] = None
            if carbon_prob_orig is not None:
                mean_carb_p = float(carbon_prob_orig[cand_mask].mean())
                if mean_carb_p < th.strip_min_prob:
                    rejection_reasons.append(f"{label_s}:low_carb_prob({mean_carb_p:.3f})")
                    return None, None, -1e9
            if cantilever_prob_orig is not None:
                mean_cant_p = float(cantilever_prob_orig[cand_mask].mean())
                if mean_cant_p > th.cantilever_max_prob or (mean_carb_p is not None and mean_carb_p <= 2.0 * mean_cant_p):
                    rejection_reasons.append(f"{label_s}:cantilever_confusion({mean_cant_p:.3f})")
                    return None, None, -1e9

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
            if abs(angle_deg) > th.strip_max_angle_deg:
                rejection_reasons.append(f"{label_s}:steep_angle({angle_deg:.1f})")
                return None, None, -1e9

            cp_dist: Optional[float] = None
            if cp_x is not None and cp_y is not None:
                if not (x0 - 25.0 <= cp_x <= x0 + w_px + 25.0):
                    rejection_reasons.append(f"{label_s}:cp_x_outside")
                    return None, None, -1e9
                y_at_cp = top_y + slope * (cp_x - center_x)
                cp_dist = abs(cp_y - y_at_cp)
                if cp_dist > 35.0:
                    rejection_reasons.append(f"{label_s}:cp_y_far({cp_dist:.1f}px)")
                    return None, None, -1e9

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
            return geom, cand_mask.astype(np.uint8), total_score

        best_score = -1e9
        best_geom: Optional[Dict[str, Any]] = None
        best_mask: Optional[np.ndarray] = None

        for cid in range(1, num_labels):
            x0 = float(stats[cid, cv2.CC_STAT_LEFT])
            y0 = float(stats[cid, cv2.CC_STAT_TOP])
            w_px = float(stats[cid, cv2.CC_STAT_WIDTH])
            h_px = float(stats[cid, cv2.CC_STAT_HEIGHT])
            area_c = int(stats[cid, cv2.CC_STAT_AREA])
            comp_mask = (labels == cid) & (m > 0)
            geom, sel_m, sc = _eval_mask(comp_mask, f"c{cid}", x0, y0, w_px, h_px, area_c, cid)
            if geom is not None and sc > best_score:
                best_score = sc
                best_geom = geom
                best_mask = sel_m

        # Same-frame collinear fragment grouping (never bridges unrelated thin tubes or >340 px spans)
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

            if seed_frag is not None:
                group = [seed_frag]
                gx0, gx1 = seed_frag["x0"], seed_frag["x1"]
                gym = seed_frag["y_mid"]
                changed = True
                while changed:
                    changed = False
                    for frag in fragments:
                        if any(g["cid"] == frag["cid"] for g in group):
                            continue
                        if abs(frag["y_mid"] - gym) > 14.0:
                            continue
                        if max(0.0, max(frag["x0"] - gx1, gx0 - frag["x1"])) > 65.0:
                            continue
                        nx0, nx1 = min(gx0, frag["x0"]), max(gx1, frag["x1"])
                        if (nx1 - nx0) > min(th.strip_max_width_px, 340.0):
                            continue
                        group.append(frag)
                        gx0, gx1 = nx0, nx1
                        gym = float(np.mean([g["y_mid"] for g in group]))
                        changed = True

                if len(group) > 1:
                    merged = np.zeros_like(m, dtype=bool)
                    for g in group:
                        merged |= g["mask"]
                    ys_m, xs_m = np.nonzero(merged)
                    if xs_m.size > 0:
                        mx0, mx1 = float(xs_m.min()), float(xs_m.max() + 1)
                        my0, my1 = float(ys_m.min()), float(ys_m.max() + 1)
                        m_geom, m_mask, _ = _eval_mask(
                            merged,
                            "merged",
                            mx0,
                            my0,
                            mx1 - mx0,
                            my1 - my0,
                            int(sum(g["area_c"] for g in group)),
                            int(group[0]["cid"]),
                        )
                        if m_geom is not None and (best_geom is None or (mx1 - mx0) > float(best_geom["width_px"]) + 10.0):
                            m_geom["grouped_fragment_ids"] = [int(g["cid"]) for g in group]
                            best_geom = m_geom
                            best_mask = m_mask

        if best_geom is None or best_mask is None:
            return {
                "valid": False,
                "mask": np.zeros_like(m),
                "raw_pixels": raw_total_px,
                "component_count": cand_count,
                "geometry": None,
                "endpoints": None,
                "centerline": None,
                "orientation": None,
                "width_px": None,
                "height_px": None,
                "bbox": None,
                "confidence": round(float(carbon_prob_orig.max()), 4) if carbon_prob_orig is not None else 0.0,
                "quality": "INVALID",
                "rejection_reason": ";".join(rejection_reasons[:4]) if rejection_reasons else "NO_VALID_CANDIDATE",
            }

        lx = float(best_geom["left_x"])
        rx = float(best_geom["right_x"])
        cx = float(best_geom["center_x"])
        ty = float(best_geom["top_y"])
        by = float(best_geom["bottom_y"])
        slope = float(best_geom["slope"])
        w_px = float(best_geom["width_px"])
        h_px = max(1.0, by - ty)
        conf = best_geom.get("carbon_strip_mean_prob")
        if conf is None:
            conf = 0.85
        return {
            "valid": True,
            "mask": best_mask,
            "raw_pixels": raw_total_px,
            "component_count": cand_count,
            "geometry": best_geom,
            "endpoints": (
                (round(lx, 2), round(ty + slope * (lx - cx), 2)),
                (round(rx, 2), round(ty + slope * (rx - cx), 2)),
            ),
            "centerline": {"center_x": cx, "top_y": ty, "slope": slope},
            "orientation": float(best_geom["angle_deg"]),
            "width_px": w_px,
            "height_px": round(h_px, 2),
            "bbox": (lx, ty, rx, by),
            "confidence": round(float(conf), 4),
            "quality": "STRONG" if (w_px >= 180.0 and float(conf) >= 0.70) else "MODERATE",
            "rejection_reason": None,
        }

    def detect_frame(
        self,
        seg_i: np.ndarray,
        cp_prob_map: np.ndarray,
        tfm: Any,
        model_name: str,
        runtime: str,
        model_variant: str,
        seg_logits_i: Optional[np.ndarray] = None,
        inference_time_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """Executes single-frame authoritative extraction of carbon strip and Head C contact point."""
        c_ids = self.class_ids
        carbon_m = (seg_i == c_ids["carbon_strip"]).astype(np.uint8)
        carbon_orig = unletterbox_mask(carbon_m, tfm)
        has_raw_strip = bool(np.any(carbon_orig))

        p_carb_orig = p_cant_orig = None
        if has_raw_strip and seg_logits_i is not None:
            pdict = softmax_channels_2d(seg_logits_i, (c_ids["cantilever_assembly"], c_ids["carbon_strip"]))
            p_carb_orig = unletterbox_prob(pdict[c_ids["carbon_strip"]], tfm)
            p_cant_orig = unletterbox_prob(pdict[c_ids["cantilever_assembly"]], tfm)

        wire_m = (seg_i == c_ids["contact_wire"]).astype(np.uint8)
        cp_hint = self._extract_head_c_contact_point(cp_prob_map, tfm=tfm, strip_geom=None, wire_mask_m=wire_m)
        strip_res = self._extract_carbon_strip(
            carbon_orig,
            p_carb_orig,
            p_cant_orig,
            cp_hint=(cp_hint.get("x"), cp_hint.get("y")),
        )
        cp_res = self._extract_head_c_contact_point(
            cp_prob_map,
            tfm=tfm,
            strip_geom=strip_res.get("geometry"),
            wire_mask_m=wire_m,
        )

        # Preserve unrendered background segmentation masks in original resolution for Phase 2 obstacle context
        bridge_m = (seg_i == c_ids["bridge_structure"]).astype(np.uint8)
        bridge_frac = float(np.mean(bridge_m > 0))
        bridge_orig = unletterbox_mask(bridge_m, tfm) if np.any(bridge_m) else None

        ohe_mast_m = (seg_i == c_ids["ohe_mast"]).astype(np.uint8)
        ohe_mast_orig = unletterbox_mask(ohe_mast_m, tfm) if np.any(ohe_mast_m) else None

        portal_gantry_m = (seg_i == c_ids["ohe_portal_gantry"]).astype(np.uint8)
        portal_gantry_orig = unletterbox_mask(portal_gantry_m, tfm) if np.any(portal_gantry_m) else None

        wire_orig = unletterbox_mask(wire_m, tfm) if np.any(wire_m) else None

        mast_m = (
            (seg_i == c_ids["ohe_mast"])
            | (seg_i == c_ids["cantilever_assembly"])
            | (seg_i == c_ids["ohe_portal_gantry"])
            | (seg_i == c_ids["ohe_insulator"])
        ).astype(np.uint8)
        mast_px = int(np.sum(mast_m > 0))
        mast_detected = mast_px >= 60
        mast_orig = unletterbox_mask(mast_m, tfm) if mast_px > 0 else None
        mast_side: Optional[str] = None
        if mast_detected:
            _, m_xs = np.where(mast_m > 0)
            mast_cx_m = float(np.mean(m_xs))
            mast_cx_orig, _ = tfm.map_point_to_original(mast_cx_m, 0.0) if tfm is not None else (mast_cx_m, 0.0)
            ref_cx = strip_res["geometry"]["center_x"] if strip_res["geometry"] else (tfm.orig_width * 0.5 if tfm else 320.0)
            mast_side = "LEFT" if mast_cx_orig < ref_cx else "RIGHT"

        if not has_raw_strip:
            inf_diag_code = "CARBON_STRIP_MASK_EMPTY"
        elif not strip_res["valid"]:
            rej_str = strip_res.get("rejection_reason") or ""
            inf_diag_code = "MASK_REJECTED" if ("low_carb_prob" in rej_str or "cantilever" in rej_str) else "GEOMETRY_INVALID"
        else:
            inf_diag_code = "MODEL_INFERENCE_OK"

        # Structured strip & CP candidate payloads (immutable Phase 1 detections)
        strip_candidate = {
            "candidate_valid": strip_res["valid"],
            "raw_probability_statistics": (
                {
                    "min": round(float(p_carb_orig.min()), 5),
                    "mean": round(float(p_carb_orig.mean()), 5),
                    "p99": round(float(np.percentile(p_carb_orig, 99.0)), 5),
                    "max": round(float(p_carb_orig.max()), 5),
                }
                if p_carb_orig is not None
                else {"min": 0.0, "mean": 0.0, "p99": 0.0, "max": 0.0}
            ),
            "raw_mask_pixels": strip_res["raw_pixels"],
            "component_count": strip_res["component_count"],
            "candidate_mask": strip_res["mask"] if strip_res["valid"] else None,
            "candidate_bbox": strip_res["bbox"],
            "candidate_width_px": strip_res["width_px"],
            "candidate_height_px": strip_res["height_px"],
            "candidate_centerline": strip_res["centerline"],
            "candidate_endpoints": strip_res["endpoints"],
            "candidate_confidence": strip_res["confidence"],
            "candidate_quality": strip_res["quality"],
            "rejection_reason": strip_res["rejection_reason"],
            "geometry": strip_res["geometry"],
        }
        cp_candidate = {
            "candidate_valid": cp_res["valid"],
            "candidate_x": cp_res["x"],
            "candidate_y": cp_res["y"],
            "candidate_confidence": cp_res["confidence"],
            "heatmap_peak": cp_res["peak_confidence"],
            "heatmap_statistics": cp_res["heatmap_stats"],
            "candidate_source": "HEAD_C" if cp_res["x"] is not None else "NONE",
            "candidate_quality": cp_res["quality"],
            "rejection_reason": cp_res["rejection_reason"],
            "raw_peak_model_xy": cp_res["raw_peak_model_xy"],
            "contact_wire_near_cp": cp_res["contact_wire_near_cp"],
            "wire_candidate_count": cp_res["wire_candidate_count"],
            "selected_wire_id": cp_res["selected_wire_id"],
        }

        return {
            # Canonical Phase 1 structured outputs (Section 5)
            "carbon_strip_valid": strip_res["valid"],
            "carbon_strip_mask": strip_res["mask"],
            "carbon_strip_endpoints": strip_res["endpoints"],
            "carbon_strip_centerline": strip_res["centerline"],
            "carbon_strip_orientation": strip_res["orientation"],
            "carbon_strip_width_px": strip_res["width_px"],
            "carbon_strip_height_px": strip_res["height_px"],
            "carbon_strip_bbox": strip_res["bbox"],
            "carbon_strip_confidence": strip_res["confidence"],
            "carbon_strip_quality": strip_res["quality"],
            "carbon_strip_raw_mask": carbon_orig,
            "contact_point_valid": cp_res["valid"],
            "contact_point_x": cp_res["x"] if cp_res["valid"] else None,
            "contact_point_y": cp_res["y"] if cp_res["valid"] else None,
            "contact_point_confidence": cp_res["confidence"],
            "contact_point_peak_confidence": cp_res["peak_confidence"],
            "contact_point_raw_heatmap": cp_prob_map.astype(np.float32),
            "contact_point_rejection_reason": cp_res["rejection_reason"],
            "model_variant": model_variant,
            "inference_status": "OK",
            # Phase 2 obstacle masks (not rendered) & backward-compatible pipeline keys
            "diagnostic_code": inf_diag_code,
            "model_name": model_name,
            "runtime": runtime,
            "detected": cp_res["valid"],
            "raw_x": cp_res["x"] if cp_res["valid"] else None,
            "raw_y": cp_res["y"] if cp_res["valid"] else None,
            "confidence": cp_res["confidence"],
            "cp_source": "HEAD_C" if cp_res["valid"] else "NONE",
            "head_c_x": cp_hint.get("x"),
            "head_c_y": cp_hint.get("y"),
            "head_c_conf": cp_hint.get("confidence", 0.0),
            "mast_mask_orig": mast_orig,
            "ohe_mast_mask_orig": ohe_mast_orig,
            "portal_gantry_mask_orig": portal_gantry_orig,
            "wire_mask_orig": wire_orig,
            "bridge_mask_orig": bridge_orig,
            "carbon_strip_candidate": strip_candidate,
            "contact_point_candidate": cp_candidate,
            "has_carbon_strip": has_raw_strip,
            "carbon_strip_px": int(np.sum(seg_i == c_ids["carbon_strip"])),
            "contact_wire_px": int(np.sum(wire_m > 0)),
            "bridge_px": int(np.sum(bridge_m > 0)),
            "carbon_strip_geometry": strip_res["geometry"],
            "strip_validation_status": "VALID" if strip_res["valid"] else "INVALID",
            "strip_rejection_reason": strip_res["rejection_reason"],
            "bridge_seg_frac": round(bridge_frac, 4),
            "mast_detected": mast_detected,
            "mast_side": mast_side,
            "contact_wire_near_cp": cp_res["contact_wire_near_cp"],
            "wire_candidate_count": cp_res["wire_candidate_count"],
            "selected_wire_id": cp_res["selected_wire_id"],
            "internal_active_class_ids": [int(c) for c in np.unique(seg_i) if int(c) > 0],
            "inference_time_ms": round(inference_time_ms, 2),
        }
