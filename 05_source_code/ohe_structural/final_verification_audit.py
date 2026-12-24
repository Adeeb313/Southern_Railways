"""Read-only final verification audit on 24_MAS-AJJ DN fast line-19_Dec_2025_02_48_28_PM.avi."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = PROJECT_ROOT / "05_source_code" / "ohe_video_api"
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
for p in (str(API_ROOT), str(OHE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import settings  # noqa: E402
from models.model_loader import RESOLUTION_SPECS, model_registry  # noqa: E402
from services.inference_service import _sigmoid_np, _unletterbox_mask, run_batch_model_frames  # noqa: E402
from services.tracking_service import StrictContactPointLockTracker  # noqa: E402
from services.visualization_service import draw_accepted_ruler, overlay_carbon_strip  # noqa: E402
from video_reader import preprocess_frame_for_model  # noqa: E402


def _read_before_csv(csv_path: Path, key_frames: set[int]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fidx = int(float(row["frame_idx"]))
            if fidx in key_frames or (25130 <= fidx <= 25270) or (26680 <= fidx <= 27000):
                out[fidx] = row
    return out


def _save_7panel_overlay(
    bgr: np.ndarray,
    seg_orig: np.ndarray,
    cp_prob_orig: np.ndarray,
    det: Dict[str, Any],
    trk: Dict[str, Any],
    frame_idx: int,
    out_path: Path,
) -> None:
    h, w = bgr.shape[:2]

    # 1. Original
    p1 = bgr.copy()
    cv2.putText(p1, f"1. Original F{frame_idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # 2. Carbon-strip mask
    p2 = overlay_carbon_strip(bgr, (seg_orig == settings.carbon_strip_class_id).astype(np.uint8), alpha=0.55)
    cv2.putText(p2, f"2. Carbon Strip ({det['carbon_strip_px']} px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    # 3. Contact-wire mask
    p3 = bgr.copy()
    cw_m = seg_orig == settings.contact_wire_class_id
    p3[cw_m] = (0, 255, 255)
    cv2.putText(p3, f"3. Contact Wire ({det['contact_wire_px']} px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    # 4. Head C probability heatmap
    hm_u8 = np.clip(cp_prob_orig * 255.0, 0, 255).astype(np.uint8)
    p4 = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    cv2.putText(p4, f"4. Head C Heatmap (p={det['head_c_conf']:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    # 5. Raw model candidate
    p5 = bgr.copy()
    if det["raw_x"] is not None:
        cv2.circle(p5, (int(round(det["raw_x"])), int(round(det["raw_y"]))), 9, (0, 0, 255), 2)
    cv2.putText(p5, f"5. Raw ({det['cp_source']}): ({det['raw_x']},{det['raw_y']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # 6. Accepted contact point
    p6 = bgr.copy()
    if trk["tracked_x"] is not None:
        cv2.circle(p6, (int(round(trk["tracked_x"])), int(round(trk["tracked_y"]))), 9, (0, 255, 0), 2)
    cv2.putText(p6, f"6. Accepted ({trk['measurement_status']}): ({trk['tracked_x']},{trk['tracked_y']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # 7. Ruler reference
    p7 = bgr.copy()
    stagger_info = trk.get("last_valid_stagger") or {}
    draw_accepted_ruler(p7, trk.get("last_accepted_ruler_geometry"), trk.get("tracked_x"), stagger_info.get("safety_state"))
    cv2.putText(p7, f"7. Ruler Stagger={trk['stagger_mm']}mm RelH={trk['height_mm']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    blank = np.zeros_like(bgr)
    cv2.putText(blank, f"Frame {frame_idx} | Scene={trk['scene_classification']} | Mast={trk['mast_stability_active']}", (12, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    grid = np.vstack([
        np.hstack([p1, p2, p3, p4]),
        np.hstack([p5, p6, p7, blank]),
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def run_continuous_sequence(
    vid_path: Path,
    start_f: int,
    end_f: int,
    stride: int,
    resolution: str,
    key_frames: set[int],
    diag_dir: Path,
    save_overlays: bool = False,
) -> Dict[str, Any]:
    target_hw, bs, _ = RESOLUTION_SPECS[resolution]
    ov_pred = model_registry.get_openvino_model("full_multitask_head_ac", resolution)
    tracker = StrictContactPointLockTracker()

    cap = cv2.VideoCapture(str(vid_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    records: List[Dict[str, Any]] = []
    batch_items: List[Tuple[int, np.ndarray, torch.Tensor, Any]] = []

    def _flush() -> None:
        if not batch_items:
            return
        tensors = torch.cat([it[2] for it in batch_items], dim=0)
        tfms = [it[3] for it in batch_items]
        dets = run_batch_model_frames(
            "full_multitask",
            tensors,
            tfms,
            runtime="openvino",
            model_variant="full_multitask_head_ac",
            resolution=resolution,
        )
        for i_b, (fidx, bgr, tensor, tfm) in enumerate(batch_items):
            det = dets[i_b]
            trk = tracker.update(
                det["detected"],
                det["raw_x"],
                det["raw_y"],
                det["confidence"],
                strip_geom=det.get("carbon_strip_geometry"),
                bgr_frame=bgr,
                bridge_seg_frac=det.get("bridge_seg_frac", 0.0),
                mast_detected=det.get("mast_detected", False),
                mast_side=det.get("mast_side"),
                contact_wire_near_cp=det.get("contact_wire_near_cp", True),
                wire_candidate_count=det.get("wire_candidate_count", 1),
                selected_wire_id=det.get("selected_wire_id"),
            )
            rec = {
                "frame_idx": fidx,
                "cp_source": det["cp_source"],
                "raw_xy": [det["raw_x"], det["raw_y"]],
                "head_c_xy": [det["head_c_x"], det["head_c_y"]],
                "head_c_conf": det["head_c_conf"],
                "accepted_xy": [trk["tracked_x"], trk["tracked_y"]],
                "displacement_px": trk["displacement_px"],
                "status": trk["measurement_status"],
                "scene": trk["scene_classification"],
                "sky_dark_frac": trk["sky_dark_frac"],
                "bridge_hold": trk["bridge_hold_active"],
                "mast_detected": det["mast_detected"],
                "mast_side_detected": det["mast_side"],
                "stagger_mm": trk["stagger_mm"],
                "height_mm": trk["height_mm"],
                "ruler_cx": (trk["last_accepted_ruler_geometry"] or {}).get("center_x"),
                "carbon_strip_px": det["carbon_strip_px"],
                "contact_wire_px": det["contact_wire_px"],
            }
            records.append(rec)

            if save_overlays and fidx in key_frames:
                arr = tensor.numpy()
                if arr.shape[0] < bs:
                    arr = np.repeat(arr, bs, axis=0)
                ov_raw = ov_pred.infer_raw(arr)
                seg_m = np.argmax(ov_raw["seg_logits"][0], axis=0).astype(np.uint8)
                cp_m = _sigmoid_np(ov_raw["contact_point_logits"][0, 0])
                seg_orig = _unletterbox_mask(seg_m, tfm)
                cp_orig = cv2.resize(cp_m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR) if cp_m.shape != bgr.shape[:2] else cp_m
                _save_7panel_overlay(
                    bgr, seg_orig, cp_orig, det, trk, fidx,
                    diag_dir / f"overlay_024828_{resolution}_stride{stride}_F{fidx}.png",
                )

    try:
        for fidx in range(start_f, end_f + 1):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if (fidx - start_f) % stride != 0:
                continue
            tensor, tfm = preprocess_frame_for_model(bgr, target_size=target_hw)
            batch_items.append((fidx, bgr, tensor, tfm))
            if len(batch_items) >= bs:
                _flush()
                batch_items.clear()
        _flush()
        batch_items.clear()
    finally:
        cap.release()

    statuses = {}
    for r in records:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    acc_pts = [r["accepted_xy"] for r in records if r["accepted_xy"][0] is not None]
    acc_jumps = [
        round(math.hypot(acc_pts[i][0] - acc_pts[i - 1][0], acc_pts[i][1] - acc_pts[i - 1][1]), 2)
        for i in range(1, len(acc_pts))
    ]
    stags = [r["stagger_mm"] for r in records if r["stagger_mm"] is not None]
    heights = [r["height_mm"] for r in records if r["height_mm"] is not None]

    return {
        "range": f"{start_f}-{end_f}",
        "stride": stride,
        "resolution": resolution,
        "frames_processed": len(records),
        "status_counts": statuses,
        "rejected_jump_count": tracker.rejected_jump_count,
        "bridge_hold_frames": tracker.bridge_hold_frames_total,
        "mast_hold_frames": tracker.mast_hold_frames_total,
        "max_accepted_cp_jump_px": max(acc_jumps) if acc_jumps else 0.0,
        "stagger_min_max_mm": [min(stags), max(stags)] if stags else None,
        "height_min_max_mm": [min(heights), max(heights)] if heights else None,
        "key_frames": {r["frame_idx"]: r for r in records if r["frame_idx"] in key_frames},
        "records": records,
    }


def main() -> None:
    model_registry.verify_and_init_openvino()
    vid_path = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_48_28_PM.avi"
    before_csv = PROJECT_ROOT / "01_documentation" / "outputs" / "session-20261208-144209-6d9ff407" / "measurements.csv"
    diag_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "diagnostics"

    before_rows = _read_before_csv(before_csv, {25170, 25220, 26730, 26950})

    # Run exact screenshot mode (384x512, stride=10) + full-density (480x640, stride=1)
    res_stag_384_s10 = run_continuous_sequence(vid_path, 25130, 25270, stride=10, resolution="384x512", key_frames={25170, 25220}, diag_dir=diag_dir, save_overlays=True)
    res_br_384_s10 = run_continuous_sequence(vid_path, 26680, 27000, stride=10, resolution="384x512", key_frames={26730, 26950}, diag_dir=diag_dir, save_overlays=True)
    res_stag_480_s1 = run_continuous_sequence(vid_path, 25130, 25270, stride=1, resolution="480x640", key_frames={25170, 25220}, diag_dir=diag_dir, save_overlays=True)
    res_br_480_s1 = run_continuous_sequence(vid_path, 26680, 27000, stride=1, resolution="480x640", key_frames={26730, 26950}, diag_dir=diag_dir, save_overlays=True)

    summary = {
        "source_video": str(vid_path),
        "before_csv_key_frames": {k: before_rows[k] for k in (25170, 25220, 26730, 26950) if k in before_rows},
        "after_384x512_stride10_stagger_seq": {k: v for k, v in res_stag_384_s10.items() if k != "records"},
        "after_384x512_stride10_bridge_seq": {k: v for k, v in res_br_384_s10.items() if k != "records"},
        "after_480x640_stride1_stagger_seq": {k: v for k, v in res_stag_480_s1.items() if k != "records"},
        "after_480x640_stride1_bridge_seq": {k: v for k, v in res_br_480_s1.items() if k != "records"},
    }
    out_json = diag_dir / "final_verification_audit_024828.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE] Audit summary:", json.dumps(summary, indent=2)[:2500], flush=True)


if __name__ == "__main__":
    main()
