"""Diagnostic script for frames 25130-25270 and 26680-27000 of the inspection video."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from models.model_loader import model_registry  # noqa: E402
from services.calibration_service import extract_carbon_strip_geometry  # noqa: E402
from services.inference_service import _sigmoid_np, run_batch_model_frames  # noqa: E402
from services.tracking_service import StrictContactPointLockTracker  # noqa: E402
from video_reader import preprocess_frame_for_model  # noqa: E402


def _save_6panel_diag(
    bgr: np.ndarray,
    seg_np: np.ndarray,
    cp_prob: np.ndarray,
    det: Dict[str, Any],
    trk: Dict[str, Any],
    frame_idx: int,
    out_path: Path,
) -> None:
    h, w = bgr.shape[:2]
    p1 = bgr.copy()
    cv2.putText(p1, f"1. Original F{frame_idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    p2 = bgr.copy()
    cs_m = seg_np == settings.carbon_strip_class_id
    p2[cs_m] = (230, 210, 0)
    cv2.putText(p2, f"2. Carbon Strip ({int(cs_m.sum())} px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    p3 = bgr.copy()
    cw_m = seg_np == settings.contact_wire_class_id
    p3[cw_m] = (0, 255, 255)
    cv2.putText(p3, f"3. Contact Wire ({int(cw_m.sum())} px)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    hm_u8 = np.clip(cp_prob * 255.0, 0, 255).astype(np.uint8)
    p4 = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    cv2.putText(p4, f"4. Head C Heatmap (max={cp_prob.max():.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    p5 = bgr.copy()
    if det["raw_x"] is not None:
        cv2.circle(p5, (int(round(det["raw_x"])), int(round(det["raw_y"]))), 9, (0, 255, 0), 2)
    cv2.putText(
        p5,
        f"5. Model Cand: ({det['raw_x']},{det['raw_y']}) w_near={det['contact_wire_near_cp']}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
    )

    p6 = bgr.copy()
    if trk["tracked_x"] is not None:
        cv2.circle(p6, (int(round(trk["tracked_x"])), int(round(trk["tracked_y"]))), 9, (255, 180, 0), 2)
    cv2.putText(
        p6,
        f"6. Accepted: {trk['measurement_status']} stag={trk['stagger_mm']}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
    )

    row1 = np.hstack([p1, p2, p3])
    row2 = np.hstack([p4, p5, p6])
    grid = np.vstack([row1, row2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def inspect_sequence(
    cap: cv2.VideoCapture,
    start_f: int,
    end_f: int,
    step: int,
    key_frames: set[int],
    diag_dir: Path,
) -> List[Dict[str, Any]]:
    ov_pred = model_registry.get_openvino_model("full_multitask_head_ac", "480x640")
    tracker = StrictContactPointLockTracker()
    rows: List[Dict[str, Any]] = []

    indices = sorted(set(list(range(start_f, end_f + 1, step)) + list(key_frames)))
    for fidx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        tensor, tfm = preprocess_frame_for_model(bgr, target_size=(480, 640))
        det = run_batch_model_frames(
            "full_multitask",
            tensor,
            [tfm],
            runtime="openvino",
            model_variant="full_multitask_head_ac",
            resolution="480x640",
        )[0]

        ov_raw = ov_pred.infer_raw(tensor.numpy())
        seg_np = np.argmax(ov_raw["seg_logits"][0], axis=0).astype(np.uint8)
        cp_prob = _sigmoid_np(ov_raw["contact_point_logits"][0, 0])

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
            "head_c_detected": det["detected"],
            "head_c_xy": [det["raw_x"], det["raw_y"]],
            "head_c_conf": det["confidence"],
            "carbon_strip_px": int(np.sum(seg_np == settings.carbon_strip_class_id)),
            "carbon_strip_geom": det.get("carbon_strip_geometry"),
            "contact_wire_px": int(np.sum(seg_np == settings.contact_wire_class_id)),
            "contact_wire_near_cp": det.get("contact_wire_near_cp"),
            "wire_candidate_count": det.get("wire_candidate_count"),
            "bridge_px": int(np.sum(seg_np == settings.bridge_class_id)),
            "bridge_seg_frac": det.get("bridge_seg_frac"),
            "sky_dark_frac": trk["sky_dark_frac"],
            "sky_mean": trk["sky_mean"],
            "scene_classification": trk["scene_classification"],
            "mast_detected": det.get("mast_detected"),
            "mast_side": det.get("mast_side"),
            "current_status": trk["measurement_status"],
            "accepted_xy": trk["last_accepted_contact_point"],
            "current_stagger_mm": trk["stagger_mm"],
        }
        rows.append(rec)

        if fidx in key_frames:
            _save_6panel_diag(
                bgr,
                seg_np,
                cp_prob,
                det,
                trk,
                fidx,
                diag_dir / f"after_frame_{fidx}.png",
            )
            print(f"[AFTER KEY FRAME {fidx}]", json.dumps(rec), flush=True)
    return rows


def main() -> None:
    model_registry.verify_and_init_openvino()
    vid_path = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
    diag_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid_path))
    try:
        seq_stag = inspect_sequence(cap, 25130, 25270, step=10, key_frames={25170, 25220}, diag_dir=diag_dir)
        seq_br = inspect_sequence(cap, 26680, 27000, step=10, key_frames={26730, 26950}, diag_dir=diag_dir)
    finally:
        cap.release()

    (diag_dir / "after_sequence_diagnosis.json").write_text(
        json.dumps({"stagger_sequence_25130_25270": seq_stag, "bridge_sequence_26680_27000": seq_br}, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] Saved after-fix diagnostics to {diag_dir}", flush=True)


if __name__ == "__main__":
    main()
