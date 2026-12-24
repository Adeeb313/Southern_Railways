"""Independent Production-Readiness & Measurement Validation (Phases 2-6)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

ROOT = Path(r"C:\AiSpry")
API_DIR = ROOT / "05_source_code" / "ohe_video_api"
MIX_SRC = ROOT / "05_source_code" / "ohe_structural" / "mix_16ch"
OHE_SRC = ROOT / "05_source_code" / "ohe_structural"
for p in (str(API_DIR), str(OHE_SRC), str(MIX_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from main import app  # noqa: E402
from models.model_loader import model_registry  # noqa: E402
from services.calibration_service import (  # noqa: E402
    StaggerCalibrator,
    _softmax_2d_probs,
    extract_carbon_strip_geometry_with_diagnostics,
)
from services.inference_service import run_batch_model_frames  # noqa: E402
from services.tracking_service import StrictContactPointLockTracker  # noqa: E402
from utils.video_decoder import probe_and_validate_video, stream_video_frames  # noqa: E402
from video_reader import LetterboxTransform, preprocess_frame_for_model  # noqa: E402
from workers.video_worker import job_manager  # noqa: E402

OUT_DIR = ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "cantilever_carbon_audit" / "production_readiness"
SEQ_DIR = OUT_DIR / "sequence_comparison"
V_AJJ = ROOT / "02_raw_data" / "raw_videos" / "8_AJJ-JTJ DN LINE-19_Dec_2025_05_09_34_PM.avi"
V_MAS = ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"


def validate_126_dataset_thresholds() -> Dict[str, Any]:
    val_ds = OHEStructuralMixDataset("val", dataset_root=ROOT / "04_datasets" / "ohe_structural_mix", aug_config={"enabled": False})
    pred_ov = model_registry.get_openvino_model("mix_16ch_head_ac", "480x640")

    rows: List[Dict[str, Any]] = []
    false_rejections: List[Dict[str, Any]] = []
    false_acceptances: List[Dict[str, Any]] = []
    gt_widths, gt_heights, gt_aspects = [], [], []

    for idx in range(len(val_ds)):
        s = val_ds[idx]
        iid = int(val_ds.images[idx]["id"])
        scen = str(val_ds.images[idx].get("scenario") or ("original" if val_ds.images[idx].get("is_original_benchmark") else "mix"))
        gt_seg = s["seg_mask"].numpy()
        gt_carb = (gt_seg == 3).astype(np.uint8)
        gt_cant = (gt_seg == 2).astype(np.uint8)

        gt_w = gt_h = 0
        if np.any(gt_carb):
            ys, xs = np.where(gt_carb > 0)
            gt_w = int(xs.max() - xs.min() + 1)
            gt_h = int(ys.max() - ys.min() + 1)
            gt_widths.append(gt_w)
            gt_heights.append(gt_h)
            gt_aspects.append(round(gt_w / max(1, gt_h), 2))

        ov_out = pred_ov.infer_raw(s["image"].unsqueeze(0).numpy())
        seg_logits = ov_out["seg_logits"][0]
        cp_prob = 1.0 / (1.0 + np.exp(-np.clip(ov_out["contact_point_logits"][0, 0], -40.0, 40.0)))
        seg_pred = seg_logits.argmax(axis=0).astype(np.uint8)
        m_carb = (seg_pred == 3).astype(np.uint8)

        py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
        cp_hint = (float(px), float(py)) if cp_prob[py, px] >= 0.30 else (None, None)
        probs = _softmax_2d_probs(seg_logits, (2, 3))
        geom, diag = extract_carbon_strip_geometry_with_diagnostics(
            m_carb, carbon_prob=probs[3], cantilever_prob=probs[2], cp_hint=cp_hint
        )

        # Check false rejection (GT has valid carbon_strip >= 80px wide, but validation rejected)
        is_false_rej = bool(gt_w >= 80 and geom is None)
        # Check false acceptance (selected component overlaps > 30% with GT cantilever or < 20% with GT carbon_strip)
        is_false_acc = False
        if geom is not None and diag.get("selected_component_mask") is not None:
            sel = diag["selected_component_mask"] > 0
            ov_cant = int(np.logical_and(sel, gt_cant > 0).sum())
            ov_carb = int(np.logical_and(sel, gt_carb > 0).sum())
            if ov_cant > 0.30 * max(1, int(sel.sum())) or (np.any(gt_carb) and ov_carb < 0.20 * max(1, int(sel.sum()))):
                is_false_acc = True

        row = {
            "image_id": iid,
            "scenario": scen,
            "gt_strip_w": gt_w,
            "gt_strip_h": gt_h,
            "pred_status": diag["validation_status"],
            "pred_strip_w": geom["width_px"] if geom else "",
            "pred_carb_prob": diag["carbon_strip_mean_prob"] if diag["carbon_strip_mean_prob"] is not None else "",
            "pred_cant_prob": diag["cantilever_mean_prob"] if diag["cantilever_mean_prob"] is not None else "",
            "rejection_reason": diag["rejection_reason"] or "",
            "false_rejection": is_false_rej,
            "false_acceptance": is_false_acc,
        }
        rows.append(row)
        if is_false_rej:
            false_rejections.append(row)
        if is_false_acc:
            false_acceptances.append(row)

    with (OUT_DIR / "geometry_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    (OUT_DIR / "false_rejection_report.json").write_text(json.dumps({
        "total_images": len(rows),
        "false_rejection_count": len(false_rejections),
        "gt_width_min_max": [min(gt_widths), max(gt_widths)] if gt_widths else [],
        "gt_height_min_max": [min(gt_heights), max(gt_heights)] if gt_heights else [],
        "gt_aspect_min_max": [min(gt_aspects), max(gt_aspects)] if gt_aspects else [],
        "cases": false_rejections,
    }, indent=2), encoding="utf-8")

    (OUT_DIR / "false_acceptance_report.json").write_text(json.dumps({
        "total_images": len(rows),
        "false_acceptance_count": len(false_acceptances),
        "cases": false_acceptances,
    }, indent=2), encoding="utf-8")
    return {"total_val": len(rows), "false_rejections": len(false_rejections), "false_acceptances": len(false_acceptances)}


def compare_morphological_5x65_vs_3x9() -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(V_AJJ))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10810)
    ok, bgr = cap.read()
    cap.release()
    assert ok
    tensor, tfm = preprocess_frame_for_model(bgr, (480, 640))
    ov = model_registry.get_openvino_model("mix_16ch_head_ac", "480x640")
    out = ov.infer_raw(tensor.numpy())
    seg = out["seg_logits"][0].argmax(axis=0).astype(np.uint8)
    m_carb = (seg == 3).astype(np.uint8)

    m_5x65 = cv2.morphologyEx(m_carb, cv2.MORPH_CLOSE, np.ones((5, 65), dtype=np.uint8))
    m_3x9 = cv2.morphologyEx(m_carb, cv2.MORPH_CLOSE, np.ones((3, 9), dtype=np.uint8))
    n5, _, s5, _ = cv2.connectedComponentsWithStats(m_5x65, connectivity=8)
    n3, _, s3, _ = cv2.connectedComponentsWithStats(m_3x9, connectivity=8)

    vis5 = bgr.copy()
    vis5[m_5x65 > 0] = (0.45 * vis5[m_5x65 > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.putText(vis5, f"5x65 Closing: {n5-1} comps (max_w={max(int(s5[i,2]) for i in range(1,n5))}px)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    vis3 = bgr.copy()
    vis3[m_3x9 > 0] = (0.45 * vis3[m_3x9 > 0] + 0.55 * np.array([230, 210, 0])).astype(np.uint8)
    cv2.putText(vis3, f"3x9 Closing: {n3-1} comps (main_w={int(s3[1,2])}px)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.imwrite(str(SEQ_DIR / "frame10810_5x65_vs_3x9_components.png"), np.hstack([vis5, vis3]))

    # Independent stagger check
    geom, _ = extract_carbon_strip_geometry_with_diagnostics(m_carb, cp_hint=(277.0, 86.0))
    ind_scale = 1000.0 / geom["width_px"]
    ind_stagger = (277.0 - geom["center_x"]) * ind_scale
    api_stagger = StaggerCalibrator().compute(277.0, geom, "LEFT")["stagger_mm"]
    return {
        "comps_5x65": n5 - 1,
        "comps_3x9": n3 - 1,
        "independent_stagger_mm": round(ind_stagger, 2),
        "api_stagger_mm": api_stagger,
        "strip_geom": geom,
    }


def run_continuous_sequences_and_api_test() -> Dict[str, Any]:
    seqs = [
        ("ajj_cantilever_10760_10860", V_AJJ, 10760, 10860),
        ("mas_normal_mast_25130_25230", V_MAS, 25130, 25230),
        ("mas_bridge_26680_26780", V_MAS, 26680, 26780),
    ]
    stagger_rows: List[Dict[str, Any]] = []
    seq_summaries: List[Dict[str, Any]] = []

    for name, vpath, sf, ef in seqs:
        trk = StrictContactPointLockTracker()
        valid_strips = rej_strips = 0
        staggers, d_staggers = [], []
        prev_st = None
        for fidx, ts, bgr, tensor, tfm in stream_video_frames(vpath, start_frame=sf, end_frame=ef, stride=1, target_size=(480, 640)):
            det = run_batch_model_frames("mix_16ch", tensor, [tfm], runtime="openvino", model_variant="mix_16ch_head_ac", resolution="480x640")[0]
            t = trk.update(det["detected"], det["raw_x"], det["raw_y"], det["confidence"], strip_geom=det.get("carbon_strip_geometry"), bgr_frame=bgr, bridge_seg_frac=det.get("bridge_seg_frac",0.0), mast_detected=det.get("mast_detected",False), mast_side=det.get("mast_side"))
            if det.get("strip_validation_status") == "VALID":
                valid_strips += 1
            else:
                rej_strips += 1
            smm = t["stagger_mm"]
            if smm is not None:
                staggers.append(smm)
                if prev_st is not None:
                    d_staggers.append(abs(smm - prev_st))
                prev_st = smm
            g = det.get("carbon_strip_geometry")
            stagger_rows.append({
                "sequence": name,
                "frame": fidx,
                "timestamp_s": ts,
                "strip_status": det.get("strip_validation_status"),
                "rejection_reason": det.get("strip_rejection_reason") or "",
                "strip_width_px": g["width_px"] if g else "",
                "cp_x": t["tracked_x"],
                "cp_y": t["tracked_y"],
                "tracking_status": t["measurement_status"],
                "stagger_mm": smm if smm is not None else "",
            })
        seq_summaries.append({
            "sequence": name,
            "frames": ef - sf + 1,
            "valid_strips": valid_strips,
            "rejected_strips": rej_strips,
            "stagger_mean_mm": round(float(np.mean(staggers)), 2) if staggers else None,
            "stagger_std_mm": round(float(np.std(staggers)), 2) if staggers else None,
            "max_frame_to_frame_stagger_change_mm": round(float(max(d_staggers)), 2) if d_staggers else 0.0,
        })

    with (OUT_DIR / "stagger_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stagger_rows[0].keys()))
        w.writeheader()
        w.writerows(stagger_rows)

    # Phase 6: End-to-end FastAPI TestClient job on 8_AJJ-JTJ frames 10785-10835 (51 frames)
    with TestClient(app) as client:
        upload_meta = {"upload_id": "upl_ajj_prod_readiness", "status": "UPLOADED", "assembled_path": str(V_AJJ), "created_at": "2026-12-17T07:00:00Z"}
        job = job_manager.create_and_submit_job(upload_meta=upload_meta, model_mode="mix_16ch", start_frame=10785, end_frame=10835, stride=1, runtime="openvino", model_variant="mix_16ch_head_ac", resolution="480x640")
        jid = job["job_id"]
        while True:
            st = client.get(f"/jobs/{jid}/progress").json()
            if st["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.5)
    job_full = json.loads((ROOT / f"08_outputs/ohe_structural/video_api/jobs/{jid}.json").read_text(encoding="utf-8"))
    return {"sequences": seq_summaries, "api_job": {"job_id": jid, "status": job_full["status"], "frames": job_full["processed_frames"], "fps": job_full["processing_fps"], "video": job_full["artifacts"]["video"]}}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SEQ_DIR.mkdir(parents=True, exist_ok=True)
    r_val = validate_126_dataset_thresholds()
    r_morph = compare_morphological_5x65_vs_3x9()
    r_seq = run_continuous_sequences_and_api_test()
    res = {"val_126": r_val, "morph_5x65_vs_3x9": r_morph, "sequences_and_api": r_seq}
    (SEQ_DIR / "production_readiness_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
