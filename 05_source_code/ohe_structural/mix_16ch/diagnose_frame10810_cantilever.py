"""Read-only Phase 2, 3 & 6 diagnostic: Frame 10810 cantilever vs carbon_strip + dataset/val audit."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(r"C:\AiSpry")
API_DIR = ROOT / "05_source_code" / "ohe_video_api"
MIX_SRC = ROOT / "05_source_code" / "ohe_structural" / "mix_16ch"
OHE_SRC = ROOT / "05_source_code" / "ohe_structural"
for p in (str(API_DIR), str(OHE_SRC), str(MIX_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from model_16ch import OHEStructuralModel16  # noqa: E402
from services.calibration_service import extract_carbon_strip_geometry  # noqa: E402
from video_reader import preprocess_frame_for_model  # noqa: E402

OUT_DIR = ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "cantilever_carbon_audit"
VIDEO_PATH = ROOT / "02_raw_data" / "raw_videos" / "8_AJJ-JTJ DN LINE-19_Dec_2025_05_09_34_PM.avi"


def analyze_frame_10810(model: OHEStructuralModel16) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10810)
    ok, bgr = cap.read()
    cap.release()
    assert ok and bgr is not None, "Could not read Frame 10810"

    tensor, tfm = preprocess_frame_for_model(bgr, target_size=(480, 640))
    with torch.inference_mode():
        fpn = model.encoder(tensor)
        seg_logits = model.head_a(fpn, target_size=(480, 640))
        cp_logits = model.head_c(fpn, seg_logits=seg_logits, target_size=(480, 640))
        probs = F.softmax(seg_logits, dim=1)[0].numpy()  # [16, 480, 640]
        seg_mask = seg_logits[0].argmax(dim=0).numpy().astype(np.uint8)
        cp_prob = torch.sigmoid(cp_logits[0, 0]).numpy()

    p_cant = probs[2]   # cantilever_assembly
    p_carb = probs[3]   # carbon_strip
    m_cant = (seg_mask == 2).astype(np.uint8)
    m_carb = (seg_mask == 3).astype(np.uint8)

    # Region 1: Upper-left cantilever tube (x < 190, y < 130)
    r_up_left = m_carb[:130, :190] > 0
    # Region 2: Lower-left cantilever arm (x < 300, y > 180)
    r_low_left = m_carb[180:, :300] > 0
    # Region 3: Main pantograph carbon strip (190 <= x <= 460, 70 <= y <= 120)
    r_strip = m_carb[70:120, 190:460] > 0

    def region_stats(mask_sub: np.ndarray, p_c_sub: np.ndarray, p_k_sub: np.ndarray) -> Dict[str, Any]:
        cnt = int(mask_sub.sum())
        if cnt == 0:
            return {"pixels": 0}
        return {
            "pixels": cnt,
            "carbon_strip_mean_prob": round(float(p_c_sub[mask_sub].mean()), 4),
            "carbon_strip_max_prob": round(float(p_c_sub[mask_sub].max()), 4),
            "cantilever_mean_prob": round(float(p_k_sub[mask_sub].mean()), 4),
            "cantilever_max_prob": round(float(p_k_sub[mask_sub].max()), 4),
        }

    # Connected components before and after (5, 65) closing
    n_raw, _, stats_raw, _ = cv2.connectedComponentsWithStats(m_carb, connectivity=8)
    comps_raw = [
        {"id": i, "x": int(stats_raw[i, 0]), "y": int(stats_raw[i, 1]), "w": int(stats_raw[i, 2]), "h": int(stats_raw[i, 3]), "area": int(stats_raw[i, 4])}
        for i in range(1, n_raw) if int(stats_raw[i, 4]) >= 10
    ]
    m_closed = cv2.morphologyEx(m_carb, cv2.MORPH_CLOSE, np.ones((5, 65), dtype=np.uint8))
    n_cls, _, stats_cls, _ = cv2.connectedComponentsWithStats(m_closed, connectivity=8)
    comps_closed = [
        {"id": i, "x": int(stats_cls[i, 0]), "y": int(stats_cls[i, 1]), "w": int(stats_cls[i, 2]), "h": int(stats_cls[i, 3]), "area": int(stats_cls[i, 4])}
        for i in range(1, n_cls) if int(stats_cls[i, 4]) >= 10
    ]

    geom_current = extract_carbon_strip_geometry(m_carb)

    # Diagnostic 6-panel visualization
    def heatmap_bgr(p: np.ndarray, title: str) -> np.ndarray:
        hm = cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cv2.putText(hm, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        return hm

    p1 = bgr.copy()
    cv2.putText(p1, "1. Original Frame 10810", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    p2 = heatmap_bgr(p_carb, "2. carbon_strip Prob (ch=3)")
    p3 = heatmap_bgr(p_cant, "3. cantilever_assembly Prob (ch=2)")

    p4 = bgr.copy()
    p4[m_carb > 0] = (0.45 * p4[m_carb > 0] + 0.55 * np.array([230, 210, 0])).astype(np.uint8)
    cv2.putText(p4, f"4. carbon_strip Mask (px={int(m_carb.sum())})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    p5 = bgr.copy()
    p5[m_cant > 0] = (0.45 * p5[m_cant > 0] + 0.55 * np.array([0, 140, 255])).astype(np.uint8)
    cv2.putText(p5, f"5. cantilever Mask (px={int(m_cant.sum())})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    p6 = bgr.copy()
    p6[m_carb > 0] = (0.45 * p6[m_carb > 0] + 0.55 * np.array([230, 210, 0])).astype(np.uint8)
    p6[m_cant > 0] = (0.45 * p6[m_cant > 0] + 0.55 * np.array([0, 140, 255])).astype(np.uint8)
    if geom_current:
        cv2.rectangle(p6, (int(geom_current["left_x"]), int(geom_current["top_y"] - 4)), (int(geom_current["right_x"]), int(geom_current["bottom_y"])), (0, 0, 255), 2)
    cv2.putText(p6, "6. Combined + Current Ruler Box (Red)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
    cv2.imwrite(str(OUT_DIR / "frame10810_probability_diagnosis.png"), grid)

    py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
    return {
        "frame_idx": 10810,
        "head_c_peak_xy": [int(px), int(py)],
        "head_c_max_conf": round(float(cp_prob.max()), 4),
        "total_carbon_strip_pixels": int(m_carb.sum()),
        "total_cantilever_pixels": int(m_cant.sum()),
        "upper_left_cantilever_fp_region": region_stats(r_up_left, p_carb[:130, :190], p_cant[:130, :190]),
        "lower_left_cantilever_fp_region": region_stats(r_low_left, p_carb[180:, :300], p_cant[180:, :300]),
        "actual_carbon_strip_region": region_stats(r_strip, p_carb[70:120, 190:460], p_cant[70:120, 190:460]),
        "components_raw_carbon_strip": comps_raw,
        "components_after_5x65_closing": comps_closed,
        "current_extracted_geometry": geom_current,
    }


def audit_dataset_and_confusion() -> Dict[str, Any]:
    ds_root = ROOT / "04_datasets" / "ohe_structural_mix"
    stats: Dict[str, Any] = {}
    for split in ("train", "val"):
        coco = json.loads((ds_root / "annotations" / f"{split}_coco_mix16.json").read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by_img: Dict[int, set] = {}
        cant_anns = carb_anns = 0
        cant_mix = carb_mix = 0
        img_src = {im["id"]: im.get("source_dataset", "unknown") for im in coco["images"]}
        for a in coco["annotations"]:
            cname = cats[a["category_id"]]
            iid = a["image_id"]
            by_img.setdefault(iid, set()).add(cname)
            if cname == "cantilever_assembly":
                cant_anns += 1
                if img_src.get(iid) == "mix":
                    cant_mix += 1
            elif cname == "carbon_strip":
                carb_anns += 1
                if img_src.get(iid) == "mix":
                    carb_mix += 1
        both_imgs = sum(1 for s in by_img.values() if "cantilever_assembly" in s and "carbon_strip" in s)
        cant_imgs = sum(1 for s in by_img.values() if "cantilever_assembly" in s)
        carb_imgs = sum(1 for s in by_img.values() if "carbon_strip" in s)
        stats[split] = {
            "total_images": len(coco["images"]),
            "carbon_strip_images": carb_imgs,
            "carbon_strip_anns": carb_anns,
            "carbon_strip_mix_anns": carb_mix,
            "cantilever_images": cant_imgs,
            "cantilever_anns": cant_anns,
            "cantilever_mix_anns": cant_mix,
            "images_with_both": both_imgs,
        }

    # Read confusion_matrix.csv from final_evaluation
    cm_path = ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "final_evaluation" / "confusion_matrix.csv"
    rows = list(csv.reader(cm_path.open("r", encoding="utf-8")))
    header = rows[0][1:]
    cant_row = [int(x) for x in rows[1 + 2][1:]]  # GT = cantilever_assembly (id 2)
    carb_row = [int(x) for x in rows[1 + 3][1:]]  # GT = carbon_strip (id 3)
    stats["val_confusion"] = {
        "gt_cantilever_total_px": sum(cant_row),
        "gt_cantilever_pred_as_cantilever_px": cant_row[2],
        "gt_cantilever_pred_as_carbon_strip_px": cant_row[3],
        "gt_cantilever_pred_as_background_px": cant_row[0],
        "gt_carbon_strip_total_px": sum(carb_row),
        "gt_carbon_strip_pred_as_carbon_strip_px": carb_row[3],
        "gt_carbon_strip_pred_as_cantilever_px": carb_row[2],
        "gt_carbon_strip_pred_as_background_px": carb_row[0],
    }
    return stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "ohe_structural_mix.yaml").read_text(encoding="utf-8"))
    ckpt = torch.load(ROOT / "06_models" / "ohe_structural" / "mix_16ch_v2" / "best_checkpoint.pth", map_location="cpu", weights_only=False)
    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=16,
        contact_wire_id=6,
        carbon_strip_id=3,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    f_rep = analyze_frame_10810(model)
    d_rep = audit_dataset_and_confusion()
    report = {"frame_10810": f_rep, "dataset_and_val_confusion": d_rep}
    (OUT_DIR / "cantilever_carbon_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
