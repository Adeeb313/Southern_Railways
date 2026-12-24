"""Phase 7: Evaluation script for 16-ch Mix model (overall, per-class, scenario-based, Head B & Head C)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
for p in (str(MIX_SRC), str(OHE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from evaluate_structural import extract_peaks  # noqa: E402
from model_16ch import OHEStructuralModel16  # noqa: E402


def evaluate_16ch(
    model: OHEStructuralModel16,
    val_ds: OHEStructuralMixDataset,
    only_original_benchmark: bool = False,
) -> Dict[str, Any]:
    model.eval()
    inter_cls = np.zeros(16, dtype=np.int64)
    union_cls = np.zeros(16, dtype=np.int64)
    pred_cls = np.zeros(16, dtype=np.int64)
    gt_cls = np.zeros(16, dtype=np.int64)

    cl_tp = cl_fp = cl_fn = 0
    ep_tp = ep_fp = ep_fn = 0
    orient_cos_errs: List[float] = []
    cp_errs: List[float] = []
    cp_det_5px = cp_det_10px = cp_gt_cnt = 0
    scenario_ious: Dict[str, List[float]] = defaultdict(list)

    for idx in range(len(val_ds)):
        im_meta = val_ds.images[idx]
        if only_original_benchmark and not im_meta.get("is_original_benchmark", False):
            continue

        sample = val_ds[idx]
        x = sample["image"].unsqueeze(0)
        with torch.inference_mode():
            out = model(x)

        seg_pred = out["seg_logits"][0].argmax(dim=0).cpu().numpy()
        seg_gt = sample["seg_mask"].numpy()
        valid_px = seg_gt != 255

        frame_ious = []
        for cid in range(1, 16):
            gt_m = (seg_gt == cid) & valid_px
            pr_m = (seg_pred == cid) & valid_px
            inter = int(np.logical_and(pr_m, gt_m).sum())
            union = int(np.logical_or(pr_m, gt_m).sum())
            inter_cls[cid] += inter
            union_cls[cid] += union
            pred_cls[cid] += int(pr_m.sum())
            gt_cls[cid] += int(gt_m.sum())
            if union > 0 and gt_m.any():
                frame_ious.append(inter / union)

        scen = im_meta.get("scenario") or ("original_benchmark" if im_meta.get("is_original_benchmark") else "mix")
        if frame_ious:
            scenario_ious[scen].append(float(np.mean(frame_ious)))

        # Head B
        cl_gt = sample["wire_centerline"][0].numpy() > 0.5
        cl_pr = torch.sigmoid(out["centerline_logits"][0, 0]).cpu().numpy() >= 0.5
        cl_tp += int(np.logical_and(cl_pr, cl_gt).sum())
        cl_fp += int(np.logical_and(cl_pr, ~cl_gt).sum())
        cl_fn += int(np.logical_and(~cl_pr, cl_gt).sum())
        if cl_gt.any():
            u_pr = out["orientation_undirected"][0].permute(1, 2, 0).cpu().numpy()[cl_gt]
            u_gt = sample["orientation_undirected"].permute(1, 2, 0).numpy()[cl_gt]
            dots = np.clip(np.sum(u_pr * u_gt, axis=-1), -1.0, 1.0)
            orient_cos_errs.extend(np.degrees(0.5 * np.arccos(dots)).tolist())

        ep_gt = sample["endpoint_interior_heatmap"][0].numpy() >= 0.5
        ep_pr = torch.sigmoid(out["endpoint_interior_logits"][0, 0]).cpu().numpy() >= 0.3
        ep_tp += int(np.logical_and(ep_pr, ep_gt).sum())
        ep_fp += int(np.logical_and(ep_pr, ~ep_gt).sum())
        ep_fn += int(np.logical_and(~ep_pr, ep_gt).sum())

        # Head C
        if bool(sample["contact_point_valid"].item()):
            cp_gt_hm = sample["contact_point_heatmap"][0].numpy()
            if cp_gt_hm.max() >= 0.9:
                cp_gt_cnt += 1
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                cp_prob = torch.sigmoid(out["contact_point_logits"][0, 0]).cpu().numpy()
                peaks = extract_peaks(cp_prob, threshold=0.30, min_dist=10)
                if peaks:
                    px, py, _ = peaks[0]
                    err = float(np.hypot(px - gx, py - gy))
                else:
                    py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                    err = float(np.hypot(px - gx, py - gy))
                cp_errs.append(err)
                if err <= 5.0:
                    cp_det_5px += 1
                if err <= 10.0:
                    cp_det_10px += 1

    per_class = {}
    valid_ious, valid_dices = [], []
    for cid in range(1, 16):
        cname = val_ds.id_to_name[cid]
        if gt_cls[cid] == 0:
            per_class[cname] = {"iou": "UNAVAILABLE", "dice": "UNAVAILABLE", "gt_pixels": 0}
        else:
            iou = float(inter_cls[cid] / max(1, union_cls[cid]))
            dice = float((2.0 * inter_cls[cid]) / max(1, pred_cls[cid] + gt_cls[cid]))
            per_class[cname] = {"iou": round(iou, 4), "dice": round(dice, 4), "gt_pixels": int(gt_cls[cid])}
            valid_ious.append(iou)
            valid_dices.append(dice)

    cl_p = cl_tp / max(1, cl_tp + cl_fp)
    cl_r = cl_tp / max(1, cl_tp + cl_fn)
    cl_f1 = (2 * cl_p * cl_r) / max(1e-8, cl_p + cl_r)
    ep_p = ep_tp / max(1, ep_tp + ep_fp)
    ep_r = ep_tp / max(1, ep_tp + ep_fn)

    return {
        "segmentation": {
            "mean_iou_available_classes": round(float(np.mean(valid_ious)), 4) if valid_ious else None,
            "mean_dice_available_classes": round(float(np.mean(valid_dices)), 4) if valid_dices else None,
            "per_class": per_class,
            "scenario_mean_frame_iou": {k: round(float(np.mean(v)), 4) for k, v in scenario_ious.items()},
        },
        "head_b_wire_continuity": {
            "centerline_precision": round(cl_p, 4),
            "centerline_recall": round(cl_r, 4),
            "centerline_f1": round(cl_f1, 4),
            "orientation_mean_deg_error": round(float(np.mean(orient_cos_errs)), 2) if orient_cos_errs else None,
            "endpoint_precision": round(ep_p, 4),
            "endpoint_recall": round(ep_r, 4),
        },
        "head_c_contact_point": {
            "evaluated_images": cp_gt_cnt,
            "mean_error_px": round(float(np.mean(cp_errs)), 2) if cp_errs else None,
            "median_error_px": round(float(np.median(cp_errs)), 2) if cp_errs else None,
            "recall_at_5px": round(cp_det_5px / max(1, cp_gt_cnt), 4),
            "recall_at_10px": round(cp_det_10px / max(1, cp_gt_cnt), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 16-channel Mix model.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml"))
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds_root = PROJECT_ROOT / cfg["dataset"]["root_dir"]
    val_ds = OHEStructuralMixDataset("val", dataset_root=ds_root)

    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=16,
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    full_val = evaluate_16ch(model, val_ds, only_original_benchmark=False)
    orig88_val = evaluate_16ch(model, val_ds, only_original_benchmark=True)
    out_dir = PROJECT_ROOT / cfg["outputs"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"merged_val_126": full_val, "original_benchmark_88": orig88_val}
    (out_dir / "mix_16ch_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[DONE] Saved evaluation report to", out_dir / "mix_16ch_evaluation_report.json")


if __name__ == "__main__":
    main()
