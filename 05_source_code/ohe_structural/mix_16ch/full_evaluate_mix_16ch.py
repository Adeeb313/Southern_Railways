"""Phase 2 & 3: Comprehensive Quantitative Evaluation & Visual Comparison for 16-Channel Mix Model."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
for p in (str(MOBILESAM_SRC), str(OHE_SRC), str(MIX_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from model_16ch import OHEStructuralModel16  # noqa: E402


def extract_peaks(prob: np.ndarray, threshold: float = 0.30, min_dist: int = 10) -> List[Tuple[int, int, float]]:
    """Extract local maxima above threshold with NMS window min_dist."""
    k = 2 * min_dist + 1
    local_max = cv2.dilate(prob.astype(np.float32), np.ones((k, k), np.float32))
    ys, xs = np.where((prob >= threshold) & (prob == local_max))
    peaks = sorted([(int(x), int(y), float(prob[y, x])) for y, x in zip(ys, xs)], key=lambda t: t[2], reverse=True)
    return peaks


def _tol_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tol_px: int = 2) -> Tuple[int, int, int]:
    """Return (tp_prec, tp_rec, fn) with tol_px spatial tolerance."""
    if tol_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
        gt_dil = cv2.dilate(gt_mask.astype(np.uint8), k) > 0
        pr_dil = cv2.dilate(pred_mask.astype(np.uint8), k) > 0
    else:
        gt_dil, pr_dil = gt_mask, pred_mask
    tp_prec = int(np.logical_and(pred_mask, gt_dil).sum())
    fp = int(np.logical_and(pred_mask, ~gt_dil).sum())
    tp_rec = int(np.logical_and(gt_mask, pr_dil).sum())
    fn = int(np.logical_and(gt_mask, ~pr_dil).sum())
    return tp_prec, fp, tp_rec, fn


def evaluate_subset(
    model: OHEStructuralModel16,
    val_ds: OHEStructuralMixDataset,
    subset_name: str,
    indices: List[int],
    save_visuals_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    model.eval()
    num_classes = 16
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    img_support = np.zeros(num_classes, dtype=np.int64)

    # Head B accumulators
    cl_tp_p = cl_fp = cl_tp_r = cl_fn = 0
    orient_errs: List[float] = []
    tangent_errs: List[float] = []
    epi_tp = epi_fp = epi_fn = 0
    epe_tp = epe_fp = epe_fn = 0
    aff_tp = aff_fp = aff_fn = 0

    # Head C accumulators
    cp_errs: List[float] = []
    cp_det_5 = cp_det_10 = cp_det_valid = cp_gt_cnt = 0
    cp_fp_invalid = cp_invalid_cnt = 0

    per_image_rows: List[Dict[str, Any]] = []
    nbr_kernel = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]).view(1, 1, 3, 3)

    visual_picks: Dict[str, int] = {}
    if save_visuals_dir is not None:
        save_visuals_dir.mkdir(parents=True, exist_ok=True)
        for idx in indices:
            im = val_ds.images[idx]
            scen = str(im.get("scenario") or im.get("original_subset") or ("original" if im.get("is_original_benchmark") else "mix")).lower()
            iid = int(im["id"])
            if iid in (244, 243, 318, 423, 544) or scen not in visual_picks:
                visual_picks[f"{scen}_{iid}" if iid in (244, 243, 318, 423, 544) else scen] = idx

    for idx in indices:
        im_meta = val_ds.images[idx]
        iid = int(im_meta["id"])
        sample = val_ds[idx]
        x = sample["image"].unsqueeze(0)
        with torch.inference_mode():
            out = model(x)

        seg_pred = out["seg_logits"][0].argmax(dim=0).cpu().numpy()
        seg_gt = sample["seg_mask"].numpy()
        valid_px = seg_gt != 255

        # Confusion matrix (rows = GT, cols = Pred)
        g_v = seg_gt[valid_px]
        p_v = seg_pred[valid_px]
        flat = g_v.astype(np.int64) * num_classes + p_v.astype(np.int64)
        conf_mat += np.bincount(flat, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

        fg_ious, fg_dices = [], []
        for c in range(1, num_classes):
            gm = g_v == c
            pm = p_v == c
            g_cnt = int(gm.sum())
            p_cnt = int(pm.sum())
            if g_cnt > 0:
                img_support[c] += 1
                inter = int(np.logical_and(gm, pm).sum())
                union = int(np.logical_or(gm, pm).sum())
                fg_ious.append(inter / max(1, union))
                fg_dices.append((2.0 * inter) / max(1, g_cnt + p_cnt))

        img_iou = float(np.mean(fg_ious)) if fg_ious else 0.0
        img_dice = float(np.mean(fg_dices)) if fg_dices else 0.0
        img_px_acc = float((g_v == p_v).mean()) if g_v.size > 0 else 0.0

        # Head B
        cl_gt = sample["wire_centerline"][0].numpy() > 0.5
        cl_pr = torch.sigmoid(out["centerline_logits"][0, 0]).cpu().numpy() >= 0.5
        tp_p, fp, tp_r, fn = _tol_f1(cl_pr, cl_gt, tol_px=2)
        cl_tp_p += tp_p
        cl_fp += fp
        cl_tp_r += tp_r
        cl_fn += fn

        skel_t = sample["wire_skeleton"]
        u_gt = sample["orientation_undirected"]
        t_gt = sample["tangent_directed"]
        undir_valid = (skel_t > 0.5) & (u_gt.norm(dim=0) > 0.5)
        if undir_valid.any():
            u_pr = F.normalize(out["orientation_undirected"][0].cpu(), dim=0, eps=1e-6)
            u_gt_n = F.normalize(u_gt, dim=0, eps=1e-6)
            dots = (u_pr * u_gt_n).sum(dim=0)[undir_valid].clamp(-1.0, 1.0)
            orient_errs.extend((0.5 * torch.acos(dots) * (180.0 / np.pi)).numpy().tolist())

        nbr_cnt = F.conv2d(skel_t.unsqueeze(0).unsqueeze(0), nbr_kernel, padding=1).squeeze(0).squeeze(0)
        dir_valid = undir_valid & (nbr_cnt <= 2.0) & (t_gt.norm(dim=0) > 0.5)
        if dir_valid.any():
            t_pr = F.normalize(out["tangent_directed"][0].cpu(), dim=0, eps=1e-6)
            t_gt_n = F.normalize(t_gt, dim=0, eps=1e-6)
            dots_d = (t_pr * t_gt_n).sum(dim=0)[dir_valid].clamp(-1.0, 1.0)
            tangent_errs.extend((torch.acos(dots_d) * (180.0 / np.pi)).numpy().tolist())

        ep_i_gt = sample["endpoint_interior_heatmap"][0].numpy() >= 0.5
        ep_i_pr = torch.sigmoid(out["endpoint_interior_logits"][0, 0]).cpu().numpy() >= 0.3
        epi_tp += int(np.logical_and(ep_i_pr, ep_i_gt).sum())
        epi_fp += int(np.logical_and(ep_i_pr, ~ep_i_gt).sum())
        epi_fn += int(np.logical_and(~ep_i_pr, ep_i_gt).sum())

        ep_e_gt = sample["endpoint_frame_exit_mask"][0].numpy() >= 0.5
        ep_e_pr = torch.sigmoid(out["endpoint_exit_logits"][0, 0]).cpu().numpy() >= 0.3
        epe_tp += int(np.logical_and(ep_e_pr, ep_e_gt).sum())
        epe_fp += int(np.logical_and(ep_e_pr, ~ep_e_gt).sum())
        epe_fn += int(np.logical_and(~ep_e_pr, ep_e_gt).sum())

        aff_gt = sample["continuity_affinity"].numpy() >= 0.5
        aff_pr = torch.sigmoid(out["continuity_affinity_logits"][0]).cpu().numpy() >= 0.5
        aff_tp += int(np.logical_and(aff_pr, aff_gt).sum())
        aff_fp += int(np.logical_and(aff_pr, ~aff_gt).sum())
        aff_fn += int(np.logical_and(~aff_pr, aff_gt).sum())

        # Head C
        cp_prob = torch.sigmoid(out["contact_point_logits"][0, 0]).cpu().numpy()
        peaks = extract_peaks(cp_prob, threshold=0.30, min_dist=10)
        cp_err_val: Optional[float] = None
        if bool(sample["contact_point_valid"].item()):
            cp_gt_hm = sample["contact_point_heatmap"][0].numpy()
            if cp_gt_hm.max() >= 0.9:
                cp_gt_cnt += 1
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                if peaks:
                    cp_det_valid += 1
                    px, py, _ = peaks[0]
                else:
                    py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                err = float(np.hypot(px - gx, py - gy))
                cp_errs.append(err)
                cp_err_val = round(err, 3)
                if err <= 5.0:
                    cp_det_5 += 1
                if err <= 10.0:
                    cp_det_10 += 1
        else:
            cp_invalid_cnt += 1
            if peaks:
                cp_fp_invalid += 1

        scen_lbl = str(im_meta.get("scenario") or ("original_benchmark" if im_meta.get("is_original_benchmark") else "mix"))
        per_image_rows.append({
            "image_id": iid,
            "file_name": Path(im_meta["file_name"]).name,
            "scenario": scen_lbl,
            "is_original_benchmark": bool(im_meta.get("is_original_benchmark", False)),
            "mean_fg_iou": round(img_iou, 4),
            "mean_fg_dice": round(img_dice, 4),
            "pixel_accuracy": round(img_px_acc, 4),
            "cp_error_px": cp_err_val if cp_err_val is not None else "N/A",
        })

        # 7-panel visual comparison
        if save_visuals_dir is not None and idx in visual_picks.values():
            raw_bgr = cv2.imread(str(val_ds.dataset_root / im_meta["file_name"]))
            p1 = raw_bgr.copy()
            p2 = raw_bgr.copy()
            p3 = raw_bgr.copy()
            p4 = raw_bgr.copy()
            p5 = np.zeros_like(raw_bgr)
            p6 = raw_bgr.copy()
            p7 = raw_bgr.copy()

            p2[seg_gt > 0] = (0.5 * p2[seg_gt > 0] + 0.5 * np.array([0, 220, 255])).astype(np.uint8)
            p3[seg_pred > 0] = (0.5 * p3[seg_pred > 0] + 0.5 * np.array([255, 200, 0])).astype(np.uint8)
            p4[seg_gt > 0] = (0.6 * p4[seg_gt > 0] + 0.4 * np.array([0, 220, 0])).astype(np.uint8)
            p4[seg_pred > 0] = (0.6 * p4[seg_pred > 0] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)

            p5[(seg_gt > 0) & (seg_pred == seg_gt)] = [0, 200, 0]
            p5[(seg_gt > 0) & (seg_pred != seg_gt)] = [255, 80, 0]  # FN (blue)
            p5[(seg_gt == 0) & (seg_pred > 0)] = [0, 0, 255]        # FP (red)

            if bool(sample["contact_point_valid"].item()) and sample["contact_point_heatmap"][0].numpy().max() >= 0.9:
                gy, gx = np.unravel_index(np.argmax(sample["contact_point_heatmap"][0].numpy()), cp_prob.shape)
                py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                cv2.circle(p6, (int(gx), int(gy)), 6, (0, 255, 0), 2)
                cv2.circle(p6, (int(px), int(py)), 3, (0, 0, 255), -1)

            p7[cl_gt] = [0, 220, 0]
            p7[cl_pr] = [0, 0, 255]

            p8 = np.zeros_like(raw_bgr)
            lines = [
                f"Subset: {subset_name} | ID: {iid}",
                f"Scenario: {scen_lbl}",
                f"Mean FG IoU: {img_iou:.4f}",
                f"Mean FG Dice: {img_dice:.4f}",
                f"Pixel Acc: {img_px_acc:.4f}",
                f"CP Error: {cp_err_val if cp_err_val is not None else 'N/A'} px",
            ]
            for li, txt in enumerate(lines):
                cv2.putText(p8, txt, (16, 60 + li * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

            titles = [
                (p1, "1. Original RGB"),
                (p2, "2. GT Seg"),
                (p3, "3. Pred Seg"),
                (p4, "4. GT(G) vs Pred(R)"),
                (p5, "5. Err (G=TP,B=FN,R=FP)"),
                (p6, "6. CP (G=GT,R=Pred)"),
                (p7, "7. CL (G=GT,R=Pred)"),
                (p8, "8. Metrics"),
            ]
            for pan, ttl in titles:
                cv2.putText(pan, ttl, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            row1 = np.hstack([p1, p2, p3, p4])
            row2 = np.hstack([p5, p6, p7, p8])
            cv2.imwrite(str(save_visuals_dir / f"eval_{subset_name}_{scen_lbl}_id{iid}.png"), np.vstack([row1, row2]))

    # Aggregate Head A
    per_class: Dict[str, Any] = {}
    supported_ious, supported_dices, supported_weights = [], [], []
    for c in range(num_classes):
        cname = val_ds.id_to_name[c]
        gt_px = int(conf_mat[c, :].sum())
        pred_px = int(conf_mat[:, c].sum())
        tp = int(conf_mat[c, c])
        supp_imgs = int(img_support[c]) if c > 0 else len(indices)

        if c > 0 and gt_px == 0:
            per_class[cname] = {
                "class_id": c,
                "val_images": 0,
                "gt_pixels": 0,
                "pred_pixels": pred_px,
                "iou": "N/A",
                "dice": "N/A",
                "precision": "N/A",
                "recall": "N/A",
            }
            continue

        union = gt_px + pred_px - tp
        iou = float(tp / max(1, union))
        dice = float((2.0 * tp) / max(1, gt_px + pred_px))
        prec = float(tp / max(1, pred_px)) if pred_px > 0 else 0.0
        rec = float(tp / max(1, gt_px))
        per_class[cname] = {
            "class_id": c,
            "val_images": supp_imgs,
            "gt_pixels": gt_px,
            "pred_pixels": pred_px,
            "iou": round(iou, 4),
            "dice": round(dice, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }
        if c > 0:
            supported_ious.append(iou)
            supported_dices.append(dice)
            supported_weights.append(gt_px)

    pixel_acc = float(np.trace(conf_mat) / max(1, conf_mat.sum()))
    macro_iou = float(np.mean(supported_ious)) if supported_ious else 0.0
    macro_dice = float(np.mean(supported_dices)) if supported_dices else 0.0
    sw_iou = float(np.average(supported_ious, weights=supported_weights)) if supported_weights else 0.0
    sw_dice = float(np.average(supported_dices, weights=supported_weights)) if supported_weights else 0.0

    # Aggregate Head B
    cl_p = cl_tp_p / max(1, cl_tp_p + cl_fp)
    cl_r = cl_tp_r / max(1, cl_tp_r + cl_fn)
    cl_f1 = (2 * cl_p * cl_r) / max(1e-8, cl_p + cl_r)
    epi_p = epi_tp / max(1, epi_tp + epi_fp)
    epi_r = epi_tp / max(1, epi_tp + epi_fn)
    epe_p = epe_tp / max(1, epe_tp + epe_fp)
    epe_r = epe_tp / max(1, epe_tp + epe_fn)
    aff_p = aff_tp / max(1, aff_tp + aff_fp)
    aff_r = aff_tp / max(1, aff_tp + aff_fn)
    aff_f1 = (2 * aff_p * aff_r) / max(1e-8, aff_p + aff_r)

    head_b = {
        "centerline_tol2px_precision": round(cl_p, 4),
        "centerline_tol2px_recall": round(cl_r, 4),
        "centerline_tol2px_f1": round(cl_f1, 4),
        "orientation_mean_deg_error": round(float(np.mean(orient_errs)), 2) if orient_errs else "N/A",
        "orientation_median_deg_error": round(float(np.median(orient_errs)), 2) if orient_errs else "N/A",
        "tangent_mean_deg_error": round(float(np.mean(tangent_errs)), 2) if tangent_errs else "N/A",
        "tangent_median_deg_error": round(float(np.median(tangent_errs)), 2) if tangent_errs else "N/A",
        "endpoint_interior_precision": round(epi_p, 4),
        "endpoint_interior_recall": round(epi_r, 4),
        "endpoint_exit_precision": round(epe_p, 4),
        "endpoint_exit_recall": round(epe_r, 4),
        "continuity_affinity_precision": round(aff_p, 4),
        "continuity_affinity_recall": round(aff_r, 4),
        "continuity_affinity_f1": round(aff_f1, 4),
    }

    head_c = {
        "evaluated_valid_images": cp_gt_cnt,
        "mean_error_px": round(float(np.mean(cp_errs)), 3) if cp_errs else "N/A",
        "median_error_px": round(float(np.median(cp_errs)), 3) if cp_errs else "N/A",
        "p90_error_px": round(float(np.percentile(cp_errs, 90)), 3) if cp_errs else "N/A",
        "recall_at_5px": round(cp_det_5 / max(1, cp_gt_cnt), 4),
        "recall_at_10px": round(cp_det_10 / max(1, cp_gt_cnt), 4),
        "detection_rate_thresh_0_30": round(cp_det_valid / max(1, cp_gt_cnt), 4),
        "false_positive_rate_on_invalid": round(cp_fp_invalid / cp_invalid_cnt, 4) if cp_invalid_cnt > 0 else "N/A (0 invalid-CP images in subset)",
    }

    return {
        "subset_name": subset_name,
        "num_images": len(indices),
        "head_a_segmentation": {
            "pixel_accuracy": round(pixel_acc, 4),
            "macro_mean_iou_supported_fg": round(macro_iou, 4),
            "macro_mean_dice_supported_fg": round(macro_dice, 4),
            "support_weighted_iou_fg": round(sw_iou, 4),
            "support_weighted_dice_fg": round(sw_dice, 4),
            "aggregation_note": "Macro averages equal-weight all foreground classes (1..15) with gt_pixels > 0; support-weighted averages weight by gt_pixels; zero-support classes are reported as N/A.",
            "per_class": per_class,
        },
        "head_b_structural": head_b,
        "head_c_contact_point": head_c,
        "confusion_matrix": conf_mat.tolist(),
        "per_image_rows": per_image_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Quantitative Evaluation for 16-Channel Mix Model.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml"))
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "06_models" / "ohe_structural" / "mix_16ch_v2" / "best_checkpoint.pth"))
    parser.add_argument("--compare-checkpoint", type=str, default=str(PROJECT_ROOT / "06_models" / "ohe_structural" / "mix_16ch" / "best_checkpoint.pth"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "final_evaluation"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    val_ds = OHEStructuralMixDataset("val", dataset_root=PROJECT_ROOT / cfg["dataset"]["root_dir"], aug_config={"enabled": False})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_idx = list(range(len(val_ds)))
    orig_idx = [i for i, im in enumerate(val_ds.images) if bool(im.get("is_original_benchmark", False))]
    mix_idx = [i for i, im in enumerate(val_ds.images) if str(im.get("source_dataset", "")) == "mix"]

    def load_m(ckpt_path: Path) -> Tuple[OHEStructuralModel16, Dict[str, Any]]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = OHEStructuralModel16(
            backbone_name=cfg["model"]["backbone"],
            pretrained=False,
            fpn_channels=int(cfg["model"]["fpn_channels"]),
            num_classes=16,
            contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
            carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
        )
        m.load_state_dict(ck["model_state_dict"], strict=True)
        return m, ck

    model_v2, ck_v2 = load_m(Path(args.checkpoint))
    res_126 = evaluate_subset(model_v2, val_ds, "merged_val_126", all_idx, save_visuals_dir=out_dir / "visuals")
    res_88 = evaluate_subset(model_v2, val_ds, "original_88", orig_idx, save_visuals_dir=None)
    res_38 = evaluate_subset(model_v2, val_ds, "mix_38", mix_idx, save_visuals_dir=None)

    model_v1, ck_v1 = load_m(Path(args.compare_checkpoint))
    res_v1_126 = evaluate_subset(model_v1, val_ds, "v1_epoch6_126", all_idx, save_visuals_dir=None)

    # Save CSVs
    with (out_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "val_images", "gt_pixels", "pred_pixels", "iou", "dice", "precision", "recall"])
        for cname, d in res_126["head_a_segmentation"]["per_class"].items():
            w.writerow([d["class_id"], cname, d["val_images"], d["gt_pixels"], d["pred_pixels"], d["iou"], d["dice"], d["precision"], d["recall"]])

    with (out_dir / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["image_id", "file_name", "scenario", "is_original_benchmark", "mean_fg_iou", "mean_fg_dice", "pixel_accuracy", "cp_error_px"]
        dw = csv.DictWriter(f, fieldnames=cols)
        dw.writeheader()
        dw.writerows(res_126["per_image_rows"])

    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        names = [val_ds.id_to_name[c] for c in range(16)]
        w.writerow(["gt \\ pred"] + names)
        for c, row in enumerate(res_126["confusion_matrix"]):
            w.writerow([names[c]] + row)

    # Save JSONs
    (out_dir / "head_b_metrics.json").write_text(json.dumps(res_126["head_b_structural"], indent=2), encoding="utf-8")
    (out_dir / "head_c_metrics.json").write_text(json.dumps(res_126["head_c_contact_point"], indent=2), encoding="utf-8")
    (out_dir / "original_88_benchmark.json").write_text(json.dumps({k: v for k, v in res_88.items() if k not in ("confusion_matrix", "per_image_rows")}, indent=2), encoding="utf-8")
    (out_dir / "mix_38_validation.json").write_text(json.dumps({k: v for k, v in res_38.items() if k not in ("confusion_matrix", "per_image_rows")}, indent=2), encoding="utf-8")

    summary = {
        "evaluated_checkpoint": str(args.checkpoint),
        "evaluated_epoch": int(ck_v2["epoch"]),
        "baseline_compare_checkpoint": str(args.compare_checkpoint),
        "baseline_compare_epoch": int(ck_v1["epoch"]),
        "merged_val_126": {k: v for k, v in res_126.items() if k not in ("confusion_matrix", "per_image_rows")},
        "original_88_summary": {
            "pixel_accuracy": res_88["head_a_segmentation"]["pixel_accuracy"],
            "macro_mean_iou_supported_fg": res_88["head_a_segmentation"]["macro_mean_iou_supported_fg"],
            "support_weighted_iou_fg": res_88["head_a_segmentation"]["support_weighted_iou_fg"],
            "cp_mean_error_px": res_88["head_c_contact_point"]["mean_error_px"],
        },
        "mix_38_summary": {
            "pixel_accuracy": res_38["head_a_segmentation"]["pixel_accuracy"],
            "macro_mean_iou_supported_fg": res_38["head_a_segmentation"]["macro_mean_iou_supported_fg"],
            "support_weighted_iou_fg": res_38["head_a_segmentation"]["support_weighted_iou_fg"],
            "cp_mean_error_px": res_38["head_c_contact_point"]["mean_error_px"],
        },
        "comparison_v1_ep6_vs_v2_ep12": {
            "v1_ep6_macro_iou": res_v1_126["head_a_segmentation"]["macro_mean_iou_supported_fg"],
            "v2_ep12_macro_iou": res_126["head_a_segmentation"]["macro_mean_iou_supported_fg"],
            "v1_ep6_sw_iou": res_v1_126["head_a_segmentation"]["support_weighted_iou_fg"],
            "v2_ep12_sw_iou": res_126["head_a_segmentation"]["support_weighted_iou_fg"],
            "v1_ep6_cp_mean_px": res_v1_126["head_c_contact_point"]["mean_error_px"],
            "v2_ep12_cp_mean_px": res_126["head_c_contact_point"]["mean_error_px"],
            "v1_ep6_cl_f1": res_v1_126["head_b_structural"]["centerline_tol2px_f1"],
            "v2_ep12_cl_f1": res_126["head_b_structural"]["centerline_tol2px_f1"],
        },
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    md = [
        "# OHE Structural Mix 16-Channel — Final Quantitative Evaluation Report",
        "",
        f"- **Evaluated Checkpoint:** `{args.checkpoint}` (Epoch {ck_v2['epoch']})",
        f"- **Comparison Baseline:** `{args.compare_checkpoint}` (Epoch {ck_v1['epoch']})",
        "",
        "## 1. Overall Summary (126 Val / 88 Orig / 38 Mix)",
        "",
        "| Subset | Images | Pixel Acc | Macro FG IoU | Support-Weighted FG IoU | Macro FG Dice | CP Mean Err (px) | CP Recall@5px |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Complete Val | 126 | {res_126['head_a_segmentation']['pixel_accuracy']:.4f} | {res_126['head_a_segmentation']['macro_mean_iou_supported_fg']:.4f} | {res_126['head_a_segmentation']['support_weighted_iou_fg']:.4f} | {res_126['head_a_segmentation']['macro_mean_dice_supported_fg']:.4f} | {res_126['head_c_contact_point']['mean_error_px']} | {res_126['head_c_contact_point']['recall_at_5px']:.4f} |",
        f"| Original Benchmark | 88 | {res_88['head_a_segmentation']['pixel_accuracy']:.4f} | {res_88['head_a_segmentation']['macro_mean_iou_supported_fg']:.4f} | {res_88['head_a_segmentation']['support_weighted_iou_fg']:.4f} | {res_88['head_a_segmentation']['macro_mean_dice_supported_fg']:.4f} | {res_88['head_c_contact_point']['mean_error_px']} | {res_88['head_c_contact_point']['recall_at_5px']:.4f} |",
        f"| Mix Validation | 38 | {res_38['head_a_segmentation']['pixel_accuracy']:.4f} | {res_38['head_a_segmentation']['macro_mean_iou_supported_fg']:.4f} | {res_38['head_a_segmentation']['support_weighted_iou_fg']:.4f} | {res_38['head_a_segmentation']['macro_mean_dice_supported_fg']:.4f} | {res_38['head_c_contact_point']['mean_error_px']} | {res_38['head_c_contact_point']['recall_at_5px']:.4f} |",
        "",
        "## 2. Epoch 6 (`mix_16ch`) vs Epoch 12 (`mix_16ch_v2`) Comparison (126 Val)",
        "",
        f"- Macro FG IoU: `{res_v1_126['head_a_segmentation']['macro_mean_iou_supported_fg']:.4f}` → `{res_126['head_a_segmentation']['macro_mean_iou_supported_fg']:.4f}`",
        f"- Support-Weighted FG IoU: `{res_v1_126['head_a_segmentation']['support_weighted_iou_fg']:.4f}` → `{res_126['head_a_segmentation']['support_weighted_iou_fg']:.4f}`",
        f"- Centerline F1 (@2px): `{res_v1_126['head_b_structural']['centerline_tol2px_f1']:.4f}` → `{res_126['head_b_structural']['centerline_tol2px_f1']:.4f}`",
        f"- Contact-Point Mean Error: `{res_v1_126['head_c_contact_point']['mean_error_px']}` px → `{res_126['head_c_contact_point']['mean_error_px']}` px",
        "",
        "## 3. Head B & Head C Metrics (126 Val)",
        "```json",
        json.dumps({"head_b": res_126["head_b_structural"], "head_c": res_126["head_c_contact_point"]}, indent=2),
        "```",
    ]
    (out_dir / "evaluation_report.md").write_text("\n".join(md), encoding="utf-8")
    print("[DONE] Saved full evaluation deliverables to", out_dir)


if __name__ == "__main__":
    main()
