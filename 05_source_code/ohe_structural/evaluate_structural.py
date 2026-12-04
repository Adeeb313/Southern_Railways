"""
evaluate_structural.py
----------------------
Validation evaluation pipeline for the OHE Structural Understanding Model.
Strictly evaluates on the approved validation split (`val_coco_iter3.json`, 88 images;
test split is never used).

Reports:
  - Segmentation: Overall & per-class IoU/Dice (`N/A` for classes with 0 GT instances)
    and Normal/Bridge/Mast scenario breakdown.
  - Wire Continuity: Centerline Precision, Recall, F1 (2-px tolerance), Direction angular
    error & accuracy on valid skeleton pixels, Endpoint detection Precision & Recall (5-px).
  - Contact Point: Mean & median Euclidean localization error (px in 640x480),
    detection Precision & Recall at 5-px and 10-px tolerances.
  - CPU inference latency (ms/frame).
  - Visual overlays (segmentation, wire centerlines, contact points).
  - Direct Baseline vs Full Multi-Task comparison mode (`--compare-baseline`, `--compare-full`).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))
if str(MOBILESAM_SRC) not in sys.path:
    sys.path.append(str(MOBILESAM_SRC))

from mlflow_utils import (
    log_artifact_file,
    log_metrics_dict,
    log_nested_dict_params,
    log_reproducibility_metadata,
    mlflow_run_context,
)
if str(MOBILESAM_SRC) not in sys.path:
    sys.path.append(str(MOBILESAM_SRC))

from dataset import OHEStructuralDataset, load_project_class_mapping
from heads import OHEStructuralModel
from visualize_predictions import resolve_image_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ohe_structural_eval")


def extract_peaks(prob_map: np.ndarray, threshold: float = 0.3, min_dist: int = 5) -> List[Tuple[int, int, float]]:
    """Extracts local maximum keypoints above threshold via 3x3 max-pooling NMS."""
    k = 2 * min_dist + 1
    dilated = cv2.dilate(prob_map, np.ones((k, k), dtype=np.uint8))
    peaks_mask = (prob_map == dilated) & (prob_map >= threshold)
    ys, xs = np.where(peaks_mask)
    pts = [(int(x), int(y), float(prob_map[y, x])) for y, x in zip(ys, xs)]
    pts.sort(key=lambda t: t[2], reverse=True)
    return pts


def match_points_pr(
    pred_pts: List[Tuple[int, int, float]],
    gt_pts: List[Tuple[int, int]],
    tol_px: float,
) -> Tuple[int, int, int]:
    """Greedy 1-to-1 point matching within tol_px. Returns (tp, fp, fn)."""
    if not pred_pts and not gt_pts:
        return 0, 0, 0
    if not pred_pts:
        return 0, 0, len(gt_pts)
    if not gt_pts:
        return 0, len(pred_pts), 0

    used_gt = set()
    tp = 0
    for px, py, _ in pred_pts:
        best_j = -1
        best_d = tol_px + 1.0
        for j, (gx, gy) in enumerate(gt_pts):
            if j in used_gt:
                continue
            d = float(np.hypot(px - gx, py - gy))
            if d <= tol_px and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
    fp = len(pred_pts) - tp
    fn = len(gt_pts) - tp
    return tp, fp, fn


def compute_centerline_2px_prf(pred_bin: np.ndarray, gt_skel: np.ndarray) -> Tuple[int, int, int]:
    """Computes TP_prec, FP, TP_rec, FN at 2-px tolerance; returns (tp_p, n_pred, tp_r, n_gt)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # radius 2px
    gt_dil = cv2.dilate(gt_skel.astype(np.uint8), kernel) > 0
    pred_dil = cv2.dilate(pred_bin.astype(np.uint8), kernel) > 0

    n_pred = int(pred_bin.sum())
    n_gt = int(gt_skel.sum())
    tp_prec = int(np.logical_and(pred_bin, gt_dil).sum())
    tp_rec = int(np.logical_and(gt_skel, pred_dil).sum())
    return tp_prec, n_pred, tp_rec, n_gt


def evaluate_checkpoint(cfg: Dict[str, Any], ckpt_path: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(int(cfg["training"].get("cpu_threads", 4)))
    _, id_to_name = load_project_class_mapping(PROJECT_ROOT / "model_class_mapping.json")

    model = OHEStructuralModel(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,  # Weights loaded directly from checkpoint
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=int(cfg["classes"]["num_classes"]),
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
        pantograph_body_id=int(cfg["classes"]["pantograph_class_id"]),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    val_ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["val_coco"],
        targets_dir=PROJECT_ROOT / cfg["dataset"]["targets_dir"],
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # Accumulators
    class_inter = defaultdict(int)
    class_union = defaultdict(int)
    class_pred_area = defaultdict(int)
    class_gt_area = defaultdict(int)

    scen_ious = defaultdict(list)
    scen_dices = defaultdict(list)

    cl_tp_p = cl_n_pred = cl_tp_r = cl_n_gt = 0
    dir_errors_deg: List[float] = []
    ep_tp = ep_fp = ep_fn = 0

    cp_l2_errors: List[float] = []
    cp5_tp = cp5_fp = cp5_fn = 0
    cp10_tp = cp10_fp = cp10_fn = 0

    latencies_ms: List[float] = []
    vis_saved = defaultdict(int)

    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            t0 = time.perf_counter()
            preds = model(batch["image"])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            scen = batch["scenario"][0]
            img_id = int(batch["image_id"][0])
            panto_valid = bool(batch["pantograph_valid"][0].item())
            cp_valid = bool(batch["contact_point_valid"][0].item())

            seg_pred = preds["seg_logits"][0].argmax(dim=0).cpu().numpy()
            seg_gt = batch["seg_mask"][0].cpu().numpy()

            frame_ious, frame_dices = [], []
            for cid in range(1, 17):
                if cid == 16 and not panto_valid:
                    continue
                gt_c = seg_gt == cid
                p_c = seg_pred == cid
                inter = int(np.logical_and(p_c, gt_c).sum())
                union = int(np.logical_or(p_c, gt_c).sum())
                gt_a = int(gt_c.sum())
                p_a = int(p_c.sum())
                class_inter[cid] += inter
                class_union[cid] += union
                class_pred_area[cid] += p_a
                class_gt_area[cid] += gt_a
                if gt_a > 0:
                    frame_ious.append(inter / max(1, union))
                    frame_dices.append((2.0 * inter) / max(1, p_a + gt_a))

            if frame_ious:
                scen_ious[scen].append(float(np.mean(frame_ious)))
                scen_dices[scen].append(float(np.mean(frame_dices)))

            # Head B: Centerline 2-px tolerance, Direction error, Endpoints
            cl_prob = torch.sigmoid(preds["centerline_logits"][0, 0]).cpu().numpy()
            cl_pred = cl_prob > 0.5
            gt_skel = batch["wire_skeleton"][0].cpu().numpy() > 0.5
            tp_p, np_p, tp_r, ng_t = compute_centerline_2px_prf(cl_pred, gt_skel)
            cl_tp_p += tp_p
            cl_n_pred += np_p
            cl_tp_r += tp_r
            cl_n_gt += ng_t

            # Direction angular error on valid skeleton pixels
            pred_undir = preds["orientation_undirected"][0].cpu().numpy()
            gt_undir = batch["orientation_undirected"][0].cpu().numpy()
            valid_dir = gt_skel & (np.linalg.norm(gt_undir, axis=0) > 0.5)
            if np.any(valid_dir):
                dot = np.clip((pred_undir[:, valid_dir] * gt_undir[:, valid_dir]).sum(axis=0), -1.0, 1.0)
                # Doubled angle error / 2 -> [0, 90] deg
                ang_err = np.degrees(np.arccos(dot)) * 0.5
                dir_errors_deg.extend(ang_err.tolist())

            # Interior endpoints
            ep_prob = torch.sigmoid(preds["endpoint_interior_logits"][0, 0]).cpu().numpy()
            ep_gt_hm = batch["endpoint_interior_heatmap"][0].cpu().numpy()
            pred_eps = extract_peaks(ep_prob, threshold=0.35, min_dist=4)
            gt_eps = [(x, y) for x, y, _ in extract_peaks(ep_gt_hm, threshold=0.95, min_dist=2)]
            tp, fp, fn = match_points_pr(pred_eps, gt_eps, tol_px=5.0)
            ep_tp += tp
            ep_fp += fp
            ep_fn += fn

            # Head C: Contact Point
            cp_prob = torch.sigmoid(preds["contact_point_logits"][0, 0]).cpu().numpy()
            cp_gt_hm = batch["contact_point_heatmap"][0].cpu().numpy()
            if cp_valid and cp_gt_hm.max() >= 0.9:
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                cp_l2_errors.append(float(np.hypot(px - gx, py - gy)))

                pred_cps = extract_peaks(cp_prob, threshold=0.30, min_dist=10)[:1]
                t5, f5, n5 = match_points_pr(pred_cps, [(int(gx), int(gy))], tol_px=5.0)
                t10, f10, n10 = match_points_pr(pred_cps, [(int(gx), int(gy))], tol_px=10.0)
                cp5_tp += t5; cp5_fp += f5; cp5_fn += n5
                cp10_tp += t10; cp10_fp += f10; cp10_fn += n10

            # Save 2 visualizations per scenario
            if vis_saved[scen] < 2:
                vis_saved[scen] += 1
                im_info = val_ds.images[idx]
                rgb = np.array(Image.open(resolve_image_path(im_info["file_name"], PROJECT_ROOT)).convert("RGB"))
                fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)
                axes[0].imshow(rgb); axes[0].set_title(f"{scen.upper()} #{img_id} Original"); axes[0].axis("off")
                axes[1].imshow(seg_pred, cmap="tab20", vmin=0, vmax=16); axes[1].set_title("Head A: Seg Prediction"); axes[1].axis("off")
                axes[2].imshow(rgb)
                axes[2].imshow(cl_prob, cmap="hot", alpha=0.45)
                py, px = np.unravel_index(np.argmax(cp_prob), cp_prob.shape)
                axes[2].scatter([px], [py], c="lime", s=70, marker="+", linewidths=2, label="Pred CP")
                if cp_valid and cp_gt_hm.max() >= 0.9:
                    gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                    axes[2].scatter([gx], [gy], c="cyan", s=50, marker="o", facecolors="none", linewidths=2, label="GT CP")
                axes[2].set_title("Head B Centerline & Head C CP"); axes[2].axis("off")
                fig.tight_layout()
                plt.savefig(vis_dir / f"eval_{scen}_id_{img_id}.png", bbox_inches="tight")
                plt.close(fig)

    # Aggregate per-class segmentation (reporting "N/A" when GT area == 0)
    per_class: Dict[str, Any] = {}
    valid_ious, valid_dices = [], []
    for cid in range(1, 17):
        cname = id_to_name[cid]
        if class_gt_area[cid] == 0:
            per_class[cname] = {"iou": "N/A", "dice": "N/A", "gt_pixels": 0}
        else:
            iou = class_inter[cid] / max(1, class_union[cid])
            dice = (2.0 * class_inter[cid]) / max(1, class_pred_area[cid] + class_gt_area[cid])
            per_class[cname] = {"iou": round(iou, 4), "dice": round(dice, 4), "gt_pixels": class_gt_area[cid]}
            valid_ious.append(iou)
            valid_dices.append(dice)

    cl_prec = cl_tp_p / max(1, cl_n_pred)
    cl_rec = cl_tp_r / max(1, cl_n_gt)
    cl_f1 = (2 * cl_prec * cl_rec) / max(1e-7, cl_prec + cl_rec)

    ep_prec = ep_tp / max(1, ep_tp + ep_fp)
    ep_rec = ep_rec = ep_tp / max(1, ep_tp + ep_fn)

    report = {
        "checkpoint": str(ckpt_path),
        "val_images": len(val_ds),
        "segmentation": {
            "overall_mean_iou": round(float(np.mean(valid_ious)), 4) if valid_ious else 0.0,
            "overall_mean_dice": round(float(np.mean(valid_dices)), 4) if valid_dices else 0.0,
            "by_class": per_class,
            "by_scenario": {
                s: {"mean_iou": round(float(np.mean(scen_ious[s])), 4), "mean_dice": round(float(np.mean(scen_dices[s])), 4)}
                for s in sorted(scen_ious.keys())
            },
        },
        "wire_continuity": {
            "centerline_2px_precision": round(cl_prec, 4),
            "centerline_2px_recall": round(cl_rec, 4),
            "centerline_2px_f1": round(cl_f1, 4),
            "direction_mean_error_deg": round(float(np.mean(dir_errors_deg)), 2) if dir_errors_deg else "N/A",
            "direction_acc_within_15deg": round(float(np.mean(np.array(dir_errors_deg) <= 15.0)), 4) if dir_errors_deg else "N/A",
            "endpoint_5px_precision": round(ep_prec, 4),
            "endpoint_5px_recall": round(ep_rec, 4),
        },
        "contact_point": {
            "mean_error_px": round(float(np.mean(cp_l2_errors)), 2) if cp_l2_errors else "N/A",
            "median_error_px": round(float(np.median(cp_l2_errors)), 2) if cp_l2_errors else "N/A",
            "precision_5px": round(cp5_tp / max(1, cp5_tp + cp5_fp), 4),
            "recall_5px": round(cp5_tp / max(1, cp5_tp + cp5_fn), 4),
            "precision_10px": round(cp10_tp / max(1, cp10_tp + cp10_fp), 4),
            "recall_10px": round(cp10_tp / max(1, cp10_tp + cp10_fn), 4),
        },
        "cpu_inference_ms_per_image": round(float(np.mean(latencies_ms)), 2),
    }

    with open(out_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(out_dir / "class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_name", "iou", "dice", "gt_pixels"])
        for cname, stats in per_class.items():
            w.writerow([cname, stats["iou"], stats["dice"], stats["gt_pixels"]])

    logger.info(f"Evaluation report saved to {out_dir / 'evaluation_report.json'}")
    exp_cfg = cfg.get("experiment", {})
    with mlflow_run_context(
        run_name=f"{exp_cfg.get('run_name', 'ohe_structural')}_eval",
        tracking_uri=exp_cfg.get("tracking_uri", "07_experiments/mlruns"),
        experiment_name=exp_cfg.get("name", "OHE_Structural_Understanding"),
        tags={
            "model_family": "ohe_structural",
            "model_architecture": str(cfg["model"]["backbone"]),
            "training_iteration": str(cfg["pipeline"]["version"]),
            "dataset_split": "val",
        },
    ):
        log_reproducibility_metadata(
            config_path=cfg.get("_config_path"),
            dataset_paths={"val_coco": PROJECT_ROOT / cfg["dataset"]["val_coco"]},
            dvc_lock_path="dvc.lock",
        )
        log_nested_dict_params({"checkpoint": str(ckpt_path.name), "split": "val"})
        log_metrics_dict({
            "val_seg_mean_iou": report["segmentation"]["overall_mean_iou"],
            "val_cp_recall_5px": report["contact_point"]["recall_5px"],
            "val_cp_recall_10px": report["contact_point"]["recall_10px"],
            "val_centerline_f1": report["wire_continuity"]["centerline_2px_f1"],
        })
        log_artifact_file(out_dir / "evaluation_report.json", artifact_path="reports")
        log_artifact_file(out_dir / "class_metrics.csv", artifact_path="reports")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OHE Structural Model on validation split.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--compare-baseline", type=str, default=None, help="Path to baseline evaluation_report.json")
    parser.add_argument("--compare-full", type=str, default=None, help="Path to full multitask evaluation_report.json")
    args = parser.parse_args()

    if args.compare_baseline and args.compare_full:
        b = json.load(open(PROJECT_ROOT / args.compare_baseline, encoding="utf-8"))
        f = json.load(open(PROJECT_ROOT / args.compare_full, encoding="utf-8"))
        comp = {
            "seg_mean_iou": {"baseline": b["segmentation"]["overall_mean_iou"], "full": f["segmentation"]["overall_mean_iou"]},
            "cp_mean_err_px": {"baseline": b["contact_point"]["mean_error_px"], "full": f["contact_point"]["mean_error_px"]},
            "cp_recall_5px": {"baseline": b["contact_point"]["recall_5px"], "full": f["contact_point"]["recall_5px"]},
            "centerline_f1": {"baseline": b["wire_continuity"]["centerline_2px_f1"], "full": f["wire_continuity"]["centerline_2px_f1"]},
        }
        print(json.dumps(comp, indent=2))
        return

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = args.config
    ckpt = PROJECT_ROOT / (args.checkpoint or (Path(cfg["training"]["save_dir"]) / "best_checkpoint.pth"))
    out_dir = PROJECT_ROOT / (args.output_dir or cfg["outputs"]["output_dir"])
    evaluate_checkpoint(cfg, ckpt, out_dir)


if __name__ == "__main__":
    main()
