"""
Phase 3B.2.1: Proper COCO Bounding Box & Instance Segmentation Evaluation.

Evaluates the trained Mask R-CNN ResNet-50-FPN checkpoint on the 88 validation
images (04_datasets/model_ready/val_coco_model_ready.json) without accessing
the test dataset.

Implements:
1. COCO Bounding Box evaluation (AP@[0.50:0.95], AP@0.50, AP@0.75, AR, per-class AP)
   using pycocotools at score_threshold=0.001.
2. COCO Instance Segmentation evaluation (mask RLE encoding, Fortran-contiguous).
3. Operating-point evaluation at confidence >= 0.50 and IoU >= 0.50 (1-to-1 matching).
4. Rare-class handling (N/A for 0-GT classes, statistical reliability flags).
5. Visualizations (GT vs Pred overlays for Normal/Bridge/Mast, score distribution,
   per-class AP chart, PR curves, BBox vs Segm comparison).
6. MLflow logging in a separate evaluation run linked to training_run_id.

Usage:
    python 05_source_code/models/evaluate_baseline.py
"""

import sys
import os
import csv
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgb
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from mobilesam.mlflow_utils import log_reproducibility_metadata
from pycocotools import mask as mask_util
import mlflow

project_root = Path(r"C:\AiSpry")
source_code_dir = project_root / "05_source_code"
if str(source_code_dir) not in sys.path:
    sys.path.insert(0, str(source_code_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.dataset import get_ohe_dataloader
from models.model_factory import get_ohe_maskrcnn_model

COLOR_PALETTE = [
    "#E6194B", "#3CB44B", "#FFE119", "#4363D8", "#F58231",
    "#911EB4", "#42D4F4", "#F032E6", "#BFEF45", "#FABED4",
    "#469990", "#DCBEFF", "#9A6324", "#FFFAC8", "#800000",
]


def compute_box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def extract_coco_summary(coco_eval: COCOeval) -> Dict[str, float]:
    """Extract standard 12 COCOeval summary metrics."""
    s = coco_eval.stats
    return {
        "AP_50_95": round(float(s[0]), 5),
        "AP_50": round(float(s[1]), 5),
        "AP_75": round(float(s[2]), 5),
        "AP_small": round(float(s[3]), 5),
        "AP_medium": round(float(s[4]), 5),
        "AP_large": round(float(s[5]), 5),
        "AR_max1": round(float(s[6]), 5),
        "AR_max10": round(float(s[7]), 5),
        "AR_max100": round(float(s[8]), 5),
        "AR_small": round(float(s[9]), 5),
        "AR_medium": round(float(s[10]), 5),
        "AR_large": round(float(s[11]), 5),
    }


def extract_per_class_ap(coco_eval: COCOeval, cat_ids: List[int]) -> Dict[int, Any]:
    """Extract per-class AP@[0.50:0.95] and AP@0.50 from COCOeval precision tensor."""
    # precision shape: [T=10, R=101, K=num_cats, A=4, M=3]
    prec = coco_eval.eval["precision"]
    per_class = {}
    for k_idx, cat_id in enumerate(cat_ids):
        p_all = prec[:, :, k_idx, 0, 2]
        valid_all = p_all[p_all > -1]
        ap_50_95 = round(float(np.mean(valid_all)), 5) if valid_all.size > 0 else "N/A"

        p_50 = prec[0, :, k_idx, 0, 2]
        valid_50 = p_50[p_50 > -1]
        ap_50 = round(float(np.mean(valid_50)), 5) if valid_50.size > 0 else "N/A"

        per_class[cat_id] = {"AP_50_95": ap_50_95, "AP_50": ap_50}
    return per_class


def render_gt_vs_pred(
    img_tensor: torch.Tensor,
    gt_target: Dict[str, torch.Tensor],
    pred_out: Dict[str, torch.Tensor],
    tv_id_to_name: Dict[str, str],
    title: str,
    save_path: Path,
    score_thresh: float = 0.5,
):
    """Render side-by-side Ground Truth vs Predicted masks and bounding boxes."""
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)

    # Left: Ground Truth
    ax_gt = axes[0]
    ax_gt.imshow(img_np)
    gt_boxes = gt_target["boxes"].cpu().numpy()
    gt_labels = gt_target["labels"].cpu().numpy()
    gt_masks = gt_target["masks"].cpu().numpy()
    gt_overlay = np.zeros((*img_np.shape[:2], 4), dtype=np.float32)

    for i in range(len(gt_boxes)):
        lbl = int(gt_labels[i])
        color_hex = COLOR_PALETTE[(lbl - 1) % len(COLOR_PALETTE)]
        gt_overlay[gt_masks[i] == 1] = [*to_rgb(color_hex), 0.4]
        x1, y1, x2, y2 = gt_boxes[i]
        ax_gt.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.5, edgecolor=color_hex, facecolor="none"))
        ax_gt.text(x1, max(y1 - 3, 10), tv_id_to_name.get(str(lbl), str(lbl)), color="white", fontsize=7,
                   bbox=dict(boxstyle="square,pad=0.15", facecolor=color_hex, alpha=0.8, edgecolor="none"))
    ax_gt.imshow(gt_overlay)
    ax_gt.set_title(f"Ground Truth ({len(gt_boxes)} instances)", fontsize=10, fontweight="bold")
    ax_gt.axis("off")

    # Right: Predictions (score >= score_thresh)
    ax_pr = axes[1]
    ax_pr.imshow(img_np)
    scores = pred_out["scores"].cpu().numpy()
    keep = scores >= score_thresh
    pr_boxes = pred_out["boxes"].cpu().numpy()[keep]
    pr_labels = pred_out["labels"].cpu().numpy()[keep]
    pr_scores = scores[keep]
    pr_masks = (pred_out["masks"].cpu().numpy()[keep, 0] >= 0.5).astype(np.uint8)
    pr_overlay = np.zeros((*img_np.shape[:2], 4), dtype=np.float32)

    for i in range(len(pr_boxes)):
        lbl = int(pr_labels[i])
        color_hex = COLOR_PALETTE[(lbl - 1) % len(COLOR_PALETTE)]
        pr_overlay[pr_masks[i] == 1] = [*to_rgb(color_hex), 0.4]
        x1, y1, x2, y2 = pr_boxes[i]
        ax_pr.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.5, edgecolor=color_hex, facecolor="none"))
        cls_name = tv_id_to_name.get(str(lbl), str(lbl))
        ax_pr.text(x1, max(y1 - 3, 10), f"{cls_name} {pr_scores[i]:.2f}", color="white", fontsize=7,
                   bbox=dict(boxstyle="square,pad=0.15", facecolor=color_hex, alpha=0.8, edgecolor="none"))
    ax_pr.imshow(pr_overlay)
    ax_pr.set_title(f"Predictions >= {score_thresh:.2f} ({len(pr_boxes)} instances)", fontsize=10, fontweight="bold")
    ax_pr.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def evaluate_baseline(
    config_rel_path: str = "configs/train_baseline_config.yaml",
    coco_score_threshold: float = 0.001,
    operating_score_threshold: float = 0.5,
    operating_iou_threshold: float = 0.5,
    training_run_id: str = "197ca9a93936412abea62811e388fe7c",
):
    config_path = project_root / config_rel_path
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    mapping_path = project_root / config["data"]["mapping_file"]
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    tv_id_to_name = mapping["torchvision_id_to_name"]
    model_idx_to_name = mapping["model_index_to_name"]
    name_to_model_idx = mapping["name_to_model_index"]

    eval_dir = project_root / config["checkpoint"]["output_dir"] / "evaluation"
    vis_dir = eval_dir / "prediction_visualizations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config["training"].get("device", "cpu"))
    checkpoint_path = project_root / config["checkpoint"]["save_dir"] / config["checkpoint"]["checkpoint_name"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = get_ohe_maskrcnn_model(num_classes=config["model"]["num_classes"], pretrained=False)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    val_coco_path = project_root / config["data"]["val_annotation_file"]
    coco_gt = COCO(str(val_coco_path))
    val_loader = get_ohe_dataloader(
        split="val",
        batch_size=1,
        shuffle=False,
        num_workers=0,
        use_model_ready_json=True,
        project_root=str(project_root),
    )

    bbox_detections = []
    segm_detections = []
    all_scores = []
    pred_counts_coco = {int(k): 0 for k in model_idx_to_name.keys()}
    pred_counts_op = {int(k): 0 for k in model_idx_to_name.keys()}
    gt_counts = {int(k): 0 for k in model_idx_to_name.keys()}
    op_stats = {int(k): {"tp": 0, "fp": 0, "fn": 0} for k in model_idx_to_name.keys()}

    scenario_samples = {"normal": None, "bridge": None, "mast": None}
    img_id_to_meta = {img["id"]: img for img in coco_gt.dataset["images"]}

    t0 = time.time()
    with torch.no_grad():
        for images, targets in val_loader:
            images_dev = [img.to(device) for img in images]
            outputs = model(images_dev)

            for img_tensor, tgt, out in zip(images, targets, outputs):
                image_id = int(tgt["image_id"].item())
                gt_boxes = tgt["boxes"].cpu().numpy()
                gt_labels_tv = tgt["labels"].cpu().numpy()

                # Count GT per contiguous category_id (torchvision_label - 1)
                for lbl_tv in gt_labels_tv:
                    cat_id = int(lbl_tv) - 1
                    gt_counts[cat_id] = gt_counts.get(cat_id, 0) + 1

                scores = out["scores"].cpu().numpy()
                boxes = out["boxes"].cpu().numpy()
                labels_tv = out["labels"].cpu().numpy()
                masks_prob = out["masks"].cpu().numpy()  # [N, 1, H, W]

                all_scores.extend(scores.tolist())

                # Capture representative scenario samples
                meta = img_id_to_meta.get(image_id, {})
                subset = str(meta.get("original_subset", "")).lower()
                if subset in scenario_samples and scenario_samples[subset] is None:
                    scenario_samples[subset] = (image_id, img_tensor, tgt, out)

                # 1. COCOeval detections (low score threshold 0.001)
                keep_coco = scores >= coco_score_threshold
                for box, lbl_tv, sc, m_prob in zip(
                    boxes[keep_coco], labels_tv[keep_coco], scores[keep_coco], masks_prob[keep_coco]
                ):
                    cat_id = int(lbl_tv) - 1
                    if str(cat_id) not in model_idx_to_name:
                        continue
                    pred_counts_coco[cat_id] += 1
                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    bbox_xywh = [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]

                    bbox_detections.append({
                        "image_id": image_id,
                        "category_id": cat_id,
                        "bbox": bbox_xywh,
                        "score": float(sc),
                    })

                    binary_mask = (m_prob[0] >= 0.5).astype(np.uint8)
                    rle = mask_util.encode(np.asfortranarray(binary_mask))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    segm_detections.append({
                        "image_id": image_id,
                        "category_id": cat_id,
                        "segmentation": rle,
                        "score": float(sc),
                    })

                # 2. Operating-point 1-to-1 matching (score >= 0.50, IoU >= 0.50)
                keep_op = scores >= operating_score_threshold
                op_boxes = boxes[keep_op]
                op_labels_tv = labels_tv[keep_op]
                op_scores = scores[keep_op]

                for cat_id in op_stats.keys():
                    tv_lbl = cat_id + 1
                    gt_idx = np.where(gt_labels_tv == tv_lbl)[0]
                    pr_idx = np.where(op_labels_tv == tv_lbl)[0]
                    pred_counts_op[cat_id] += len(pr_idx)

                    if len(gt_idx) == 0 and len(pr_idx) == 0:
                        continue
                    if len(gt_idx) == 0:
                        op_stats[cat_id]["fp"] += len(pr_idx)
                        continue
                    if len(pr_idx) == 0:
                        op_stats[cat_id]["fn"] += len(gt_idx)
                        continue

                    # Greedy matching by descending confidence
                    pr_sorted = pr_idx[np.argsort(-op_scores[pr_idx])]
                    matched_gt = set()
                    tp = 0
                    for p_i in pr_sorted:
                        best_iou = 0.0
                        best_g = -1
                        for g_i in gt_idx:
                            if g_i in matched_gt:
                                continue
                            iou = compute_box_iou(op_boxes[p_i], gt_boxes[g_i])
                            if iou > best_iou:
                                best_iou = iou
                                best_g = g_i
                        if best_iou >= operating_iou_threshold and best_g != -1:
                            matched_gt.add(best_g)
                            tp += 1
                    fp = len(pr_sorted) - tp
                    fn = len(gt_idx) - tp
                    op_stats[cat_id]["tp"] += tp
                    op_stats[cat_id]["fp"] += fp
                    op_stats[cat_id]["fn"] += fn

    eval_time = round(time.time() - t0, 2)

    # Run COCOeval for BBox and Segmentation
    cat_ids = sorted([int(k) for k in model_idx_to_name.keys()])

    coco_dt_bbox = coco_gt.loadRes(bbox_detections) if bbox_detections else coco_gt.loadRes([])
    coco_eval_bbox = COCOeval(coco_gt, coco_dt_bbox, iouType="bbox")
    coco_eval_bbox.evaluate()
    coco_eval_bbox.accumulate()
    coco_eval_bbox.summarize()
    bbox_summary = extract_coco_summary(coco_eval_bbox)
    bbox_per_class = extract_per_class_ap(coco_eval_bbox, cat_ids)

    coco_dt_segm = coco_gt.loadRes(segm_detections) if segm_detections else coco_gt.loadRes([])
    coco_eval_segm = COCOeval(coco_gt, coco_dt_segm, iouType="segm")
    coco_eval_segm.evaluate()
    coco_eval_segm.accumulate()
    coco_eval_segm.summarize()
    segm_summary = extract_coco_summary(coco_eval_segm)
    segm_per_class = extract_per_class_ap(coco_eval_segm, cat_ids)

    # Save COCO JSONs
    with open(eval_dir / "coco_bbox_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"overall": bbox_summary, "score_threshold": coco_score_threshold, "evaluation_time_seconds": eval_time}, f, indent=2)
    with open(eval_dir / "coco_segmentation_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"overall": segm_summary, "score_threshold": coco_score_threshold, "evaluation_time_seconds": eval_time}, f, indent=2)

    # Operating-point summary
    total_tp = sum(v["tp"] for v in op_stats.values())
    total_fp = sum(v["fp"] for v in op_stats.values())
    total_fn = sum(v["fn"] for v in op_stats.values())
    overall_prec = round(total_tp / (total_tp + total_fp), 5) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = round(total_tp / (total_tp + total_fn), 5) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = round(2 * overall_prec * overall_rec / (overall_prec + overall_rec), 5) if (overall_prec + overall_rec) > 0 else 0.0

    operating_summary = {
        "confidence_threshold": operating_score_threshold,
        "iou_threshold": operating_iou_threshold,
        "overall": {"TP": total_tp, "FP": total_fp, "FN": total_fn, "precision": overall_prec, "recall": overall_rec, "f1": overall_f1},
        "per_class": {},
    }

    # Per-class CSV & Operating-Point details
    csv_rows = []
    for cid in cat_ids:
        cname = model_idx_to_name[str(cid)]
        gt_n = gt_counts[cid]
        tp, fp, fn = op_stats[cid]["tp"], op_stats[cid]["fp"], op_stats[cid]["fn"]
        if gt_n == 0:
            b_ap, b_ap50 = "N/A", "N/A"
            s_ap, s_ap50 = "N/A", "N/A"
            prec_op, rec_op, f1_op = "N/A", "N/A", "N/A"
            reliability = "no_val_instances"
        else:
            b_ap = bbox_per_class[cid]["AP_50_95"]
            b_ap50 = bbox_per_class[cid]["AP_50"]
            s_ap = segm_per_class[cid]["AP_50_95"]
            s_ap50 = segm_per_class[cid]["AP_50"]
            prec_op = round(tp / (tp + fp), 5) if (tp + fp) > 0 else 0.0
            rec_op = round(tp / (tp + fn), 5) if (tp + fn) > 0 else 0.0
            f1_op = round(2 * prec_op * rec_op / (prec_op + rec_op), 5) if (prec_op + rec_op) > 0 else 0.0
            reliability = "unreliable_rare_class" if gt_n < 10 else "reliable"

        operating_summary["per_class"][cname] = {"TP": tp, "FP": fp, "FN": fn, "precision": prec_op, "recall": rec_op, "f1": f1_op}
        csv_rows.append({
            "category_id": cid,
            "class_name": cname,
            "gt_instances": gt_n,
            "pred_instances_coco_0.001": pred_counts_coco[cid],
            "pred_instances_op_0.5": pred_counts_op[cid],
            "bbox_AP_50_95": b_ap,
            "bbox_AP_50": b_ap50,
            "segm_AP_50_95": s_ap,
            "segm_AP_50": s_ap50,
            "op_precision_0.5": prec_op,
            "op_recall_0.5": rec_op,
            "op_f1_0.5": f1_op,
            "statistical_reliability": reliability,
        })

    with open(eval_dir / "operating_point_metrics.json", "w", encoding="utf-8") as f:
        json.dump(operating_summary, f, indent=2)

    with open(eval_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Visualizations
    for subset, sample in scenario_samples.items():
        if sample is not None:
            img_id, img_t, tgt, out = sample
            render_gt_vs_pred(
                img_t, tgt, out, tv_id_to_name,
                title=f"Validation {subset.capitalize()} Scenario (Image ID {img_id})",
                save_path=vis_dir / f"gt_vs_pred_{subset}_img_{img_id}.png",
                score_thresh=operating_score_threshold,
            )

    # Confidence score distribution
    plt.figure(figsize=(8, 5), dpi=150)
    plt.hist(all_scores, bins=30, color="#4363D8", edgecolor="black", alpha=0.8)
    plt.axvline(operating_score_threshold, color="red", linestyle="--", label=f"Operating Threshold ({operating_score_threshold})")
    plt.title("Validation Prediction Confidence Score Distribution")
    plt.xlabel("Confidence Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(vis_dir / "confidence_score_distribution.png")
    plt.close()

    # Per-class AP chart
    valid_rows = [r for r in csv_rows if r["bbox_AP_50_95"] != "N/A"]
    names = [r["class_name"] for r in valid_rows]
    b_vals = [float(r["bbox_AP_50_95"]) for r in valid_rows]
    s_vals = [float(r["segm_AP_50_95"]) for r in valid_rows]
    x = np.arange(len(names))
    plt.figure(figsize=(12, 6), dpi=150)
    plt.bar(x - 0.18, b_vals, width=0.35, label="BBox AP@[0.50:0.95]", color="#4363D8")
    plt.bar(x + 0.18, s_vals, width=0.35, label="Segm AP@[0.50:0.95]", color="#3CB44B")
    plt.xticks(x, names, rotation=45, ha="right", fontsize=8)
    plt.ylabel("AP@[0.50:0.95]")
    plt.title("Per-Class Detection vs Segmentation AP (Validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(vis_dir / "per_class_ap_chart.png")
    plt.close()

    # PR Curve at IoU=0.50 (mean across valid classes)
    recalls = np.linspace(0.0, 1.0, 101)
    b_pr = coco_eval_bbox.eval["precision"][0, :, :, 0, 2]
    s_pr = coco_eval_segm.eval["precision"][0, :, :, 0, 2]
    b_mean_pr = np.mean(np.where(b_pr > -1, b_pr, np.nan), axis=1)
    s_mean_pr = np.mean(np.where(s_pr > -1, s_pr, np.nan), axis=1)
    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(recalls, b_mean_pr, label=f"BBox AP@0.50 ({bbox_summary['AP_50']:.3f})", linewidth=2)
    plt.plot(recalls, s_mean_pr, label=f"Segm AP@0.50 ({segm_summary['AP_50']:.3f})", linewidth=2)
    plt.title("Mean Precision-Recall Curve at IoU=0.50")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(vis_dir / "precision_recall_curves.png")
    plt.close()

    # Detection vs Segmentation overall comparison
    comp_keys = ["AP_50_95", "AP_50", "AP_75", "AR_max100"]
    b_comp = [bbox_summary[k] for k in comp_keys]
    s_comp = [segm_summary[k] for k in comp_keys]
    xc = np.arange(len(comp_keys))
    plt.figure(figsize=(8, 5), dpi=150)
    plt.bar(xc - 0.18, b_comp, width=0.35, label="BBox", color="#4363D8")
    plt.bar(xc + 0.18, s_comp, width=0.35, label="Segmentation", color="#3CB44B")
    plt.xticks(xc, comp_keys)
    plt.ylabel("Score")
    plt.title("Detection vs Segmentation Overall Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(vis_dir / "detection_vs_segmentation_comparison.png")
    plt.close()

    # Evaluation Markdown Report
    report_lines = [
        "# Phase 3B.2.1: COCO Validation Evaluation Report",
        "",
        f"- **Checkpoint**: `{checkpoint_path}`",
        f"- **Validation Set**: 88 images, 1,512 annotations (`{val_coco_path}`)",
        f"- **Linked Training Run ID**: `{training_run_id}`",
        "",
        "## Overall COCO Metrics (score >= 0.001)",
        f"- **BBox AP@[0.50:0.95]**: {bbox_summary['AP_50_95']} | **AP@0.50**: {bbox_summary['AP_50']} | **AP@0.75**: {bbox_summary['AP_75']} | **AR@100**: {bbox_summary['AR_max100']}",
        f"- **Segm AP@[0.50:0.95]**: {segm_summary['AP_50_95']} | **AP@0.50**: {segm_summary['AP_50']} | **AP@0.75**: {segm_summary['AP_75']} | **AR@100**: {segm_summary['AR_max100']}",
        "",
        "## Operating-Point Metrics (score >= 0.50, IoU >= 0.50)",
        f"- **TP**: {total_tp} | **FP**: {total_fp} | **FN**: {total_fn}",
        f"- **Precision**: {overall_prec} | **Recall**: {overall_rec} | **F1**: {overall_f1}",
    ]
    with open(eval_dir / "evaluation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    # MLflow separate evaluation run
    mlruns_dir = project_root / config["experiment"]["tracking_uri"]
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(config["experiment"]["name"])
    with mlflow.start_run(run_name="Phase3B2_1_Val_COCO_Evaluation"):
        log_reproducibility_metadata(
            config_path=project_root / "configs" / "train_baseline_config.yaml",
            dataset_paths={
                "val_coco": project_root / "04_datasets" / "model_ready" / "val_coco_model_ready.json",
            },
            dvc_lock_path=project_root / "dvc.lock",
        )
        mlflow.set_tags({
            "model_architecture": str(config["model"]["architecture"]),
            "training_iteration": "baseline",
            "dataset_split": "val",
        })
        mlflow.log_params({
            "training_run_id": training_run_id,
            "checkpoint": str(checkpoint_path),
            "val_images": len(val_loader.dataset),
            "coco_score_threshold": coco_score_threshold,
            "operating_score_threshold": operating_score_threshold,
            "operating_iou_threshold": operating_iou_threshold,
        })
        for k, v in bbox_summary.items():
            mlflow.log_metric(f"val_bbox_{k}", v)
        for k, v in segm_summary.items():
            mlflow.log_metric(f"val_segm_{k}", v)
        mlflow.log_metrics({
            "val_op_precision": overall_prec,
            "val_op_recall": overall_rec,
            "val_op_f1": overall_f1,
        })
        mlflow.log_artifacts(str(eval_dir), artifact_path="evaluation")


if __name__ == "__main__":
    evaluate_baseline()
