"""
visualize_comparisons.py
------------------------
Inference-only visual comparison and error-analysis pipeline for the trained
OHE Structural Baseline (Head A + C) and Full Multi-Task (Heads A + B + C)
checkpoints on the approved 88-image validation dataset (`val_coco_iter3.json`).

Outputs under `08_outputs/ohe_structural/model_comparisons/`:
  - `individual_frames/`       : 88 six-panel comparison PNGs (640x480 panels)
  - `contact_sheets/`          : Normal, Bridge, Mast, and Summary Highlights sheets
  - `error_analysis/`          : `per_frame_metrics.csv`, `error_analysis_report.json`
  - `visualization_report.json`: Complete run & integrity verification summary
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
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
import matplotlib.patches as mpatches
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

from dataset import OHEStructuralDataset, load_project_class_mapping
from evaluate_structural import compute_centerline_2px_prf, extract_peaks
from heads import OHEStructuralModel
from visualize_predictions import resolve_image_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ohe_structural_vis")

# Deterministic 17-class RGB palette (0 = background, 1..16 = OHE classes)
CLASS_PALETTE: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (128, 128, 128),   # bridge_structure
    2: (255, 165, 0),     # cantilever_assembly
    3: (0, 255, 255),     # carbon_strip
    4: (65, 105, 225),    # catenary_wire
    5: (255, 255, 0),     # contact_point
    6: (255, 50, 50),     # contact_wire
    7: (186, 85, 211),    # cross_span_wire
    8: (50, 205, 50),     # dropper
    9: (255, 105, 180),   # jumper_wire
    10: (160, 82, 45),    # ohe_insulator
    11: (0, 128, 128),    # ohe_mast
    12: (70, 130, 180),   # ohe_portal_gantry
    13: (169, 169, 169),  # other_background
    14: (255, 215, 0),    # section _insulator_assembly
    15: (34, 139, 34),    # tree_vegetation
    16: (255, 0, 255),    # pantograph_body
}


def build_seg_overlay(rgb: np.ndarray, seg_mask: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Blends foreground class colors (1..16) onto RGB image, leaving 0 and 255 transparent."""
    out = rgb.astype(np.float32).copy()
    color_layer = np.zeros_like(out)
    fg_mask = (seg_mask >= 1) & (seg_mask <= 16)
    for cid in range(1, 17):
        m = seg_mask == cid
        if np.any(m):
            color_layer[m] = CLASS_PALETTE[cid]
    out[fg_mask] = (1.0 - alpha) * out[fg_mask] + alpha * color_layer[fg_mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def load_verified_model(cfg: Dict[str, Any], ckpt_path: Path) -> OHEStructuralModel:
    """Instantiates OHEStructuralModel and strictly loads checkpoint weights."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = OHEStructuralModel(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=int(cfg["classes"]["num_classes"]),
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
        pantograph_body_id=int(cfg["classes"]["pantograph_class_id"]),
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def compute_frame_seg_iou(seg_pred: np.ndarray, seg_gt: np.ndarray, panto_valid: bool) -> Optional[float]:
    """Computes mean IoU across foreground classes present in GT for a single frame."""
    ious: List[float] = []
    for cid in range(1, 17):
        if cid == 16 and not panto_valid:
            continue
        gt_c = seg_gt == cid
        gt_a = int(gt_c.sum())
        if gt_a == 0:
            continue
        p_c = seg_pred == cid
        inter = int(np.logical_and(p_c, gt_c).sum())
        union = int(np.logical_or(p_c, gt_c).sum())
        ious.append(inter / max(1, union))
    return float(np.mean(ious)) if ious else None


def draw_sparse_vectors(
    ax: plt.Axes,
    cl_mask: np.ndarray,
    undir: np.ndarray,
    tangent: np.ndarray,
) -> None:
    """Draws sparse undirected orientation segments and directed tangent arrows on predicted centerlines."""
    ys, xs = np.where(cl_mask)
    if len(xs) == 0:
        return
    # Grid-bucket sampling to avoid visual clutter
    seen_undir = set()
    seen_dir = set()
    ux, uy, udx, udy = [], [], [], []
    tx, ty, tdx, tdy = [], [], [], []
    for x, y in zip(xs, ys):
        b_u = (x // 18, y // 18)
        if b_u not in seen_undir:
            seen_undir.add(b_u)
            c2, s2 = float(undir[0, y, x]), float(undir[1, y, x])
            theta = 0.5 * math.atan2(s2, c2)
            ux.append(x)
            uy.append(y)
            udx.append(math.cos(theta) * 7.0)
            udy.append(math.sin(theta) * 7.0)
        b_t = (x // 26, y // 26)
        if b_t not in seen_dir:
            seen_dir.add(b_t)
            ct, st = float(tangent[0, y, x]), float(tangent[1, y, x])
            tx.append(x)
            ty.append(y)
            tdx.append(ct * 10.0)
            tdy.append(st * 10.0)

    if ux:
        for x0, y0, dx, dy in zip(ux, uy, udx, udy):
            ax.plot([x0 - dx, x0 + dx], [y0 - dy, y0 + dy], color="#FFEE58", linewidth=1.1, alpha=0.85)
    if tx:
        ax.quiver(
            tx,
            ty,
            tdx,
            tdy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#FF6D00",
            width=0.004,
            headwidth=3.5,
            headlength=4.0,
            alpha=0.9,
        )


def render_six_panel(
    rgb: np.ndarray,
    img_id: int,
    frame_name: str,
    scenario: str,
    seg_gt: np.ndarray,
    gt_skel: np.ndarray,
    gt_cp: Optional[Tuple[int, int]],
    base_seg: np.ndarray,
    base_cp_prob: np.ndarray,
    base_cp_pt: Tuple[int, int],
    base_cp_det: bool,
    base_cp_err: Optional[float],
    full_seg: np.ndarray,
    full_cl_pred: np.ndarray,
    full_undir: np.ndarray,
    full_tangent: np.ndarray,
    full_ep_int: List[Tuple[int, int, float]],
    full_ep_exit: List[Tuple[int, int, float]],
    full_cp_pt: Tuple[int, int],
    full_cp_det: bool,
    full_cp_err: Optional[float],
    base_iou: Optional[float],
    full_iou: Optional[float],
    full_cl_f1: Optional[float],
    legend_handles: List[mpatches.Patch],
    out_path: Path,
) -> None:
    """Renders and saves the 6-panel comparison PNG for one validation frame."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.2), dpi=130)
    short_name = Path(frame_name).name
    if len(short_name) > 52:
        short_name = short_name[:24] + "..." + short_name[-25:]

    # Panel 1: Original Frame
    ax = axes[0, 0]
    ax.imshow(rgb)
    ax.set_title(f"1. Original | ID {img_id} ({scenario.upper()})\n{short_name}", fontsize=10)
    ax.axis("off")

    # Panel 2: Ground Truth
    ax = axes[0, 1]
    gt_vis = build_seg_overlay(rgb, seg_gt)
    ax.imshow(gt_vis)
    sy, sx = np.where(gt_skel)
    if len(sx) > 0:
        ax.scatter(sx, sy, c="#00E5FF", s=0.8, alpha=0.85, label="GT Centerline")
    if gt_cp is not None:
        ax.scatter([gt_cp[0]], [gt_cp[1]], c="yellow", edgecolors="black", s=95, marker="o", linewidths=1.5, label="GT CP")
    ax.set_title("2. Ground Truth (Seg + Centerline + CP)", fontsize=10)
    ax.axis("off")

    # Panel 3: Baseline Prediction
    ax = axes[0, 2]
    base_vis = build_seg_overlay(rgb, base_seg)
    ax.imshow(base_vis)
    ax.imshow(base_cp_prob, cmap="hot", alpha=0.40, vmin=0.0, vmax=1.0)
    bx, by = base_cp_pt
    b_conf = float(base_cp_prob[by, bx])
    ax.scatter([bx], [by], c="#76FF03", s=110, marker="+", linewidths=2.2)
    b_iou_s = f"{base_iou:.3f}" if base_iou is not None else "NA"
    ax.set_title(f"3. Baseline Pred (IoU={b_iou_s} | CP p={b_conf:.2f}, det={base_cp_det})", fontsize=10)
    ax.axis("off")

    # Panel 4: Full Multi-Task Prediction
    ax = axes[1, 0]
    full_vis = build_seg_overlay(rgb, full_seg)
    ax.imshow(full_vis)
    cy, cx = np.where(full_cl_pred)
    if len(cx) > 0:
        ax.scatter(cx, cy, c="#00E5FF", s=0.8, alpha=0.90)
    draw_sparse_vectors(ax, full_cl_pred, full_undir, full_tangent)
    if full_ep_int:
        ax.scatter(
            [p[0] for p in full_ep_int],
            [p[1] for p in full_ep_int],
            c="#FF00FF",
            edgecolors="black",
            s=48,
            marker="^",
            linewidths=0.8,
            label="Interior EP",
        )
    if full_ep_exit:
        ax.scatter(
            [p[0] for p in full_ep_exit],
            [p[1] for p in full_ep_exit],
            c="#00E676",
            edgecolors="black",
            s=48,
            marker="s",
            linewidths=0.8,
            label="Exit EP",
        )
    f_iou_s = f"{full_iou:.3f}" if full_iou is not None else "NA"
    f_cl_s = f"{full_cl_f1:.3f}" if full_cl_f1 is not None else "NA"
    ax.set_title(
        f"4. Full Multi-Task (IoU={f_iou_s} | CL_F1={f_cl_s})\n"
        "Cyan: CL | Yellow: Undir | Orange: Tangent | ^Int / sExit",
        fontsize=9.5,
    )
    ax.axis("off")

    # Panel 5: Baseline CP Comparison
    ax = axes[1, 1]
    ax.imshow(rgb)
    if gt_cp is not None:
        ax.scatter([gt_cp[0]], [gt_cp[1]], c="#00E5FF", s=110, marker="o", facecolors="none", linewidths=2.2, label="GT CP")
    ax.scatter([bx], [by], c="#76FF03", s=110, marker="+", linewidths=2.2, label="Baseline CP")
    b_err_s = f"{base_cp_err:.2f} px" if base_cp_err is not None else "NA (No GT)"
    ax.set_title(f"5. Baseline Contact Point\nErr: {b_err_s} | Det={base_cp_det} (p={b_conf:.2f})", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    ax.axis("off")

    # Panel 6: Full Multi-Task CP Comparison
    ax = axes[1, 2]
    ax.imshow(rgb)
    fx, fy = full_cp_pt
    f_conf = float(full_cp_err) if False else None  # unused placeholder
    if gt_cp is not None:
        ax.scatter([gt_cp[0]], [gt_cp[1]], c="#00E5FF", s=110, marker="o", facecolors="none", linewidths=2.2, label="GT CP")
    ax.scatter([fx], [fy], c="#76FF03", s=110, marker="+", linewidths=2.2, label="Full CP")
    f_err_s = f"{full_cp_err:.2f} px" if full_cp_err is not None else "NA (No GT)"
    ax.set_title(f"6. Full Multi-Task Contact Point\nErr: {f_err_s} | Det={full_cp_det}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    ax.axis("off")

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=8,
        fontsize=7.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 1.0])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_contact_sheet(
    image_paths: List[Path],
    titles: List[str],
    out_path: Path,
    cols: int = 4,
    sheet_title: str = "",
) -> None:
    """Combines individual PNGs into a grid contact sheet."""
    if not image_paths:
        return
    rows = math.ceil(len(image_paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 3.1), dpi=110)
    axes_flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes_flat):
        if i < len(image_paths):
            im = Image.open(image_paths[i]).convert("RGB")
            im.thumbnail((960, 560))
            ax.imshow(im)
            if i < len(titles):
                ax.set_title(titles[i], fontsize=8)
        ax.axis("off")
    if sheet_title:
        fig.suptitle(sheet_title, fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_comparisons(
    baseline_cfg_path: Path,
    full_cfg_path: Path,
    baseline_ckpt_path: Path,
    full_ckpt_path: Path,
    out_root: Path,
) -> Dict[str, Any]:
    with open(baseline_cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(full_cfg_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    torch.set_num_threads(int(full_cfg["training"].get("cpu_threads", 4)))
    _, id_to_name = load_project_class_mapping(PROJECT_ROOT / "model_class_mapping.json")

    legend_handles = [
        mpatches.Patch(
            color=tuple(c / 255.0 for c in CLASS_PALETTE[cid]),
            label=f"{cid}:{id_to_name[cid]}",
        )
        for cid in range(1, 17)
    ]

    logger.info("Loading Baseline and Full Multi-Task checkpoints...")
    base_model = load_verified_model(base_cfg, baseline_ckpt_path)
    full_model = load_verified_model(full_cfg, full_ckpt_path)

    val_ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / full_cfg["dataset"]["val_coco"],
        targets_dir=PROJECT_ROOT / full_cfg["dataset"]["targets_dir"],
    )
    if len(val_ds) != 88:
        raise RuntimeError(f"Expected 88 validation images, got {len(val_ds)}")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    indiv_dir = out_root / "individual_frames"
    sheets_dir = out_root / "contact_sheets"
    err_dir = out_root / "error_analysis"
    for d in (indiv_dir, sheets_dir, err_dir):
        d.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    by_scen_paths: Dict[str, List[Path]] = defaultdict(list)
    by_scen_titles: Dict[str, List[str]] = defaultdict(list)

    t_start = time.perf_counter()
    with torch.no_grad():
        for idx, batch in enumerate(val_loader):
            img_id = int(batch["image_id"][0])
            scen = str(batch["scenario"][0])
            im_info = val_ds.images[idx]
            frame_name = str(im_info["file_name"])
            panto_valid = bool(batch["pantograph_valid"][0].item())
            cp_valid = bool(batch["contact_point_valid"][0].item())

            rgb = np.array(Image.open(resolve_image_path(frame_name, PROJECT_ROOT)).convert("RGB"))
            seg_gt = batch["seg_mask"][0].cpu().numpy()
            gt_skel = batch["wire_skeleton"][0].cpu().numpy() > 0.5
            cp_gt_hm = batch["contact_point_heatmap"][0].cpu().numpy()
            gt_cp: Optional[Tuple[int, int]] = None
            if cp_valid and cp_gt_hm.max() >= 0.9:
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                gt_cp = (int(gx), int(gy))

            # Forward passes
            base_preds = base_model(batch["image"])
            full_preds = full_model(batch["image"])

            base_seg = base_preds["seg_logits"][0].argmax(dim=0).cpu().numpy()
            full_seg = full_preds["seg_logits"][0].argmax(dim=0).cpu().numpy()
            base_iou = compute_frame_seg_iou(base_seg, seg_gt, panto_valid)
            full_iou = compute_frame_seg_iou(full_seg, seg_gt, panto_valid)

            # Contact point decoding (exact evaluation criteria)
            base_cp_prob = torch.sigmoid(base_preds["contact_point_logits"][0, 0]).cpu().numpy()
            full_cp_prob = torch.sigmoid(full_preds["contact_point_logits"][0, 0]).cpu().numpy()

            bpy, bpx = np.unravel_index(np.argmax(base_cp_prob), base_cp_prob.shape)
            fpy, fpx = np.unravel_index(np.argmax(full_cp_prob), full_cp_prob.shape)
            base_cp_det = len(extract_peaks(base_cp_prob, threshold=0.30, min_dist=10)) > 0
            full_cp_det = len(extract_peaks(full_cp_prob, threshold=0.30, min_dist=10)) > 0

            base_cp_err: Optional[float] = (
                float(np.hypot(int(bpx) - gt_cp[0], int(bpy) - gt_cp[1])) if gt_cp is not None else None
            )
            full_cp_err: Optional[float] = (
                float(np.hypot(int(fpx) - gt_cp[0], int(fpy) - gt_cp[1])) if gt_cp is not None else None
            )

            # Head B (Full Multi-Task)
            full_cl_prob = torch.sigmoid(full_preds["centerline_logits"][0, 0]).cpu().numpy()
            full_cl_pred = full_cl_prob > 0.5
            full_undir = full_preds["orientation_undirected"][0].cpu().numpy()
            full_tangent = full_preds["tangent_directed"][0].cpu().numpy()
            ep_int_prob = torch.sigmoid(full_preds["endpoint_interior_logits"][0, 0]).cpu().numpy()
            ep_exit_prob = torch.sigmoid(full_preds["endpoint_exit_logits"][0, 0]).cpu().numpy()
            full_ep_int = extract_peaks(ep_int_prob, threshold=0.35, min_dist=4)
            full_ep_exit = extract_peaks(ep_exit_prob, threshold=0.35, min_dist=4)

            tp_p, n_pred, tp_r, n_gt = compute_centerline_2px_prf(full_cl_pred, gt_skel)
            if n_gt == 0 and n_pred == 0:
                cl_prec = cl_rec = cl_f1 = None
            else:
                cl_prec = tp_p / max(1, n_pred) if n_pred > 0 else 0.0
                cl_rec = tp_r / max(1, n_gt) if n_gt > 0 else 0.0
                cl_f1 = (2.0 * cl_prec * cl_rec) / max(1e-7, cl_prec + cl_rec) if (cl_prec + cl_rec) > 0 else 0.0

            png_path = indiv_dir / f"{scen}_id_{img_id:04d}.png"
            render_six_panel(
                rgb=rgb,
                img_id=img_id,
                frame_name=frame_name,
                scenario=scen,
                seg_gt=seg_gt,
                gt_skel=gt_skel,
                gt_cp=gt_cp,
                base_seg=base_seg,
                base_cp_prob=base_cp_prob,
                base_cp_pt=(int(bpx), int(bpy)),
                base_cp_det=base_cp_det,
                base_cp_err=base_cp_err,
                full_seg=full_seg,
                full_cl_pred=full_cl_pred,
                full_undir=full_undir,
                full_tangent=full_tangent,
                full_ep_int=full_ep_int,
                full_ep_exit=full_ep_exit,
                full_cp_pt=(int(fpx), int(fpy)),
                full_cp_det=full_cp_det,
                full_cp_err=full_cp_err,
                base_iou=base_iou,
                full_iou=full_iou,
                full_cl_f1=cl_f1,
                legend_handles=legend_handles,
                out_path=png_path,
            )

            rec = {
                "image_id": img_id,
                "frame_name": frame_name,
                "scenario": scen,
                "baseline_segmentation_iou": round(base_iou, 4) if base_iou is not None else "",
                "full_segmentation_iou": round(full_iou, 4) if full_iou is not None else "",
                "baseline_contact_point_error_px": round(base_cp_err, 2) if base_cp_err is not None else "",
                "full_contact_point_error_px": round(full_cp_err, 2) if full_cp_err is not None else "",
                "baseline_contact_point_detected": base_cp_det,
                "full_contact_point_detected": full_cp_det,
                "full_centerline_precision": round(cl_prec, 4) if cl_prec is not None else "",
                "full_centerline_recall": round(cl_rec, 4) if cl_rec is not None else "",
                "full_centerline_f1": round(cl_f1, 4) if cl_f1 is not None else "",
                "_png_path": png_path,
                "_base_iou": base_iou,
                "_full_iou": full_iou,
                "_base_cp_err": base_cp_err,
                "_full_cp_err": full_cp_err,
                "_cl_f1": cl_f1,
            }
            records.append(rec)
            by_scen_paths[scen].append(png_path)
            by_scen_titles[scen].append(f"ID {img_id} | Full IoU={rec['full_segmentation_iou']} | CL_F1={rec['full_centerline_f1']}")

            if (idx + 1) % 22 == 0 or (idx + 1) == len(val_ds):
                logger.info(f"Processed {idx + 1}/{len(val_ds)} validation frames.")

    # Save CSV
    csv_cols = [
        "image_id",
        "frame_name",
        "scenario",
        "baseline_segmentation_iou",
        "full_segmentation_iou",
        "baseline_contact_point_error_px",
        "full_contact_point_error_px",
        "baseline_contact_point_detected",
        "full_contact_point_detected",
        "full_centerline_precision",
        "full_centerline_recall",
        "full_centerline_f1",
    ]
    csv_path = err_dir / "per_frame_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in csv_cols})

    # Error-analysis lists
    base_better_cp = [
        r["image_id"] for r in records
        if r["_base_cp_err"] is not None and r["_full_cp_err"] is not None and r["_base_cp_err"] < r["_full_cp_err"]
    ]
    full_better_cp = [
        r["image_id"] for r in records
        if r["_base_cp_err"] is not None and r["_full_cp_err"] is not None and r["_full_cp_err"] < r["_base_cp_err"]
    ]
    strong_cl_weak_seg = [
        r["image_id"] for r in records
        if r["_cl_f1"] is not None and r["_full_iou"] is not None and r["_cl_f1"] >= 0.85 and r["_full_iou"] < 0.45
    ]
    both_fail_cp = [
        r["image_id"] for r in records
        if r["_base_cp_err"] is not None and r["_full_cp_err"] is not None and (
            (not r["baseline_contact_point_detected"] or r["_base_cp_err"] > 10.0)
            and (not r["full_contact_point_detected"] or r["_full_cp_err"] > 10.0)
        )
    ]

    error_report = {
        "total_frames": len(records),
        "baseline_lower_cp_error_image_ids": base_better_cp,
        "full_lower_cp_error_image_ids": full_better_cp,
        "full_strong_centerline_weak_seg_image_ids": strong_cl_weak_seg,
        "both_fail_cp_localization_image_ids": both_fail_cp,
        "counts": {
            "baseline_lower_cp_error": len(base_better_cp),
            "full_lower_cp_error": len(full_better_cp),
            "full_strong_centerline_weak_seg": len(strong_cl_weak_seg),
            "both_fail_cp_localization": len(both_fail_cp),
        },
    }
    err_json_path = err_dir / "error_analysis_report.json"
    with open(err_json_path, "w", encoding="utf-8") as f:
        json.dump(error_report, f, indent=2)

    # Scenario Contact Sheets
    for scen_name in ("normal", "bridge", "mast"):
        build_contact_sheet(
            by_scen_paths[scen_name],
            by_scen_titles[scen_name],
            sheets_dir / f"{scen_name}_contact_sheet.png",
            cols=4,
            sheet_title=f"OHE Structural Validation Contact Sheet — {scen_name.upper()} ({len(by_scen_paths[scen_name])} frames)",
        )

    # Metric-driven Summary Highlights Sheet
    with_iou = [r for r in records if r["_full_iou"] is not None]
    with_cl = [r for r in records if r["_cl_f1"] is not None]
    with_cp = [r for r in records if r["_base_cp_err"] is not None and r["_full_cp_err"] is not None]

    best_seg = sorted(with_iou, key=lambda r: r["_full_iou"], reverse=True)[:2]
    poor_seg = sorted(with_iou, key=lambda r: r["_full_iou"])[:2]
    strong_cl = sorted(with_cl, key=lambda r: r["_cl_f1"], reverse=True)[:2]
    frag_cl = sorted(with_cl, key=lambda r: r["_cl_f1"])[:2]
    cp_disagree = sorted(with_cp, key=lambda r: abs(r["_base_cp_err"] - r["_full_cp_err"]), reverse=True)[:2]

    hl_records = best_seg + poor_seg + strong_cl + frag_cl + cp_disagree
    hl_labels = (
        [f"Best Seg (#{r['image_id']} IoU={r['_full_iou']:.3f})" for r in best_seg]
        + [f"Poor Seg (#{r['image_id']} IoU={r['_full_iou']:.3f})" for r in poor_seg]
        + [f"Strong CL (#{r['image_id']} F1={r['_cl_f1']:.3f})" for r in strong_cl]
        + [f"Frag CL (#{r['image_id']} F1={r['_cl_f1']:.3f})" for r in frag_cl]
        + [f"CP Disagree (#{r['image_id']} B={r['_base_cp_err']:.1f} F={r['_full_cp_err']:.1f})" for r in cp_disagree]
    )
    build_contact_sheet(
        [r["_png_path"] for r in hl_records],
        hl_labels,
        sheets_dir / "summary_highlights_sheet.png",
        cols=2,
        sheet_title="OHE Structural Metric-Selected Summary Highlights",
    )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    vis_report = {
        "total_frames_processed": len(records),
        "elapsed_seconds": elapsed_s,
        "baseline_checkpoint": str(baseline_ckpt_path),
        "full_checkpoint": str(full_ckpt_path),
        "outputs": {
            "individual_frames_count": len(list(indiv_dir.glob("*.png"))),
            "contact_sheets": [p.name for p in sorted(sheets_dir.glob("*.png"))],
            "per_frame_csv": str(csv_path),
            "error_analysis_json": str(err_json_path),
        },
        "error_analysis_counts": error_report["counts"],
        "highlight_image_ids": {
            "best_segmentation": [r["image_id"] for r in best_seg],
            "poor_segmentation": [r["image_id"] for r in poor_seg],
            "strong_wire_continuity": [r["image_id"] for r in strong_cl],
            "wire_fragmentation": [r["image_id"] for r in frag_cl],
            "cp_localization_disagreement": [r["image_id"] for r in cp_disagree],
        },
    }
    with open(out_root / "visualization_report.json", "w", encoding="utf-8") as f:
        json.dump(vis_report, f, indent=2)
    logger.info(f"Completed 88-frame visual comparison in {elapsed_s}s.")
    return vis_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 6-panel Baseline vs Full Multi-Task comparisons.")
    parser.add_argument("--baseline-config", type=str, default="configs/ohe_structural_baseline.yaml")
    parser.add_argument("--full-config", type=str, default="configs/ohe_structural_full.yaml")
    parser.add_argument("--baseline-ckpt", type=str, default="06_models/ohe_structural/baseline/best_checkpoint.pth")
    parser.add_argument("--full-ckpt", type=str, default="06_models/ohe_structural/full_multitask/best_checkpoint.pth")
    parser.add_argument("--output-dir", type=str, default="08_outputs/ohe_structural/model_comparisons")
    args = parser.parse_args()

    run_comparisons(
        baseline_cfg_path=PROJECT_ROOT / args.baseline_config,
        full_cfg_path=PROJECT_ROOT / args.full_config,
        baseline_ckpt_path=PROJECT_ROOT / args.baseline_ckpt,
        full_ckpt_path=PROJECT_ROOT / args.full_ckpt,
        out_root=PROJECT_ROOT / args.output_dir,
    )


if __name__ == "__main__":
    main()
