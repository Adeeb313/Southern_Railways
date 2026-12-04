"""
compare_visuals_iter2.py
------------------------
Generates individual per-frame visual comparison images for Iteration 2:
  1. Optimizer Comparison (Adam vs AdamW) -> 08_outputs/mobilesam_iter2/optimizer_comparison/
  2. Loss-Function Comparison             -> 08_outputs/mobilesam_iter2/loss_comparison/

Strict rules:
  - Uses identical validation frames (4 Normal, 4 Mast, 4 Bridge) from val_coco.json.
  - Consistent image dimensions, prompts, preprocessing, and class color mapping.
  - Generates individual PNG images per frame and per model (never combines all frames).
  - Does NOT create CSV, JSON, Excel, or other summary files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from mask_utils import polygon_to_binary_mask
from metrics import compute_mask_iou
from visualize_predictions import CLASS_COLORS, predict_frame_masks, resolve_image_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_compare_visuals")


def create_mask_overlay(base_img: np.ndarray, masks: np.ndarray, class_names: List[str]) -> np.ndarray:
    """Overlays instance masks onto the RGB image using consistent CLASS_COLORS."""
    overlay = base_img.copy().astype(np.float32)
    for i, mask in enumerate(masks):
        cname = class_names[i]
        color_hex = CLASS_COLORS.get(cname, "#00ff00")
        c_rgb = tuple(int(color_hex.lstrip("#")[j : j + 2], 16) for j in (0, 2, 4))
        overlay[mask] = overlay[mask] * 0.45 + np.array(c_rgb, dtype=np.float32) * 0.55
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_single_image(
    img_np: np.ndarray,
    title: str,
    output_path: Path,
    boxes_xyxy: np.ndarray | None = None,
    class_names: List[str] | None = None,
) -> None:
    """Saves a single high-resolution PNG frame without creating any non-image files."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=150)
    ax.imshow(img_np)
    if boxes_xyxy is not None and class_names is not None:
        for i, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box
            c_hex = CLASS_COLORS.get(class_names[i], "#00ff00")
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor=c_hex, facecolor="none")
            ax.add_patch(rect)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def load_sam_checkpoint(ckpt_path: Path, model_type: str, device: torch.device) -> torch.nn.Module:
    """Loads a MobileSAM checkpoint with weights_only=False."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = sam_model_registry[model_type](checkpoint=None)
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt_obj, dict) and "model_state_dict" in ckpt_obj:
        model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
    else:
        model.load_state_dict(ckpt_obj, strict=True)
    model.to(device=device)
    model.eval()
    return model


def select_validation_frames(val_coco_path: Path, per_scenario: int = 4) -> Tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]], Dict[int, str]]:
    """Selects identical validation frames: 4 Normal, 4 Mast, 4 Bridge."""
    with open(val_coco_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco_data.get("categories", [])}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco_data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    images_by_scen: Dict[str, List[Dict[str, Any]]] = {"normal": [], "mast": [], "bridge": []}
    for img in coco_data.get("images", []):
        scen = img.get("original_subset", "normal").lower()
        if scen in images_by_scen and img["id"] in anns_by_img:
            images_by_scen[scen].append(img)

    selected: List[Dict[str, Any]] = []
    for scen in ["normal", "mast", "bridge"]:
        for idx, img in enumerate(images_by_scen[scen][:per_scenario], 1):
            selected.append({"scenario": scen, "sample_idx": idx, "img_info": img})

    return selected, anns_by_img, cat_id_to_name


def prepare_frame_inputs(
    img_info: Dict[str, Any],
    anns: List[Dict[str, Any]],
    cat_id_to_name: Dict[int, str],
) -> Tuple[np.ndarray, torch.Tensor, np.ndarray, List[str]]:
    """Loads RGB frame, bounding boxes, ground-truth masks, and class names."""
    phys_path = resolve_image_path(img_info["file_name"], PROJECT_ROOT)
    image_np = np.array(Image.open(phys_path).convert("RGB"))
    img_h, img_w = image_np.shape[:2]

    boxes_list: List[List[float]] = []
    gt_masks_list: List[np.ndarray] = []
    cnames_list: List[str] = []

    for ann in anns:
        seg = ann.get("segmentation", [])
        bx, by, bw, bh = ann["bbox"]
        if bw <= 1.0 or bh <= 1.0 or not seg or len(seg[0]) < 6:
            continue
        boxes_list.append([bx, by, bx + bw, by + bh])
        gt_masks_list.append(polygon_to_binary_mask(seg, height=img_h, width=img_w))
        cnames_list.append(cat_id_to_name.get(ann["category_id"], f"class_{ann['category_id']}"))

    boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
    gt_masks_np = np.stack(gt_masks_list, axis=0)
    return image_np, boxes_tensor, gt_masks_np, cnames_list


def run_comparison(mode: str, cfg: Dict[str, Any]) -> None:
    device = torch.device(cfg["model"].get("device", "cpu"))
    model_type = cfg["model"]["architecture"]
    val_coco_path = PROJECT_ROOT / cfg["dataset"]["val_coco"]

    selected_frames, anns_by_img, cat_id_to_name = select_validation_frames(val_coco_path, per_scenario=4)
    logger.info(f"Selected {len(selected_frames)} validation frames (4 Normal, 4 Mast, 4 Bridge).")

    if mode in ("optimizer", "all"):
        opt_out = PROJECT_ROOT / "08_outputs" / "mobilesam_iter2" / "optimizer_comparison"
        opt_models = {
            "adam": (
                "Adam (lr=1e-4, Epoch 5)",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_adam.pth",
            ),
            "adamw": (
                "AdamW (lr=1e-4, Epoch 5)",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_adamw.pth",
            ),
        }
        loaded_opt = {
            k: (label, load_sam_checkpoint(path, model_type, device))
            for k, (label, path) in opt_models.items()
            if path.exists()
        }
        logger.info(f"Loaded {len(loaded_opt)} optimizer checkpoints: {list(loaded_opt.keys())}")

        for entry in selected_frames:
            scen = entry["scenario"]
            idx = entry["sample_idx"]
            img_info = entry["img_info"]
            img_id = img_info["id"]
            prefix = f"{scen}_{idx:02d}_img_{img_id}"

            image_np, boxes_tensor, gt_masks_np, cnames = prepare_frame_inputs(
                img_info, anns_by_img[img_id], cat_id_to_name
            )

            # Save Original + Boxes and Ground Truth
            save_single_image(
                image_np,
                f"Original Frame | {scen.upper()} #{img_id} ({len(boxes_tensor)} Boxes)",
                opt_out / f"{prefix}_original.png",
                boxes_xyxy=boxes_tensor.numpy(),
                class_names=cnames,
            )
            gt_overlay = create_mask_overlay(image_np, gt_masks_np, cnames)
            save_single_image(
                gt_overlay,
                f"Ground-Truth Mask | {scen.upper()} #{img_id}",
                opt_out / f"{prefix}_ground_truth.png",
            )

            for key, (label, model) in loaded_opt.items():
                pred_masks = predict_frame_masks(model, image_np, boxes_tensor, device)
                ious = [compute_mask_iou(pred_masks[i], gt_masks_np[i]) for i in range(len(gt_masks_np))]
                mean_iou = float(np.mean(ious)) if ious else 0.0
                overlay = create_mask_overlay(image_np, pred_masks, cnames)
                save_single_image(
                    overlay,
                    f"{label} | {scen.upper()} #{img_id} | Mean IoU: {mean_iou:.4f}",
                    opt_out / f"{prefix}_{key}.png",
                )

    if mode in ("loss", "all"):
        loss_out = PROJECT_ROOT / "08_outputs" / "mobilesam_iter2" / "loss_comparison"
        loss_models = {
            "bce_dice_iou": (
                "Loss: BCE + Dice + IoU",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_adam.pth",
            ),
            "focal_dice_iou": (
                "Loss: Focal + Dice + IoU",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_focal_dice.pth",
            ),
            "bce_dice_boundary": (
                "Loss: BCE + Dice + Boundary",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_bce_boundary.pth",
            ),
            "focal_dice_boundary_iou": (
                "Loss: Focal + Dice + Boundary + IoU",
                PROJECT_ROOT / "06_models" / "mobilesam_iter2" / "mobilesam_best_composite.pth",
            ),
        }
        loaded_loss = {
            k: (label, load_sam_checkpoint(path, model_type, device))
            for k, (label, path) in loss_models.items()
            if path.exists()
        }
        logger.info(f"Loaded {len(loaded_loss)} loss checkpoints: {list(loaded_loss.keys())}")

        for entry in selected_frames:
            scen = entry["scenario"]
            idx = entry["sample_idx"]
            img_info = entry["img_info"]
            img_id = img_info["id"]
            prefix = f"{scen}_{idx:02d}_img_{img_id}"

            image_np, boxes_tensor, gt_masks_np, cnames = prepare_frame_inputs(
                img_info, anns_by_img[img_id], cat_id_to_name
            )

            gt_overlay = create_mask_overlay(image_np, gt_masks_np, cnames)
            save_single_image(
                gt_overlay,
                f"Ground-Truth Mask | {scen.upper()} #{img_id}",
                loss_out / f"{prefix}_ground_truth.png",
            )

            for key, (label, model) in loaded_loss.items():
                pred_masks = predict_frame_masks(model, image_np, boxes_tensor, device)
                ious = [compute_mask_iou(pred_masks[i], gt_masks_np[i]) for i in range(len(gt_masks_np))]
                mean_iou = float(np.mean(ious)) if ious else 0.0
                overlay = create_mask_overlay(image_np, pred_masks, cnames)
                save_single_image(
                    overlay,
                    f"{label} | {scen.upper()} #{img_id} | Mean IoU: {mean_iou:.4f}",
                    loss_out / f"{prefix}_{key}.png",
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-frame optimizer & loss visual comparisons.")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training_iter2.yaml")
    parser.add_argument("--mode", type=str, choices=["optimizer", "loss", "all"], default="all")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_comparison(args.mode, cfg)
    logger.info("Visual comparison generation completed.")


if __name__ == "__main__":
    main()
