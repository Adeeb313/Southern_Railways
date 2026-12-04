"""
compare_visuals_iter3.py
------------------------
Generates consistent 4-panel visual comparisons for Iteration 3 (Adam vs AdamW)
on `val_coco_iter3.json`, prioritizing Bridge frames containing `pantograph_body`.

Panels:
  1. Original image + bounding box prompts
  2. Ground-truth masks (including pantograph_body)
  3. Adam Iteration 3 prediction
  4. AdamW Iteration 3 prediction
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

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
logger = logging.getLogger("mobilesam_iter3_visuals")


def load_ckpt(ckpt_path: Path, model_type: str, device: torch.device) -> torch.nn.Module:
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


def create_overlay(base_img: np.ndarray, masks: np.ndarray, cnames: List[str]) -> np.ndarray:
    overlay = base_img.copy().astype(np.float32)
    for i, mask in enumerate(masks):
        hex_c = CLASS_COLORS.get(cnames[i], "#00ff00").lstrip("#")
        c_rgb = np.array([int(hex_c[j : j + 2], 16) for j in (0, 2, 4)], dtype=np.float32)
        overlay[mask] = overlay[mask] * 0.45 + c_rgb * 0.55
    return np.clip(overlay, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Iteration 3 Adam vs AdamW Visual Comparison")
    parser.add_argument("--val-coco", type=str, default="04_datasets/mobilesam/iteration_3/val_coco_iter3.json")
    parser.add_argument("--adam-ckpt", type=str, default="06_models/mobilesam_finetuned/iteration_3/adam/mobilesam_best_decoder_iter3_adam.pth")
    parser.add_argument("--adamw-ckpt", type=str, default="06_models/mobilesam_finetuned/iteration_3/adamw/mobilesam_best_decoder_iter3_adamw.pth")
    parser.add_argument("--output-dir", type=str, default="08_outputs/mobilesam_iter3/visualizations")
    parser.add_argument("--extra-per-scenario", type=int, default=2, help="Additional Normal/Mast samples to include")
    args = parser.parse_args()

    device = torch.device("cpu")
    adam_model = load_ckpt(PROJECT_ROOT / args.adam_ckpt, "vit_t", device)
    adamw_model = load_ckpt(PROJECT_ROOT / args.adamw_ckpt, "vit_t", device)

    with open(PROJECT_ROOT / args.val_coco, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    panto_img_ids = set()
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
        if cats.get(ann["category_id"]) == "pantograph_body":
            panto_img_ids.add(ann["image_id"])

    # Prioritize all Bridge frames containing pantograph_body, plus representative Normal & Mast frames
    selected_imgs = [im for im in coco["images"] if im["id"] in panto_img_ids]
    for scen in ("normal", "mast"):
        scen_imgs = [im for im in coco["images"] if im.get("original_subset", "").lower() == scen]
        selected_imgs.extend(scen_imgs[: args.extra_per_scenario])

    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for im in selected_imgs:
        img_id = im["id"]
        scen = im.get("original_subset", "bridge").lower()
        phys_path = resolve_image_path(im["file_name"], PROJECT_ROOT)
        image_np = np.array(Image.open(phys_path).convert("RGB"))
        img_h, img_w = image_np.shape[:2]

        boxes_list, gt_list, cnames = [], [], []
        for ann in anns_by_img.get(img_id, []):
            seg = ann.get("segmentation", [])
            bx, by, bw, bh = ann["bbox"]
            if bw <= 1.0 or bh <= 1.0 or not seg or len(seg[0]) < 6:
                continue
            boxes_list.append([bx, by, bx + bw, by + bh])
            gt_list.append(polygon_to_binary_mask(seg, height=img_h, width=img_w))
            cnames.append(cats[ann["category_id"]])

        if not boxes_list:
            continue

        boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
        gt_np = np.stack(gt_list, axis=0)

        adam_masks = predict_frame_masks(adam_model, image_np, boxes_tensor, device)
        adamw_masks = predict_frame_masks(adamw_model, image_np, boxes_tensor, device)

        adam_iou = float(np.mean([compute_mask_iou(adam_masks[i], gt_np[i]) for i in range(len(gt_np))]))
        adamw_iou = float(np.mean([compute_mask_iou(adamw_masks[i], gt_np[i]) for i in range(len(gt_np))]))

        fig, axes = plt.subplots(2, 2, figsize=(18, 13), dpi=160)
        axes[0, 0].imshow(image_np)
        for i, (x1, y1, x2, y2) in enumerate(boxes_list):
            c_hex = CLASS_COLORS.get(cnames[i], "#00ff00")
            axes[0, 0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor=c_hex, facecolor="none"))
        axes[0, 0].set_title(f"1. Original ({scen.upper()} #{img_id}) + {len(boxes_list)} Box Prompts", fontsize=11, fontweight="bold")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(create_overlay(image_np, gt_np, cnames))
        axes[0, 1].set_title("2. Ground-Truth Masks (incl. pantograph_body)", fontsize=11, fontweight="bold")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(create_overlay(image_np, adam_masks, cnames))
        axes[1, 0].set_title(f"3. Adam Iter 3 (Mean IoU: {adam_iou:.4f})", fontsize=11, fontweight="bold")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(create_overlay(image_np, adamw_masks, cnames))
        axes[1, 1].set_title(f"4. AdamW Iter 3 (Mean IoU: {adamw_iou:.4f})", fontsize=11, fontweight="bold")
        axes[1, 1].axis("off")

        fig.suptitle(f"Iteration 3 Optimizer Comparison | {scen.upper()} Img #{img_id}", fontsize=14, fontweight="bold")
        fig.tight_layout()
        out_path = out_dir / f"{scen}_img_{img_id}_adam_vs_adamw.png"
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
