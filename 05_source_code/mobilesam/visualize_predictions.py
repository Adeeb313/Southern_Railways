"""
visualize_predictions.py
-------------------------
Stage 6: Generates visual comparisons showing:
  1. Original image with annotated bounding boxes.
  2. Ground-truth instance masks.
  3. Pretrained MobileSAM predictions.
  4. Fine-Tuned MobileSAM predictions.
Generates side-by-side diagnostic figures for Normal, Bridge, and Mast scenarios.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from mask_utils import polygon_to_binary_mask, resize_longest_side, transform_boxes_to_sam_coords
from metrics import compute_mask_dice, compute_mask_iou

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_visualize")

# Distinct color palette for 15 active OHE classes
CLASS_COLORS = {
    "bridge_structure": "#e41a1c",
    "cantilever_assembly": "#377eb8",
    "carbon_strip": "#4daf4a",
    "catenary_wire": "#984ea3",
    "contact_point": "#ff7f00",
    "contact_wire": "#ffff33",
    "cross_span_wire": "#a65628",
    "dropper": "#f781bf",
    "jumper_wire": "#999999",
    "ohe_insulator": "#66c2a5",
    "ohe_mast": "#fc8d62",
    "ohe_portal_gantry": "#8da0cb",
    "other_background": "#e78ac3",
    "section _insulator_assembly": "#a6d854",
    "tree_vegetation": "#ffd92f",
    "pantograph_body": "#ff1493",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize MobileSAM Baseline vs Fine-Tuned predictions.")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training.yaml")
    parser.add_argument("--baseline-checkpoint", type=str, default=None)
    parser.add_argument("--finetuned-checkpoint", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Alias for --finetuned-checkpoint")
    parser.add_argument("--split", type=str, default="val", help="Split to visualize from.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--num-samples-per-scenario", type=int, default=2)
    parser.add_argument("--samples-per-scenario", type=int, default=None, help="Alias for --num-samples-per-scenario")
    args = parser.parse_args()
    if args.finetuned_checkpoint is None and args.checkpoint is not None:
        args.finetuned_checkpoint = args.checkpoint
    if args.samples_per_scenario is not None:
        args.num_samples_per_scenario = args.samples_per_scenario
    return args


def resolve_checkpoint_path(ckpt_str: Optional[str], default_path: Path) -> Path:
    """
    Flexibly resolves checkpoint path across candidate model folders.
    Supports 06_models/mobilesam/ or 06_models/mobilesam_finetuned/.
    """
    if not ckpt_str:
        return default_path

    raw_path = Path(ckpt_str)
    candidates = [
        raw_path,
        PROJECT_ROOT / raw_path,
        PROJECT_ROOT / "06_models" / "mobilesam_finetuned" / raw_path.name,
        PROJECT_ROOT / "06_models" / "mobilesam" / raw_path.name,
        PROJECT_ROOT / "06_models" / raw_path.name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()

    return (PROJECT_ROOT / raw_path) if not raw_path.is_absolute() else raw_path


def resolve_image_path(file_name: str, project_root: Path) -> Path:
    candidates = [
        project_root / file_name,
        project_root / Path(file_name).name,
        project_root / "04_datasets" / "detection" / "images" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_normal" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_bridge" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_mast" / Path(file_name).name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError(f"Image not found: {file_name}")


def predict_frame_masks(
    model: torch.nn.Module,
    image_np: np.ndarray,
    boxes_xyxy: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Predicts masks for a frame using the specified MobileSAM model."""
    orig_h, orig_w = image_np.shape[:2]
    n_boxes = len(boxes_xyxy)
    if n_boxes == 0:
        return np.zeros((0, orig_h, orig_w), dtype=bool)

    # 1. Resize and normalize image
    resized_img, input_size = resize_longest_side(image_np, target_length=1024)
    img_tensor = torch.as_tensor(resized_img, dtype=torch.float32, device=device).permute(2, 0, 1)
    pixel_mean = model.pixel_mean.to(device)
    pixel_std = model.pixel_std.to(device)
    norm_img = (img_tensor - pixel_mean) / pixel_std
    pad_h = 1024 - resized_img.shape[0]
    pad_w = 1024 - resized_img.shape[1]
    padded_img = torch.nn.functional.pad(norm_img, (0, pad_w, 0, pad_h)).unsqueeze(0)

    # 2. Encode image
    image_embedding = model.image_encoder(padded_img)
    if image_embedding.dim() == 3:
        image_embedding = image_embedding.unsqueeze(0)

    # 3. Scale boxes and encode prompts
    scaled_boxes = transform_boxes_to_sam_coords(boxes_xyxy, original_size=(orig_h, orig_w), target_length=1024).to(device)
    sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=scaled_boxes, masks=None)

    # 4. Decode masks
    low_res_masks, _ = model.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=False,
    )

    pred_logits = model.postprocess_masks(
        low_res_masks,
        input_size=input_size,
        original_size=(orig_h, orig_w),
    ).squeeze(1)

    if pred_logits.dim() == 2:
        pred_logits = pred_logits.unsqueeze(0)

    pred_binary = (pred_logits > model.mask_threshold).cpu().numpy()
    return pred_binary


def render_4panel_comparison(
    image_np: np.ndarray,
    boxes_xyxy: np.ndarray,
    gt_masks: np.ndarray,
    baseline_masks: np.ndarray,
    finetuned_masks: np.ndarray,
    class_names: List[str],
    scenario: str,
    image_id: int,
    output_path: Path,
) -> None:
    """
    Renders 4-panel comparison:
      Panel 1: Original Image + Bounding Boxes
      Panel 2: Ground-Truth Instance Masks
      Panel 3: Pretrained MobileSAM Predictions
      Panel 4: Fine-Tuned MobileSAM Predictions
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 14), dpi=180)

    # Helper to overlay masks
    def create_overlay(base_img: np.ndarray, masks: np.ndarray, cnames: List[str]) -> np.ndarray:
        overlay = base_img.copy().astype(np.float32)
        for i, mask in enumerate(masks):
            cname = cnames[i]
            color_hex = CLASS_COLORS.get(cname, "#00ff00")
            # Convert hex to rgb
            c_rgb = tuple(int(color_hex.lstrip("#")[j:j+2], 16) for j in (0, 2, 4))
            overlay[mask] = overlay[mask] * 0.45 + np.array(c_rgb, dtype=np.float32) * 0.55
        return np.clip(overlay, 0, 255).astype(np.uint8)

    # 1. Original Image + Prompt Boxes
    ax1 = axes[0, 0]
    ax1.imshow(image_np)
    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = box
        cname = class_names[i]
        c_hex = CLASS_COLORS.get(cname, "#00ff00")
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.2, edgecolor=c_hex, facecolor="none")
        ax1.add_patch(rect)
    ax1.set_title(f"1. Original Frame ({scenario.upper()} #{image_id}) with {len(boxes_xyxy)} Prompt Boxes", fontsize=11, fontweight="bold")
    ax1.axis("off")

    # 2. Ground Truth Masks
    ax2 = axes[0, 1]
    gt_overlay = create_overlay(image_np, gt_masks, class_names)
    ax2.imshow(gt_overlay)
    ax2.set_title(f"2. Ground-Truth Instance Masks ({len(gt_masks)} Objects)", fontsize=11, fontweight="bold")
    ax2.axis("off")

    # 3. Pretrained MobileSAM Predictions
    ax3 = axes[1, 0]
    base_overlay = create_overlay(image_np, baseline_masks, class_names)
    ax3.imshow(base_overlay)
    base_ious = [compute_mask_iou(baseline_masks[i], gt_masks[i]) for i in range(len(gt_masks))]
    mean_base_iou = float(np.mean(base_ious)) if base_ious else 0.0
    ax3.set_title(f"3. Pretrained MobileSAM Predictions (Mean IoU: {mean_base_iou:.4f})", fontsize=11, fontweight="bold")
    ax3.axis("off")

    # 4. Fine-Tuned MobileSAM Predictions
    ax4 = axes[1, 1]
    fine_overlay = create_overlay(image_np, finetuned_masks, class_names)
    ax4.imshow(fine_overlay)
    fine_ious = [compute_mask_iou(finetuned_masks[i], gt_masks[i]) for i in range(len(gt_masks))]
    mean_fine_iou = float(np.mean(fine_ious)) if fine_ious else 0.0
    gain_iou = mean_fine_iou - mean_base_iou
    gain_str = f"+{gain_iou:.4f}" if gain_iou >= 0 else f"{gain_iou:.4f}"
    ax4.set_title(f"4. Fine-Tuned MobileSAM Predictions (Mean IoU: {mean_fine_iou:.4f} | Gain: {gain_str})", fontsize=11, fontweight="bold", color="#00802b")
    ax4.axis("off")

    fig.suptitle(
        f"MobileSAM Pipeline Visual Comparison: Pretrained vs Fine-Tuned | {scenario.upper()} Img #{image_id}",
        fontsize=15, fontweight="bold", y=0.98
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved visual comparison: {output_path}")


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["model"].get("device", "cpu"))
    model_type = cfg["model"]["architecture"]

    default_base_p = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    baseline_ckpt = resolve_checkpoint_path(args.baseline_checkpoint, default_base_p)

    default_fine_p = PROJECT_ROOT / cfg["training"]["save_dir"] / cfg["training"]["best_checkpoint_name"]
    finetuned_ckpt = resolve_checkpoint_path(args.finetuned_checkpoint, default_fine_p)

    if not baseline_ckpt.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_ckpt}")
    if not finetuned_ckpt.exists():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {finetuned_ckpt}")

    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / cfg["evaluation"]["output_dir"] / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic split selection (val or test)
    split = (args.split or "val").lower()
    coco_key = f"{split}_coco"
    split_coco_path = PROJECT_ROOT / cfg["dataset"][coco_key]
    with open(split_coco_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco_data.get("categories", [])}
    anns_by_img = {}
    for ann in coco_data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Group images by scenario
    images_by_scen = {"normal": [], "bridge": [], "mast": []}
    for img in coco_data.get("images", []):
        scen = img.get("original_subset", "normal").lower()
        if scen in images_by_scen:
            images_by_scen[scen].append(img)

    logger.info("Loading Pretrained MobileSAM model...")
    base_model = sam_model_registry[model_type](checkpoint=str(baseline_ckpt))
    base_model.to(device=device)
    base_model.eval()

    logger.info("Loading Fine-Tuned MobileSAM model...")
    fine_model = sam_model_registry[model_type](checkpoint=None)
    fine_ckpt_obj = torch.load(finetuned_ckpt, map_location="cpu", weights_only=False)
    if isinstance(fine_ckpt_obj, dict) and "model_state_dict" in fine_ckpt_obj:
        fine_model.load_state_dict(fine_ckpt_obj["model_state_dict"], strict=True)
    else:
        fine_model.load_state_dict(fine_ckpt_obj, strict=True)
    fine_model.to(device=device)
    fine_model.eval()

    n_samples = args.num_samples_per_scenario

    for scen, img_list in images_by_scen.items():
        if not img_list:
            continue
        selected_imgs = img_list[:n_samples]

        for idx, img_info in enumerate(selected_imgs, 1):
            img_id = img_info["id"]
            file_name = img_info["file_name"]
            phys_path = resolve_image_path(file_name, PROJECT_ROOT)

            orig_pil = Image.open(phys_path).convert("RGB")
            image_np = np.array(orig_pil)
            img_h, img_w = image_np.shape[:2]

            anns = anns_by_img.get(img_id, [])
            if not anns:
                continue

            boxes_list = []
            gt_masks_list = []
            cnames_list = []

            for ann in anns:
                seg = ann.get("segmentation", [])
                bx, by, bw, bh = ann["bbox"]
                if bw <= 1.0 or bh <= 1.0 or not seg or len(seg[0]) < 6:
                    continue

                boxes_list.append([bx, by, bx + bw, by + bh])
                gt_masks_list.append(polygon_to_binary_mask(seg, height=img_h, width=img_w))
                cnames_list.append(cat_id_to_name.get(ann["category_id"], f"class_{ann['category_id']}"))

            if not boxes_list:
                continue

            boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
            gt_masks_np = np.stack(gt_masks_list, axis=0)

            # Predict with Baseline and Fine-Tuned models
            base_masks = predict_frame_masks(base_model, image_np, boxes_tensor, device)
            fine_masks = predict_frame_masks(fine_model, image_np, boxes_tensor, device)

            out_file = output_dir / f"{scen}_sample_{idx:02d}_img_{img_id}_comparison.png"
            render_4panel_comparison(
                image_np=image_np,
                boxes_xyxy=np.array(boxes_list),
                gt_masks=gt_masks_np,
                baseline_masks=base_masks,
                finetuned_masks=fine_masks,
                class_names=cnames_list,
                scenario=scen,
                image_id=img_id,
                output_path=out_file,
            )

    logger.info("Visual comparison generation completed successfully.")


if __name__ == "__main__":
    main()
