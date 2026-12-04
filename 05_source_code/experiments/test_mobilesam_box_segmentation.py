"""
MobileSAM Experiment 1: Single OHE Image Box-Prompt Segmentation
-----------------------------------------------------------------
Evaluates MobileSAM (vit_t) on a real overhead equipment (OHE) image
using an authoritative COCO ground-truth bounding box for 'contact_wire'.

Device: CPU
Checkpoint: 06_models/mobilesam/mobile_sam.pt
Architecture: vit_t

Outputs:
  - 08_outputs/mobilesam_test/mobilesam_box_test.png
  - 08_outputs/mobilesam_test/candidate_masks.png
  - 08_outputs/mobilesam_test/mobilesam_test_summary.json

STRICT RESTRICTION: Artifact script for manual execution.
DO NOT execute automatically during artifact generation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import MobileSAM
try:
    from mobile_sam import SamPredictor, sam_model_registry
except ImportError:
    raise ImportError(
        "mobile_sam package not found. Please activate conda environment 'mlops_project' "
        "where mobile-sam is installed."
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_experiment_1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MobileSAM Single OHE Image Box-Prompt Segmentation Test."
    )
    parser.add_argument(
        "--coco-json",
        type=str,
        default="04_datasets/detection/processed/train_detection.json",
        help="Path to training COCO detection annotations JSON.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="06_models/mobilesam/mobile_sam.pt",
        help="Path to official MobileSAM vit_t checkpoint.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="vit_t",
        choices=["vit_t", "vit_b", "vit_l", "vit_h"],
        help="MobileSAM backbone architecture (default: vit_t).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="08_outputs/mobilesam_test",
        help="Directory to save visual comparisons and summary JSON.",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default="contact_wire",
        help="Target OHE class name to segment (default: contact_wire).",
    )
    parser.add_argument(
        "--image-id",
        type=int,
        default=None,
        help="Specific COCO image ID to test. If omitted, selects the first valid instance.",
    )
    parser.add_argument(
        "--ann-id",
        type=int,
        default=None,
        help="Specific COCO annotation ID to test. If omitted, selects the first matching target-class annotation.",
    )
    return parser.parse_args()


def resolve_image_path(file_name: str, project_root: Path) -> Path:
    """
    Deterministically resolves physical image path on Windows using existing repository structures.
    """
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
    raise FileNotFoundError(f"Physical image file could not be resolved for: {file_name}")


def find_target_annotation(
    coco_data: Dict[str, Any],
    target_class: str = "contact_wire",
    req_image_id: Optional[int] = None,
    req_ann_id: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Finds the exact image and annotation record matching target requirements.
    """
    images_by_id = {img["id"]: img for img in coco_data["images"]}
    cat_id_to_name = {c["id"]: c["name"] for c in coco_data.get("categories", [])}

    matching_anns = []
    for ann in coco_data["annotations"]:
        cname = ann.get("category_name", cat_id_to_name.get(ann["category_id"], ""))
        if cname == target_class:
            if req_image_id is not None and ann["image_id"] != req_image_id:
                continue
            if req_ann_id is not None and ann["id"] != req_ann_id:
                continue
            matching_anns.append(ann)

    if not matching_anns:
        raise ValueError(
            f"No annotation found for class '{target_class}' with "
            f"image_id={req_image_id}, ann_id={req_ann_id}."
        )

    # Pick the target annotation
    selected_ann = matching_anns[0]
    selected_img = images_by_id[selected_ann["image_id"]]
    return selected_img, selected_ann


def render_candidate_masks_plot(
    orig_np: np.ndarray,
    box_xyxy: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    best_idx: int,
    class_name: str,
    output_path: Path,
) -> None:
    """
    Renders 3-panel figure showing the 3 candidate masks generated by multimask_output=True.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    x1, y1, x2, y2 = box_xyxy

    for i in range(3):
        ax = axes[i]
        mask = masks[i]
        score = scores[i]
        is_best = (i == best_idx)

        # Create blended overlay
        overlay = orig_np.copy()
        color = np.array([30, 144, 255] if not is_best else [0, 230, 115], dtype=np.uint8)  # Blue vs Green
        overlay[mask] = (overlay[mask] * 0.4 + color * 0.6).astype(np.uint8)

        ax.imshow(overlay)
        # Draw prompt box
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.8,
            edgecolor="#ff3333",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)

        title_suffix = " ★ SELECTED BEST" if is_best else ""
        ax.set_title(
            f"Candidate Mask {i+1} | Score: {score:.4f}{title_suffix}",
            fontweight="bold" if is_best else "normal",
            fontsize=12,
            color="#00802b" if is_best else "#1a1a1a",
        )
        ax.axis("off")

    fig.suptitle(
        f"MobileSAM Candidate Masks (multimask_output=True) | Class: {class_name}",
        fontweight="bold",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved candidate masks comparison: {output_path}")


def render_box_test_plot(
    orig_pil: Image.Image,
    orig_np: np.ndarray,
    box_xyxy: np.ndarray,
    best_mask: np.ndarray,
    best_score: float,
    class_name: str,
    ann_id: int,
    image_id: int,
    output_path: Path,
) -> None:
    """
    Renders 4-panel comprehensive test visualization:
      Panel 1: Full image with Ground Truth bounding box prompt.
      Panel 2: Local region crop around the contact wire box prompt.
      Panel 3: MobileSAM generated binary mask.
      Panel 4: High-contrast segmentation overlay on original image.
    """
    x1, y1, x2, y2 = box_xyxy
    w_box = max(1.0, x2 - x1)
    h_box = max(1.0, y2 - y1)
    img_h, img_w = orig_np.shape[:2]

    # Calculate zoom crop window with padding around prompt box
    pad_x = max(25, int(w_box * 0.5))
    pad_y = max(25, int(h_box * 0.5))
    crop_x1 = max(0, int(x1 - pad_x))
    crop_y1 = max(0, int(y1 - pad_y))
    crop_x2 = min(img_w, int(x2 + pad_x))
    crop_y2 = min(img_h, int(y2 + pad_y))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)

    # 1. Full Image + Bounding Box Prompt
    ax1 = axes[0, 0]
    ax1.imshow(orig_pil)
    rect1 = patches.Rectangle(
        (x1, y1), w_box, h_box, linewidth=1.8, edgecolor="#00ff00", facecolor="none"
    )
    ax1.add_patch(rect1)
    ax1.text(
        x1,
        max(0, y1 - 4),
        f"{class_name} (Ann #{ann_id})",
        fontsize=8,
        color="white",
        bbox=dict(boxstyle="square,pad=0.15", fc="#00aa00", ec="none", alpha=0.9),
    )
    ax1.set_title(
        f"1. Original OHE Frame (Image ID: {image_id}) with Box Prompt",
        fontweight="bold",
        fontsize=11,
    )
    ax1.axis("off")

    # 2. Zoomed-In Crop around Prompt Box
    ax2 = axes[0, 1]
    cropped_img = orig_np[crop_y1:crop_y2, crop_x1:crop_x2]
    ax2.imshow(cropped_img)
    rel_x1 = x1 - crop_x1
    rel_y1 = y1 - crop_y1
    rect2 = patches.Rectangle(
        (rel_x1, rel_y1),
        w_box,
        h_box,
        linewidth=2.0,
        edgecolor="#ffcc00",
        facecolor="none",
        linestyle="--",
    )
    ax2.add_patch(rect2)
    ax2.set_title(
        f"2. Local Zoom Crop around Prompt Box [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]",
        fontweight="bold",
        fontsize=11,
    )
    ax2.axis("off")

    # 3. MobileSAM Binary Mask
    ax3 = axes[1, 0]
    ax3.imshow(best_mask, cmap="gray")
    rect3 = patches.Rectangle(
        (x1, y1), w_box, h_box, linewidth=1.2, edgecolor="#ff3333", facecolor="none", linestyle=":"
    )
    ax3.add_patch(rect3)
    mask_pixels = int(np.sum(best_mask))
    ax3.set_title(
        f"3. MobileSAM Predicted Mask (Active Pixels: {mask_pixels:,})",
        fontweight="bold",
        fontsize=11,
    )
    ax3.axis("off")

    # 4. Color Mask Overlay + Contour
    ax4 = axes[1, 1]
    overlay = orig_np.copy()
    # Neon cyan overlay for wire mask
    cyan = np.array([0, 255, 255], dtype=np.uint8)
    overlay[best_mask] = (overlay[best_mask] * 0.45 + cyan * 0.55).astype(np.uint8)

    # Extract mask contours for sharp boundary delineation
    contours, _ = cv2.findContours(
        best_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (255, 50, 50), 1)

    ax4.imshow(overlay)
    rect4 = patches.Rectangle(
        (x1, y1), w_box, h_box, linewidth=1.5, edgecolor="#00ff00", facecolor="none"
    )
    ax4.add_patch(rect4)
    ax4.set_title(
        f"4. Mask Overlay + Bounding Box (Predicted Quality Score: {best_score:.4f})",
        fontweight="bold",
        fontsize=11,
    )
    ax4.axis("off")

    fig.suptitle(
        f"MobileSAM Box-Prompt Segmentation Test | Target: {class_name} | Arch: vit_t (CPU)",
        fontweight="bold",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved primary test visualization: {output_path}")


def main() -> None:
    args = parse_args()
    coco_json_path = PROJECT_ROOT / args.coco_json
    checkpoint_path = PROJECT_ROOT / args.checkpoint
    output_dir = PROJECT_ROOT / args.output_dir

    logger.info("==================================================================")
    logger.info("  MobileSAM Experiment 1: Single OHE Image Box-Prompt Segmentation")
    logger.info("==================================================================")
    logger.info(f"Host OS:             Windows 11")
    logger.info(f"Target Device:       CPU")
    logger.info(f"Model Architecture:  {args.model_type}")
    logger.info(f"Checkpoint Path:     {checkpoint_path}")
    logger.info(f"COCO Dataset Path:   {coco_json_path}")
    logger.info(f"Target Class:        {args.target_class}")
    logger.info(f"Output Directory:    {output_dir}")
    logger.info("------------------------------------------------------------------")

    # 1. Validate paths
    if not coco_json_path.exists():
        logger.error(f"COCO JSON file not found: {coco_json_path}")
        sys.exit(1)
    if not checkpoint_path.exists():
        logger.error(f"MobileSAM checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    # 2. Load COCO annotations and find target
    logger.info(f"Loading COCO dataset: {coco_json_path}")
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    img_info, ann_info = find_target_annotation(
        coco_data,
        target_class=args.target_class,
        req_image_id=args.image_id,
        req_ann_id=args.ann_id,
    )

    image_id = img_info["id"]
    ann_id = ann_info["id"]
    file_name = img_info["file_name"]
    physical_img_path = resolve_image_path(file_name, PROJECT_ROOT)

    logger.info(f"Selected Image ID:   {image_id}")
    logger.info(f"Selected Ann ID:     {ann_id}")
    logger.info(f"Physical Image Path: {physical_img_path}")

    # 3. Read image
    orig_pil = Image.open(physical_img_path).convert("RGB")
    orig_np = np.array(orig_pil)
    img_h, img_w = orig_np.shape[:2]

    # 4. Convert bounding box [x, y, w, h] to [x_min, y_min, x_max, y_max]
    if "box_2pt" in ann_info:
        box_xyxy = np.array(ann_info["box_2pt"], dtype=np.float32)
        x_min, y_min, x_max, y_max = box_xyxy
        bbox_xywh = [x_min, y_min, x_max - x_min, y_max - y_min]
    else:
        bx, by, bw, bh = ann_info["bbox"]
        bbox_xywh = [bx, by, bw, bh]
        box_xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float32)

    logger.info(f"Ground-Truth BBox (XYWH): {bbox_xywh}")
    logger.info(f"Box Prompt (XYXY):        {box_xyxy.tolist()}")

    # 5. Initialize MobileSAM on CPU
    logger.info(f"Loading MobileSAM ({args.model_type}) checkpoint onto CPU...")
    start_load = time.perf_counter()
    model = sam_model_registry[args.model_type](checkpoint=str(checkpoint_path))
    model.to(device="cpu")
    model.eval()
    predictor = SamPredictor(model)
    time_load = time.perf_counter() - start_load
    logger.info(f"Model loaded successfully in {time_load:.3f} s.")

    # 6. Encode image (image embedding)
    logger.info("Computing image embeddings with MobileSAM ViT-T encoder (CPU)...")
    start_embed = time.perf_counter()
    predictor.set_image(orig_np)
    time_embed = time.perf_counter() - start_embed
    logger.info(f"Image embeddings computed in {time_embed:.3f} s.")

    # 7. Predict masks with box prompt (multimask_output=True)
    logger.info("Running lightweight mask decoder with box prompt (multimask_output=True)...")
    start_predict = time.perf_counter()
    masks, scores, logits = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box_xyxy[None, :],  # shape: (1, 4)
        multimask_output=True,
    )
    time_predict = time.perf_counter() - start_predict
    time_total_inference = time_embed + time_predict
    logger.info(f"Prompt inference completed in {time_predict * 1000.0:.2f} ms.")

    # In multimask mode with 1 box, masks has shape (3, H, W) and scores has shape (3,)
    if masks.ndim == 4:
        masks = masks[0]
        scores = scores[0]

    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx]
    best_score = float(scores[best_idx])
    mask_pixels = int(np.sum(best_mask))
    total_pixels = img_w * img_h
    coverage_pct = (mask_pixels / total_pixels) * 100.0

    logger.info("------------------------------------------------------------------")
    logger.info("  INFERENCE RESULTS")
    logger.info("------------------------------------------------------------------")
    for i, s in enumerate(scores):
        mark = " (Selected Best)" if i == best_idx else ""
        logger.info(f"  Candidate Mask {i+1}: Score = {s:.4f}{mark}")
    logger.info(f"  Selected Candidate Index: {best_idx}")
    logger.info(f"  Selected Candidate Score: {best_score:.4f}")
    logger.info(f"  Mask Active Pixels:       {mask_pixels:,} ({coverage_pct:.3f}% of canvas)")
    logger.info(f"  Image Encoding Time:      {time_embed:.3f} s")
    logger.info(f"  Decoder Prompt Time:      {time_predict:.4f} s")
    logger.info(f"  Total Inference Time:     {time_total_inference:.3f} s")
    logger.info("------------------------------------------------------------------")

    # 8. Render Visualizations
    output_dir.mkdir(parents=True, exist_ok=True)
    box_test_png = output_dir / "mobilesam_box_test.png"
    candidates_png = output_dir / "candidate_masks.png"
    summary_json_path = output_dir / "mobilesam_test_summary.json"

    logger.info("Rendering visual comparison plots...")
    render_box_test_plot(
        orig_pil=orig_pil,
        orig_np=orig_np,
        box_xyxy=box_xyxy,
        best_mask=best_mask,
        best_score=best_score,
        class_name=args.target_class,
        ann_id=ann_id,
        image_id=image_id,
        output_path=box_test_png,
    )

    render_candidate_masks_plot(
        orig_np=orig_np,
        box_xyxy=box_xyxy,
        masks=masks,
        scores=scores,
        best_idx=best_idx,
        class_name=args.target_class,
        output_path=candidates_png,
    )

    # 9. Save Summary JSON
    summary_data = {
        "experiment_name": "mobilesam_single_image_box_prompt",
        "device": "cpu",
        "model_architecture": args.model_type,
        "checkpoint_path": str(checkpoint_path),
        "target_class": args.target_class,
        "image_metadata": {
            "image_id": image_id,
            "file_name": file_name,
            "physical_path": str(physical_img_path),
            "width": img_w,
            "height": img_h,
            "original_subset": img_info.get("original_subset", "unknown"),
        },
        "annotation_metadata": {
            "annotation_id": ann_id,
            "class_name": args.target_class,
            "coco_bbox_xywh": [round(float(v), 2) for v in bbox_xywh],
            "box_prompt_xyxy": [round(float(v), 2) for v in box_xyxy.tolist()],
            "box_width": round(float(box_xyxy[2] - box_xyxy[0]), 2),
            "box_height": round(float(box_xyxy[3] - box_xyxy[1]), 2),
            "box_aspect_ratio_w_over_h": round(
                float((box_xyxy[2] - box_xyxy[0]) / max(0.01, box_xyxy[3] - box_xyxy[1])), 4
            ),
        },
        "mobilesam_results": {
            "multimask_output": True,
            "candidate_scores": [round(float(s), 4) for s in scores],
            "selected_candidate_index": best_idx,
            "selected_candidate_score": round(best_score, 4),
            "mask_dimensions": [img_h, img_w],
            "mask_active_pixel_count": mask_pixels,
            "mask_canvas_coverage_pct": round(coverage_pct, 4),
        },
        "benchmark_timing_seconds": {
            "model_load_time_s": round(time_load, 3),
            "image_embedding_time_s": round(time_embed, 3),
            "prompt_inference_time_s": round(time_predict, 4),
            "total_inference_time_s": round(time_total_inference, 3),
        },
        "output_artifacts": {
            "box_test_plot": str(box_test_png),
            "candidate_masks_plot": str(candidates_png),
            "summary_json": str(summary_json_path),
        },
        "status": "SUCCESS",
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    logger.info(f"Saved test summary JSON: {summary_json_path}")

    logger.info("==================================================================")
    logger.info("  EXPERIMENT 1 COMPLETE: All artifacts generated successfully.")
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
