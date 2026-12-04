"""
preview_augmentations.py
------------------------
Visual preview and inspection utility for OHE bounding-box detection augmentation.
Generates high-resolution side-by-side visual comparisons (Original vs. Augmented).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

# Add script directory to Python path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from torchvision import tv_tensors
from detection_augmentations import (
    build_train_transforms,
    load_augmentation_config,
    set_seed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("preview_augmentations")

# Distinct color palette for 15 OHE classes
CLASS_COLORS = {
    0: "#e41a1c",   # bridge_structure (red)
    1: "#377eb8",   # cantilever_assembly (blue)
    2: "#4daf4a",   # carbon_strip (green)
    3: "#984ea3",   # catenary_wire (purple)
    4: "#ff7f00",   # contact_point (orange)
    5: "#ffff33",   # contact_wire (yellow)
    6: "#a65628",   # cross_span_wire (brown)
    7: "#f781bf",   # dropper (pink)
    8: "#999999",   # jumper_wire (grey)
    9: "#66c2a5",   # ohe_mast (teal)
    10: "#fc8d62",  # ohe_portal_gantry (salmon)
    11: "#8da0cb",  # other_background (lavender)
    12: "#e78ac3",  # pantograph_pan (magenta)
    13: "#a6d854",  # section _insulator_assembly (light green)
    14: "#ffd92f",  # tree_vegetation (gold)
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview OHE Bounding-Box Augmentations."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/detection_augmentation.yaml",
        help="Path to detection_augmentation.yaml",
    )
    parser.add_argument(
        "--train-coco",
        type=str,
        default="04_datasets/detection/processed/train_detection.json",
        help="Path to train_detection.json",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default="04_datasets/detection/images",
        help="Directory containing detection images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="08_outputs/phase3_augmentation/previews",
        help="Directory to save preview plots",
    )
    parser.add_argument(
        "--num-samples-per-scenario",
        type=int,
        default=4,
        help="Number of samples to preview per scenario (Normal, Bridge, Mast)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic preview generation",
    )
    return parser.parse_args()


def resolve_image_path(images_dir: Path, file_name: str, project_root: Path) -> Path:
    candidates = [
        images_dir / file_name,
        images_dir / Path(file_name).name,
        project_root / file_name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_normal" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_bridge" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_mast" / Path(file_name).name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError(f"Image not found: {file_name}")


def render_comparison_plot(
    orig_img_pil: Image.Image,
    aug_img_tensor: torch.Tensor,
    orig_boxes: List[List[float]],
    orig_labels: List[int],
    aug_boxes: List[List[float]],
    aug_labels: List[int],
    cat_id_to_name: Dict[int, str],
    output_path: Path,
    title: str = "OHE Augmentation Preview: Original vs Augmented",
) -> None:
    """
    Renders a 2-panel side-by-side plot of Original vs Augmented image with bounding boxes.
    """
    # Convert augmented tensor [3, H, W] in [0, 1] to numpy [H, W, 3] in [0, 255]
    aug_np = aug_img_tensor.permute(1, 2, 0).cpu().numpy()
    aug_np = np.clip(aug_np * 255.0, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), dpi=150)

    # 1. Original Panel
    axes[0].imshow(orig_img_pil)
    axes[0].set_title(
        f"Original Training Frame ({len(orig_boxes)} Ground-Truth Boxes)",
        fontweight="bold",
        fontsize=12,
    )
    axes[0].axis("off")

    for i, box in enumerate(orig_boxes):
        x1, y1, x2, y2 = box
        lbl = orig_labels[i]
        cname = cat_id_to_name.get(lbl, f"class_{lbl}")
        color = CLASS_COLORS.get(lbl % 15, "#00ff00")
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        rect = patches.Rectangle(
            (x1, y1), w, h, linewidth=1.2, edgecolor=color, facecolor="none"
        )
        axes[0].add_patch(rect)
        if i % 2 == 0:  # Avoid overlapping text clutter
            axes[0].text(
                x1,
                max(0, y1 - 2),
                cname,
                fontsize=6.5,
                color="white",
                bbox=dict(boxstyle="square,pad=0.1", fc=color, ec="none", alpha=0.85),
            )

    # 2. Augmented Panel
    axes[1].imshow(aug_np)
    axes[1].set_title(
        f"Augmented Frame (Synchronized Transforms: {len(aug_boxes)} Boxes)",
        fontweight="bold",
        fontsize=12,
    )
    axes[1].axis("off")

    for i, box in enumerate(aug_boxes):
        x1, y1, x2, y2 = box
        lbl = aug_labels[i]
        cname = cat_id_to_name.get(lbl, f"class_{lbl}")
        color = CLASS_COLORS.get(lbl % 15, "#00ff00")
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        rect = patches.Rectangle(
            (x1, y1), w, h, linewidth=1.2, edgecolor=color, facecolor="none"
        )
        axes[1].add_patch(rect)
        if i % 2 == 0:
            axes[1].text(
                x1,
                max(0, y1 - 2),
                cname,
                fontsize=6.5,
                color="white",
                bbox=dict(boxstyle="square,pad=0.1", fc=color, ec="none", alpha=0.85),
            )

    fig.suptitle(title, fontweight="bold", fontsize=14, y=0.98)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved preview: {output_path}")


def generate_previews(
    config_path: Path,
    coco_path: Path,
    images_dir: Path,
    output_dir: Path,
    num_samples_per_scenario: int = 4,
    seed: int = 42,
) -> List[Path]:
    set_seed(seed)
    cfg = load_augmentation_config(config_path)
    train_transforms = build_train_transforms(cfg)

    logger.info(f"Loading COCO dataset from {coco_path}")
    with open(coco_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco_data.get("categories", [])}
    anns_by_img = {}
    for ann in coco_data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Group images by original_subset
    images_by_scenario = {"normal": [], "bridge": [], "mast": []}
    for img in coco_data.get("images", []):
        scen = img.get("original_subset", "normal").lower()
        if scen in images_by_scenario:
            images_by_scenario[scen].append(img)
        else:
            images_by_scenario["normal"].append(img)

    saved_previews = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario_name, img_list in images_by_scenario.items():
        if not img_list:
            continue
        
        # Step through scenario images to pick diverse samples
        step = max(1, len(img_list) // num_samples_per_scenario)
        selected_imgs = img_list[::step][:num_samples_per_scenario]

        for idx, img_info in enumerate(selected_imgs, 1):
            img_id = img_info["id"]
            fn = img_info["file_name"]
            try:
                img_path = resolve_image_path(images_dir, fn, PROJECT_ROOT)
            except FileNotFoundError:
                logger.warning(f"Could not resolve image {fn}, skipping.")
                continue

            orig_pil = Image.open(img_path).convert("RGB")
            w, h = orig_pil.size
            anns = anns_by_img.get(img_id, [])

            orig_boxes = []
            orig_labels = []
            for a in anns:
                if "box_2pt" in a:
                    orig_boxes.append(a["box_2pt"])
                else:
                    x, y, bw, bh = a["bbox"]
                    orig_boxes.append([x, y, x + bw, y + bh])
                orig_labels.append(a["category_id"])

            if not orig_boxes:
                continue

            boxes_tensor = tv_tensors.BoundingBoxes(
                torch.tensor(orig_boxes, dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(h, w),
            )
            labels_tensor = torch.tensor(orig_labels, dtype=torch.int64)

            target = {
                "boxes": boxes_tensor,
                "labels": labels_tensor,
                "image_id": torch.tensor([img_id]),
            }

            aug_img, aug_target = train_transforms(orig_pil, target)

            aug_boxes = aug_target["boxes"].tolist()
            aug_labels = aug_target["labels"].tolist()

            out_file = output_dir / f"preview_{scenario_name}_{idx:02d}_{Path(fn).stem}.png"
            title = (
                f"OHE Augmentation Preview – {scenario_name.capitalize()} Scenario "
                f"(Frame: {Path(fn).stem})"
            )
            render_comparison_plot(
                orig_img_pil=orig_pil,
                aug_img_tensor=aug_img,
                orig_boxes=orig_boxes,
                orig_labels=orig_labels,
                aug_boxes=aug_boxes,
                aug_labels=aug_labels,
                cat_id_to_name=cat_id_to_name,
                output_path=out_file,
                title=title,
            )
            saved_previews.append(out_file)

    logger.info(f"Generated {len(saved_previews)} preview images in {output_dir}")
    return saved_previews


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    coco_path = PROJECT_ROOT / args.train_coco
    images_dir = PROJECT_ROOT / args.images_dir
    output_dir = PROJECT_ROOT / args.output_dir

    if not config_path.exists():
        logger.error(f"Config path {config_path} does not exist.")
        sys.exit(1)
    if not coco_path.exists():
        logger.error(f"COCO file {coco_path} does not exist.")
        sys.exit(1)

    saved = generate_previews(
        config_path=config_path,
        coco_path=coco_path,
        images_dir=images_dir,
        output_dir=output_dir,
        num_samples_per_scenario=args.num_samples_per_scenario,
        seed=args.seed,
    )
    logger.info(f"Successfully created {len(saved)} preview images.")


if __name__ == "__main__":
    main()
