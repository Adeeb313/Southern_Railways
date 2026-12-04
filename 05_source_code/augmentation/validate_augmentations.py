"""
Validation utility for Phase 3 Detection Data Augmentation.
Verifies bounding box integrity, coordinate clipping, thin-wire preservation,
and rare-class retention across stochastic augmentation passes.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image

# Add script directory to Python path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
logger = logging.getLogger("validate_augmentations")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate bounding box integrity under augmentation."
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
        help="Directory containing detection images (640x480)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="08_outputs/phase3_augmentation",
        help="Directory to save validation report",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of dataset images to sample for stress testing",
    )
    parser.add_argument(
        "--passes-per-sample",
        type=int,
        default=5,
        help="Number of stochastic augmentation passes per sample image",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for validation run",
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


def load_coco_annotations(json_path: Path) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[Dict[str, Any]]], Dict[int, str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    images = {img["id"]: img for img in data["images"]}
    cat_id_to_name = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    
    image_to_anns = defaultdict(list)
    for ann in data.get("annotations", []):
        image_to_anns[ann["image_id"]].append(ann)
        
    return images, image_to_anns, cat_id_to_name


def validate_transforms(
    config_path: Path,
    coco_path: Path,
    images_dir: Path,
    output_dir: Path,
    num_samples: int = 50,
    passes_per_sample: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Stress-tests the augmentation pipeline against real training samples.
    """
    set_seed(seed)
    logger.info(f"Loading augmentation configuration from {config_path}")
    cfg = load_augmentation_config(config_path)
    train_transforms = build_train_transforms(cfg)

    logger.info(f"Loading COCO dataset from {coco_path}")
    images, image_to_anns, cat_id_to_name = load_coco_annotations(coco_path)

    image_ids = sorted(list(images.keys()))
    if num_samples < len(image_ids):
        step = max(1, len(image_ids) // num_samples)
        selected_ids = image_ids[::step][:num_samples]
    else:
        selected_ids = image_ids

    logger.info(
        f"Commencing validation test: {len(selected_ids)} images x "
        f"{passes_per_sample} passes = {len(selected_ids) * passes_per_sample} total executions."
    )

    total_passes = 0
    total_original_boxes = 0
    total_augmented_boxes = 0

    violations = {
        "out_of_bounds": 0,
        "inverted_coords": 0,
        "zero_area": 0,
        "label_length_mismatch": 0,
        "infinite_or_nan": 0,
    }

    class_original_counts = defaultdict(int)
    class_augmented_counts = defaultdict(int)
    thin_wire_stats = {
        "contact_wire_original": 0,
        "contact_wire_preserved": 0,
        "catenary_wire_original": 0,
        "catenary_wire_preserved": 0,
    }

    for img_id in selected_ids:
        img_info = images[img_id]
        img_filename = img_info["file_name"]
        try:
            img_path = resolve_image_path(images_dir, img_filename, PROJECT_ROOT)
        except FileNotFoundError:
            logger.warning(f"Image file {img_filename} could not be resolved. Skipping.")
            continue

        orig_pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = orig_pil.size
        anns = image_to_anns.get(img_id, [])

        if not anns:
            continue

        raw_boxes = []
        raw_labels = []
        for ann in anns:
            if "box_2pt" in ann:
                box = ann["box_2pt"]
            else:
                x, y, w, h = ann["bbox"]
                box = [x, y, x + w, y + h]
            raw_boxes.append(box)
            raw_labels.append(ann["category_id"])
            cname = ann.get("category_name", cat_id_to_name.get(ann["category_id"], f"class_{ann['category_id']}"))
            class_original_counts[cname] += passes_per_sample
            if cname == "contact_wire":
                thin_wire_stats["contact_wire_original"] += passes_per_sample
            elif cname == "catenary_wire":
                thin_wire_stats["catenary_wire_original"] += passes_per_sample

        total_original_boxes += len(raw_boxes) * passes_per_sample

        for pass_idx in range(passes_per_sample):
            total_passes += 1
            boxes_tensor = tv_tensors.BoundingBoxes(
                torch.tensor(raw_boxes, dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(orig_h, orig_w),
            )
            labels_tensor = torch.tensor(raw_labels, dtype=torch.int64)

            target = {
                "boxes": boxes_tensor,
                "labels": labels_tensor,
                "image_id": torch.tensor([img_id]),
            }

            try:
                aug_img, aug_target = train_transforms(orig_pil, target)
            except Exception as e:
                logger.error(f"Augmentation raised exception on image {img_filename}, pass {pass_idx}: {e}")
                raise

            aug_boxes = aug_target["boxes"]
            aug_labels = aug_target["labels"]

            # 1. Label and box length check
            if len(aug_boxes) != len(aug_labels):
                violations["label_length_mismatch"] += 1

            total_augmented_boxes += len(aug_boxes)

            # Check individual box constraints
            for b_idx in range(len(aug_boxes)):
                box = aug_boxes[b_idx].tolist()
                lbl = aug_labels[b_idx].item()
                cname = cat_id_to_name.get(lbl, f"class_{lbl}")
                class_augmented_counts[cname] += 1

                if cname == "contact_wire":
                    thin_wire_stats["contact_wire_preserved"] += 1
                elif cname == "catenary_wire":
                    thin_wire_stats["catenary_wire_preserved"] += 1

                x1, y1, x2, y2 = box

                # Check NaN / Inf
                if any(math.isnan(v) or math.isinf(v) for v in (x1, y1, x2, y2)):
                    violations["infinite_or_nan"] += 1

                # Check ordering
                if x2 <= x1 or y2 <= y1:
                    violations["inverted_coords"] += 1

                # Check area
                area = (x2 - x1) * (y2 - y1)
                if area <= 0:
                    violations["zero_area"] += 1

                # Check boundary within canvas (with floating point tolerance)
                if x1 < -0.01 or y1 < -0.01 or x2 > orig_w + 0.01 or y2 > orig_h + 0.01:
                    violations["out_of_bounds"] += 1

    # Retention analysis
    retention_rate = (
        (total_augmented_boxes / total_original_boxes * 100.0)
        if total_original_boxes > 0
        else 0.0
    )

    logger.info("==================================================")
    logger.info("        AUGMENTATION VALIDATION RESULTS          ")
    logger.info("==================================================")
    logger.info(f"Total stochastic passes executed: {total_passes}")
    logger.info(f"Total source box evaluations:    {total_original_boxes}")
    logger.info(f"Total augmented box outputs:     {total_augmented_boxes}")
    logger.info(f"Bounding box retention rate:     {retention_rate:.2f}%")
    logger.info("--------------------------------------------------")
    logger.info(f"Out of bounds violations:        {violations['out_of_bounds']}")
    logger.info(f"Inverted coordinates (x2<=x1):   {violations['inverted_coords']}")
    logger.info(f"Zero or negative area boxes:     {violations['zero_area']}")
    logger.info(f"Label / box count mismatches:    {violations['label_length_mismatch']}")
    logger.info(f"NaN / Inf coordinates:           {violations['infinite_or_nan']}")
    logger.info("--------------------------------------------------")
    logger.info(
        f"Contact wire retention:          "
        f"{thin_wire_stats['contact_wire_preserved']} / {thin_wire_stats['contact_wire_original']} "
        f"({(thin_wire_stats['contact_wire_preserved'] / max(1, thin_wire_stats['contact_wire_original']) * 100):.2f}%)"
    )
    logger.info(
        f"Catenary wire retention:         "
        f"{thin_wire_stats['catenary_wire_preserved']} / {thin_wire_stats['catenary_wire_original']} "
        f"({(thin_wire_stats['catenary_wire_preserved'] / max(1, thin_wire_stats['catenary_wire_original']) * 100):.2f}%)"
    )
    logger.info("==================================================")

    passed = (
        violations["out_of_bounds"] == 0
        and violations["inverted_coords"] == 0
        and violations["zero_area"] == 0
        and violations["label_length_mismatch"] == 0
        and violations["infinite_or_nan"] == 0
        and retention_rate >= 99.9
    )

    report = {
        "status": "PASSED" if passed else "FAILED",
        "total_passes": total_passes,
        "total_original_boxes": total_original_boxes,
        "total_augmented_boxes": total_augmented_boxes,
        "box_retention_rate_pct": round(retention_rate, 4),
        "violations": violations,
        "thin_wire_preservation": thin_wire_stats,
        "class_retention": {
            cname: {
                "original": class_original_counts[cname],
                "augmented": class_augmented_counts[cname],
                "retention_pct": round(
                    class_augmented_counts[cname] / max(1, class_original_counts[cname]) * 100.0,
                    2,
                ),
            }
            for cname in sorted(class_original_counts.keys())
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "augmentation_validation_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Validation report saved to {report_file}")

    return report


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

    report = validate_transforms(
        config_path=config_path,
        coco_path=coco_path,
        images_dir=images_dir,
        output_dir=output_dir,
        num_samples=args.num_samples,
        passes_per_sample=args.passes_per_sample,
        seed=args.seed,
    )

    if report["status"] == "PASSED":
        logger.info("ALL AUGMENTATION INTEGRITY CHECKS PASSED.")
        sys.exit(0)
    else:
        logger.error("AUGMENTATION INTEGRITY CHECKS FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
