"""
generate_detection_coco.py
--------------------------
Generates detection-ready COCO JSON files and master manifests for Faster R-CNN object detection:

Inputs:
- 04_datasets/splits/train_coco.json, val_coco.json, test_coco.json
- 04_datasets/splits/manifest_splits.csv
- canonical_class_mapping.json & model_class_mapping.json

Outputs:
- 04_datasets/detection/processed/train_detection.json
- 04_datasets/detection/processed/validation_detection.json
- 04_datasets/detection/processed/test_detection.json
- 04_datasets/detection/manifests/detection_manifest.csv

Key Architectural Features:
1. Strips instance segmentation polygon fields (reduces file size and RAM footprint for CPU-only training).
2. Retains original COCO [x, y, w, h] format in the JSON file while adding computed [x_min, y_min, x_max, y_max] box_2pt field.
3. Maps category_id cleanly to contiguous model indices 0..14 (or TorchVision labels 1..15).
4. Strictly preserves original annotation IDs, image IDs, and file names.
5. Builds a unified detection_manifest.csv retaining video provenance, timestamp, frame number, sequence group, and scenario.
6. Dry-run support without writing files.
"""

import os
import sys
import json
import csv
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("generate_detection_coco")


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_detection_coco_dict(
    source_coco: Dict[str, Any],
    split_name: str,
    model_mapping: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Transforms source COCO data into a streamlined detection-ready representation.
    """
    name_to_model_idx = model_mapping["name_to_model_index"]
    model_idx_to_name = model_mapping["model_index_to_name"]
    canonical_to_model_idx = model_mapping["canonical_id_to_model_index"]

    # Build categories list for detection: 15 active categories
    categories = []
    for idx_str, cname in sorted(model_idx_to_name.items(), key=lambda x: int(x[0])):
        categories.append({
            "id": int(idx_str),
            "name": cname,
            "supercategory": "ohe_railway",
            "torchvision_label": int(idx_str) + 1  # 1..15
        })

    detection_annotations = []
    for ann in source_coco.get("annotations", []):
        cid = ann["category_id"]
        
        # Resolve to contiguous model index 0..14
        if str(cid) in model_idx_to_name:
            model_category_id = int(cid)
        elif str(cid) in canonical_to_model_idx:
            model_category_id = canonical_to_model_idx[str(cid)]
        else:
            logger.warning(f"Skipping annotation {ann.get('id')} with unmapped category {cid}")
            continue

        x, y, w, h = ann["bbox"]
        x_min = round(float(x), 2)
        y_min = round(float(y), 2)
        x_max = round(float(x + w), 2)
        y_max = round(float(y + h), 2)

        # Faster R-CNN detection object (omitting polygons)
        det_ann = {
            "id": ann["id"],
            "image_id": ann["image_id"],
            "category_id": model_category_id,
            "category_name": model_idx_to_name[str(model_category_id)],
            "torchvision_label": model_category_id + 1,
            "bbox": [x_min, y_min, round(float(w), 2), round(float(h), 2)],
            "box_2pt": [x_min, y_min, x_max, y_max],
            "area": round(float(ann.get("area", w * h)), 2),
            "iscrowd": ann.get("iscrowd", 0)
        }
        detection_annotations.append(det_ann)

    detection_coco = {
        "info": {
            "description": f"Southern Railway OHE-MRI Faster R-CNN Detection Dataset - {split_name.capitalize()} Split",
            "url": "https://github.com/AiSpry/OHE-Inspection",
            "version": "2.0_detection",
            "year": 2026,
            "contributor": "AiSpry Computer Vision Team"
        },
        "licenses": source_coco.get("licenses", []),
        "images": source_coco.get("images", []),
        "annotations": detection_annotations,
        "categories": categories
    }

    return detection_coco


def generate_detection_artifacts(config_path: Path, dry_run: bool = False):
    project_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)

    logger.info("=" * 80)
    logger.info("Phase 2: Generating Detection-Ready COCO Annotations & Manifests")
    logger.info("Architecture: Faster R-CNN ResNet-50-FPN")
    logger.info(f"Dry-run: {dry_run}")
    logger.info("=" * 80)

    model_mapping_path = project_root / config["source_paths"]["model_mapping"]
    with open(model_mapping_path, "r", encoding="utf-8") as f:
        model_mapping = json.load(f)

    # Destination directories
    proc_dir = project_root / config["target_paths"]["processed_dir"]
    man_dir = project_root / config["target_paths"]["manifests_dir"]
    rep_dir = project_root / config["target_paths"]["reports_dir"]

    if not dry_run:
        proc_dir.mkdir(parents=True, exist_ok=True)
        man_dir.mkdir(parents=True, exist_ok=True)
        rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Process Splits
    split_configs = {
        "train": (
            project_root / config["source_paths"]["split_coco_files"]["train"],
            project_root / config["target_paths"]["detection_coco_files"]["train"]
        ),
        "validation": (
            project_root / config["source_paths"]["split_coco_files"]["validation"],
            project_root / config["target_paths"]["detection_coco_files"]["validation"]
        ),
        "test": (
            project_root / config["source_paths"]["split_coco_files"]["test"],
            project_root / config["target_paths"]["detection_coco_files"]["test"]
        )
    }

    total_images_generated = 0
    total_annotations_generated = 0

    for split_name, (in_path, out_path) in split_configs.items():
        if not in_path.exists():
            logger.error(f"Source split COCO file missing: {in_path}")
            continue

        with open(in_path, "r", encoding="utf-8") as f:
            src_coco = json.load(f)

        det_coco = build_detection_coco_dict(src_coco, split_name, model_mapping)
        n_imgs = len(det_coco["images"])
        n_anns = len(det_coco["annotations"])
        total_images_generated += n_imgs
        total_annotations_generated += n_anns

        logger.info(f"Generated {split_name} detection dataset: {n_imgs} images, {n_anns} annotations.")

        if not dry_run:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(det_coco, f, indent=2)
            logger.info(f" - Saved: {out_path}")

    # 2. Build detection_manifest.csv
    manifest_splits_path = project_root / config["source_paths"]["manifest_splits"]
    out_manifest_csv = project_root / config["target_paths"]["detection_manifest_csv"]

    if manifest_splits_path.exists():
        with open(manifest_splits_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        logger.info(f"Building detection manifest from {len(rows)} split manifest records...")
        fieldnames = [
            "image_id", "image_filename", "source_video_id", "frame_number", "timestamp_ms",
            "sequence_group_id", "scenario", "split", "image_width", "image_height",
            "image_format", "channel_format", "annotation_count", "source_path", "detection_class_ids"
        ]

        manifest_records = []
        for r in rows:
            rec = {
                "image_id": r["image_id"],
                "image_filename": Path(r["file_name"]).name,
                "source_video_id": r["video_id"],
                "frame_number": r["frame_number"],
                "timestamp_ms": r["video_offset_ms"],
                "sequence_group_id": r["sequence_group"],
                "scenario": r["original_subset"],
                "split": r["split"],
                "image_width": 640,
                "image_height": 480,
                "image_format": "JPEG",
                "channel_format": "RGB",
                "annotation_count": r["annotation_count"],
                "source_path": r["file_name"],
                "detection_class_ids": r.get("class_ids", "")
            }
            manifest_records.append(rec)

        if not dry_run:
            with open(out_manifest_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(manifest_records)
            logger.info(f" - Saved detection manifest: {out_manifest_csv} ({len(manifest_records)} records)")

    logger.info("=" * 80)
    logger.info(f"Phase 2 Detection Dataset Preparation Completed.")
    logger.info(f"Total Images: {total_images_generated} | Total Annotations: {total_annotations_generated}")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Detection COCO Annotations & Manifests")
    parser.add_argument("--config", type=str, default="configs/detection_preprocessing.yaml", help="Path to config YAML")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing files")
    args = parser.parse_args()

    generate_detection_artifacts(Path(args.config), dry_run=args.dry_run)
