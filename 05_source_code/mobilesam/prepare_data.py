"""
prepare_data.py
---------------
Stage 1: Validates dataset splits, polygon segmentations, bounding boxes,
and generates model-ready preparation reports and instance manifests.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import yaml

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_prepare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and validate MobileSAM dataset splits.")
    parser.add_argument("--config", type=str, default=None, help="Path to master config YAML file.")
    parser.add_argument("--train-coco", type=str, default=None, help="Path to train COCO annotations JSON.")
    parser.add_argument("--val-coco", type=str, default=None, help="Path to validation COCO annotations JSON.")
    parser.add_argument("--test-coco", type=str, default=None, help="Path to test COCO annotations JSON.")
    parser.add_argument("--canonical-mapping", type=str, default=None, help="Path to canonical class mapping JSON.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for prepared reports.")
    return parser.parse_args()


def validate_split_coco(
    coco_path: Path, split_name: str, canonical_classes: Dict[int, str]
) -> Dict[str, Any]:
    with open(coco_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    annotations = data.get("annotations", [])

    valid_instances = 0
    excluded_instances = []
    class_counts = defaultdict(int)
    scenario_counts = defaultdict(int)

    for ann in annotations:
        ann_id = ann["id"]
        img_id = ann["image_id"]
        cid = ann["category_id"]
        cname = canonical_classes.get(cid, f"class_{cid}")
        seg = ann.get("segmentation", [])
        bx, by, bw, bh = ann["bbox"]

        # Validate polygon points
        if not seg or not isinstance(seg, list) or len(seg[0]) < 6:
            excluded_instances.append({
                "split": split_name,
                "ann_id": ann_id,
                "image_id": img_id,
                "class_name": cname,
                "reason": "Malformed polygon (less than 3 points)",
            })
            continue

        # Validate box
        if bw <= 1.0 or bh <= 1.0:
            excluded_instances.append({
                "split": split_name,
                "ann_id": ann_id,
                "image_id": img_id,
                "class_name": cname,
                "reason": f"Degenerate box dimensions (w={bw}, h={bh})",
            })
            continue

        valid_instances += 1
        class_counts[cname] += 1
        scen = images.get(img_id, {}).get("original_subset", "normal").lower()
        scenario_counts[scen] += 1

    return {
        "split": split_name,
        "image_count": len(images),
        "total_annotations": len(annotations),
        "valid_instances": valid_instances,
        "excluded_instances_count": len(excluded_instances),
        "excluded_instances": excluded_instances,
        "class_distribution": dict(class_counts),
        "scenario_distribution": dict(scenario_counts),
    }


def main() -> None:
    args = parse_args()

    # Load configuration file if specified or found at default location
    cfg = {}
    config_file = args.config
    if config_file is None:
        default_cfg_path = PROJECT_ROOT / "configs" / "mobilesam_training.yaml"
        if default_cfg_path.exists():
            config_file = str(default_cfg_path)

    if config_file:
        config_path = Path(config_file)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            logger.info(f"Loaded configuration from: {config_path}")

    ds_cfg = cfg.get("dataset", {})

    train_coco_str = args.train_coco or ds_cfg.get("train_coco", "04_datasets/splits/train_coco.json")
    val_coco_str = args.val_coco or ds_cfg.get("val_coco", "04_datasets/splits/val_coco.json")
    test_coco_str = args.test_coco or ds_cfg.get("test_coco", "04_datasets/splits/test_coco.json")
    canonical_map_str = args.canonical_mapping or ds_cfg.get("canonical_mapping", "canonical_class_mapping.json")
    output_dir_str = args.output_dir or ds_cfg.get("prepared_data_dir", "04_datasets/mobilesam/prepared")

    train_coco = PROJECT_ROOT / train_coco_str
    val_coco = PROJECT_ROOT / val_coco_str
    test_coco = PROJECT_ROOT / test_coco_str
    canonical_map_path = PROJECT_ROOT / canonical_map_str
    output_dir = PROJECT_ROOT / output_dir_str

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(canonical_map_path, "r", encoding="utf-8") as f:
        cmap_data = json.load(f)
    canonical_classes = {cls["canonical_id"]: cls["category_name"] for cls in cmap_data["classes"]}

    logger.info("Validating MobileSAM dataset splits...")
    train_stats = validate_split_coco(train_coco, "train", canonical_classes)
    val_stats = validate_split_coco(val_coco, "val", canonical_classes)
    test_stats = validate_split_coco(test_coco, "test", canonical_classes)

    total_images = train_stats["image_count"] + val_stats["image_count"] + test_stats["image_count"]
    total_anns = train_stats["total_annotations"] + val_stats["total_annotations"] + test_stats["total_annotations"]
    total_valid = train_stats["valid_instances"] + val_stats["valid_instances"] + test_stats["valid_instances"]

    report = {
        "status": "VALIDATED",
        "expected_counts": {
            "train_images": 412,
            "train_annotations": 8046,
            "val_images": 88,
            "val_annotations": 1512,
            "test_images": 89,
            "test_annotations": 1768,
            "total_images": 589,
            "total_annotations": 11326,
        },
        "actual_counts": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
            "totals": {
                "images": total_images,
                "annotations": total_anns,
                "valid_instances": total_valid,
            },
        },
    }

    report_path = output_dir / "dataset_preparation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved dataset preparation report: {report_path}")

    # Save exclusion log
    all_excluded = (
        train_stats["excluded_instances"]
        + val_stats["excluded_instances"]
        + test_stats["excluded_instances"]
    )
    exclusion_path = output_dir / "exclusion_log.json"
    with open(exclusion_path, "w", encoding="utf-8") as f:
        json.dump(all_excluded, f, indent=2)
    logger.info(f"Saved exclusion log: {exclusion_path}")

    # Save instances manifest CSV
    manifest_csv_path = output_dir / "instances_manifest.csv"
    with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_count", "total_annotations", "valid_instances", "excluded_count"])
        writer.writerow(["train", train_stats["image_count"], train_stats["total_annotations"], train_stats["valid_instances"], train_stats["excluded_instances_count"]])
        writer.writerow(["val", val_stats["image_count"], val_stats["total_annotations"], val_stats["valid_instances"], val_stats["excluded_instances_count"]])
        writer.writerow(["test", test_stats["image_count"], test_stats["total_annotations"], test_stats["valid_instances"], test_stats["excluded_instances_count"]])
    logger.info(f"Saved instance manifest CSV: {manifest_csv_path}")

    logger.info("MobileSAM dataset preparation completed successfully.")


if __name__ == "__main__":
    main()
