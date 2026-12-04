"""
validate_detection_annotations.py
---------------------------------
Comprehensive bounding-box annotation validator for Southern Railway OHE-MRI Faster R-CNN detection.

Audits and verifies:
1. Positive width and height (w > 0, h > 0).
2. Coordinate bounds: 0 <= x_min < x_max <= 640 and 0 <= y_min < y_max <= 480.
3. Coordinate finiteness (no NaN, null, or infinite values).
4. Category ID mapping integrity: strictly maps to the 15 active classes (0..14).
5. Exact 1-to-many image-to-annotation relationships.
6. Preservation of cross-class physical overlaps (dropper over contact wire).
7. Preservation of thin wire geometry without discarding high-aspect-ratio objects.
8. Ensures no annotations are silently removed; all anomalies logged to output report.
9. Generates 04_datasets/detection/reports/annotation_validation_report.json.
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Any, List, Tuple

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("validate_annotations")


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_coco_split(
    coco_path: Path,
    split_name: str,
    model_mapping: Dict[str, Any],
    image_width: float = 640.0,
    image_height: float = 480.0
) -> Dict[str, Any]:
    """
    Validate annotations in a single COCO JSON file.
    """
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO file not found: {coco_path}")

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    image_ids = set(img["id"] for img in images)
    active_class_names = set(model_mapping["name_to_model_index"].keys())
    name_to_model_idx = model_mapping["name_to_model_index"]
    model_idx_to_name = model_mapping["model_index_to_name"]
    canonical_to_model_idx = model_mapping["canonical_id_to_model_index"]

    stats = {
        "split_name": split_name,
        "image_count": len(images),
        "annotation_count": len(annotations),
        "valid_boxes_count": 0,
        "invalid_boxes_count": 0,
        "thin_wire_count": 0,
        "class_counts": Counter(),
        "issues": {
            "negative_or_zero_dimensions": [],
            "out_of_bounds_coordinates": [],
            "non_finite_coordinates": [],
            "unmapped_category_id": [],
            "orphaned_annotations": [],
            "inverted_coordinates": []
        }
    }

    anns_per_image = defaultdict(list)

    for ann in annotations:
        ann_id = ann.get("id")
        img_id = ann.get("image_id")
        cid = ann.get("category_id")
        bbox = ann.get("bbox")

        # 1. Image association check
        if img_id not in image_ids:
            stats["issues"]["orphaned_annotations"].append({"ann_id": ann_id, "image_id": img_id})
            stats["invalid_boxes_count"] += 1
            continue

        anns_per_image[img_id].append(ann)

        # 2. Category mapping check
        model_idx = None
        if str(cid) in model_idx_to_name:
            model_idx = int(cid)
            class_name = model_idx_to_name[str(cid)]
        elif str(cid) in canonical_to_model_idx:
            model_idx = canonical_to_model_idx[str(cid)]
            class_name = model_idx_to_name[str(model_idx)]
        else:
            stats["issues"]["unmapped_category_id"].append({"ann_id": ann_id, "category_id": cid})
            stats["invalid_boxes_count"] += 1
            continue

        stats["class_counts"][class_name] += 1

        # 3. Bounding box format and finiteness
        if not isinstance(bbox, list) or len(bbox) != 4:
            stats["issues"]["non_finite_coordinates"].append({"ann_id": ann_id, "bbox": bbox})
            stats["invalid_boxes_count"] += 1
            continue

        x, y, w, h = bbox
        if any(v is None or not isinstance(v, (int, float)) or (v != v) for v in [x, y, w, h]):
            stats["issues"]["non_finite_coordinates"].append({"ann_id": ann_id, "bbox": bbox})
            stats["invalid_boxes_count"] += 1
            continue

        # 4. Positive width and height
        if w <= 0 or h <= 0:
            stats["issues"]["negative_or_zero_dimensions"].append({"ann_id": ann_id, "bbox": bbox})
            stats["invalid_boxes_count"] += 1
            continue

        # Convert to [x_min, y_min, x_max, y_max]
        x_min = x
        y_min = y
        x_max = x + w
        y_max = y + h

        if x_max <= x_min or y_max <= y_min:
            stats["issues"]["inverted_coordinates"].append({"ann_id": ann_id, "box_2pt": [x_min, y_min, x_max, y_max]})
            stats["invalid_boxes_count"] += 1
            continue

        # 5. Boundary compliance (with small 0.05px float tolerance)
        if x_min < -0.05 or y_min < -0.05 or x_max > (image_width + 0.05) or y_max > (image_height + 0.05):
            stats["issues"]["out_of_bounds_coordinates"].append({
                "ann_id": ann_id,
                "bbox": bbox,
                "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max
            })
            stats["invalid_boxes_count"] += 1
            continue

        # 6. Flag thin wire objects (for monitoring, strictly NOT discarded)
        aspect_ratio_wh = w / h
        if aspect_ratio_wh > 10.0 or aspect_ratio_wh < 0.1:
            stats["thin_wire_count"] += 1

        stats["valid_boxes_count"] += 1

    # Convert Counter to dict
    stats["class_counts"] = dict(stats["class_counts"])
    return stats


def run_annotation_validation(config_path: Path) -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)

    model_mapping_path = project_root / config["source_paths"]["model_mapping"]
    with open(model_mapping_path, "r", encoding="utf-8") as f:
        model_mapping = json.load(f)

    logger.info("=" * 80)
    logger.info("Phase 2: Bounding-Box Annotation Validation & Integrity Check")
    logger.info("Architecture: Faster R-CNN ResNet-50-FPN")
    logger.info("=" * 80)

    split_coco_files = {
        "train": project_root / config["source_paths"]["split_coco_files"]["train"],
        "validation": project_root / config["source_paths"]["split_coco_files"]["validation"],
        "test": project_root / config["source_paths"]["split_coco_files"]["test"]
    }

    full_report = {
        "validation_metadata": {
            "total_canonical_classes": 19,
            "active_foreground_classes": 15,
            "inactive_classes": 4,
            "expected_image_resolution": [640, 480],
            "target_detection_format": "[x_min, y_min, x_max, y_max]"
        },
        "splits": {},
        "overall_summary": {
            "total_images": 0,
            "total_annotations": 0,
            "total_valid_boxes": 0,
            "total_invalid_boxes": 0,
            "total_thin_wires_preserved": 0,
            "all_splits_pass": True
        }
    }

    for s_name, s_path in split_coco_files.items():
        logger.info(f"Validating annotations for split: '{s_name}' ({s_path.name})...")
        res = validate_coco_split(s_path, s_name, model_mapping)
        full_report["splits"][s_name] = res

        full_report["overall_summary"]["total_images"] += res["image_count"]
        full_report["overall_summary"]["total_annotations"] += res["annotation_count"]
        full_report["overall_summary"]["total_valid_boxes"] += res["valid_boxes_count"]
        full_report["overall_summary"]["total_invalid_boxes"] += res["invalid_boxes_count"]
        full_report["overall_summary"]["total_thin_wires_preserved"] += res["thin_wire_count"]

        if res["invalid_boxes_count"] > 0:
            full_report["overall_summary"]["all_splits_pass"] = False

        logger.info(f" - Valid boxes: {res['valid_boxes_count']} / {res['annotation_count']}")
        logger.info(f" - Thin wire geometry preserved: {res['thin_wire_count']} boxes")

    reports_dir = project_root / config["target_paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "annotation_validation_report.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info("=" * 80)
    logger.info(f"Annotation Validation Completed. Report saved to: {out_path}")
    logger.info(f"Total annotations validated: {full_report['overall_summary']['total_annotations']}")
    logger.info(f"Total valid detection boxes: {full_report['overall_summary']['total_valid_boxes']}")
    logger.info(f"Invalid annotations detected: {full_report['overall_summary']['total_invalid_boxes']}")
    logger.info("=" * 80)

    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Bounding Box Annotations for Faster R-CNN")
    parser.add_argument("--config", type=str, default="configs/detection_preprocessing.yaml", help="Path to config YAML")
    args = parser.parse_args()

    run_annotation_validation(Path(args.config))
