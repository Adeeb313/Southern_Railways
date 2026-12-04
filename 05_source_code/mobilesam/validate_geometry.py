"""
validate_geometry.py
--------------------
Ground-truth geometry diagnostic tool for OHE-MRI inspection.
Renders COCO polygon segmentations into binary masks and performs exact spatial measurements:
  - Interprets multiple polygons per annotation as a spatial UNION (standard COCO convention).
  - True component thickness via Euclidean Distance Transform (2 * R_max).
  - Interior void ratios computed from validated rendered binary masks inside bounding boxes.
  - Connected component analysis to quantify mask fragmentation.
  - Comprehensive diagnostics for both Training and Validation splits.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("validate_geometry")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def render_coco_polygons_to_mask(
    segmentation: List[List[float]], height: int = 480, width: int = 640
) -> np.ndarray:
    """
    Renders COCO polygon annotation into a 2D boolean mask.
    In COCO, multiple polygons represent a spatial UNION (disjoint or adjacent components),
    NOT holes. All valid polygons are rasterized into foreground (1).
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in segmentation:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def analyze_instance_geometry(
    mask: np.ndarray,
    bbox_xywh: List[float],
) -> Dict[str, Any]:
    """
    Analyzes physical thickness, void ratio, and fragmentation of a single instance mask.
    """
    x, y, w, h = [float(v) for v in bbox_xywh]
    box_area = max(1.0, w * h)
    fg_area = float(mask.sum())

    # Crop to bounding box to evaluate interior void ratio
    x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
    x2, y2 = min(mask.shape[1], int(round(x + w))), min(mask.shape[0], int(round(y + h)))

    crop = mask[y1:y2, x1:x2]
    crop_total_pixels = max(1, crop.size)
    crop_fg_pixels = int(crop.sum())
    crop_void_pixels = crop_total_pixels - crop_fg_pixels
    void_ratio = float(crop_void_pixels / crop_total_pixels)

    # Thickness calculation via Euclidean Distance Transform (L2)
    mask_u8 = mask.astype(np.uint8)
    if fg_area > 0:
        dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
        max_dist = float(dist_map.max())
        thickness_px = round(2.0 * max_dist, 2)
        # Connected components to detect fragmentation
        num_labels, _ = cv2.connectedComponents(mask_u8, connectivity=8)
        fragment_count = max(1, num_labels - 1)  # Subtract background label 0
    else:
        thickness_px = 0.0
        fragment_count = 0

    return {
        "box_area": round(box_area, 1),
        "fg_area": int(fg_area),
        "fill_ratio": round(fg_area / box_area, 4),
        "void_ratio": round(void_ratio, 4),
        "thickness_px": thickness_px,
        "fragment_count": fragment_count,
    }


def audit_split_geometry(
    coco_json_path: Path,
    split_name: str,
    img_height: int = 480,
    img_width: int = 640,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs full geometric analysis on all instances in a COCO split.
    """
    logger.info(f"Loading {split_name} COCO dataset: {coco_json_path}")
    with open(coco_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
    img_map = {im["id"]: im for im in data.get("images", [])}

    records: List[Dict[str, Any]] = []

    for ann in data.get("annotations", []):
        ann_id = ann.get("id")
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        class_name = cat_map.get(cat_id, f"cat_{cat_id}")
        seg = ann.get("segmentation", [])
        bbox = ann.get("bbox", [0, 0, 0, 0])

        img_info = img_map.get(img_id, {})
        file_name = img_info.get("file_name", "")
        # Determine scenario from filename or metadata
        if "bridge" in file_name.lower():
            scenario = "Bridge"
        elif "mast" in file_name.lower():
            scenario = "Mast"
        else:
            scenario = "Normal"

        # Render binary mask (union of polygons)
        mask = render_coco_polygons_to_mask(seg, height=img_height, width=img_width)
        geom = analyze_instance_geometry(mask, bbox)

        records.append({
            "split": split_name,
            "image_id": img_id,
            "ann_id": ann_id,
            "class_name": class_name,
            "scenario": scenario,
            "num_polygons": len(seg),
            "thickness_px": geom["thickness_px"],
            "box_area": geom["box_area"],
            "fg_area": geom["fg_area"],
            "void_ratio": geom["void_ratio"],
            "fill_ratio": geom["fill_ratio"],
            "fragment_count": geom["fragment_count"],
        })

    df = pd.DataFrame(records)
    logger.info(f"Audited {len(df)} instances across {len(img_map)} images in {split_name}.")

    # Aggregate statistics per class
    summary: Dict[str, Any] = {
        "split": split_name,
        "total_instances": len(df),
        "total_images": len(img_map),
        "class_summary": {},
    }

    for cname, group in df.groupby("class_name"):
        summary["class_summary"][cname] = {
            "count": int(len(group)),
            "mean_thickness_px": round(float(group["thickness_px"].mean()), 2),
            "median_thickness_px": round(float(group["thickness_px"].median()), 2),
            "min_thickness_px": round(float(group["thickness_px"].min()), 2),
            "max_thickness_px": round(float(group["thickness_px"].max()), 2),
            "mean_void_ratio": round(float(group["void_ratio"].mean()), 4),
            "median_void_ratio": round(float(group["void_ratio"].median()), 4),
            "mean_fill_ratio": round(float(group["fill_ratio"].mean()), 4),
            "mean_fragment_count": round(float(group["fragment_count"].mean()), 2),
            "multi_polygon_instance_pct": round(float((group["num_polygons"] > 1).mean() * 100), 2),
        }

    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ground-truth geometry for MobileSAM Iteration 2")
    parser.add_argument(
        "--train-coco",
        type=str,
        default="04_datasets/splits/train_coco.json",
        help="Path to training COCO JSON",
    )
    parser.add_argument(
        "--val-coco",
        type=str,
        default="04_datasets/splits/val_coco.json",
        help="Path to validation COCO JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="08_outputs/mobilesam_iter2/geometry_validation",
        help="Output directory for reports",
    )
    args = parser.parse_args()

    train_path = PROJECT_ROOT / args.train_coco
    val_path = PROJECT_ROOT / args.val_coco
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("==================================================================")
    logger.info("STARTING COCO GROUND-TRUTH GEOMETRY AUDIT (TRAIN & VAL)")
    logger.info(f"Train Dataset: {train_path}")
    logger.info(f"Val Dataset:   {val_path}")
    logger.info(f"Output Dir:    {out_dir}")
    logger.info("==================================================================")

    train_df, train_summary = audit_split_geometry(train_path, "train")
    val_df, val_summary = audit_split_geometry(val_path, "val")

    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_csv = out_dir / "instance_geometry_measurements.csv"
    combined_df.to_csv(combined_csv, index=False)
    logger.info(f"Saved instance-level geometry table: {combined_csv}")

    report = {
        "train": train_summary,
        "val": val_summary,
        "key_findings": {
            "bridge_structure_train_mean_void_ratio": train_summary["class_summary"].get("bridge_structure", {}).get("mean_void_ratio", 0.0),
            "bridge_structure_val_mean_void_ratio": val_summary["class_summary"].get("bridge_structure", {}).get("mean_void_ratio", 0.0),
            "dropper_train_mean_thickness_px": train_summary["class_summary"].get("dropper", {}).get("mean_thickness_px", 0.0),
            "dropper_val_mean_thickness_px": val_summary["class_summary"].get("dropper", {}).get("mean_thickness_px", 0.0),
            "contact_wire_val_mean_thickness_px": val_summary["class_summary"].get("contact_wire", {}).get("mean_thickness_px", 0.0),
            "catenary_wire_val_mean_thickness_px": val_summary["class_summary"].get("catenary_wire", {}).get("mean_thickness_px", 0.0),
        },
    }

    report_json = out_dir / "geometry_validation_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved summary report: {report_json}")


if __name__ == "__main__":
    main()
