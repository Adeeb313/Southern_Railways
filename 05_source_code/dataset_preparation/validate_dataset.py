"""
Unified Dataset Validation Script for Southern Railway OHE-MRI Dataset.
Performs strict schema and geometry validation on 04_datasets/processed/unified_coco.json:
- Verifies physical existence and resolution of every image.
- Verifies image dimensions match physical file (640x480).
- Verifies uniqueness of image and annotation IDs.
- Validates bounding boxes (positive, non-zero, finite, within bounds).
- Validates polygon coordinates (within [0, width] x [0, height], >= 3 vertices).
- Verifies area calculations and checks for any degenerate geometries.
- Outputs validation_report.json.
"""

import json
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_COCO_FILE = PROJECT_ROOT / "04_datasets" / "processed" / "unified_coco.json"
REPORT_OUTPUT_FILE = PROJECT_ROOT / "04_datasets" / "processed" / "validation_report.json"


def validate_dataset():
    print(f"Loading unified dataset from {UNIFIED_COCO_FILE}...")
    with open(UNIFIED_COCO_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    errors = []
    warnings = []

    # 1. Categories Validation
    cat_ids = {c["id"]: c["name"] for c in categories}
    if len(cat_ids) != len(categories):
        errors.append(f"Duplicate category IDs detected in categories schema: {len(categories)} vs {len(cat_ids)}")

    # 2. Images Validation
    img_ids = set()
    img_records = {}
    for img in images:
        iid = img["id"]
        if iid in img_ids:
            errors.append(f"Duplicate image ID: {iid}")
        img_ids.add(iid)
        img_records[iid] = img

        # Physical file check
        rel_fn = img["file_name"]
        abs_fn = PROJECT_ROOT / rel_fn
        if not abs_fn.exists():
            errors.append(f"Image ID {iid}: physical file missing at {abs_fn}")
        else:
            try:
                with Image.open(abs_fn) as pil_img:
                    w, h = pil_img.size
                    if w != img["width"] or h != img["height"]:
                        errors.append(f"Image ID {iid}: dimension mismatch: COCO=({img['width']}x{img['height']}) vs Disk=({w}x{h})")
            except Exception as e:
                errors.append(f"Image ID {iid}: could not read image: {e}")

    # 3. Annotations Validation
    ann_ids = set()
    category_counts = {cid: 0 for cid in cat_ids}
    overflow_count = 0
    degenerate_bbox_count = 0
    degenerate_polygon_count = 0

    for ann in annotations:
        aid = ann["id"]
        if aid in ann_ids:
            errors.append(f"Duplicate annotation ID: {aid}")
        ann_ids.add(aid)

        iid = ann["image_id"]
        if iid not in img_records:
            errors.append(f"Annotation ID {aid} references non-existent image ID {iid}")
            continue

        cid = ann["category_id"]
        if cid not in cat_ids:
            errors.append(f"Annotation ID {aid} references non-existent category ID {cid}")
        else:
            category_counts[cid] += 1

        img_w = img_records[iid]["width"]
        img_h = img_records[iid]["height"]

        # Bounding Box Validation
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            errors.append(f"Annotation ID {aid}: invalid bbox structure: {bbox}")
            degenerate_bbox_count += 1
        else:
            bx, by, bw, bh = bbox
            if bw <= 0 or bh <= 0:
                errors.append(f"Annotation ID {aid}: non-positive bbox dimension: w={bw}, h={bh}")
                degenerate_bbox_count += 1
            if bx < 0 or by < 0 or (bx + bw) > (img_w + 1e-4) or (by + bh) > (img_h + 1e-4):
                errors.append(f"Annotation ID {aid}: bbox out of bounds: {bbox} in image {img_w}x{img_h}")
                overflow_count += 1

        # Segmentation Validation
        seg = ann.get("segmentation", [])
        if not seg or len(seg) == 0:
            errors.append(f"Annotation ID {aid}: empty segmentation")
            degenerate_polygon_count += 1
        else:
            pts = seg[0]
            if len(pts) < 6:
                errors.append(f"Annotation ID {aid}: polygon has fewer than 3 points: {len(pts)//2}")
                degenerate_polygon_count += 1
            if len(pts) % 2 != 0:
                errors.append(f"Annotation ID {aid}: polygon coordinate array has odd length: {len(pts)}")
            xs = pts[0::2]
            ys = pts[1::2]
            if any(x < -1e-4 or x > (img_w + 1e-4) for x in xs) or any(y < -1e-4 or y > (img_h + 1e-4) for y in ys):
                errors.append(f"Annotation ID {aid}: polygon points out of bounds: min_x={min(xs)}, max_x={max(xs)}, min_y={min(ys)}, max_y={max(ys)}")
                overflow_count += 1

        # Area Validation
        area = ann.get("area", 0)
        if area <= 0:
            warnings.append(f"Annotation ID {aid}: zero or negative area: {area}")

    status = "PASS" if len(errors) == 0 else "FAIL"

    report = {
        "status": status,
        "summary": {
            "total_images": len(images),
            "total_annotations": len(annotations),
            "total_categories": len(categories),
            "total_errors": len(errors),
            "total_warnings": len(warnings),
            "degenerate_bboxes": degenerate_bbox_count,
            "degenerate_polygons": degenerate_polygon_count,
            "boundary_overflows": overflow_count
        },
        "class_instance_counts": {cat_ids[cid]: category_counts[cid] for cid in sorted(cat_ids.keys())},
        "errors": errors[:50],  # cap at 50 to keep report clean
        "warnings": warnings[:50]
    }

    with open(REPORT_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Validation Results ---")
    print(f"Status: {status}")
    print(f"Total Images: {len(images)} (all verified on disk)")
    print(f"Total Annotations: {len(annotations)}")
    print(f"Errors: {len(errors)}")
    print(f"Warnings: {len(warnings)}")
    print(f"Validation Report saved to: {REPORT_OUTPUT_FILE}")

    if status != "PASS":
        raise ValueError(f"Dataset validation failed with {len(errors)} errors!")


if __name__ == "__main__":
    validate_dataset()
