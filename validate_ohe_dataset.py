"""
OHE Computer Vision Annotation Dataset Validator
Performs comprehensive COCO dataset validation:
- Image ID uniqueness, path existence, and image dimension verification (PIL)
- Category ID uniqueness and consistency
- Annotation ID uniqueness, image/category references
- Bounding box validity (finite, positive dimensions, bounds check)
- Segmentation validity (polygon: >=3 points, even length, finite coords, non-zero area, within image)
- RLE segmentation verification
- Boundary overflow detection and measurement
- Manual-review case tracking
- Class distribution calculation
- Three-tier status determination: PASS, REVIEW, FAIL
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(r"C:\AiSpry")
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "04_datasets" / "cleaned"
DEFAULT_ORIGINAL_ROOT = PROJECT_ROOT / "03_annotations"

PROJECTS = ["normal", "bridge", "mast"]


def polygon_area(points):
    """Calculate polygon area using the shoelace formula."""
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def validate_project(project_name, dataset_root, check_image_files=True):
    dataset_dir = dataset_root / project_name
    json_path = dataset_dir / "annotations.json"
    report_path = dataset_dir / "validation_report.json"

    print("\n" + "=" * 65)
    print(f"VALIDATING DATASET: {project_name.upper()}")
    print(f"Target Directory: {dataset_dir}")
    print(f"Annotation Path:  {json_path}")
    print(f"Report Output:    {report_path}")
    print("=" * 65)

    if not json_path.exists():
        err_msg = f"Annotation file not found: {json_path}"
        print(f"[CRITICAL ERROR] {err_msg}")
        return {
            "project": project_name,
            "status": "FAIL",
            "errors": [err_msg],
            "warnings": [],
            "manual_review": []
        }

    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    errors = []
    warnings = []
    manual_review = []

    # --------------------------------------------------------
    # 1. IMAGE VALIDATION
    # --------------------------------------------------------
    image_ids = [img.get("id") for img in images]
    image_id_set = set(image_ids)
    duplicate_image_ids = len(image_ids) - len(image_id_set)

    if duplicate_image_ids > 0:
        errors.append(f"Duplicate image IDs detected: {duplicate_image_ids} duplicate entries.")

    valid_images = {}
    missing_image_files = []
    dimension_mismatches = []

    for img in images:
        img_id = img.get("id")
        filename = img.get("file_name")
        width = img.get("width")
        height = img.get("height")

        if img_id is None:
            errors.append("Image record with missing 'id' found.")
            continue

        if not filename:
            errors.append(f"Image {img_id}: missing 'file_name'.")

        if not isinstance(width, (int, float)) or width <= 0:
            errors.append(f"Image {img_id}: invalid width ({width}).")

        if not isinstance(height, (int, float)) or height <= 0:
            errors.append(f"Image {img_id}: invalid height ({height}).")

        if (
            isinstance(width, (int, float))
            and isinstance(height, (int, float))
            and width > 0
            and height > 0
        ):
            valid_images[img_id] = img

        # Physical file check
        if check_image_files and filename:
            img_path = Path(filename)
            if not img_path.exists():
                errors.append(f"Image {img_id}: physical file missing on disk: {img_path}")
                missing_image_files.append((img_id, str(img_path)))
            else:
                try:
                    with Image.open(img_path) as pil_img:
                        actual_w, actual_h = pil_img.size
                        if actual_w != width or actual_h != height:
                            errors.append(
                                f"Image {img_id}: dimension mismatch. "
                                f"COCO=({width}x{height}) vs Disk=({actual_w}x{actual_h})"
                            )
                            dimension_mismatches.append({
                                "image_id": img_id,
                                "expected": (width, height),
                                "actual": (actual_w, actual_h)
                            })
                except Exception as e:
                    errors.append(f"Image {img_id}: failed to open image file: {e}")

    # --------------------------------------------------------
    # 2. CATEGORY VALIDATION
    # --------------------------------------------------------
    category_ids = [cat.get("id") for cat in categories]
    category_id_set = set(category_ids)
    duplicate_category_ids = len(category_ids) - len(category_id_set)

    if duplicate_category_ids > 0:
        errors.append(f"Duplicate category IDs detected: {duplicate_category_ids} duplicates.")

    if not categories:
        errors.append("Dataset contains zero categories.")

    # --------------------------------------------------------
    # 3. ANNOTATION VALIDATION
    # --------------------------------------------------------
    annotation_ids = []
    class_counts = Counter()
    image_annotation_counts = Counter()

    invalid_bbox_count = 0
    invalid_polygon_count = 0
    invalid_reference_count = 0
    boundary_overflow_count = 0
    rle_count = 0

    # Also read cleaning_report if available to pick up flagged manual reviews
    cleaning_report_path = dataset_dir / "cleaning_report.json"
    flagged_from_cleaner = {}
    if cleaning_report_path.exists():
        try:
            with open(cleaning_report_path, "r", encoding="utf-8") as f:
                cl_rep = json.load(f)
            for mr in cl_rep.get("manual_review", []):
                if isinstance(mr, dict):
                    flagged_from_cleaner[mr["annotation_id"]] = mr
                elif isinstance(mr, int):
                    flagged_from_cleaner[mr] = {"annotation_id": mr, "reason": "Flagged in cleaning report"}
        except Exception:
            pass

    for ann in annotations:
        ann_id = ann.get("id")
        if ann_id is not None:
            annotation_ids.append(ann_id)
        else:
            errors.append("Annotation record with missing 'id' found.")

        image_id = ann.get("image_id")
        category_id = ann.get("category_id")

        # Image reference
        if image_id not in image_id_set:
            errors.append(f"Annotation {ann_id}: references non-existent image ID {image_id}.")
            invalid_reference_count += 1
            continue

        image_annotation_counts[image_id] += 1

        # Category reference
        if category_id not in category_id_set:
            errors.append(f"Annotation {ann_id}: references non-existent category ID {category_id}.")
            invalid_reference_count += 1
        else:
            class_counts[category_id] += 1

        img = valid_images.get(image_id)
        if img is None:
            continue

        img_w = img["width"]
        img_h = img["height"]

        # Bounding box validation
        bbox = ann.get("bbox")
        bbox_valid = True

        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)
        ):
            errors.append(f"Annotation {ann_id}: malformed or non-finite bounding box {bbox}.")
            invalid_bbox_count += 1
            bbox_valid = False
        else:
            x, y, w, h = bbox
            if w <= 0 or h <= 0:
                errors.append(f"Annotation {ann_id}: non-positive bbox dimensions (w={w}, h={h}).")
                invalid_bbox_count += 1
                bbox_valid = False
            elif x < -1e-4 or y < -1e-4 or (x + w) > (img_w + 1e-4) or (y + h) > (img_h + 1e-4):
                overflow = max(0.0, -x, -y, x + w - img_w, y + h - img_h)
                if overflow > 1.0:
                    errors.append(
                        f"Annotation {ann_id}: bbox boundary overflow ({overflow:.4f}px) > 1px."
                    )
                    invalid_bbox_count += 1
                    bbox_valid = False
                else:
                    warnings.append(
                        f"Annotation {ann_id}: minor bbox boundary overshoot ({overflow:.4f}px)."
                    )
                    boundary_overflow_count += 1

        # Segmentation validation
        segmentation = ann.get("segmentation")
        seg_valid = True

        if segmentation is None:
            errors.append(f"Annotation {ann_id}: missing segmentation.")
            invalid_polygon_count += 1
            seg_valid = False

        elif isinstance(segmentation, dict):
            # RLE format
            rle_count += 1
            counts = segmentation.get("counts")
            size = segmentation.get("size")
            if not counts or not size or len(size) != 2:
                errors.append(f"Annotation {ann_id}: invalid RLE structure.")
                invalid_polygon_count += 1
                seg_valid = False
            elif size[0] != img_h or size[1] != img_w:
                errors.append(f"Annotation {ann_id}: RLE size {size} does not match image ({img_h}, {img_w}).")
                invalid_polygon_count += 1
                seg_valid = False

        elif isinstance(segmentation, list):
            if not segmentation:
                errors.append(f"Annotation {ann_id}: empty polygon list.")
                invalid_polygon_count += 1
                seg_valid = False

            for poly_idx, polygon in enumerate(segmentation):
                if (
                    not isinstance(polygon, list)
                    or len(polygon) < 6
                    or len(polygon) % 2 != 0
                ):
                    errors.append(
                        f"Annotation {ann_id}: malformed polygon at index {poly_idx}."
                    )
                    invalid_polygon_count += 1
                    seg_valid = False
                    continue

                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in polygon):
                    errors.append(
                        f"Annotation {ann_id}: non-numeric/non-finite coordinates in polygon {poly_idx}."
                    )
                    invalid_polygon_count += 1
                    seg_valid = False
                    continue

                pts = [(polygon[i], polygon[i + 1]) for i in range(0, len(polygon), 2)]
                if len(set(pts)) < 3:
                    errors.append(
                        f"Annotation {ann_id}: polygon {poly_idx} has fewer than 3 unique vertices."
                    )
                    invalid_polygon_count += 1
                    seg_valid = False
                    continue

                area = polygon_area(pts)
                if area <= 1e-6:
                    errors.append(
                        f"Annotation {ann_id}: polygon {poly_idx} has zero area ({area})."
                    )
                    invalid_polygon_count += 1
                    seg_valid = False
                    continue

                xs = polygon[0::2]
                ys = polygon[1::2]
                min_x = min(xs)
                max_x = max(xs)
                min_y = min(ys)
                max_y = max(ys)

                poly_overflow = max(0.0, -min_x, -min_y, max_x - img_w, max_y - img_h)
                if poly_overflow > 1.0:
                    errors.append(
                        f"Annotation {ann_id}: polygon boundary overflow ({poly_overflow:.4f}px) > 1px."
                    )
                    invalid_polygon_count += 1
                    seg_valid = False
                elif poly_overflow > 1e-4:
                    warnings.append(
                        f"Annotation {ann_id}: minor polygon boundary overshoot ({poly_overflow:.4f}px)."
                    )
                    boundary_overflow_count += 1

                # Check if bbox envelopes polygon
                if bbox_valid and isinstance(bbox, list) and len(bbox) == 4:
                    bx, by, bw, bh = bbox
                    if (
                        min_x < bx - 1e-3
                        or min_y < by - 1e-3
                        or max_x > (bx + bw + 1e-3)
                        or max_y > (by + bh + 1e-3)
                    ):
                        warnings.append(
                            f"Annotation {ann_id}: bbox does not strictly envelope polygon {poly_idx}."
                        )

        else:
            errors.append(f"Annotation {ann_id}: unsupported segmentation format type {type(segmentation)}.")
            invalid_polygon_count += 1
            seg_valid = False

        # Add to manual review if flagged in cleaner
        if ann_id in flagged_from_cleaner:
            manual_review.append(flagged_from_cleaner[ann_id])

    # Check duplicate annotation IDs
    duplicate_annotation_ids = len(annotation_ids) - len(set(annotation_ids))
    if duplicate_annotation_ids > 0:
        errors.append(f"Duplicate annotation IDs detected: {duplicate_annotation_ids} duplicates.")

    # --------------------------------------------------------
    # 4. IMAGES WITHOUT ANNOTATIONS
    # --------------------------------------------------------
    images_without_annotations = [
        img["id"] for img in images if img.get("id") not in image_annotation_counts
    ]
    if images_without_annotations:
        warnings.append(f"{len(images_without_annotations)} images have no annotations.")

    # --------------------------------------------------------
    # 5. CLASS DISTRIBUTION
    # --------------------------------------------------------
    category_names = {cat["id"]: cat.get("name", f"Class_{cat['id']}") for cat in categories}
    class_distribution = {
        category_names.get(cat_id, str(cat_id)): count
        for cat_id, count in class_counts.items()
    }
    for cat in categories:
        class_distribution.setdefault(cat["name"], 0)

    # --------------------------------------------------------
    # 6. STATUS DETERMINATION
    # --------------------------------------------------------
    # PASS: 0 critical errors, 0 invalid geometry, 0 invalid references, 0 missing images, and 0 warnings / manual review
    # REVIEW: 0 critical errors, 0 invalid geometry, 0 invalid references, 0 missing images, BUT manual-review cases or non-critical warnings remain
    # FAIL: any critical error, invalid geometry, invalid reference, or missing image exists
    critical_errors_count = len(errors)

    if critical_errors_count > 0:
        status = "FAIL"
    elif len(manual_review) > 0 or len(warnings) > 0:
        status = "REVIEW"
    else:
        status = "PASS"

    report = {
        "project": project_name,
        "dataset_directory": str(dataset_dir),
        "annotation_file": str(json_path),
        "status": status,
        "summary": {
            "total_images": len(images),
            "total_annotations": len(annotations),
            "total_categories": len(categories),
            "images_without_annotations": len(images_without_annotations),
            "missing_image_files": len(missing_image_files),
            "dimension_mismatches": len(dimension_mismatches),
            "duplicate_image_ids": duplicate_image_ids,
            "duplicate_annotation_ids": duplicate_annotation_ids,
            "duplicate_category_ids": duplicate_category_ids,
            "invalid_bbox_count": invalid_bbox_count,
            "invalid_polygon_count": invalid_polygon_count,
            "invalid_reference_count": invalid_reference_count,
            "boundary_overflow_count": boundary_overflow_count,
            "rle_segmentations_count": rle_count,
            "critical_errors_count": critical_errors_count,
            "warnings_count": len(warnings),
            "manual_review_count": len(manual_review)
        },
        "class_distribution": class_distribution,
        "errors": errors,
        "warnings": warnings,
        "manual_review_cases": manual_review
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Total Images:               {len(images)}")
    print(f"Total Annotations:          {len(annotations)}")
    print(f"Total Categories:           {len(categories)}")
    print(f"Missing Image Files:        {len(missing_image_files)}")
    print(f"Dimension Mismatches:       {len(dimension_mismatches)}")
    print(f"Invalid Bounding Boxes:     {invalid_bbox_count}")
    print(f"Invalid Polygons:           {invalid_polygon_count}")
    print(f"Invalid References:         {invalid_reference_count}")
    print(f"Critical Errors:            {critical_errors_count}")
    print(f"Warnings:                   {len(warnings)}")
    print(f"Manual Review Cases:        {len(manual_review)}")
    print(f"FINAL STATUS:               {status}")
    print(f"Saved Report:               {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Validate OHE COCO Datasets")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Path to directory containing dataset subfolders (default: 04_datasets/cleaned)"
    )
    parser.add_argument(
        "--projects",
        nargs="+",
        default=PROJECTS,
        help="Projects to validate (default: normal bridge mast)"
    )
    parser.add_argument(
        "--skip-image-checks",
        action="store_true",
        help="Skip physical file existence and dimension checks"
    )
    args = parser.parse_args()

    print("\nSTARTING OHE ANNOTATION VALIDATION SUITE")
    print(f"Dataset Root: {args.dataset_root.resolve()}")
    all_reports = []

    for proj in args.projects:
        try:
            res = validate_project(
                proj,
                dataset_root=args.dataset_root,
                check_image_files=not args.skip_image_checks
            )
            all_reports.append(res)
        except Exception as e:
            print(f"[UNHANDLED EXCEPTION] {proj}: {e}")

    print("\n" + "=" * 65)
    print("VALIDATION SUITE SUMMARY")
    print("=" * 65)
    for rep in all_reports:
        print(f"  {rep['project'].upper():<12}: Status={rep['status']:<8} (Errors={rep['summary']['critical_errors_count']}, Warnings={rep['summary']['warnings_count']}, Review={rep['summary']['manual_review_count']})")
    print("Validation suite execution completed.\n")


if __name__ == "__main__":
    main()
