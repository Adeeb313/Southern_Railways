"""
Dataset Preparation Script for Southern Railway OHE-MRI Dataset.
Unifies normal, bridge, and mast COCO exports into a standardized COCO format:
- Remaps category IDs to canonical schema.
- Resolves GCS paths to verified physical disk paths via rename_map.csv.
- Enriches image records with video sequence metadata from manifest.csv.
- Identifies and excludes degenerate annotations (Normal 2864 point annotation) to exclusion_log.json.
- Retains valid overlapping wire annotations (e.g., Mast 1491 & 1499).
- Applies boundary clipping to [0, width] x [0, height] and recalculates exact bboxes and areas.
- Produces unified_coco.json and image_manifest.csv in 04_datasets/processed/.
"""

import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "02_raw_data" / "label_studio_frames"
ANNOTATION_DIR = PROJECT_ROOT / "03_annotations"
OUTPUT_DIR = PROJECT_ROOT / "04_datasets" / "processed"

CANONICAL_MAPPING_FILE = PROJECT_ROOT / "canonical_class_mapping.json"
RENAME_MAP_FILE = PROJECT_ROOT / "rename_map.csv"
MANIFEST_FILE = PROJECT_ROOT / "manifest.csv"

SUBSETS = [
    ("normal", ANNOTATION_DIR / "normal_coco.json", "label_studio_normal"),
    ("bridge", ANNOTATION_DIR / "bridge_coco.json", "label_studio_bridge"),
    ("mast", ANNOTATION_DIR / "mast_coco.json", "label_studio_mast")
]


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


def prepare_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Canonical Class Mapping
    with open(CANONICAL_MAPPING_FILE, "r", encoding="utf-8") as f:
        mapping_data = json.load(f)
        
    canonical_classes = mapping_data["classes"]
    # Map (subset_name, subset_category_id) -> canonical_id
    cat_lookup = {}
    coco_categories = []
    for c in canonical_classes:
        cid = c["canonical_id"]
        cname = c["category_name"]
        coco_categories.append({
            "id": cid,
            "name": cname,
            "supercategory": c["supercategory"]
        })
        if c["normal_id"] is not None:
            cat_lookup[("normal", c["normal_id"])] = cid
        if c["bridge_id"] is not None:
            cat_lookup[("bridge", c["bridge_id"])] = cid
        if c["mast_id"] is not None:
            cat_lookup[("mast", c["mast_id"])] = cid

    # 2. Load Rename Map (GCS path key -> old filename / basename)
    rename_lookup = {}
    with open(RENAME_MAP_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            new_p = row["new_path"].strip()
            old_p = row["old_path"].strip()
            rename_lookup[new_p] = Path(old_p).name

    # 3. Load Manifest (metadata by new_path)
    manifest_lookup = {}
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest_lookup[row["new_path"].strip()] = row

    # 4. Process Images and Annotations
    unified_images = []
    unified_annotations = []
    exclusions = []
    image_manifest_rows = []

    global_image_id = 0
    global_ann_id = 0

    clipped_count = 0
    retained_overlapping_cases = []

    for subset_name, json_path, folder_name in SUBSETS:
        with open(json_path, "r", encoding="utf-8") as f:
            sub_coco = json.load(f)

        sub_folder = RAW_DATA_DIR / folder_name

        # Map subset local image_id to global image object and global image_id
        subset_img_map = {}

        for img in sub_coco["images"]:
            global_image_id += 1
            raw_fn = img["file_name"]
            key = raw_fn.replace("gs://aispry-project/", "").strip()

            if key not in rename_lookup:
                raise FileNotFoundError(f"Missing rename mapping for {raw_fn}")

            base_fn = rename_lookup[key]
            disk_path = sub_folder / base_fn

            if not disk_path.exists():
                raise FileNotFoundError(f"Physical file missing: {disk_path}")

            relative_disk_path = str(disk_path.relative_to(PROJECT_ROOT)).replace("\\", "/")

            manifest_meta = manifest_lookup.get(key, {})
            video_id = manifest_meta.get("video", "unknown")
            offset_ms = int(manifest_meta.get("video_offset_ms", -1))
            frame_num = int(manifest_meta.get("frame_number", -1))
            section = manifest_meta.get("section", "")
            direction = manifest_meta.get("direction", "")
            line = manifest_meta.get("line", "")
            dt_iso = manifest_meta.get("datetime_iso", "")

            img_record = {
                "id": global_image_id,
                "file_name": relative_disk_path,
                "width": img["width"],
                "height": img["height"],
                "original_subset": subset_name,
                "original_image_id": img["id"],
                "original_gcs_path": raw_fn,
                "video_id": video_id,
                "video_offset_ms": offset_ms,
                "frame_number": frame_num,
                "section": section,
                "direction": direction,
                "line": line,
                "datetime_iso": dt_iso
            }
            unified_images.append(img_record)
            subset_img_map[img["id"]] = img_record

        # Process Annotations
        for ann in sub_coco["annotations"]:
            sub_ann_id = ann["id"]
            sub_img_id = ann["image_id"]
            orig_cat_id = ann["category_id"]

            parent_img = subset_img_map[sub_img_id]
            img_w = parent_img["width"]
            img_h = parent_img["height"]

            canonical_cat_id = cat_lookup.get((subset_name, orig_cat_id))
            if canonical_cat_id is None:
                raise ValueError(f"Unknown category ID {orig_cat_id} in subset {subset_name}")

            seg = ann.get("segmentation", [])
            bbox = ann.get("bbox", [])

            # Check for degenerate or point annotations
            if not seg or len(seg) == 0:
                exclusions.append({
                    "original_subset": subset_name,
                    "original_annotation_id": sub_ann_id,
                    "original_image_id": sub_img_id,
                    "image_file": parent_img["file_name"],
                    "category_id": canonical_cat_id,
                    "reason": "Empty segmentation array"
                })
                continue

            pts = seg[0]
            if len(pts) < 6: # fewer than 3 coordinates pairs (e.g. single point has length 2)
                exclusions.append({
                    "original_subset": subset_name,
                    "original_annotation_id": sub_ann_id,
                    "original_image_id": sub_img_id,
                    "image_file": parent_img["file_name"],
                    "category_id": canonical_cat_id,
                    "reason": f"Degenerate segmentation: contains only {len(pts)//2} point(s) ({pts}). Single-point annotation excluded from training dataset.",
                    "original_bbox": bbox,
                    "original_segmentation": seg
                })
                continue

            # Geometrically clip polygon coordinates to [0, width] x [0, height]
            clipped_pts = []
            was_clipped = False
            for i in range(0, len(pts), 2):
                x = pts[i]
                y = pts[i + 1]
                cx = max(0.0, min(float(img_w), float(x)))
                cy = max(0.0, min(float(img_h), float(y)))
                if cx != x or cy != y:
                    was_clipped = True
                clipped_pts.extend([cx, cy])

            if was_clipped:
                clipped_count += 1

            # Recalculate bounding box from clipped polygon coordinates
            xs = clipped_pts[0::2]
            ys = clipped_pts[1::2]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            calc_w = max(0.0, max_x - min_x)
            calc_h = max(0.0, max_y - min_y)
            recalc_bbox = [round(min_x, 4), round(min_y, 4), round(calc_w, 4), round(calc_h, 4)]

            # Recalculate area
            paired = list(zip(xs, ys))
            calc_area = polygon_area(paired)

            global_ann_id += 1
            ann_record = {
                "id": global_ann_id,
                "image_id": parent_img["id"],
                "category_id": canonical_cat_id,
                "segmentation": [clipped_pts],
                "bbox": recalc_bbox,
                "area": round(calc_area, 4),
                "iscrowd": 0,
                "original_subset": subset_name,
                "original_annotation_id": sub_ann_id,
                "original_category_id": orig_cat_id,
                "was_clipped": was_clipped
            }
            unified_annotations.append(ann_record)

            if subset_name == "mast" and sub_ann_id in [1491, 1499]:
                retained_overlapping_cases.append({
                    "annotation_id": global_ann_id,
                    "original_subset": subset_name,
                    "original_annotation_id": sub_ann_id,
                    "image_id": parent_img["id"],
                    "status": "Retained valid overlapping physical wire"
                })

    # Build Image Manifest Rows
    ann_by_img = {}
    classes_by_img = {}
    for a in unified_annotations:
        iid = a["image_id"]
        ann_by_img[iid] = ann_by_img.get(iid, 0) + 1
        if iid not in classes_by_img:
            classes_by_img[iid] = set()
        classes_by_img[iid].add(a["category_id"])

    for img in unified_images:
        iid = img["id"]
        c_list = sorted(list(classes_by_img.get(iid, set())))
        image_manifest_rows.append({
            "image_id": iid,
            "file_name": img["file_name"],
            "original_subset": img["original_subset"],
            "video_id": img["video_id"],
            "video_offset_ms": img["video_offset_ms"],
            "frame_number": img["frame_number"],
            "section": img["section"],
            "direction": img["direction"],
            "line": img["line"],
            "datetime_iso": img["datetime_iso"],
            "annotation_count": ann_by_img.get(iid, 0),
            "class_ids": ";".join(str(c) for c in c_list)
        })

    # Save Unified COCO JSON
    unified_coco = {
        "info": {
            "description": "Southern Railway OHE-MRI Processed Computer Vision Dataset",
            "url": "https://github.com/AiSpry/OHE-Inspection",
            "version": "2.0",
            "year": 2026,
            "contributor": "AiSpry",
            "date_created": "2026-11-26"
        },
        "licenses": [
            {
                "id": 1,
                "name": "Proprietary / Southern Railway",
                "url": ""
            }
        ],
        "images": unified_images,
        "annotations": unified_annotations,
        "categories": coco_categories
    }

    unified_coco_path = OUTPUT_DIR / "unified_coco.json"
    with open(unified_coco_path, "w", encoding="utf-8") as f:
        json.dump(unified_coco, f, indent=2)
    print(f"Saved Unified COCO Dataset: {unified_coco_path}")

    # Save Exclusion Log
    exclusion_log_path = OUTPUT_DIR / "exclusion_log.json"
    exclusion_payload = {
        "metadata": {
            "total_excluded": len(exclusions),
            "description": "Log of invalid, degenerate, or non-polygon annotations excluded from training"
        },
        "exclusions": exclusions,
        "retained_special_cases": retained_overlapping_cases
    }
    with open(exclusion_log_path, "w", encoding="utf-8") as f:
        json.dump(exclusion_payload, f, indent=2)
    print(f"Saved Exclusion Log: {exclusion_log_path}")

    # Save Image Manifest CSV
    image_manifest_path = OUTPUT_DIR / "image_manifest.csv"
    manifest_fields = [
        "image_id", "file_name", "original_subset", "video_id",
        "video_offset_ms", "frame_number", "section", "direction",
        "line", "datetime_iso", "annotation_count", "class_ids"
    ]
    with open(image_manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        for r in image_manifest_rows:
            writer.writerow(r)
    print(f"Saved Image Manifest CSV: {image_manifest_path}")

    print("\n--- Preparation Summary ---")
    print(f"Total Images: {len(unified_images)}")
    print(f"Total Valid Annotations: {len(unified_annotations)}")
    print(f"Excluded Annotations: {len(exclusions)}")
    print(f"Clipped Coordinate Annotations: {clipped_count}")
    print(f"Retained Special Wire Overlaps: {len(retained_overlapping_cases)}")


if __name__ == "__main__":
    prepare_dataset()
