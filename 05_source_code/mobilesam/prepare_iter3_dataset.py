"""
prepare_iter3_dataset.py
------------------------
Creates isolated Iteration 3 COCO datasets by integrating `pantograph_body`
(category_id=19) pseudo-annotations from `bridge_pantograph_coco.json` into
copies of the approved train (412 images) and val (88 images) splits.

Strict safeguards:
  - Never modifies original splits (`04_datasets/splits/*.json`).
  - Never modifies `bridge_pantograph_coco.json`.
  - Strictly excludes the 7 test-split pantograph_body annotations.
  - Preserves all original image IDs, annotation IDs, category IDs, and test split.
  - Validates uniqueness of all IDs and referential integrity.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("prepare_iter3_dataset")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def integrate_split(
    split_name: str,
    base_coco_path: Path,
    panto_by_img: Dict[int, List[Dict[str, Any]]],
    panto_category: Dict[str, Any],
    out_coco_path: Path,
) -> Dict[str, Any]:
    """Integrates category_id=19 annotations for matching image_ids into an isolated split JSON."""
    with open(base_coco_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    images = [dict(im) for im in base_data["images"]]
    orig_annotations = [dict(a) for a in base_data["annotations"]]
    categories = [dict(c) for c in base_data["categories"]]

    # Add category 19 if not already present
    existing_cat_ids = {c["id"] for c in categories}
    if panto_category["id"] not in existing_cat_ids:
        categories.append(dict(panto_category))

    image_ids: Set[int] = {im["id"] for im in images}
    orig_ann_ids: Set[int] = {a["id"] for a in orig_annotations}

    added_annotations: List[Dict[str, Any]] = []
    matched_image_ids: List[int] = []

    for img_id in sorted(image_ids):
        if img_id in panto_by_img:
            matched_image_ids.append(img_id)
            for pann in panto_by_img[img_id]:
                if pann["id"] in orig_ann_ids:
                    raise ValueError(f"Annotation ID collision detected: {pann['id']}")
                added_annotations.append(dict(pann))

    combined_annotations = orig_annotations + added_annotations

    # Integrity checks
    all_ann_ids = [a["id"] for a in combined_annotations]
    if len(all_ann_ids) != len(set(all_ann_ids)):
        raise ValueError(f"Duplicate annotation IDs found in {split_name}!")

    all_img_ids = [im["id"] for im in images]
    if len(all_img_ids) != len(set(all_img_ids)):
        raise ValueError(f"Duplicate image IDs found in {split_name}!")

    valid_cat_ids = {c["id"] for c in categories}
    for ann in combined_annotations:
        if ann["image_id"] not in image_ids:
            raise ValueError(f"Annotation {ann['id']} references missing image_id {ann['image_id']}")
        if ann["category_id"] not in valid_cat_ids:
            raise ValueError(f"Annotation {ann['id']} references missing category_id {ann['category_id']}")

    out_data = {
        "info": {
            "description": f"MobileSAM Iteration 3 Isolated {split_name.upper()} Dataset (with pantograph_body category_id=19)",
            "source_split": str(base_coco_path.relative_to(PROJECT_ROOT)),
        },
        "licenses": base_data.get("licenses", []),
        "categories": categories,
        "images": images,
        "annotations": combined_annotations,
    }

    out_coco_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_coco_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    logger.info(
        f"[{split_name.upper()}] Images: {len(images)} | Orig Anns: {len(orig_annotations)} | "
        f"Added pantograph_body: {len(added_annotations)} | Total Anns: {len(combined_annotations)}"
    )

    return {
        "split": split_name,
        "output_path": str(out_coco_path.relative_to(PROJECT_ROOT)),
        "image_count": len(images),
        "original_annotation_count": len(orig_annotations),
        "added_pantograph_body_count": len(added_annotations),
        "total_annotation_count": len(combined_annotations),
        "matched_pantograph_image_ids": matched_image_ids,
        "unique_image_ids_verified": True,
        "unique_annotation_ids_verified": True,
        "referential_integrity_verified": True,
    }


def main() -> None:
    derived_path = PROJECT_ROOT / "04_datasets/bridge_pantograph_candidates/annotations/bridge_pantograph_coco.json"
    with open(derived_path, "r", encoding="utf-8") as f:
        derived_data = json.load(f)

    panto_cat = next(c for c in derived_data["categories"] if c["id"] == 19 and c["name"] == "pantograph_body")

    # Group only category_id == 19 annotations by image_id, tagged with source_split
    img_split_map = {im["id"]: im.get("source_split", "unknown") for im in derived_data["images"]}
    panto_by_img_train: Dict[int, List[Dict[str, Any]]] = {}
    panto_by_img_val: Dict[int, List[Dict[str, Any]]] = {}
    excluded_test_panto_ids: List[int] = []

    for ann in derived_data["annotations"]:
        if ann["category_id"] != 19:
            continue
        img_id = ann["image_id"]
        sp = img_split_map.get(img_id, "unknown")
        if sp == "train":
            panto_by_img_train.setdefault(img_id, []).append(ann)
        elif sp == "val":
            panto_by_img_val.setdefault(img_id, []).append(ann)
        elif sp == "test":
            excluded_test_panto_ids.append(ann["id"])

    out_dir = PROJECT_ROOT / "04_datasets" / "mobilesam" / "iteration_3"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_report = integrate_split(
        split_name="train",
        base_coco_path=PROJECT_ROOT / "04_datasets/splits/train_coco.json",
        panto_by_img=panto_by_img_train,
        panto_category=panto_cat,
        out_coco_path=out_dir / "train_coco_iter3.json",
    )

    val_report = integrate_split(
        split_name="val",
        base_coco_path=PROJECT_ROOT / "04_datasets/splits/val_coco.json",
        panto_by_img=panto_by_img_val,
        panto_category=panto_cat,
        out_coco_path=out_dir / "val_coco_iter3.json",
    )

    # Verify test split remains untouched
    with open(PROJECT_ROOT / "04_datasets/splits/test_coco.json", "r", encoding="utf-8") as f:
        test_data = json.load(f)
    test_has_cat19 = any(a["category_id"] == 19 for a in test_data["annotations"])

    integrity_report = {
        "pantograph_category": panto_cat,
        "train": train_report,
        "val": val_report,
        "test_split_verification": {
            "path": "04_datasets/splits/test_coco.json",
            "image_count": len(test_data["images"]),
            "annotation_count": len(test_data["annotations"]),
            "contains_pantograph_body": test_has_cat19,
            "excluded_test_pantograph_annotation_ids": excluded_test_panto_ids,
            "status": "UNCHANGED_AND_BLIND",
        },
    }

    report_path = out_dir / "dataset_integrity_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(integrity_report, f, indent=2)
    logger.info(f"Saved dataset integrity report: {report_path}")


if __name__ == "__main__":
    main()
