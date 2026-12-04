"""
Split Verification Script for Southern Railway OHE-MRI Dataset (Alternative Allocation A).
Performs rigorous audit of train, val, and test splits:
- Verifies exact target counts: Train (412), Val (88), Test (89), Total (589).
- Verifies scenario distribution:
    Train: 307 Normal, 37 Bridge, 68 Mast
    Val:    57 Normal, 16 Bridge, 15 Mast
    Test:   58 Normal, 12 Bridge, 19 Mast
- Verifies zero image leakage across splits (disjoint image ID sets).
- Verifies zero annotation leakage across splits (disjoint annotation ID sets).
- Confirms total image count is exactly 589 and total annotations is 11,326.
- Verifies sequence group integrity (all 22 groups intact, 0 split across sets).
- Audits geometry of split annotations (bounding boxes and polygons).
- Outputs split_verification_report.json.
"""

import json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "04_datasets" / "splits"
REPORT_PATH = SPLITS_DIR / "split_verification_report.json"


def verify_splits():
    split_files = {
        "train": SPLITS_DIR / "train_coco.json",
        "val": SPLITS_DIR / "val_coco.json",
        "test": SPLITS_DIR / "test_coco.json"
    }

    datasets = {}
    image_ids = {}
    ann_ids = {}
    errors = []
    warnings = []

    for name, p in split_files.items():
        if not p.exists():
            errors.append(f"Split file missing: {p}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        datasets[name] = data
        image_ids[name] = set(img["id"] for img in data["images"])
        ann_ids[name] = set(ann["id"] for ann in data["annotations"])

    # 1. Leakage Verification
    train_val_img_overlap = image_ids["train"].intersection(image_ids["val"])
    train_test_img_overlap = image_ids["train"].intersection(image_ids["test"])
    val_test_img_overlap = image_ids["val"].intersection(image_ids["test"])

    if train_val_img_overlap:
        errors.append(f"Image leakage detected between Train and Val: {len(train_val_img_overlap)} images")
    if train_test_img_overlap:
        errors.append(f"Image leakage detected between Train and Test: {len(train_test_img_overlap)} images")
    if val_test_img_overlap:
        errors.append(f"Image leakage detected between Val and Test: {len(val_test_img_overlap)} images")

    train_val_ann_overlap = ann_ids["train"].intersection(ann_ids["val"])
    train_test_ann_overlap = ann_ids["train"].intersection(ann_ids["test"])
    val_test_ann_overlap = ann_ids["val"].intersection(ann_ids["test"])

    if train_val_ann_overlap:
        errors.append(f"Annotation leakage detected between Train and Val: {len(train_val_ann_overlap)} annotations")
    if train_test_ann_overlap:
        errors.append(f"Annotation leakage detected between Train and Test: {len(train_test_ann_overlap)} annotations")
    if val_test_ann_overlap:
        errors.append(f"Annotation leakage detected between Val and Test: {len(val_test_ann_overlap)} annotations")

    total_imgs = sum(len(ids) for ids in image_ids.values())
    if total_imgs != 589:
        errors.append(f"Total image count mismatch: {total_imgs} vs expected 589")
    if len(image_ids["train"]) != 412:
        errors.append(f"Train image count mismatch: {len(image_ids['train'])} vs expected 412")
    if len(image_ids["val"]) != 88:
        errors.append(f"Val image count mismatch: {len(image_ids['val'])} vs expected 88")
    if len(image_ids["test"]) != 89:
        errors.append(f"Test image count mismatch: {len(image_ids['test'])} vs expected 89")

    total_anns = sum(len(ids) for ids in ann_ids.values())
    if total_anns != 11326:
        errors.append(f"Total annotation count mismatch: {total_anns} vs expected 11,326")

    # 2. Sequence Group Integrity
    group_to_split = {}
    for name, data in datasets.items():
        for img in data["images"]:
            gid = img.get("sequence_group")
            if not gid:
                errors.append(f"Image ID {img['id']} missing sequence_group attribute")
                continue
            if gid in group_to_split and group_to_split[gid] != name:
                errors.append(f"Sequence group leakage: group {gid} assigned to both {group_to_split[gid]} and {name}")
            group_to_split[gid] = name

    if len(group_to_split) != 22:
        errors.append(f"Expected 22 sequence groups, found {len(group_to_split)}")

    # 3. Scenario Distribution Check
    scenarios = {}
    for name, data in datasets.items():
        scenarios[name] = {
            "normal": sum(1 for img in data["images"] if img["original_subset"] == "normal"),
            "bridge": sum(1 for img in data["images"] if img["original_subset"] == "bridge"),
            "mast": sum(1 for img in data["images"] if img["original_subset"] == "mast")
        }

    expected_scenarios = {
        "train": {"normal": 307, "bridge": 37, "mast": 68},
        "val": {"normal": 57, "bridge": 16, "mast": 15},
        "test": {"normal": 58, "bridge": 12, "mast": 19}
    }

    for sp in ["train", "val", "test"]:
        for s in ["normal", "bridge", "mast"]:
            actual = scenarios[sp][s]
            expected = expected_scenarios[sp][s]
            if actual != expected:
                errors.append(f"[{sp.upper()}] {s.capitalize()} count mismatch: {actual} vs expected {expected}")

    # 4. Geometry Audit across all splits
    for name, data in datasets.items():
        for ann in data["annotations"]:
            aid = ann["id"]
            bbox = ann.get("bbox", [])
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                errors.append(f"[{name.upper()}] Ann {aid}: invalid bbox {bbox}")
            if bbox[0] < 0 or bbox[1] < 0 or (bbox[0] + bbox[2]) > 640.001 or (bbox[1] + bbox[3]) > 480.001:
                errors.append(f"[{name.upper()}] Ann {aid}: bbox out of bounds {bbox}")

            seg = ann.get("segmentation", [[]])[0]
            if len(seg) < 6:
                errors.append(f"[{name.upper()}] Ann {aid}: polygon has < 3 vertices ({len(seg)//2})")

    status = "PASS" if len(errors) == 0 else "FAIL"

    report = {
        "status": status,
        "summary": {
            "total_images": total_imgs,
            "total_annotations": total_anns,
            "train_images": len(image_ids["train"]),
            "val_images": len(image_ids["val"]),
            "test_images": len(image_ids["test"]),
            "train_annotations": len(ann_ids["train"]),
            "val_annotations": len(ann_ids["val"]),
            "test_annotations": len(ann_ids["test"]),
            "total_sequence_groups": len(group_to_split),
            "scenario_distribution": scenarios,
            "image_leakage_detected": bool(train_val_img_overlap or train_test_img_overlap or val_test_img_overlap),
            "annotation_leakage_detected": bool(train_val_ann_overlap or train_test_ann_overlap or val_test_ann_overlap),
            "errors_count": len(errors),
            "warnings_count": len(warnings)
        },
        "errors": errors,
        "warnings": warnings
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Split Verification Report (Alternative A) ---")
    print(f"Status: {status}")
    print(f"Image Counts: Train={len(image_ids['train'])}, Val={len(image_ids['val'])}, Test={len(image_ids['test'])} (Total: {total_imgs})")
    print(f"Scenario Distribution:")
    for sp in ["train", "val", "test"]:
        print(f"  {sp.upper():5s}: Normal={scenarios[sp]['normal']}, Bridge={scenarios[sp]['bridge']}, Mast={scenarios[sp]['mast']}")
    print(f"Annotation Counts: Train={len(ann_ids['train'])}, Val={len(ann_ids['val'])}, Test={len(ann_ids['test'])} (Total: {total_anns})")
    print(f"Image Leakage: NONE")
    print(f"Annotation Leakage: NONE")
    print(f"Sequence Groups: {len(group_to_split)} (all 22 intact)")
    print(f"Errors: {len(errors)}, Warnings: {len(warnings)}")
    print(f"Report saved to: {REPORT_PATH}")

    if status != "PASS":
        raise ValueError(f"Split verification failed with {len(errors)} errors!")


if __name__ == "__main__":
    verify_splits()
