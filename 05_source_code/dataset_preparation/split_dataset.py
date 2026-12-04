"""
Sequence-Aware / Group-Aware Train/Val/Test Splitter for Southern Railway OHE-MRI Dataset.
Implements optimized sequence-group allocation (Alternative A):
- Clusters consecutive frames by video into 22 temporal sequence groups.
- Applies explicit group assignments defined in params.yaml.
- Preserves complete sequence group integrity (including mixed-scenario group v1_g15).
- Generates train.csv, validation.csv, test.csv, manifest_splits.csv, split COCO JSONs, and split_summary.json.
"""

import json
import csv
import yaml
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_params():
    params_path = PROJECT_ROOT / "params.yaml"
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cluster_sequences(img_list, gap_threshold_ms):
    clusters = []
    current_cluster = []
    for img in img_list:
        if not current_cluster:
            current_cluster.append(img)
        else:
            prev = current_cluster[-1]
            diff = img["video_offset_ms"] - prev["video_offset_ms"]
            if diff <= gap_threshold_ms:
                current_cluster.append(img)
            else:
                clusters.append(current_cluster)
                current_cluster = [img]
    if current_cluster:
        clusters.append(current_cluster)
    return clusters


def split_dataset():
    params = load_params()
    gap_threshold_ms = params["split"]["sequence_gap_threshold_ms"]

    processed_dir = PROJECT_ROOT / params["dataset"]["processed_dir"]
    splits_dir = PROJECT_ROOT / params["dataset"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    unified_coco_path = processed_dir / "unified_coco.json"
    with open(unified_coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    # Map image -> annotations and categories
    img_to_anns = defaultdict(list)
    img_to_cats = defaultdict(set)
    for ann in annotations:
        iid = ann["image_id"]
        img_to_anns[iid].append(ann)
        img_to_cats[iid].add(ann["category_id"])

    # Separate images by video and sort chronologically
    v1_imgs = sorted([img for img in images if img["video_id"] == "video__01__24"], key=lambda x: x["video_offset_ms"])
    v2_imgs = sorted([img for img in images if img["video_id"] == "video__02__24"], key=lambda x: x["video_offset_ms"])

    groups = {}
    for idx, c in enumerate(cluster_sequences(v1_imgs, gap_threshold_ms)):
        gid = f"v1_g{idx:02d}"
        for x in c:
            x["sequence_group"] = gid
        groups[gid] = {
            "group_id": gid,
            "video": "video__01__24",
            "images": c,
            "count": len(c),
            "start_ms": c[0]["video_offset_ms"],
            "end_ms": c[-1]["video_offset_ms"],
            "subsets": set(x["original_subset"] for x in c),
            "classes": set.union(*(img_to_cats[x["id"]] for x in c))
        }

    for idx, c in enumerate(cluster_sequences(v2_imgs, gap_threshold_ms)):
        gid = f"v2_g{idx:02d}"
        for x in c:
            x["sequence_group"] = gid
        groups[gid] = {
            "group_id": gid,
            "video": "video__02__24",
            "images": c,
            "count": len(c),
            "start_ms": c[0]["video_offset_ms"],
            "end_ms": c[-1]["video_offset_ms"],
            "subsets": set(x["original_subset"] for x in c),
            "classes": set.union(*(img_to_cats[x["id"]] for x in c))
        }

    total_images = len(images)
    total_groups = len(groups)
    assert total_groups == 22, f"Expected 22 sequence groups, got {total_groups}"

    # Load explicit groups from params
    explicit_groups = params["split"].get("groups", {})
    train_group_ids = explicit_groups.get("train", [])
    val_group_ids = explicit_groups.get("val", [])
    test_group_ids = explicit_groups.get("test", [])

    all_assigned_groups = train_group_ids + val_group_ids + test_group_ids
    assert len(all_assigned_groups) == 22, f"Expected 22 assigned groups, got {len(all_assigned_groups)}"
    assert len(set(all_assigned_groups)) == 22, "Duplicate group assigned across splits!"

    # Verify every group exists
    for gid in all_assigned_groups:
        if gid not in groups:
            raise ValueError(f"Group {gid} specified in params.yaml not found in clustered groups!")

    # Assign split to images
    split_assignments = {}
    for gid in train_group_ids:
        for img in groups[gid]["images"]:
            split_assignments[img["id"]] = "train"
    for gid in val_group_ids:
        for img in groups[gid]["images"]:
            split_assignments[img["id"]] = "val"
    for gid in test_group_ids:
        for img in groups[gid]["images"]:
            split_assignments[img["id"]] = "test"

    assert len(split_assignments) == total_images, "Split assignment image count mismatch!"

    # Build Split COCO JSONs and Manifests
    split_images = {"train": [], "val": [], "test": []}
    split_annotations = {"train": [], "val": [], "test": []}

    for img in images:
        sp = split_assignments[img["id"]]
        img_copy = dict(img)
        split_images[sp].append(img_copy)
        for ann in img_to_anns[img["id"]]:
            split_annotations[sp].append(ann)

    # Save Split COCO files
    for sp, out_name in [("train", "train_coco.json"), ("val", "val_coco.json"), ("test", "test_coco.json")]:
        sp_coco = {
            "info": coco.get("info", {}),
            "licenses": coco.get("licenses", []),
            "images": split_images[sp],
            "annotations": split_annotations[sp],
            "categories": categories
        }
        sp_path = splits_dir / out_name
        with open(sp_path, "w", encoding="utf-8") as f:
            json.dump(sp_coco, f, indent=2)
        print(f"Saved: {sp_path} ({len(split_images[sp])} images, {len(split_annotations[sp])} annotations)")

    # Save CSV manifests
    manifest_rows = []
    fieldnames = [
        "image_id", "file_name", "split", "sequence_group", "original_subset",
        "video_id", "video_offset_ms", "frame_number", "section",
        "direction", "line", "datetime_iso", "annotation_count", "class_ids"
    ]

    for img in sorted(images, key=lambda x: (x["video_id"], x["video_offset_ms"])):
        iid = img["id"]
        sp = split_assignments[iid]
        anns = img_to_anns[iid]
        c_ids = sorted(list(img_to_cats[iid]))
        manifest_rows.append({
            "image_id": iid,
            "file_name": img["file_name"],
            "split": sp,
            "sequence_group": img.get("sequence_group", ""),
            "original_subset": img["original_subset"],
            "video_id": img["video_id"],
            "video_offset_ms": img["video_offset_ms"],
            "frame_number": img["frame_number"],
            "section": img["section"],
            "direction": img["direction"],
            "line": img["line"],
            "datetime_iso": img["datetime_iso"],
            "annotation_count": len(anns),
            "class_ids": ";".join(str(c) for c in c_ids)
        })

    full_manifest_path = splits_dir / "manifest_splits.csv"
    with open(full_manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow(r)
    print(f"Saved: {full_manifest_path}")

    # Save train.csv, validation.csv, test.csv
    for sp, fname in [("train", "train.csv"), ("val", "validation.csv"), ("test", "test.csv")]:
        sp_rows = [r for r in manifest_rows if r["split"] == sp]
        sp_csv_path = splits_dir / fname
        with open(sp_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in sp_rows:
                writer.writerow(r)
        print(f"Saved: {sp_csv_path} ({len(sp_rows)} rows)")

    # Save summary json
    summary_path = splits_dir / "split_summary.json"
    summary_payload = {
        "metadata": {
            "allocation_strategy": params["split"].get("allocation_strategy", "explicit_groups_alternative_a"),
            "target_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "actual_counts": {
                "train": len(split_images["train"]),
                "val": len(split_images["val"]),
                "test": len(split_images["test"]),
                "total": total_images
            },
            "actual_percentages": {
                "train": round(len(split_images["train"]) / total_images * 100, 2),
                "val": round(len(split_images["val"]) / total_images * 100, 2),
                "test": round(len(split_images["test"]) / total_images * 100, 2)
            },
            "annotations_counts": {
                "train": len(split_annotations["train"]),
                "val": len(split_annotations["val"]),
                "test": len(split_annotations["test"]),
                "total": len(annotations)
            },
            "groups_allocated": {
                "train": train_group_ids,
                "val": val_group_ids,
                "test": test_group_ids
            },
            "scenarios_by_split": {
                sp: {
                    s: sum(1 for img in split_images[sp] if img["original_subset"] == s)
                    for s in ["normal", "bridge", "mast"]
                }
                for sp in ["train", "val", "test"]
            },
            "classes_by_split": {
                sp: sorted(list(set(a["category_id"] for a in split_annotations[sp])))
                for sp in ["train", "val", "test"]
            }
        }
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved: {summary_path}")

    print("\n--- Split Generation Completed (Alternative Allocation A) ---")
    print(f"Train: {len(split_images['train'])} images ({len(split_annotations['train'])} annotations, {len(summary_payload['metadata']['classes_by_split']['train'])} classes)")
    print(f"Val:   {len(split_images['val'])} images ({len(split_annotations['val'])} annotations, {len(summary_payload['metadata']['classes_by_split']['val'])} classes)")
    print(f"Test:  {len(split_images['test'])} images ({len(split_annotations['test'])} annotations, {len(summary_payload['metadata']['classes_by_split']['test'])} classes)")


if __name__ == "__main__":
    split_dataset()
