"""
Canonical Class Mapping Generator for Southern Railway OHE-MRI Dataset.
Creates a unified 19-class schema across normal, bridge, and mast Label Studio COCO exports.
Preserves exact category names, documents subset ID differences, and flags zero-instance classes.
"""

import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = PROJECT_ROOT / "03_annotations"
OUTPUT_DIR_DATASETS = PROJECT_ROOT / "04_datasets" / "processed"
OUTPUT_DIR_ROOT = PROJECT_ROOT

SUBSETS = {
    "normal": ANNOTATION_DIR / "normal_coco.json",
    "bridge": ANNOTATION_DIR / "bridge_coco.json",
    "mast": ANNOTATION_DIR / "mast_coco.json"
}


def build_canonical_mapping():
    OUTPUT_DIR_DATASETS.mkdir(parents=True, exist_ok=True)
    
    # Read subset categories and compute instance counts
    subset_categories = {}
    subset_instance_counts = {s: {} for s in SUBSETS}
    subset_image_counts = {s: {} for s in SUBSETS}
    
    for s_name, s_path in SUBSETS.items():
        with open(s_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        subset_categories[s_name] = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
        
        # Count instances and images per category
        img_cats = {}
        for ann in data.get("annotations", []):
            cid = ann["category_id"]
            img_id = ann["image_id"]
            subset_instance_counts[s_name][cid] = subset_instance_counts[s_name].get(cid, 0) + 1
            if cid not in img_cats:
                img_cats[cid] = set()
            img_cats[cid].add(img_id)
            
        for cid, imgs in img_cats.items():
            subset_image_counts[s_name][cid] = len(imgs)

    # All unique class names, ordered consistently with mast schema
    # Mast contains all 19 classes
    all_names = []
    # Use mast categories as base ordering if available
    mast_cats = sorted(subset_categories["mast"].items(), key=lambda x: x[0])
    for mid, name in mast_cats:
        if name not in all_names:
            all_names.append(name)
            
    # Check if any class in normal or bridge is missing in mast
    for s_name in ["normal", "bridge"]:
        for cid, name in subset_categories[s_name].items():
            if name not in all_names:
                all_names.append(name)
                
    total_annotations_dataset = sum(
        sum(counts.values()) for counts in subset_instance_counts.values()
    )

    schema = []
    for canonical_id, name in enumerate(all_names):
        # Subset IDs
        norm_id = next((cid for cid, cname in subset_categories["normal"].items() if cname == name), None)
        brid_id = next((cid for cid, cname in subset_categories["bridge"].items() if cname == name), None)
        mast_id = next((cid for cid, cname in subset_categories["mast"].items() if cname == name), None)
        
        # Instance counts
        n_inst = subset_instance_counts["normal"].get(norm_id, 0) if norm_id is not None else 0
        b_inst = subset_instance_counts["bridge"].get(brid_id, 0) if brid_id is not None else 0
        m_inst = subset_instance_counts["mast"].get(mast_id, 0) if mast_id is not None else 0
        total_inst = n_inst + b_inst + m_inst
        
        # Image counts (unique images across subsets)
        # Note images in each subset have disjoint IDs/files
        n_img = subset_image_counts["normal"].get(norm_id, 0) if norm_id is not None else 0
        b_img = subset_image_counts["bridge"].get(brid_id, 0) if brid_id is not None else 0
        m_img = subset_image_counts["mast"].get(mast_id, 0) if mast_id is not None else 0
        total_img = n_img + b_img + m_img
        
        pct = round((total_inst / total_annotations_dataset * 100), 2) if total_annotations_dataset > 0 else 0.0
        
        active = (total_inst > 0)
        reason = "" if active else "Zero annotation instances present in raw Label Studio exports"
        notes = []
        if " " in name and "_" in name:
            notes.append(f"Whitespace anomaly preserved verbatim: '{name}'")
        if norm_id is None:
            notes.append("Not present in Normal category list")
        if brid_id is None:
            notes.append("Not present in Bridge category list")
            
        schema.append({
            "canonical_id": canonical_id,
            "category_name": name,
            "supercategory": "ohe_railway",
            "normal_id": norm_id,
            "bridge_id": brid_id,
            "mast_id": mast_id,
            "normal_instances": n_inst,
            "bridge_instances": b_inst,
            "mast_instances": m_inst,
            "total_instances": total_inst,
            "image_count": total_img,
            "percentage": pct,
            "active_for_training": active,
            "inactive_reason": reason,
            "notes": "; ".join(notes)
        })

    # Output JSON and CSV
    mapping_payload = {
        "metadata": {
            "total_classes": len(schema),
            "active_classes": sum(1 for c in schema if c["active_for_training"]),
            "zero_instance_classes": sum(1 for c in schema if not c["active_for_training"]),
            "total_instances": total_annotations_dataset,
            "description": "Unified 19-class canonical schema for Southern Railway OHE dataset"
        },
        "classes": schema
    }

    # Save to both root and 04_datasets/processed
    json_paths = [
        OUTPUT_DIR_ROOT / "canonical_class_mapping.json",
        OUTPUT_DIR_DATASETS / "canonical_class_mapping.json"
    ]
    csv_paths = [
        OUTPUT_DIR_ROOT / "canonical_class_mapping.csv",
        OUTPUT_DIR_DATASETS / "canonical_class_mapping.csv"
    ]

    for jp in json_paths:
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(mapping_payload, f, indent=2)
        print(f"Saved: {jp}")

    fieldnames = [
        "canonical_id", "category_name", "supercategory",
        "normal_id", "bridge_id", "mast_id",
        "normal_instances", "bridge_instances", "mast_instances",
        "total_instances", "image_count", "percentage",
        "active_for_training", "inactive_reason", "notes"
    ]

    for cp in csv_paths:
        with open(cp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in schema:
                writer.writerow(row)
        print(f"Saved: {cp}")

    print("\n--- Canonical Mapping Summary ---")
    print(f"Total classes: {len(schema)}")
    print(f"Active classes for training: {sum(1 for c in schema if c['active_for_training'])}")
    print(f"Zero-instance classes: {sum(1 for c in schema if not c['active_for_training'])}")
    for c in schema:
        status = "ACTIVE" if c["active_for_training"] else "INACTIVE (0 instances)"
        print(f"ID {c['canonical_id']:2d}: {c['category_name']:28s} | Total: {c['total_instances']:4d} ({c['percentage']:5.2f}%) | {status}")


if __name__ == "__main__":
    build_canonical_mapping()
