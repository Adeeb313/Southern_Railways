"""
Generate Model-Ready COCO JSON datasets with contiguous class IDs.

Reads:
- 04_datasets/splits/train_coco.json
- 04_datasets/splits/val_coco.json
- 04_datasets/splits/test_coco.json
- model_class_mapping.json

Produces:
- 04_datasets/model_ready/train_coco_model_ready.json
- 04_datasets/model_ready/val_coco_model_ready.json
- 04_datasets/model_ready/test_coco_model_ready.json
- 04_datasets/model_ready/model_ready_summary.json

Features:
- Categories array contains strictly active classes mapped to contiguous IDs (0..14).
- Each category entry also includes torchvision_label (1..15, with 0 as background).
- All annotations are updated with new category_id = model_index (0..14).
- Preserves all image metadata, polygon segmentation, bounding boxes, and sequence groups.
"""

import json
from pathlib import Path

def convert_split(split_name, project_root, mapping_data):
    input_file = project_root / "04_datasets" / "splits" / f"{split_name}_coco.json"
    output_file = project_root / "04_datasets" / "model_ready" / f"{split_name}_coco_model_ready.json"
    
    with open(input_file, "r", encoding="utf-8") as f:
        coco_data = json.load(f)
        
    canonical_to_model = mapping_data["canonical_id_to_model_index"]
    active_classes = mapping_data["active_classes"]
    
    # Build model-ready categories
    # In standard COCO, category_id is 0..14. We also embed torchvision_label: 1..15
    new_categories = []
    for c in active_classes:
        new_categories.append({
            "id": c["model_index"],
            "name": c["category_name"],
            "supercategory": c.get("supercategory", "ohe_railway"),
            "model_index": c["model_index"],
            "torchvision_label": c["torchvision_label"],
            "canonical_id": c["canonical_id"]
        })
    new_categories.sort(key=lambda x: x["id"])
    
    # Update annotations
    new_annotations = []
    skipped_count = 0
    class_hist = {c["category_name"]: 0 for c in active_classes}
    
    for ann in coco_data.get("annotations", []):
        can_id_str = str(ann["category_id"])
        if can_id_str not in canonical_to_model:
            skipped_count += 1
            continue
            
        model_idx = canonical_to_model[can_id_str]
        cat_name = mapping_data["model_index_to_name"][str(model_idx)]
        class_hist[cat_name] += 1
        
        new_ann = dict(ann)
        new_ann["category_id"] = model_idx
        new_ann["model_index"] = model_idx
        new_ann["torchvision_label"] = model_idx + 1
        new_ann["canonical_category_id"] = ann["category_id"]
        new_annotations.append(new_ann)
        
    output_coco = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "images": coco_data.get("images", []),
        "annotations": new_annotations,
        "categories": new_categories
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_coco, f, indent=2)
        
    print(f"[{split_name.upper()}] Saved {len(output_coco['images'])} images, {len(new_annotations)} annotations to {output_file.name}")
    
    return {
        "split": split_name,
        "images_count": len(output_coco["images"]),
        "annotations_count": len(new_annotations),
        "skipped_inactive_annotations": skipped_count,
        "categories_count": len(new_categories),
        "class_distribution": class_hist
    }

def main():
    project_root = Path(r"C:\AiSpry")
    mapping_path = project_root / "model_class_mapping.json"
    
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping_data = json.load(f)
        
    output_dir = project_root / "04_datasets" / "model_ready"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    splits = ["train", "val", "test"]
    summary = {
        "metadata": {
            "title": "Model-Ready COCO Datasets Summary",
            "contiguous_range": "0..14",
            "torchvision_range": "1..15 (0 is background)",
            "num_classes_standard": 15,
            "num_classes_torchvision": 16
        },
        "splits": {}
    }
    
    for split in splits:
        res = convert_split(split, project_root, mapping_data)
        summary["splits"][split] = res
        
    summary_path = output_dir / "model_ready_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_path}")

if __name__ == "__main__":
    main()
