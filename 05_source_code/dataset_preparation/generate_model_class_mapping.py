"""
Generate Contiguous Model Class Mapping for OHE Model Training.

Reads canonical_class_mapping.json, filters active classes,
and generates contiguous class mappings for:
- Standard 0-indexed models (YOLO, Detectron2, etc.): 0..14
- TorchVision Mask R-CNN (where 0 is background): 1..15 (num_classes=16)

Outputs:
- model_class_mapping.json (project root)
- 04_datasets/model_ready/model_class_mapping.json
"""

import json
from pathlib import Path

def generate_mapping():
    project_root = Path(r"C:\AiSpry")
    canonical_path = project_root / "canonical_class_mapping.json"
    
    with open(canonical_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    classes = data.get("classes", [])
    
    active_classes = []
    inactive_classes = []
    
    for c in classes:
        if c.get("active_for_training", False):
            active_classes.append(c)
        else:
            inactive_classes.append(c)
            
    # Sort active classes by canonical_id to ensure deterministic order
    active_classes.sort(key=lambda x: x["canonical_id"])
    
    # Build mappings
    name_to_model_index = {}
    model_index_to_name = {}
    canonical_id_to_model_index = {}
    model_index_to_canonical_id = {}
    torchvision_id_to_name = {0: "__background__"}
    name_to_torchvision_id = {"__background__": 0}
    
    detailed_classes = []
    
    for model_idx, c in enumerate(active_classes):
        cat_name = c["category_name"]
        can_id = c["canonical_id"]
        tv_id = model_idx + 1  # 0 is __background__ in torchvision
        
        name_to_model_index[cat_name] = model_idx
        model_index_to_name[str(model_idx)] = cat_name
        canonical_id_to_model_index[str(can_id)] = model_idx
        model_index_to_canonical_id[str(model_idx)] = can_id
        
        torchvision_id_to_name[tv_id] = cat_name
        name_to_torchvision_id[cat_name] = tv_id
        
        detailed_classes.append({
            "model_index": model_idx,
            "torchvision_label": tv_id,
            "canonical_id": can_id,
            "category_name": cat_name,
            "supercategory": c.get("supercategory", "ohe_railway"),
            "total_instances": c.get("total_instances", 0),
            "image_count": c.get("image_count", 0),
            "notes": c.get("notes", "")
        })
        
    detailed_inactive = []
    for c in inactive_classes:
        detailed_inactive.append({
            "canonical_id": c["canonical_id"],
            "category_name": c["category_name"],
            "total_instances": c.get("total_instances", 0),
            "reason": c.get("inactive_reason", "Zero annotation instances present in dataset")
        })
        
    output_schema = {
        "metadata": {
            "title": "Southern Railway OHE-MRI Model Contiguous Class Mapping",
            "total_active_classes": len(active_classes),
            "total_inactive_classes": len(inactive_classes),
            "total_torchvision_classes": len(active_classes) + 1,  # including __background__
            "background_index_torchvision": 0,
            "contiguous_range": f"0..{len(active_classes)-1}",
            "description": "Standardized contiguous class mapping for computer vision models (TorchVision Mask R-CNN, YOLO, etc.)."
        },
        "framework_configurations": {
            "torchvision_maskrcnn": {
                "num_classes": len(active_classes) + 1,
                "background_label": 0,
                "foreground_labels": f"1..{len(active_classes)}",
                "label_offset_formula": "torchvision_label = model_index + 1"
            },
            "yolo_standard": {
                "num_classes": len(active_classes),
                "background": "implicit",
                "foreground_labels": f"0..{len(active_classes)-1}",
                "label_formula": "yolo_label = model_index"
            }
        },
        "name_to_model_index": name_to_model_index,
        "model_index_to_name": model_index_to_name,
        "canonical_id_to_model_index": canonical_id_to_model_index,
        "model_index_to_canonical_id": model_index_to_canonical_id,
        "torchvision_id_to_name": {str(k): v for k, v in torchvision_id_to_name.items()},
        "name_to_torchvision_id": name_to_torchvision_id,
        "active_classes": detailed_classes,
        "inactive_classes": detailed_inactive
    }
    
    # Save to project root
    root_out = project_root / "model_class_mapping.json"
    with open(root_out, "w", encoding="utf-8") as f:
        json.dump(output_schema, f, indent=2)
    print(f"Saved: {root_out}")
    
    # Save to 04_datasets/model_ready/
    model_ready_dir = project_root / "04_datasets" / "model_ready"
    model_ready_dir.mkdir(parents=True, exist_ok=True)
    model_ready_out = model_ready_dir / "model_class_mapping.json"
    with open(model_ready_out, "w", encoding="utf-8") as f:
        json.dump(output_schema, f, indent=2)
    print(f"Saved: {model_ready_out}")

if __name__ == "__main__":
    generate_mapping()
