"""
Phase 3A Smoke Test: Dataset Adapter, DataLoader, Model Forward/Loss, and Visualizations.

Performs:
1. Dataset instantiation and size verification (Train: 412, Val: 88, Test: 89).
2. DataLoader iteration smoke test (Train & Val).
3. Coordinate, mask geometry, and label tensor sanity assertions.
4. TorchVision Mask R-CNN instantiation (num_classes=16).
5. Forward-pass loss calculation in training mode (all 5 loss components).
6. Forward-pass prediction test in eval mode.
7. Visual rendering of 3 sample images with overlaid masks, boxes, and labels to 08_outputs/phase3a_smoke_test/.
8. Export of structured JSON test results.
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgb
import torch

# Ensure 05_source_code is in sys.path
project_root = Path(r"C:\AiSpry")
source_code_dir = project_root / "05_source_code"
if str(source_code_dir) not in sys.path:
    sys.path.insert(0, str(source_code_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.dataset import OHEDataset, get_ohe_dataloader
from models.model_factory import get_ohe_maskrcnn_model

# 15 distinct high-contrast colors for visualization
COLOR_PALETTE = [
    "#E6194B", "#3CBL54", "#FFE119", "#4363D8", "#F58231",
    "#911EB4", "#42D4F4", "#F032E6", "#BFEF45", "#FABED4",
    "#469990", "#DCBEFF", "#9A6324", "#FFFAC8", "#800000"
]

def run_smoke_test():
    print("=" * 70)
    print("STARTING PHASE 3A DATASET ADAPTER & MODEL SMOKE TEST")
    print("=" * 70)
    
    output_dir = project_root / "08_outputs" / "phase3a_smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load class mapping
    mapping_path = project_root / "model_class_mapping.json"
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
        
    tv_id_to_name = mapping["torchvision_id_to_name"]
    name_to_tv_id = mapping["name_to_torchvision_id"]
    
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pytorch_version": torch.__version__,
        "dataset_verification": {},
        "dataloader_batch_check": {},
        "model_training_mode_check": {},
        "model_eval_mode_check": {},
        "visualization_artifacts": [],
        "overall_status": "PASSED"
    }
    
    # -------------------------------------------------------------------------
    # STEP 1: Verify Dataset Instantiation & Lengths
    # -------------------------------------------------------------------------
    print("\n[1/6] Verifying Dataset Splits...")
    expected_counts = {"train": 412, "val": 88, "test": 89}
    
    datasets = {}
    for split, exp_len in expected_counts.items():
        ds = OHEDataset(
            annotation_file=f"04_datasets/model_ready/{split}_coco_model_ready.json",
            project_root=str(project_root),
            use_torchvision_labels=True
        )
        datasets[split] = ds
        actual_len = len(ds)
        print(f"  - {split.upper()} dataset length: {actual_len} (Expected: {exp_len})")
        assert actual_len == exp_len, f"Length mismatch for {split}: {actual_len} != {exp_len}"
        results["dataset_verification"][split] = {
            "expected_length": exp_len,
            "actual_length": actual_len,
            "status": "PASSED"
        }
        
    # -------------------------------------------------------------------------
    # STEP 2: Verify DataLoader Iteration & Batch Shapes
    # -------------------------------------------------------------------------
    print("\n[2/6] Testing DataLoader Iteration (batch_size=2)...")
    train_loader = get_ohe_dataloader("train", batch_size=2, shuffle=True, use_model_ready_json=True)
    val_loader = get_ohe_dataloader("val", batch_size=2, shuffle=False, use_model_ready_json=True)
    
    # Fetch first training batch
    train_iter = iter(train_loader)
    images_batch, targets_batch = next(train_iter)
    
    print(f"  - Batch size: {len(images_batch)} images")
    assert len(images_batch) == 2, f"Expected 2 images, got {len(images_batch)}"
    assert len(targets_batch) == 2, f"Expected 2 targets, got {len(targets_batch)}"
    
    batch_stats = []
    for i, (img, tgt) in enumerate(zip(images_batch, targets_batch)):
        img_shape = list(img.shape)
        num_boxes = tgt["boxes"].shape[0]
        num_labels = tgt["labels"].shape[0]
        num_masks = tgt["masks"].shape[0]
        
        print(f"  - Image {i}: shape={img_shape}, dtype={img.dtype}, range=[{img.min():.2f}, {img.max():.2f}]")
        print(f"    Target {i}: boxes={num_boxes}, labels={num_labels}, masks={num_masks}")
        
        assert img_shape == [3, 480, 640], f"Invalid image shape: {img_shape}"
        assert num_boxes == num_labels == num_masks, "Count mismatch between boxes, labels, and masks"
        
        # Verify box coordinates
        if num_boxes > 0:
            boxes = tgt["boxes"]
            x1 = boxes[:, 0]
            y1 = boxes[:, 1]
            x2 = boxes[:, 2]
            y2 = boxes[:, 3]
            
            assert (x1 >= 0.0).all() and (x2 <= 640.0).all(), "Bounding box x out of bounds"
            assert (y1 >= 0.0).all() and (y2 <= 480.0).all(), "Bounding box y out of bounds"
            assert (x2 > x1).all(), "Degenerate box width (x2 <= x1)"
            assert (y2 > y1).all(), "Degenerate box height (y2 <= y1)"
            
            # Verify labels range [1..15]
            labels = tgt["labels"]
            assert (labels >= 1).all() and (labels <= 15).all(), f"Labels out of range [1..15]: {labels}"
            
            # Verify masks binary [0, 1]
            masks = tgt["masks"]
            assert masks.dtype == torch.uint8, "Mask tensor must be uint8"
            unique_vals = set(masks.unique().tolist())
            assert unique_vals.issubset({0, 1}), f"Non-binary mask values: {unique_vals}"
            
        batch_stats.append({
            "image_index": i,
            "shape": img_shape,
            "num_instances": num_boxes,
            "labels_present": [tv_id_to_name[str(l.item())] for l in tgt["labels"][:5]]
        })
        
    results["dataloader_batch_check"] = {
        "batch_size": 2,
        "image_shape": [3, 480, 640],
        "samples": batch_stats,
        "status": "PASSED"
    }
    
    # -------------------------------------------------------------------------
    # STEP 3: Model Instantiation & Training-Mode Loss Smoke Test
    # -------------------------------------------------------------------------
    print("\n[3/6] Initializing TorchVision Mask R-CNN (num_classes=16)...")
    model = get_ohe_maskrcnn_model(num_classes=16, pretrained=False)
    model.train()
    
    print("  - Running forward pass in training mode to calculate losses...")
    loss_dict = model(images_batch, targets_batch)
    
    loss_records = {}
    total_loss = 0.0
    for k, v in loss_dict.items():
        val = float(v.item())
        loss_records[k] = round(val, 5)
        total_loss += val
        print(f"    * {k}: {val:.4f}")
        
    print(f"    * Total Loss: {total_loss:.4f}")
    assert total_loss > 0.0 and np.isfinite(total_loss), f"Invalid total loss: {total_loss}"
    
    results["model_training_mode_check"] = {
        "losses": loss_records,
        "total_loss": round(total_loss, 5),
        "status": "PASSED"
    }
    
    # -------------------------------------------------------------------------
    # STEP 4: Evaluation-Mode Inference Smoke Test
    # -------------------------------------------------------------------------
    print("\n[4/6] Running forward pass in evaluation mode (model.eval())...")
    model.eval()
    with torch.no_grad():
        predictions = model(images_batch)
        
    print(f"  - Predictions received for {len(predictions)} images.")
    assert len(predictions) == 2, f"Expected 2 prediction dicts, got {len(predictions)}"
    for idx, pred in enumerate(predictions):
        pred_keys = list(pred.keys())
        print(f"  - Image {idx} output keys: {pred_keys}")
        assert set(["boxes", "labels", "scores", "masks"]).issubset(pred_keys), "Missing prediction keys"
        print(f"    Detections: {pred['boxes'].shape[0]} boxes, scores range: [{pred['scores'].min().item() if len(pred['scores'])>0 else 0:.3f}, {pred['scores'].max().item() if len(pred['scores'])>0 else 0:.3f}]")
        
    results["model_eval_mode_check"] = {
        "output_keys": list(predictions[0].keys()),
        "status": "PASSED"
    }
    
    # -------------------------------------------------------------------------
    # STEP 5: Visual Check & Sample Overlays
    # -------------------------------------------------------------------------
    print("\n[5/6] Generating Ground Truth Visual Overlay Samples...")
    
    # Select 3 diverse samples from training set
    sample_indices = [0, 50, 100]
    fig, axes = plt.subplots(1, 3, figsize=(20, 7), dpi=150)
    
    vis_files = []
    
    for plot_idx, ds_idx in enumerate(sample_indices):
        img_tensor, tgt = datasets["train"][ds_idx]
        # Convert image tensor [3, H, W] to numpy [H, W, 3] in [0, 1]
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        ax = axes[plot_idx]
        ax.imshow(img_np)
        
        boxes = tgt["boxes"].numpy()
        labels = tgt["labels"].numpy()
        masks = tgt["masks"].numpy()
        img_id = tgt["image_id"].item()
        
        # Overlay masks with semi-transparency
        mask_overlay = np.zeros((*img_np.shape[:2], 4), dtype=np.float32)
        
        drawn_classes = set()
        for b_idx in range(len(boxes)):
            label_val = labels[b_idx]
            cls_name = tv_id_to_name.get(str(label_val), f"Class {label_val}")
            drawn_classes.add(cls_name)
            
            color_hex = COLOR_PALETTE[(label_val - 1) % len(COLOR_PALETTE)]
            rgb = to_rgb(color_hex)
            
            # Mask overlay
            m = masks[b_idx]
            mask_overlay[m == 1] = [*rgb, 0.4]
            
            # Box overlay
            x1, y1, x2, y2 = boxes[b_idx]
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.5,
                edgecolor=color_hex,
                facecolor="none"
            )
            ax.add_patch(rect)
            
            # Text label
            ax.text(
                x1, max(y1 - 3, 10),
                cls_name,
                color="white",
                fontsize=7,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.15", facecolor=color_hex, alpha=0.8, edgecolor="none")
            )
            
        ax.imshow(mask_overlay)
        ax.set_title(f"Train Sample #{ds_idx} (Img ID {img_id})\n{len(boxes)} Instances", fontsize=10)
        ax.axis("off")
        
    plt.tight_layout()
    grid_path = output_dir / "sample_batch_visualizations.png"
    plt.savefig(grid_path, bbox_inches="tight")
    plt.close()
    print(f"  - Saved batch visualization grid: {grid_path}")
    vis_files.append(str(grid_path))
    
    # Also save each individual sample for clear inspection
    for plot_idx, ds_idx in enumerate(sample_indices):
        img_tensor, tgt = datasets["train"][ds_idx]
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        fig_single, ax_s = plt.subplots(figsize=(10, 7.5), dpi=150)
        ax_s.imshow(img_np)
        
        boxes = tgt["boxes"].numpy()
        labels = tgt["labels"].numpy()
        masks = tgt["masks"].numpy()
        img_id = tgt["image_id"].item()
        
        mask_overlay = np.zeros((*img_np.shape[:2], 4), dtype=np.float32)
        for b_idx in range(len(boxes)):
            label_val = labels[b_idx]
            cls_name = tv_id_to_name.get(str(label_val), f"Class {label_val}")
            color_hex = COLOR_PALETTE[(label_val - 1) % len(COLOR_PALETTE)]
            rgb = to_rgb(color_hex)
            
            m = masks[b_idx]
            mask_overlay[m == 1] = [*rgb, 0.45]
            
            x1, y1, x2, y2 = boxes[b_idx]
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.8,
                edgecolor=color_hex,
                facecolor="none"
            )
            ax_s.add_patch(rect)
            ax_s.text(
                x1, max(y1 - 3, 10),
                cls_name,
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.2", facecolor=color_hex, alpha=0.85, edgecolor="none")
            )
            
        ax_s.imshow(mask_overlay)
        ax_s.set_title(f"OHE-MRI Ground Truth Overlay: Image #{img_id} (Sample Index {ds_idx}) | Instances: {len(boxes)}", fontsize=11)
        ax_s.axis("off")
        
        single_path = output_dir / f"sample_{plot_idx+1:02d}_img_{img_id}.png"
        plt.savefig(single_path, bbox_inches="tight")
        plt.close()
        print(f"  - Saved individual sample: {single_path}")
        vis_files.append(str(single_path))
        
    results["visualization_artifacts"] = vis_files
    
    # -------------------------------------------------------------------------
    # STEP 6: Save Test Results JSON
    # -------------------------------------------------------------------------
    summary_path = output_dir / "smoke_test_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[6/6] Saved Smoke Test Results JSON: {summary_path}")
    
    print("\n" + "=" * 70)
    print("ALL PHASE 3A SMOKE TESTS PASSED CLEANLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_smoke_test()
