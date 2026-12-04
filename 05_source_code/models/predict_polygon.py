"""
Phase 3B.3: Polygon Segmentation Inference Script for OHE Mask R-CNN.

Loads the trained Mask R-CNN ResNet-50-FPN checkpoint, runs inference on a
user-supplied image or directory of images, extracts polygon coordinates from
predicted instance masks, saves structured polygon JSON, and renders polygon
overlay visualizations.

Usage:
    python 05_source_code/models/predict_polygon.py --input <image_or_dir>
"""

import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from PIL import Image

project_root = Path(r"C:\AiSpry")
source_code_dir = project_root / "05_source_code"
if str(source_code_dir) not in sys.path:
    sys.path.insert(0, str(source_code_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.model_factory import get_ohe_maskrcnn_model
from models.polygon_utils import extract_polygons_from_mask, render_polygon_overlay

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = [p for p in sorted(input_path.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS]
        return files
    raise FileNotFoundError(f"Input path not found: {input_path}")


def predict_polygons(
    input_path: str,
    checkpoint_path: str = "06_models/checkpoints/baseline_maskrcnn_epoch1.pth",
    mapping_path: str = "model_class_mapping.json",
    output_dir: str = "08_outputs/polygon_segmentation/predictions",
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    simplify_epsilon: float = 1.0,
    draw_boxes: bool = False,
):
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_absolute():
        ckpt_file = project_root / ckpt_file
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    map_file = Path(mapping_path)
    if not map_file.is_absolute():
        map_file = project_root / map_file
    with open(map_file, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    model_idx_to_name = mapping["model_index_to_name"]
    model_idx_to_canonical = mapping["model_index_to_canonical_id"]
    num_classes = mapping["metadata"]["total_torchvision_classes"]

    device = torch.device("cpu")
    model = get_ohe_maskrcnn_model(num_classes=num_classes, pretrained=False)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    out_root = Path(output_dir)
    if not out_root.is_absolute():
        out_root = project_root / out_root
    json_dir = out_root / "json"
    vis_dir = out_root / "overlays"
    json_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(Path(input_path))
    all_results: List[Dict[str, Any]] = []

    for img_path in image_paths:
        pil_img = Image.open(img_path).convert("RGB")
        width, height = pil_img.size
        img_np = np.array(pil_img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose((2, 0, 1))).to(device)

        with torch.no_grad():
            outputs = model([img_tensor])[0]

        scores = outputs["scores"].cpu().numpy()
        labels_tv = outputs["labels"].cpu().numpy()
        boxes = outputs["boxes"].cpu().numpy()
        masks_prob = outputs["masks"].cpu().numpy()

        detections: List[Dict[str, Any]] = []
        for idx in range(len(scores)):
            score = float(scores[idx])
            if score < score_threshold:
                continue

            tv_label = int(labels_tv[idx])
            model_idx = tv_label - 1
            if str(model_idx) not in model_idx_to_name:
                continue

            polygons_xy, coco_segm = extract_polygons_from_mask(
                masks_prob[idx, 0],
                mask_threshold=mask_threshold,
                simplify_epsilon=simplify_epsilon,
            )
            if not polygons_xy:
                continue

            x1, y1, x2, y2 = [round(float(v), 2) for v in boxes[idx]]
            detections.append({
                "class_name": model_idx_to_name[str(model_idx)],
                "canonical_class_id": int(model_idx_to_canonical[str(model_idx)]),
                "model_class_id": model_idx,
                "torchvision_label": tv_label,
                "confidence": round(score, 5),
                "polygons_xy": polygons_xy,
                "coco_segmentation": coco_segm,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [x1, y1, round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)],
            })

        image_record = {
            "image_filename": img_path.name,
            "image_width": width,
            "image_height": height,
            "num_detections": len(detections),
            "detections": detections,
        }
        all_results.append(image_record)

        with open(json_dir / f"{img_path.stem}_polygons.json", "w", encoding="utf-8") as f:
            json.dump(image_record, f, indent=2)

        render_polygon_overlay(
            image_rgb=img_np,
            detections=detections,
            save_path=vis_dir / f"{img_path.stem}_polygon_overlay.png",
            draw_boxes=draw_boxes,
            title=f"{img_path.name} | {len(detections)} Polygon Detections",
        )

    with open(out_root / "all_polygon_predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Processed {len(image_paths)} images. Outputs saved to: {out_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OHE Mask R-CNN Polygon Inference")
    parser.add_argument("--input", required=True, help="Path to input image or directory")
    parser.add_argument("--checkpoint", default="06_models/checkpoints/baseline_maskrcnn_epoch1.pth")
    parser.add_argument("--output-dir", default="08_outputs/polygon_segmentation/predictions")
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--mask-thresh", type=float, default=0.5)
    parser.add_argument("--simplify-epsilon", type=float, default=1.0)
    parser.add_argument("--draw-boxes", action="store_true", help="Optional diagnostic bbox overlay")
    args = parser.parse_args()

    predict_polygons(
        input_path=args.input,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        score_threshold=args.score_thresh,
        mask_threshold=args.mask_thresh,
        simplify_epsilon=args.simplify_epsilon,
        draw_boxes=args.draw_boxes,
    )
