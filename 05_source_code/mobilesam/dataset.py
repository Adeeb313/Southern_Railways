"""
dataset.py
----------
PyTorch Dataset and DataLoader implementations for MobileSAM fine-tuning.
Supports both disk-backed FP16 cached embedding mode (Experiment A) and
on-the-fly image encoding mode (Experiment B).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mask_utils import (
    apply_box_jitter,
    box_xywh_to_xyxy,
    extract_interior_point_distance_transform,
    polygon_to_binary_mask,
    resize_longest_side,
    transform_boxes_to_sam_coords,
    transform_points_to_sam_coords,
)

logger = logging.getLogger("mobilesam_dataset")


def resolve_image_path(file_name: str, project_root: Path) -> Path:
    candidates = [
        project_root / file_name,
        project_root / Path(file_name).name,
        project_root / "04_datasets" / "detection" / "images" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_normal" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_bridge" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_mast" / Path(file_name).name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError(f"Image not found: {file_name}")


class MobileSAMDataset(Dataset):
    """
    Dataset for MobileSAM fine-tuning.
    Groups annotations by image so all object prompts belonging to an image
    share the same image embedding (or single image pass).
    """

    def __init__(
        self,
        coco_json_path: Union[str, Path],
        project_root: Union[str, Path] = Path(r"C:\AiSpry"),
        split: str = "train",
        cache_dir: Optional[Union[str, Path]] = None,
        is_train: bool = True,
        box_jitter_ratio: float = 0.05,
        max_prompts_per_image: int = 16,
        target_resolution: int = 1024,
        prompt_mode: str = "box",
    ) -> None:
        super().__init__()
        self.coco_json_path = Path(coco_json_path)
        self.project_root = Path(project_root)
        self.split = split
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.is_train = is_train
        self.box_jitter_ratio = box_jitter_ratio if is_train else 0.0
        self.max_prompts_per_image = max_prompts_per_image
        self.target_resolution = target_resolution
        self.prompt_mode = prompt_mode.lower()

        if not self.coco_json_path.exists():
            raise FileNotFoundError(f"COCO JSON not found: {self.coco_json_path}")

        with open(self.coco_json_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.images_by_id = {img["id"]: img for img in coco_data.get("images", [])}
        self.cat_id_to_name = {c["id"]: c["name"] for c in coco_data.get("categories", [])}

        # Group valid annotations by image_id
        self.image_to_anns: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        self.excluded_instances: List[Dict[str, Any]] = []

        total_raw_anns = 0
        for ann in coco_data.get("annotations", []):
            total_raw_anns += 1
            img_id = ann["image_id"]
            seg = ann.get("segmentation", [])
            bx, by, bw, bh = ann["bbox"]

            # Validation: must have valid polygon with >= 3 points and positive dims
            if not seg or not isinstance(seg, list) or len(seg[0]) < 6:
                self.excluded_instances.append({
                    "ann_id": ann["id"],
                    "image_id": img_id,
                    "reason": "Malformed polygon (less than 3 coordinate pairs)",
                })
                continue
            if bw <= 1.0 or bh <= 1.0:
                self.excluded_instances.append({
                    "ann_id": ann["id"],
                    "image_id": img_id,
                    "reason": f"Degenerate bbox dimensions: w={bw}, h={bh}",
                })
                continue

            self.image_to_anns[img_id].append(ann)

        # Image list preserves original split ordering
        self.image_ids = [img_id for img_id in self.images_by_id.keys() if img_id in self.image_to_anns]

        logger.info(
            f"MobileSAMDataset [{split.upper()}]: Loaded {len(self.image_ids)} images with "
            f"{sum(len(v) for v in self.image_to_anns.values())} valid instances "
            f"({len(self.excluded_instances)} excluded out of {total_raw_anns} raw)."
        )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_id = self.image_ids[idx]
        img_info = self.images_by_id[image_id]
        orig_w, orig_h = img_info["width"], img_info["height"]
        scenario = img_info.get("original_subset", "normal").lower()
        file_name = img_info["file_name"]

        anns = self.image_to_anns[image_id]

        # In training, subsample if image has excessive prompts to control CPU memory
        if self.is_train and len(anns) > self.max_prompts_per_image:
            selected_indices = np.random.choice(len(anns), self.max_prompts_per_image, replace=False)
            anns = [anns[i] for i in selected_indices]

        # 1. Prepare Box Prompts & Ground-Truth Binary Masks
        boxes_list = []
        masks_list = []
        meta_list = []
        points_list = []
        point_labels_list = []

        for ann in anns:
            ann_id = ann["id"]
            cname = ann.get("category_name", self.cat_id_to_name.get(ann["category_id"], f"class_{ann['category_id']}"))
            bx, by, bw, bh = ann["bbox"]
            box_xyxy = box_xywh_to_xyxy([bx, by, bw, bh])

            # Apply box jitter in training
            if self.is_train and self.box_jitter_ratio > 0.0:
                box_xyxy = apply_box_jitter(
                    box_xyxy,
                    max_jitter_ratio=self.box_jitter_ratio,
                    img_width=orig_w,
                    img_height=orig_h,
                )

            # Rasterize GT polygon mask
            gt_mask_2d = polygon_to_binary_mask(ann["segmentation"], height=orig_h, width=orig_w)

            # Extract interior positive point if requested (Oracle Box + Point mode)
            if self.prompt_mode == "box_point":
                pt_x, pt_y = extract_interior_point_distance_transform(gt_mask_2d)
                points_list.append([[pt_x, pt_y]])
                point_labels_list.append([1])  # 1 = positive foreground prompt

            boxes_list.append(box_xyxy)
            masks_list.append(gt_mask_2d)
            meta_list.append({
                "image_id": image_id,
                "ann_id": ann_id,
                "class_name": cname,
                "scenario": scenario,
                "raw_bbox_xywh": [bx, by, bw, bh],
            })

        boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)  # shape (N, 4)
        masks_tensor = torch.tensor(np.stack(masks_list, axis=0), dtype=torch.bool)  # shape (N, H, W)

        # Transform box coordinates to MobileSAM's 1024 coordinate system
        scaled_boxes = transform_boxes_to_sam_coords(
            boxes_tensor, original_size=(orig_h, orig_w), target_length=self.target_resolution
        )

        item: Dict[str, Any] = {
            "image_id": image_id,
            "scenario": scenario,
            "original_size": (orig_h, orig_w),
            "boxes": scaled_boxes,
            "raw_boxes_xyxy": boxes_tensor,
            "masks": masks_tensor,
            "metadata": meta_list,
            "prompt_mode": self.prompt_mode,
        }

        # Transform point coordinates if active
        if self.prompt_mode == "box_point" and len(points_list) > 0:
            points_tensor = torch.tensor(points_list, dtype=torch.float32)  # shape (N, 1, 2)
            point_labels_tensor = torch.tensor(point_labels_list, dtype=torch.int)  # shape (N, 1)
            scaled_points = transform_points_to_sam_coords(
                points_tensor, original_size=(orig_h, orig_w), target_length=self.target_resolution
            )
            item["points"] = scaled_points  # shape (N, 1, 2)
            item["point_labels"] = point_labels_tensor  # shape (N, 1)

        # 2. Check if cached embedding is available (Experiment A)
        if self.cache_dir is not None:
            cache_file = self.cache_dir / self.split / f"{image_id}.pt"
            if cache_file.exists():
                # Load disk-backed FP16 embedding and cast to float32
                embedding_fp16 = torch.load(cache_file, map_location="cpu", weights_only=False)
                if isinstance(embedding_fp16, dict) and "embedding" in embedding_fp16:
                    embedding = embedding_fp16["embedding"].to(torch.float32)
                else:
                    embedding = embedding_fp16.to(torch.float32)
                item["image_embedding"] = embedding  # shape (1, 256, 64, 64)
                item["cached"] = True
                return item

        # 3. Fallback: Load physical RGB image (Experiment B or uncached mode)
        phys_path = resolve_image_path(file_name, self.project_root)
        orig_pil = Image.open(phys_path).convert("RGB")
        img_np = np.array(orig_pil)

        resized_img, input_size = resize_longest_side(img_np, target_length=self.target_resolution)
        img_tensor = torch.as_tensor(resized_img, dtype=torch.float32).permute(2, 0, 1)  # (3, H, W)

        # Pad to 1024x1024 square canvas
        pad_h = self.target_resolution - resized_img.shape[0]
        pad_w = self.target_resolution - resized_img.shape[1]
        padded_img = torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h))

        item["image"] = padded_img  # shape (3, 1024, 1024)
        item["input_size"] = input_size
        item["cached"] = False
        return item


def mobilesam_collate_fn(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Collate function that preserves variable instance counts per image.
    """
    return batch
