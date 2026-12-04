"""
PyTorch Dataset and DataLoader Adapter for Southern Railway OHE-MRI Inspection System.

Provides:
- OHEDataset: torch.utils.data.Dataset implementation for COCO instance segmentation.
- collate_fn: Custom batch collator for variable-length detections and masks.
- get_ohe_dataloader: Helper factory function to instantiate DataLoaders for train, val, test.

Designed for TorchVision Mask R-CNN (BSD-3 Clause) and compatible with general CV architectures.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class OHEDataset(Dataset):
    """
    Dataset adapter for OHE instance segmentation.
    
    Reads COCO JSON annotations (either split COCO or model-ready COCO) and corresponding
    640x480 video frames. Converts polygon segmentations into binary mask tensors (N, H, W)
    and bounding boxes into [x1, y1, x2, y2] format.
    
    Label Convention:
    - When use_torchvision_labels=True (default for Mask R-CNN):
      Labels are 1..15, with 0 reserved for __background__.
    - When use_torchvision_labels=False (e.g. YOLO/standard):
      Labels are 0..14.
    """
    
    def __init__(
        self,
        annotation_file: str,
        image_dir: Optional[str] = None,
        mapping_file: Optional[str] = None,
        use_torchvision_labels: bool = True,
        transforms: Optional[Callable] = None,
        project_root: Optional[str] = None
    ):
        """
        Args:
            annotation_file: Path to COCO JSON annotations.
            image_dir: Root directory for images (optional, auto-resolved if None).
            mapping_file: Path to model_class_mapping.json (optional, auto-resolved).
            use_torchvision_labels: If True, adds +1 offset so labels are 1..15 (0 is bg).
            transforms: Optional callable transforms applied to (image, target).
            project_root: Path to project root (default C:\\AiSpry).
        """
        super().__init__()
        self.annotation_path = Path(annotation_file)
        self.project_root = Path(project_root) if project_root else Path(r"C:\AiSpry")
        self.image_dir = Path(image_dir) if image_dir else self.project_root
        self.use_torchvision_labels = use_torchvision_labels
        self.transforms = transforms
        
        # Load annotations
        if not self.annotation_path.is_absolute():
            self.annotation_path = self.project_root / self.annotation_path
            
        with open(self.annotation_path, "r", encoding="utf-8") as f:
            self.coco_data = json.load(f)
            
        # Load class mapping
        if mapping_file is None:
            mapping_path = self.project_root / "model_class_mapping.json"
        else:
            mapping_path = Path(mapping_file)
            if not mapping_path.is_absolute():
                mapping_path = self.project_root / mapping_path
                
        with open(mapping_path, "r", encoding="utf-8") as f:
            self.mapping_data = json.load(f)
            
        self.canonical_to_model = self.mapping_data["canonical_id_to_model_index"]
        self.model_to_name = self.mapping_data["model_index_to_name"]
        
        # Index images and annotations
        self.images = self.coco_data.get("images", [])
        self.image_id_to_index = {img["id"]: idx for idx, img in enumerate(self.images)}
        
        # Group annotations by image_id
        self.image_to_anns: Dict[int, List[Dict[str, Any]]] = {img["id"]: [] for img in self.images}
        for ann in self.coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in self.image_to_anns:
                self.image_to_anns[img_id].append(ann)
                
    def __len__(self) -> int:
        return len(self.images)
        
    def _resolve_image_path(self, rel_path: str) -> Path:
        """Resolve image path across standard project directories."""
        # 1. Direct relative to project_root
        p1 = self.project_root / rel_path
        if p1.exists():
            return p1
            
        # 2. Relative to specified image_dir
        p2 = self.image_dir / rel_path
        if p2.exists():
            return p2
            
        # 3. Filename inside 02_raw_data/label_studio_frames subfolders
        fname = Path(rel_path).name
        search_dirs = [
            self.project_root / "02_raw_data" / "label_studio_frames" / "label_studio_normal",
            self.project_root / "02_raw_data" / "label_studio_frames" / "label_studio_bridge",
            self.project_root / "02_raw_data" / "label_studio_frames" / "label_studio_mast",
            self.project_root / "02_data" / "extracted_frames" / "label_studio_frames"
        ]
        for sdir in search_dirs:
            candidate = sdir / fname
            if candidate.exists():
                return candidate
                
        raise FileNotFoundError(f"Could not locate image file '{rel_path}' in project directories.")
        
    def _polygon_to_mask(self, segmentation: List[List[float]], height: int, width: int) -> np.ndarray:
        """Rasterize COCO polygon coordinates into a binary uint8 mask (H, W)."""
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in segmentation:
            if len(poly) < 6:
                continue
            pts = np.array(poly, dtype=np.float32).reshape((-1, 2))
            pts = np.round(pts).astype(np.int32)
            cv2.fillPoly(mask, [pts], color=1)
        return mask
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_info = self.images[idx]
        image_id = img_info["id"]
        height = img_info.get("height", 480)
        width = img_info.get("width", 640)
        
        # Load image
        img_path = self._resolve_image_path(img_info["file_name"])
        # Load using PIL to ensure RGB
        pil_img = Image.open(img_path).convert("RGB")
        img_w, img_h = pil_img.size
        
        # Convert image to FloatTensor [3, H, W] in [0, 1]
        img_np = np.array(pil_img, dtype=np.float32) / 255.0
        # HWC to CHW
        img_tensor = torch.from_numpy(img_np.transpose((2, 0, 1)))
        
        anns = self.image_to_anns.get(image_id, [])
        
        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowds = []
        
        for ann in anns:
            # Handle category ID
            if "model_index" in ann:
                model_idx = ann["model_index"]
            else:
                can_id_str = str(ann["category_id"])
                if can_id_str not in self.canonical_to_model:
                    # Inactive class, skip
                    continue
                model_idx = self.canonical_to_model[can_id_str]
                
            label = model_idx + 1 if self.use_torchvision_labels else model_idx
            
            # Parse bbox [x, y, w, h] -> [x1, y1, x2, y2]
            bbox = ann["bbox"]
            x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
            
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(width), float(x + w))
            y2 = min(float(height), float(y + h))
            
            # Filter degenerate bounding boxes
            if x2 <= x1 or y2 <= y1:
                continue
                
            # Parse segmentation mask
            segm = ann.get("segmentation", [])
            if not segm or len(segm) == 0:
                # If no polygon, generate mask from bounding box
                box_mask = np.zeros((height, width), dtype=np.uint8)
                box_mask[int(y1):int(y2), int(x1):int(x2)] = 1
                mask_np = box_mask
            else:
                mask_np = self._polygon_to_mask(segm, height, width)
                
            # Check if mask has any positive pixels
            if mask_np.sum() == 0:
                continue
                
            boxes.append([x1, y1, x2, y2])
            labels.append(label)
            masks.append(mask_np)
            areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
            iscrowds.append(int(ann.get("iscrowd", 0)))
            
        # Build target tensors
        if len(boxes) > 0:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            masks_tensor = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            areas_tensor = torch.as_tensor(areas, dtype=torch.float32)
            iscrowds_tensor = torch.as_tensor(iscrowds, dtype=torch.uint8)
        else:
            # Empty tensors for zero-annotation images
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            masks_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
            areas_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowds_tensor = torch.zeros((0,), dtype=torch.uint8)
            
        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas_tensor,
            "iscrowd": iscrowds_tensor
        }
        
        if self.transforms is not None:
            img_tensor, target = self.transforms(img_tensor, target)
            
        return img_tensor, target

def ohe_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]) -> Tuple[Tuple[torch.Tensor, ...], Tuple[Dict[str, torch.Tensor], ...]]:
    """
    Collate function for TorchVision object detection and instance segmentation models.
    Returns:
        tuple of images (tensors of shape [3, H, W])
        tuple of targets (dicts of tensors)
    """
    return tuple(zip(*batch))

def get_ohe_dataloader(
    split: str,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0,
    use_model_ready_json: bool = True,
    use_torchvision_labels: bool = True,
    project_root: Optional[str] = None
) -> DataLoader:
    """
    Factory function to create a PyTorch DataLoader for OHE dataset.
    
    Args:
        split: 'train', 'val', or 'test'
        batch_size: Number of images per batch (default 2 for CPU)
        shuffle: Whether to shuffle data (default True for train)
        num_workers: Worker subprocesses (default 0 for Windows CPU stability)
        use_model_ready_json: If True, uses 04_datasets/model_ready/{split}_coco_model_ready.json
        use_torchvision_labels: If True, foreground labels are 1..15 (0 is background)
        project_root: Project root path
    """
    root = Path(project_root) if project_root else Path(r"C:\AiSpry")
    
    if use_model_ready_json:
        ann_file = root / "04_datasets" / "model_ready" / f"{split}_coco_model_ready.json"
    else:
        ann_file = root / "04_datasets" / "splits" / f"{split}_coco.json"
        
    dataset = OHEDataset(
        annotation_file=str(ann_file),
        use_torchvision_labels=use_torchvision_labels,
        project_root=str(root)
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=ohe_collate_fn,
        pin_memory=False
    )
    
    return loader
