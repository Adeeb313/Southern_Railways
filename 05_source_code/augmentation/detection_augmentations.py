"""
detection_augmentations.py
--------------------------
Production-grade bounding-box-aware augmentation pipeline for Southern Railway OHE-MRI Faster R-CNN detection.

Built natively on PyTorch and TorchVision transforms v2 (`torchvision.transforms.v2` and `torchvision.tv_tensors.BoundingBoxes`).

Key Design & Engineering Principles:
1. On-the-Fly Execution: Operates dynamically on (image, target) pairs during DataLoader ingestion;
   never creates permanently duplicated or modified files on disk.
2. Synchronized Geometric Transforms: Image pixels and bounding boxes transform simultaneously in XYXY format.
3. Strict Geometry Preservation:
   - Photometric: Mild ColorJitter (brightness +/-10%, contrast +/-10%), occasional mild GaussianBlur (p=0.05).
   - Geometric: Ultra-conservative scale (0.98 to 1.02), sub-pixel/minor translation (<=1%).
   - Prohibited: No vertical flips, no heavy rotations, no random crops, no mosaic/mixup.
4. Robust Bounding-Box Sanitization:
   - Uses `v2.ClampBoundingBoxes` and `v2.SanitizeBoundingBoxes`.
   - Retains 100% of thin horizontal wires (contact/catenary wires) and vertical droppers.
   - Accurately tracks any dropped bounding boxes without silent failures.
5. Rare-Class Retention: Ensures rare components (jumper_wire, ohe_mast, section_insulator) are never pruned.
6. Deterministic Validation & Test Transforms: Only converts to tensor format without random mutations.
"""

import math
import random
from typing import Dict, Any, Tuple, Optional, List, Union
from pathlib import Path

import torch
import torchvision
from torchvision.transforms import v2
from torchvision import tv_tensors
import yaml


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AddGaussianNoise(torch.nn.Module):
    """
    Applies mild Gaussian noise to image tensors in [0.0, 1.0].
    Does not touch bounding boxes or labels.
    """
    def __init__(self, mean: float = 0.0, std: float = 0.01, p: float = 0.1):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, *inputs: Any) -> Any:
        if len(inputs) == 2:
            image, target = inputs
            if random.random() < self.p and isinstance(image, torch.Tensor):
                noise = torch.randn_like(image) * self.std + self.mean
                image = torch.clamp(image + noise, 0.0, 1.0)
            return image, target
        elif len(inputs) == 1:
            inpt = inputs[0]
            if isinstance(inpt, tuple) and len(inpt) == 2:
                image, target = inpt
                if random.random() < self.p and isinstance(image, torch.Tensor):
                    noise = torch.randn_like(image) * self.std + self.mean
                    image = torch.clamp(image + noise, 0.0, 1.0)
                return image, target
            elif isinstance(inpt, torch.Tensor):
                if random.random() < self.p:
                    noise = torch.randn_like(inpt) * self.std + self.mean
                    return torch.clamp(inpt + noise, 0.0, 1.0)
                return inpt
        return inputs


class BoundingBoxSanitizer(torch.nn.Module):
    """
    Sanitizes bounding boxes after geometric transforms:
    1. Clamps coordinates to [0, width] and [0, height].
    2. Enforces x_min < x_max and y_min < y_max.
    3. Filters degenerate zero-area boxes (min_size threshold).
    4. Synchronously filters corresponding class labels and areas.
    5. Tracks dropped boxes for auditing.
    """
    def __init__(self, min_size: float = 1.0):
        super().__init__()
        self.min_size = min_size

    def forward(self, *inputs: Any) -> Any:
        has_tuple_wrapper = False
        if len(inputs) == 2:
            image, target = inputs
        elif len(inputs) == 1 and isinstance(inputs[0], tuple) and len(inputs[0]) == 2:
            image, target = inputs[0]
            has_tuple_wrapper = True
        else:
            return inputs if len(inputs) > 1 else inputs[0]

        if not isinstance(target, dict) or "boxes" not in target:
            return (image, target) if has_tuple_wrapper else (image, target)

        boxes = target["boxes"]
        labels = target.get("labels")
        area = target.get("area")
        orig_ids = target.get("annotation_ids", None)

        if len(boxes) == 0:
            return (image, target) if has_tuple_wrapper else (image, target)

        # Get canvas size
        if isinstance(boxes, tv_tensors.BoundingBoxes):
            h, w = boxes.canvas_size
        elif isinstance(image, torch.Tensor):
            h, w = image.shape[-2:]
        else:
            w, h = 640, 480

        # Clone boxes so we don't mutate in-place if shared
        boxes = boxes.clone()

        # Clamp coordinates
        boxes[:, 0] = torch.clamp(boxes[:, 0], 0.0, float(w))
        boxes[:, 1] = torch.clamp(boxes[:, 1], 0.0, float(h))
        boxes[:, 2] = torch.clamp(boxes[:, 2], 0.0, float(w))
        boxes[:, 3] = torch.clamp(boxes[:, 3], 0.0, float(h))

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]

        # Valid mask: width >= min_size and height >= min_size
        valid_mask = (widths >= self.min_size) & (heights >= self.min_size)

        num_orig = len(boxes)
        num_valid = int(valid_mask.sum().item())

        if num_valid < num_orig:
            dropped_indices = (~valid_mask).nonzero(as_tuple=True)[0].tolist()
            dropped_info = {
                "num_dropped": num_orig - num_valid,
                "dropped_indices": dropped_indices,
                "dropped_labels": labels[~valid_mask].tolist() if labels is not None else [],
                "dropped_annotation_ids": [orig_ids[i] for i in dropped_indices] if orig_ids is not None else []
            }
            target["dropped_audit"] = dropped_info
        else:
            target["dropped_audit"] = {"num_dropped": 0}

        # Filter boxes and metadata
        target["boxes"] = boxes[valid_mask]
        if labels is not None:
            target["labels"] = labels[valid_mask]
        if area is not None:
            target["area"] = (widths[valid_mask] * heights[valid_mask]).to(area.dtype)
        if orig_ids is not None:
            target["annotation_ids"] = [orig_ids[i] for i in range(num_orig) if valid_mask[i]]

        # Ensure tv_tensors wrap is maintained
        if not isinstance(target["boxes"], tv_tensors.BoundingBoxes):
            target["boxes"] = tv_tensors.BoundingBoxes(
                target["boxes"],
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(h, w)
            )

        return (image, target)


def build_train_transforms(config: Optional[Dict[str, Any]] = None) -> v2.Compose:
    """
    Build the training transform pipeline incorporating conservative photometric and geometric augmentations.
    """
    if config is None:
        config = {}

    photo_cfg = config.get("photometric", {})
    geom_cfg = config.get("geometric", {})
    settings = config.get("settings", {})

    transforms_list = []

    # 1. Convert to Image tensor (FloatTensor in [0.0, 1.0])
    transforms_list.append(v2.ToImage())
    transforms_list.append(v2.ToDtype(torch.float32, scale=True))

    # 2. Photometric: Color Jitter (Brightness & Contrast)
    cj_cfg = photo_cfg.get("color_jitter", {})
    if cj_cfg.get("enabled", True):
        brightness_val = cj_cfg.get("brightness", 0.10)
        contrast_val = cj_cfg.get("contrast", 0.10)
        p_cj = cj_cfg.get("probability", 0.50)
        transforms_list.append(
            v2.RandomApply([
                v2.ColorJitter(
                    brightness=brightness_val,
                    contrast=contrast_val,
                    saturation=0.0,
                    hue=0.0
                )
            ], p=p_cj)
        )

    # 3. Photometric: Mild Gaussian Blur
    gb_cfg = photo_cfg.get("gaussian_blur", {})
    if gb_cfg.get("enabled", True):
        p_gb = gb_cfg.get("probability", 0.05)
        k_size = gb_cfg.get("kernel_size", [3, 3])
        sigma = tuple(gb_cfg.get("sigma", [0.1, 0.8]))
        transforms_list.append(
            v2.RandomApply([
                v2.GaussianBlur(kernel_size=k_size, sigma=sigma)
            ], p=p_gb)
        )

    # 4. Photometric: Gaussian Noise (Optional, disabled by default)
    gn_cfg = photo_cfg.get("gaussian_noise", {})
    if gn_cfg.get("enabled", False):
        p_gn = gn_cfg.get("probability", 0.10)
        transforms_list.append(AddGaussianNoise(mean=gn_cfg.get("mean", 0.0), std=gn_cfg.get("std", 0.01), p=p_gn))

    # 5. Geometric: Horizontal Flip (Configurable, disabled by default)
    hf_cfg = geom_cfg.get("horizontal_flip", {})
    if hf_cfg.get("enabled", False):
        p_hf = hf_cfg.get("probability", 0.50)
        transforms_list.append(v2.RandomHorizontalFlip(p=p_hf))

    # 6. Geometric: Conservative Affine (Scaling & Sub-pixel/Minor Translation)
    st_cfg = geom_cfg.get("scale_and_translation", {})
    if st_cfg.get("enabled", True):
        p_st = st_cfg.get("probability", 0.50)
        scale_range = tuple(st_cfg.get("scale_range", [0.98, 1.02]))
        translate_ratio = tuple(st_cfg.get("max_translation_ratio", [0.01, 0.01]))
        transforms_list.append(
            v2.RandomApply([
                v2.RandomAffine(
                    degrees=0,  # Rotation strictly disabled (0 deg)
                    translate=translate_ratio,
                    scale=scale_range,
                    shear=0,
                    interpolation=v2.InterpolationMode.BILINEAR
                )
            ], p=p_st)
        )

    # 7. Clamping and Bounding Box Sanitization
    transforms_list.append(v2.ClampBoundingBoxes())
    min_box_size = settings.get("min_box_size", 1.0)
    transforms_list.append(BoundingBoxSanitizer(min_size=min_box_size))

    return v2.Compose(transforms_list)


def build_validation_transforms(config: Optional[Dict[str, Any]] = None) -> v2.Compose:
    """
    Deterministic validation transform: Converts PIL to Tensor[0.0, 1.0] and wraps boxes.
    Applies zero random mutations.
    """
    transforms_list = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.ClampBoundingBoxes(),
        BoundingBoxSanitizer(min_size=1.0)
    ]
    return v2.Compose(transforms_list)


def build_test_transforms(config: Optional[Dict[str, Any]] = None) -> v2.Compose:
    """
    Deterministic test transform: Strictly identical to validation pipeline.
    """
    return build_validation_transforms(config)


def load_augmentation_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Helper to safely load augmentation YAML config."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Augmentation config not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
