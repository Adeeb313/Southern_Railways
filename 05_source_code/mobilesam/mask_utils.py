"""
mask_utils.py
-------------
Spatial utility functions for polygon rasterization, bounding box coordinate conversions,
box-prompt jitter, and MobileSAM coordinate transformations.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch


def box_xywh_to_xyxy(box_xywh: Union[List[float], Tuple[float, ...], np.ndarray]) -> List[float]:
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    x, y, w, h = box_xywh
    return [float(x), float(y), float(x + w), float(y + h)]


def box_xyxy_to_xywh(box_xyxy: Union[List[float], Tuple[float, ...], np.ndarray]) -> List[float]:
    """Convert [x1, y1, x2, y2] to [x, y, w, h]."""
    x1, y1, x2, y2 = box_xyxy
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def polygon_to_binary_mask(
    segmentation: List[List[float]], height: int = 480, width: int = 640
) -> np.ndarray:
    """
    Renders COCO polygon segmentation into a 2D boolean mask.
    Handles multi-polygon annotations and disjoint fragments safely.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in segmentation:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def apply_box_jitter(
    box_xyxy: List[float],
    max_jitter_ratio: float = 0.05,
    img_width: int = 640,
    img_height: int = 480,
    min_box_size: float = 2.0,
) -> List[float]:
    """
    Applies configurable random box jitter during training:
      - Perturbs x1, y1, x2, y2 by delta in [-max_ratio * dim, +max_ratio * dim].
      - Clamps coordinates to canvas boundaries [0, W] and [0, H].
      - Ensures strictly positive box dimensions (x2 > x1, y2 > y1).
    """
    x1, y1, x2, y2 = box_xyxy
    bw = max(min_box_size, x2 - x1)
    bh = max(min_box_size, y2 - y1)

    dx1 = random.uniform(-max_jitter_ratio, max_jitter_ratio) * bw
    dy1 = random.uniform(-max_jitter_ratio, max_jitter_ratio) * bh
    dx2 = random.uniform(-max_jitter_ratio, max_jitter_ratio) * bw
    dy2 = random.uniform(-max_jitter_ratio, max_jitter_ratio) * bh

    nx1 = max(0.0, min(float(img_width - min_box_size), x1 + dx1))
    ny1 = max(0.0, min(float(img_height - min_box_size), y1 + dy1))
    nx2 = max(nx1 + min_box_size, min(float(img_width), x2 + dx2))
    ny2 = max(ny1 + min_box_size, min(float(img_height), y2 + dy2))

    return [nx1, ny1, nx2, ny2]


def resize_longest_side(
    image: np.ndarray, target_length: int = 1024
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Resizes image so that its longest side equals target_length, preserving aspect ratio.
    Returns:
      resized_image: shape (new_h, new_w, 3)
      new_size: (new_h, new_w)
    """
    h, w = image.shape[:2]
    scale = target_length / max(h, w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, (new_h, new_w)


def transform_boxes_to_sam_coords(
    boxes_xyxy: torch.Tensor,
    original_size: Tuple[int, int],
    target_length: int = 1024,
) -> torch.Tensor:
    """
    Transforms bounding box coordinates from original image space (H, W)
    into MobileSAM's scaled coordinate space (new_h, new_w).
    """
    orig_h, orig_w = original_size
    scale = target_length / max(orig_h, orig_w)
    scaled_boxes = boxes_xyxy.clone()
    scaled_boxes = scaled_boxes * scale
    return scaled_boxes


def transform_points_to_sam_coords(
    points_xy: torch.Tensor,
    original_size: Tuple[int, int],
    target_length: int = 1024,
) -> torch.Tensor:
    """
    Transforms point coordinates (x, y) from original image space (H, W)
    into MobileSAM's scaled coordinate space (new_h, new_w).
    Preserves input tensor shape: [N, 2] or [B, N, 2].
    """
    orig_h, orig_w = original_size
    scale = target_length / max(orig_h, orig_w)
    scaled_points = points_xy.clone().float() * scale
    return scaled_points


def extract_interior_point_distance_transform(mask: np.ndarray) -> Tuple[float, float]:
    """
    Computes a guaranteed interior point using Euclidean Distance Transform (L2).
    Returns (x, y) coordinates of the pole of inaccessibility (maximum distance from boundary).
    Guarantees the point lies strictly inside the positive mask, even for concave,
    U-shaped, hollow lattice, or fragmented thin-wire annotations.
    """
    if not np.any(mask):
        return (0.0, 0.0)

    mask_u8 = mask.astype(np.uint8)
    dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist_map)
    # max_loc is (x, y) coordinate
    return (float(max_loc[0]), float(max_loc[1]))

