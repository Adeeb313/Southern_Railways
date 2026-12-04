"""
Polygon Extraction & Visualization Utilities for Mask R-CNN Instance Segmentation.

Converts predicted binary/probability instance masks into valid, simplified
polygon vertices while preserving thin-wire geometry and disconnected contours.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgb

COLOR_PALETTE = [
    "#E6194B", "#3CB44B", "#FFE119", "#4363D8", "#F58231",
    "#911EB4", "#42D4F4", "#F032E6", "#BFEF45", "#FABED4",
    "#469990", "#DCBEFF", "#9A6324", "#FFFAC8", "#800000",
]


def extract_polygons_from_mask(
    mask_prob: np.ndarray,
    mask_threshold: float = 0.5,
    simplify_epsilon: float = 1.0,
    min_contour_area: float = 4.0,
) -> Tuple[List[List[List[float]]], List[List[float]]]:
    """
    Extract external polygon contours from a predicted 2D mask.

    Args:
        mask_prob: 2D float array (H, W) with values in [0, 1] or binary {0, 1}.
        mask_threshold: Threshold to binarize mask_prob.
        simplify_epsilon: Douglas-Peucker approximation epsilon in pixels.
                          Keep small (e.g. 1.0) to preserve thin OHE wire geometry.
        min_contour_area: Minimum pixel area to filter degenerate noise contours.

    Returns:
        polygons_xy: List of polygons, each a list of [x, y] vertex pairs.
        coco_segmentation: List of flattened [x0, y0, x1, y1, ...] lists for COCO export.
    """
    binary_mask = (mask_prob >= mask_threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons_xy: List[List[List[float]]] = []
    coco_segmentation: List[List[float]] = []

    for contour in contours:
        if len(contour) < 3:
            continue
        area = cv2.contourArea(contour)
        if area < min_contour_area:
            continue

        if simplify_epsilon > 0.0:
            approx = cv2.approxPolyDP(contour, epsilon=simplify_epsilon, closed=True)
        else:
            approx = contour

        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            continue

        poly_xy = [[float(x), float(y)] for x, y in pts]
        poly_flat = [float(coord) for pt in poly_xy for coord in pt]

        if len(poly_flat) >= 6:
            polygons_xy.append(poly_xy)
            coco_segmentation.append(poly_flat)

    return polygons_xy, coco_segmentation


def render_polygon_overlay(
    image_rgb: np.ndarray,
    detections: List[Dict[str, Any]],
    save_path: Path,
    draw_boxes: bool = False,
    title: str = "",
) -> None:
    """
    Render polygon outlines, semi-transparent fills, and class labels onto an image.
    Bounding boxes are optional diagnostic overlays (disabled by default).
    """
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
    ax.imshow(image_rgb)

    for det in detections:
        model_id = det["model_class_id"]
        color_hex = COLOR_PALETTE[model_id % len(COLOR_PALETTE)]
        rgb = to_rgb(color_hex)
        cls_name = det["class_name"]
        score = det["confidence"]

        for poly_xy in det["polygons_xy"]:
            pts = np.array(poly_xy, dtype=np.float32)
            poly_patch = patches.Polygon(
                pts,
                closed=True,
                facecolor=(*rgb, 0.35),
                edgecolor=color_hex,
                linewidth=1.8,
            )
            ax.add_patch(poly_patch)

        if det["polygons_xy"]:
            anchor_x, anchor_y = det["polygons_xy"][0][0]
            ax.text(
                anchor_x,
                max(anchor_y - 4, 10),
                f"{cls_name} ({score:.2f})",
                color="white",
                fontsize=7.5,
                fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.18", facecolor=color_hex, alpha=0.85, edgecolor="none"),
            )

        if draw_boxes and "bbox_xyxy" in det:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.0, linestyle="--", edgecolor=color_hex, facecolor="none",
            )
            ax.add_patch(rect)

    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
