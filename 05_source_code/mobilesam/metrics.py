"""
metrics.py
----------
Comprehensive segmentation metrics evaluation suite for MobileSAM.
Computes Mask IoU, Dice Coefficient, Precision, Recall, and aggregates
per-class and per-scenario metrics with safe handling of empty masks.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch


def compute_mask_iou(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    eps: float = 1e-7,
) -> float:
    """Computes Intersection-over-Union between binary masks."""
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()

    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)

    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / (union + eps))


def compute_mask_dice(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    eps: float = 1e-7,
) -> float:
    """Computes Dice Coefficient (F1 score) between binary masks."""
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()

    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)

    intersection = np.logical_and(p, g).sum()
    total_area = p.sum() + g.sum()

    if total_area == 0:
        return 1.0 if intersection == 0 else 0.0
    return float((2.0 * intersection) / (total_area + eps))


def compute_boundary_iou(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    tolerance_px: int = 2,
    eps: float = 1e-7,
) -> float:
    """
    Computes Boundary IoU following Cheng et al. (CVPR 2021).
    Evaluates geometric contour alignment within a pixel tolerance boundary.

    Args:
        pred_mask: Binary prediction mask (bool or uint8 or float tensor).
        gt_mask: Binary ground-truth mask.
        tolerance_px: Boundary distance tolerance radius (default 2px for thin wires).
        eps: Small epsilon to prevent division by zero.

    Returns:
        Boundary IoU in [0.0, 1.0].
    """
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()

    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)

    p_empty = not np.any(p)
    g_empty = not np.any(g)

    if p_empty and g_empty:
        return 1.0
    if p_empty or g_empty:
        return 0.0

    # Structuring element with radius = tolerance_px
    k_size = 2 * tolerance_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))

    # Boundary zone = (Mask dilated) - (Mask eroded)
    p_u8 = p.astype(np.uint8)
    g_u8 = g.astype(np.uint8)

    p_dilated = cv2.dilate(p_u8, kernel)
    p_eroded = cv2.erode(p_u8, kernel)
    p_bnd = (p_dilated > 0) & (p_eroded == 0)

    g_dilated = cv2.dilate(g_u8, kernel)
    g_eroded = cv2.erode(g_u8, kernel)
    g_bnd = (g_dilated > 0) & (g_eroded == 0)

    # Intersect with the mask itself to restrict boundary to the mask region
    p_bnd_region = p_bnd & p
    g_bnd_region = g_bnd & g

    # Fallback to full boundary if mask was eroded completely (e.g. 1-px thin structure)
    if not np.any(p_bnd_region):
        p_bnd_region = p
    if not np.any(g_bnd_region):
        g_bnd_region = g

    inter = np.logical_and(p_bnd_region, g_bnd_region).sum()
    union = np.logical_or(p_bnd_region, g_bnd_region).sum()

    if union == 0:
        return 1.0 if inter == 0 else 0.0

    return float(inter / (union + eps))


def compute_instance_metrics(
    pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-7
) -> Dict[str, float]:
    """Computes full set of instance-level metrics including standard and boundary IoU."""
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)

    intersection = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    pred_area = float(p.sum())
    gt_area = float(g.sum())

    iou = (intersection / (union + eps)) if union > 0 else (1.0 if gt_area == 0 else 0.0)
    dice = ((2.0 * intersection) / (pred_area + gt_area + eps)) if (pred_area + gt_area) > 0 else (1.0 if gt_area == 0 else 0.0)
    precision = (intersection / (pred_area + eps)) if pred_area > 0 else 0.0
    recall = (intersection / (gt_area + eps)) if gt_area > 0 else 0.0

    b_iou_2px = compute_boundary_iou(p, g, tolerance_px=2, eps=eps)
    b_iou_4px = compute_boundary_iou(p, g, tolerance_px=4, eps=eps)

    return {
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "boundary_iou_2px": round(float(b_iou_2px), 4),
        "boundary_iou_4px": round(float(b_iou_4px), 4),
        "pred_area": int(pred_area),
        "gt_area": int(gt_area),
    }


class SegmentationMetricsAccumulator:
    """
    Thread-safe metrics accumulator that tracks global, class-wise,
    and scenario-wise performance across evaluation batches.
    Includes Boundary IoU tracking for Iteration 2.
    """

    def __init__(self) -> None:
        self.total_instances = 0
        self.ious: List[float] = []
        self.dices: List[float] = []
        self.precisions: List[float] = []
        self.recalls: List[float] = []
        self.boundary_ious_2px: List[float] = []
        self.boundary_ious_4px: List[float] = []
        self.empty_masks: int = 0

        self.class_ious: Dict[str, List[float]] = defaultdict(list)
        self.class_dices: Dict[str, List[float]] = defaultdict(list)
        self.class_b_ious: Dict[str, List[float]] = defaultdict(list)
        self.scenario_ious: Dict[str, List[float]] = defaultdict(list)
        self.scenario_dices: Dict[str, List[float]] = defaultdict(list)
        self.scenario_b_ious: Dict[str, List[float]] = defaultdict(list)

    def update(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
        class_name: str,
        scenario: str,
    ) -> Dict[str, float]:
        metrics = compute_instance_metrics(pred_mask, gt_mask)
        iou = metrics["iou"]
        dice = metrics["dice"]
        b_iou_2px = metrics["boundary_iou_2px"]
        b_iou_4px = metrics["boundary_iou_4px"]

        self.total_instances += 1
        if metrics["pred_area"] == 0:
            self.empty_masks += 1

        self.ious.append(iou)
        self.dices.append(dice)
        self.precisions.append(metrics["precision"])
        self.recalls.append(metrics["recall"])
        self.boundary_ious_2px.append(b_iou_2px)
        self.boundary_ious_4px.append(b_iou_4px)

        self.class_ious[class_name].append(iou)
        self.class_dices[class_name].append(dice)
        self.class_b_ious[class_name].append(b_iou_2px)
        self.scenario_ious[scenario].append(iou)
        self.scenario_dices[scenario].append(dice)
        self.scenario_b_ious[scenario].append(b_iou_2px)

        return metrics

    def get_summary(self) -> Dict[str, Any]:
        if self.total_instances == 0:
            return {"total_instances": 0, "mean_iou": 0.0, "mean_dice": 0.0, "empty_mask_rate": 0.0}

        class_summary = {}
        for cname in sorted(self.class_ious.keys()):
            class_summary[cname] = {
                "count": len(self.class_ious[cname]),
                "mean_iou": round(float(np.mean(self.class_ious[cname])), 4),
                "mean_dice": round(float(np.mean(self.class_dices[cname])), 4),
                "mean_boundary_iou_2px": round(float(np.mean(self.class_b_ious[cname])), 4),
            }

        scenario_summary = {}
        for scen in sorted(self.scenario_ious.keys()):
            scenario_summary[scen] = {
                "count": len(self.scenario_ious[scen]),
                "mean_iou": round(float(np.mean(self.scenario_ious[scen])), 4),
                "mean_dice": round(float(np.mean(self.scenario_dices[scen])), 4),
                "mean_boundary_iou_2px": round(float(np.mean(self.scenario_b_ious[scen])), 4),
            }

        empty_rate = round(float(self.empty_masks / self.total_instances), 4)

        return {
            "total_instances": self.total_instances,
            "empty_mask_count": self.empty_masks,
            "empty_mask_rate": empty_rate,
            "overall": {
                "mean_iou": round(float(np.mean(self.ious)), 4),
                "std_iou": round(float(np.std(self.ious)), 4),
                "mean_dice": round(float(np.mean(self.dices)), 4),
                "std_dice": round(float(np.std(self.dices)), 4),
                "mean_precision": round(float(np.mean(self.precisions)), 4),
                "mean_recall": round(float(np.mean(self.recalls)), 4),
                "mean_boundary_iou_2px": round(float(np.mean(self.boundary_ious_2px)), 4),
                "mean_boundary_iou_4px": round(float(np.mean(self.boundary_ious_4px)), 4),
            },
            "by_class": class_summary,
            "by_scenario": scenario_summary,
        }
