"""
loss.py
-------
Modular, numerically stable, and differentiable loss suite for MobileSAM fine-tuning.
Includes:
  - SoftDiceLoss: Continuous Dice coefficient loss.
  - BinaryFocalLoss: Modulated cross-entropy downweighting easy background/void pixels.
  - BoundaryLoss: Differentiable 2D Laplacian boundary contour loss.
  - CompositeMobileSAMLoss: Configurable aggregator supporting BCE, Focal, Dice,
    Boundary, and IoU-head regression losses.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    Differentiable Soft Dice Loss for binary segmentation.
    Computes smooth intersection over union on continuous sigmoid probabilities.
    """

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_probs: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_probs: [B, 1, H, W] or [B, H, W] continuous probabilities in [0, 1].
            target_masks: [B, 1, H, W] or [B, H, W] binary targets in {0, 1}.
        Returns:
            Scalar Dice loss in [0, 1].
        """
        pred_flat = pred_probs.contiguous().view(pred_probs.shape[0], -1)
        target_flat = target_masks.contiguous().view(target_masks.shape[0], -1).float()

        intersection = (pred_flat * target_flat).sum(dim=1)
        cardinality = (pred_flat * pred_flat).sum(dim=1) + (target_flat * target_flat).sum(dim=1)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return (1.0 - dice_score).mean()


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss with sigmoid logit stabilization.
    Focuses gradient updates on hard boundary pixels and downweights easy background voids.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        reduction: str = "mean",
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred_logits: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_logits: [B, 1, H, W] or [B, H, W] raw unnormalized logits.
            target_masks: [B, 1, H, W] or [B, H, W] binary targets in {0, 1}.
        Returns:
            Scalar focal loss.
        """
        # Clamp logits to prevent numerical instability in exp / log
        clamped_logits = torch.clamp(pred_logits, min=-30.0, max=30.0)
        target = target_masks.float()

        bce = F.binary_cross_entropy_with_logits(clamped_logits, target, reduction="none")
        probs = torch.sigmoid(clamped_logits)
        p_t = target * probs + (1.0 - target) * (1.0 - probs)
        p_t = torch.clamp(p_t, min=self.eps, max=1.0 - self.eps)

        modulating_factor = torch.pow(1.0 - p_t, self.gamma)

        # Alpha balance
        alpha_t = target * self.alpha + (1.0 - target) * (1.0 - self.alpha)
        focal_loss = alpha_t * modulating_factor * bce

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class BoundaryLoss(nn.Module):
    """
    Differentiable 2D Boundary Contour Loss.
    Uses a fixed 2D discrete Laplacian kernel to compute continuous boundary responses:
      K = [[ 0,  1,  0],
           [ 1, -4,  1],
           [ 0,  1,  0]]
    Convolves predicted probabilities and ground truth to extract edge fields,
    then optimizes their overlap via continuous boundary Dice formulation.
    """

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth
        # Fixed 2D discrete Laplacian kernel
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel", kernel)

    def extract_boundaries(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts boundary contour response using 2D Laplacian with reflection padding.
        Args:
            x: [B, 1, H, W] tensor in [0, 1].
        Returns:
            [B, 1, H, W] normalized boundary response.
        """
        # Pad with replicate to avoid boundary artifacts at image frame edges
        x_padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
        boundary = F.conv2d(x_padded, self.kernel, padding=0)
        # Take absolute response and pass through tanh to normalize edges into [0, 1]
        boundary = torch.abs(boundary)
        return torch.tanh(boundary)

    def forward(self, pred_probs: torch.Tensor, target_masks: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_probs: [B, 1, H, W] or [B, H, W] continuous probabilities in [0, 1].
            target_masks: [B, 1, H, W] or [B, H, W] binary targets in {0, 1}.
        Returns:
            Scalar boundary loss in [0, 1].
        """
        if pred_probs.dim() == 3:
            pred_probs = pred_probs.unsqueeze(1)
        if target_masks.dim() == 3:
            target_masks = target_masks.unsqueeze(1)

        target_float = target_masks.float()

        pred_boundary = self.extract_boundaries(pred_probs)
        target_boundary = self.extract_boundaries(target_float)

        pred_flat = pred_boundary.contiguous().view(pred_boundary.shape[0], -1)
        target_flat = target_boundary.contiguous().view(target_boundary.shape[0], -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        cardinality = (pred_flat * pred_flat).sum(dim=1) + (target_flat * target_flat).sum(dim=1)

        boundary_dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return (1.0 - boundary_dice).mean()


class CompositeMobileSAMLoss(nn.Module):
    """
    Configurable composite loss engine for MobileSAM fine-tuning.
    Supports controlled experiments across:
      1. BCE + Dice + IoU
      2. Focal + Dice + IoU
      3. BCE + Dice + Boundary + IoU
      4. Focal + Dice + Boundary + IoU
    """

    def __init__(
        self,
        loss_type: str = "focal_dice_boundary_iou",
        bce_weight: float = 0.0,
        focal_weight: float = 1.0,
        focal_gamma: float = 2.0,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.25,
        iou_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.loss_type = loss_type.lower()
        self.bce_weight = float(bce_weight)
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.boundary_weight = float(boundary_weight)
        self.iou_weight = float(iou_weight)

        # Configure sub-components based on loss_type
        if self.loss_type == "bce_dice_iou":
            self.use_bce = True
            self.use_focal = False
            self.use_boundary = False
            self.bce_weight = self.bce_weight if self.bce_weight > 0 else 1.0
        elif self.loss_type == "focal_dice_iou":
            self.use_bce = False
            self.use_focal = True
            self.use_boundary = False
            self.focal_weight = self.focal_weight if self.focal_weight > 0 else 1.0
        elif self.loss_type == "bce_dice_boundary":
            self.use_bce = True
            self.use_focal = False
            self.use_boundary = True
            self.bce_weight = self.bce_weight if self.bce_weight > 0 else 1.0
            self.boundary_weight = self.boundary_weight if self.boundary_weight > 0 else 0.25
        elif self.loss_type == "focal_dice_boundary_iou":
            self.use_bce = False
            self.use_focal = True
            self.use_boundary = True
            self.focal_weight = self.focal_weight if self.focal_weight > 0 else 1.0
            self.boundary_weight = self.boundary_weight if self.boundary_weight > 0 else 0.25
        else:
            # Custom weight-driven mode
            self.use_bce = self.bce_weight > 0.0
            self.use_focal = self.focal_weight > 0.0
            self.use_boundary = self.boundary_weight > 0.0

        self.focal_loss_fn = BinaryFocalLoss(gamma=focal_gamma) if self.use_focal else None
        self.dice_loss_fn = SoftDiceLoss()
        self.boundary_loss_fn = BoundaryLoss() if self.use_boundary else None
        self.mse_loss_fn = nn.MSELoss()

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_masks: torch.Tensor,
        pred_ious: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes the weighted composite loss and individual component metrics.
        Args:
            pred_logits: [B, 1, H, W] or [B, H, W] raw unnormalized prediction logits.
            target_masks: [B, 1, H, W] or [B, H, W] binary ground truth masks.
            pred_ious: Optional [B, 1] or [B] predicted IoU quality tokens from SAM decoder.
        Returns:
            total_loss: Differentiable scalar loss tensor.
            loss_dict: Dictionary of float loss component values for logging.
        """
        if pred_logits.dim() == 4 and pred_logits.shape[1] == 1:
            pred_logits = pred_logits.squeeze(1)
        if target_masks.dim() == 4 and target_masks.shape[1] == 1:
            target_masks = target_masks.squeeze(1)

        # Numerical stabilization of logits
        clamped_logits = torch.clamp(pred_logits, min=-30.0, max=30.0)
        pred_probs = torch.sigmoid(clamped_logits)
        target_float = target_masks.float()

        total_loss = torch.tensor(0.0, device=pred_logits.device, dtype=pred_logits.dtype)
        loss_dict: Dict[str, float] = {}

        # 1. BCE Loss
        if self.use_bce:
            bce = F.binary_cross_entropy_with_logits(clamped_logits, target_float)
            total_loss = total_loss + self.bce_weight * bce
            loss_dict["loss_bce"] = float(bce.detach().item())

        # 2. Focal Loss
        if self.use_focal and self.focal_loss_fn is not None:
            focal = self.focal_loss_fn(clamped_logits, target_float)
            total_loss = total_loss + self.focal_weight * focal
            loss_dict["loss_focal"] = float(focal.detach().item())

        # 3. Dice Loss
        dice = self.dice_loss_fn(pred_probs, target_float)
        total_loss = total_loss + self.dice_weight * dice
        loss_dict["loss_dice"] = float(dice.detach().item())

        # 4. Boundary Loss
        if self.use_boundary and self.boundary_loss_fn is not None:
            bnd = self.boundary_loss_fn(pred_probs, target_float)
            total_loss = total_loss + self.boundary_weight * bnd
            loss_dict["loss_boundary"] = float(bnd.detach().item())

        # 5. IoU Head MSE Loss
        if pred_ious is not None and self.iou_weight > 0.0:
            with torch.no_grad():
                pred_binary = (pred_probs > 0.5).float()
                inter = (pred_binary * target_float).sum(dim=(-2, -1))
                union = pred_binary.sum(dim=(-2, -1)) + target_float.sum(dim=(-2, -1)) - inter
                gt_ious = (inter + 1e-6) / (union + 1e-6)
                if pred_ious.dim() > 1:
                    gt_ious = gt_ious.view_as(pred_ious)

            iou_loss = self.mse_loss_fn(pred_ious.float(), gt_ious.float())
            total_loss = total_loss + self.iou_weight * iou_loss
            loss_dict["loss_iou_mse"] = float(iou_loss.detach().item())

        loss_dict["loss_total"] = float(total_loss.detach().item())
        return total_loss, loss_dict
