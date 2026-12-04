"""
losses.py
---------
Calibrated, resolution-invariant, missing-label-aware multi-task loss suite:
  - Head A: Pixel-level Partial-Label Softmax Cross-Entropy + Masked Soft Dice.
            - Verified foreground classes (1..15) and verified pantograph_body (16, when
              pantograph_valid=True) use standard 17-class NLL.
            - When pantograph_valid=False, pixels with target==0 (unknown/unannotated
              background or unannotated pantograph) use marginalized partial-label NLL:
              -log(p_0 + p_16), so unannotated pantographs are never forced to background.
            - Respects ignore_index=255.
  - Head B & C: Scale-invariant Focal Heatmap Loss separating positive-pixel mean and
                negative-pixel mean so loss magnitude does NOT scale with H * W.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OHEStructuralLoss(nn.Module):
    """Configurable, missing-label-aware multi-task loss."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        ignore_index: int = 255,
        pantograph_class_id: int = 16,
        enable_head_b: bool = True,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.pantograph_class_id = pantograph_class_id
        self.enable_head_b = enable_head_b
        self.weights = weights or {
            "seg": 1.0,
            "centerline": 1.0,
            "orientation_undir": 0.5,
            "tangent_dir": 0.5,
            "endpoint_interior": 1.0,
            "endpoint_exit": 0.5,
            "affinity": 0.5,
            "contact_point": 1.0,
        }
        nbr_kernel = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("nbr_kernel", nbr_kernel)

    def _masked_partial_seg_loss(
        self,
        seg_logits: torch.Tensor,
        seg_mask: torch.Tensor,
        pantograph_valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pixel-level partial-label Cross-Entropy + Soft Dice:
          - If pantograph_valid[b] is True: standard 17-class CE + Dice over all valid pixels.
          - If pantograph_valid[b] is False:
              * Verified OHE pixels (target in 1..15): standard 17-class CE (-log p_c).
              * Unknown/unannotated pixels (target == 0): marginalized CE -log(p_0 + p_16),
                preventing unannotated pantograph regions from being treated as confirmed background.
              * Soft Dice computed strictly over verified foreground classes 1..15.
        """
        bsz, num_c, _, _ = seg_logits.shape
        ce_losses = []
        dice_losses = []

        for b in range(bsz):
            logits_b = seg_logits[b : b + 1]  # [1, 17, H, W]
            target_b = seg_mask[b : b + 1]    # [1, H, W]
            valid_px = target_b != self.ignore_index

            if not valid_px.any():
                continue

            is_panto = bool(pantograph_valid[b].item())
            if is_panto:
                ce_b = F.cross_entropy(logits_b, target_b, ignore_index=self.ignore_index)
                ce_losses.append(ce_b)
            else:
                log_probs = F.log_softmax(logits_b, dim=1)  # [1, 17, H, W]
                safe_t = torch.where(valid_px, target_b, torch.zeros_like(target_b))
                # Standard NLL for all pixels first
                nll_standard = -torch.gather(log_probs, dim=1, index=safe_t.unsqueeze(1)).squeeze(1)
                # Marginalized NLL -log(p_0 + p_16) for target == 0 pixels
                log_p_bg_or_panto = torch.logaddexp(log_probs[:, 0], log_probs[:, self.pantograph_class_id])
                nll_partial = -log_p_bg_or_panto

                is_zero = safe_t == 0
                pixel_nll = torch.where(is_zero, nll_partial, nll_standard)
                ce_losses.append(pixel_nll[valid_px].mean())

            # Masked Soft Dice over verified classes
            probs_b = torch.softmax(logits_b, dim=1)
            safe_target = torch.where(valid_px, target_b, torch.zeros_like(target_b))
            one_hot = F.one_hot(safe_target, num_classes=num_c).permute(0, 3, 1, 2).float()
            valid_f = valid_px.unsqueeze(1).float()
            probs_b = probs_b * valid_f
            one_hot = one_hot * valid_f

            inter = (probs_b * one_hot).sum(dim=(0, 2, 3))
            denom = probs_b.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
            present = one_hot.sum(dim=(0, 2, 3)) > 0
            if not is_panto:
                # Exclude class 0 and class 16 from Dice when pantograph_valid is False
                present[0] = False
                present[self.pantograph_class_id] = False
            if present.any():
                dice_c = (2.0 * inter[present] + 1e-6) / (denom[present] + 1e-6)
                dice_losses.append(1.0 - dice_c.mean())

        ce_mean = torch.stack(ce_losses).mean() if ce_losses else torch.tensor(0.0, device=seg_logits.device)
        dice_mean = torch.stack(dice_losses).mean() if dice_losses else torch.tensor(0.0, device=seg_logits.device)
        return ce_mean + 0.5 * dice_mean

    @staticmethod
    def _bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        clamped = torch.clamp(logits.squeeze(1), -20.0, 20.0)
        bce = F.binary_cross_entropy_with_logits(clamped, targets)
        probs = torch.sigmoid(clamped)
        inter = (probs * targets).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1e-6
        dice = (1.0 - (2.0 * inter + 1e-6) / denom).mean()
        return bce + dice

    @staticmethod
    def _heatmap_focal_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Resolution-invariant Gaussian heatmap focal loss:
          - Normalizes positive pixels by N_pos (0.0 if image has no positives).
          - Normalizes negative pixels by N_neg (mean over background pixels) so
            loss magnitude does NOT grow proportionally with H * W.
          - Respects per-image `valid_mask`.
        """
        probs = torch.clamp(torch.sigmoid(logits.squeeze(1)), min=1e-6, max=1.0 - 1e-6)
        pos_inds = targets >= 0.99
        neg_inds = ~pos_inds

        pos_loss_map = -torch.pow(1.0 - probs, 2.0) * torch.log(probs) * pos_inds.float()
        neg_weights = torch.pow(1.0 - targets, 4.0)
        neg_loss_map = -torch.pow(probs, 2.0) * torch.log(1.0 - probs) * neg_weights * neg_inds.float()

        num_pos = pos_inds.float().sum(dim=(-2, -1))
        num_neg = neg_inds.float().sum(dim=(-2, -1)).clamp(min=1.0)

        pos_term = torch.where(
            num_pos > 0,
            pos_loss_map.sum(dim=(-2, -1)) / num_pos.clamp(min=1.0),
            torch.zeros_like(num_pos),
        )
        neg_term = neg_loss_map.sum(dim=(-2, -1)) / num_neg

        per_img_loss = pos_term + neg_term

        if valid_mask is not None:
            vm = valid_mask.float()
            if vm.sum() < 0.5:
                return (per_img_loss * 0.0).sum()
            return (per_img_loss * vm).sum() / vm.sum()
        return per_img_loss.mean()

    def forward(self, preds: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = preds["seg_logits"].device

        l_seg = self._masked_partial_seg_loss(
            preds["seg_logits"], batch["seg_mask"].to(device), batch["pantograph_valid"].to(device)
        )
        l_cp = self._heatmap_focal_loss(
            preds["contact_point_logits"],
            batch["contact_point_heatmap"].to(device),
            valid_mask=batch["contact_point_valid"].to(device),
        )

        raw_losses: Dict[str, torch.Tensor] = {
            "seg": l_seg,
            "contact_point": l_cp,
        }

        if self.enable_head_b:
            l_center = self._bce_dice_loss(preds["centerline_logits"], batch["wire_centerline"].to(device))

            skel = batch["wire_skeleton"].to(device)
            gt_undir = batch["orientation_undirected"].to(device)
            gt_dir = batch["tangent_directed"].to(device)

            undir_valid = (skel > 0.5) & (gt_undir.norm(dim=1) > 0.5)
            if undir_valid.any():
                cos_sim_u = (preds["orientation_undirected"] * gt_undir).sum(dim=1)
                l_undir = (1.0 - cos_sim_u[undir_valid]).mean()
            else:
                l_undir = torch.tensor(0.0, device=device)

            nbr_cnt = F.conv2d(skel.unsqueeze(1), self.nbr_kernel, padding=1).squeeze(1)
            dir_valid = undir_valid & (nbr_cnt <= 2.0) & (gt_dir.norm(dim=1) > 0.5)
            if dir_valid.any():
                cos_sim_d = (preds["tangent_directed"] * gt_dir).sum(dim=1)
                l_dir = (1.0 - cos_sim_d[dir_valid]).mean()
            else:
                l_dir = torch.tensor(0.0, device=device)

            l_ep_int = self._heatmap_focal_loss(preds["endpoint_interior_logits"], batch["endpoint_interior_heatmap"].to(device))
            l_ep_exit = F.binary_cross_entropy_with_logits(
                torch.clamp(preds["endpoint_exit_logits"].squeeze(1), -20.0, 20.0),
                batch["endpoint_frame_exit_mask"].to(device),
            )
            l_aff = F.binary_cross_entropy_with_logits(
                torch.clamp(preds["continuity_affinity_logits"], -20.0, 20.0),
                batch["continuity_affinity"].to(device),
            )

            raw_losses.update({
                "centerline": l_center,
                "orientation_undir": l_undir,
                "tangent_dir": l_dir,
                "endpoint_interior": l_ep_int,
                "endpoint_exit": l_ep_exit,
                "affinity": l_aff,
            })

        w = self.weights
        total = torch.tensor(0.0, device=device)
        breakdown: Dict[str, float] = {}
        for k in ("seg", "centerline", "orientation_undir", "tangent_dir", "endpoint_interior", "endpoint_exit", "affinity", "contact_point"):
            if k in raw_losses:
                val = raw_losses[k]
                wk = float(w[k])
                total = total + wk * val
                breakdown[f"raw_{k}"] = float(val.detach().item())
                breakdown[f"weighted_{k}"] = float((wk * val).detach().item())
            else:
                breakdown[f"raw_{k}"] = 0.0
                breakdown[f"weighted_{k}"] = 0.0

        breakdown["loss_total"] = float(total.detach().item())
        return total, breakdown
