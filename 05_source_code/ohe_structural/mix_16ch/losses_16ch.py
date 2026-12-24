"""16-class Multi-Task Loss (no pantograph_body or pantograph_valid marginalization)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OHEStructuralLoss16(nn.Module):
    """16-class CE + Soft Dice + Head B Wire Continuity + Masked Head C Contact-Point Loss."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        ignore_index: int = 255,
        enable_head_b: bool = True,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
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

    @staticmethod
    def _focal_heatmap_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
        pos_thresh: float = 0.90,
        alpha: float = 2.0,
        beta: float = 4.0,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        pos_mask = target >= pos_thresh
        neg_mask = ~pos_mask
        pos_loss = -torch.pow(1.0 - probs, alpha) * torch.log(probs)
        neg_loss = -torch.pow(1.0 - target, beta) * torch.pow(probs, alpha) * torch.log(1.0 - probs)
        pos_mean = pos_loss[pos_mask].mean() if pos_mask.any() else probs.new_tensor(0.0)
        neg_mean = neg_loss[neg_mask].mean() if neg_mask.any() else probs.new_tensor(0.0)
        return pos_mean + neg_mean

    def _seg_loss(self, seg_logits: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(seg_logits, seg_mask, ignore_index=self.ignore_index)
        valid_px = seg_mask != self.ignore_index
        if not valid_px.any():
            return ce
        probs = torch.softmax(seg_logits, dim=1)
        safe_t = torch.where(valid_px, seg_mask, torch.zeros_like(seg_mask))
        one_hot = F.one_hot(safe_t, num_classes=seg_logits.shape[1]).permute(0, 3, 1, 2).float()
        valid_f = valid_px.unsqueeze(1).float()
        probs_v = probs[:, 1:16] * valid_f
        tgt_v = one_hot[:, 1:16] * valid_f
        inter = (probs_v * tgt_v).sum(dim=(0, 2, 3))
        denom = (probs_v + tgt_v).sum(dim=(0, 2, 3))
        present = tgt_v.sum(dim=(0, 2, 3)) > 0
        dice = 1.0 - ((2.0 * inter[present] + 1e-5) / (denom[present] + 1e-5)).mean() if present.any() else seg_logits.new_tensor(0.0)
        return ce + dice

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_seg = self._seg_loss(outputs["seg_logits"], batch["seg_mask"])

        cp_valid = batch["contact_point_valid"]
        if cp_valid.any():
            loss_cp = self._focal_heatmap_loss(
                outputs["contact_point_logits"][cp_valid],
                batch["contact_point_heatmap"][cp_valid],
            )
        else:
            loss_cp = outputs["contact_point_logits"].new_tensor(0.0)

        total = self.weights["seg"] * loss_seg + self.weights["contact_point"] * loss_cp
        parts = {
            "loss_seg": float(loss_seg.detach().item()),
            "loss_contact_point": float(loss_cp.detach().item()),
        }

        if self.enable_head_b:
            cl_t = batch["wire_centerline"]
            loss_cl = F.binary_cross_entropy_with_logits(outputs["centerline_logits"], cl_t)
            pos_cl = (cl_t > 0.5).squeeze(1)
            if pos_cl.any():
                u_p = outputs["orientation_undirected"].permute(0, 2, 3, 1)[pos_cl]
                u_t = batch["orientation_undirected"].permute(0, 2, 3, 1)[pos_cl]
                loss_ou = (1.0 - F.cosine_similarity(u_p, u_t, dim=-1)).mean()
                t_p = outputs["tangent_directed"].permute(0, 2, 3, 1)[pos_cl]
                t_t = batch["tangent_directed"].permute(0, 2, 3, 1)[pos_cl]
                loss_td = (1.0 - F.cosine_similarity(t_p, t_t, dim=-1)).mean()
            else:
                loss_ou = outputs["centerline_logits"].new_tensor(0.0)
                loss_td = outputs["centerline_logits"].new_tensor(0.0)

            loss_epi = self._focal_heatmap_loss(outputs["endpoint_interior_logits"], batch["endpoint_interior_heatmap"])
            loss_epe = F.binary_cross_entropy_with_logits(outputs["endpoint_exit_logits"], batch["endpoint_frame_exit_mask"])
            loss_aff = F.binary_cross_entropy_with_logits(outputs["continuity_affinity_logits"], batch["continuity_affinity"])

            total = total + (
                self.weights["centerline"] * loss_cl
                + self.weights["orientation_undir"] * loss_ou
                + self.weights["tangent_dir"] * loss_td
                + self.weights["endpoint_interior"] * loss_epi
                + self.weights["endpoint_exit"] * loss_epe
                + self.weights["affinity"] * loss_aff
            )
            parts.update({
                "loss_centerline": float(loss_cl.detach().item()),
                "loss_orientation_undir": float(loss_ou.detach().item()),
                "loss_tangent_dir": float(loss_td.detach().item()),
                "loss_endpoint_interior": float(loss_epi.detach().item()),
                "loss_endpoint_exit": float(loss_epe.detach().item()),
                "loss_affinity": float(loss_aff.detach().item()),
            })

        parts["loss_total"] = float(total.detach().item())
        return total, parts
