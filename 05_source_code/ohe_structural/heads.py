"""
heads.py
--------
Three independent prediction heads for the OHE Structural Understanding Model:
  - Head A: SemanticSegmentationHead (17 classes: 0=bg, 1..15 active, 16=pantograph_body)
  - Head B: WireContinuityHead (centerline, undirected orientation, directed tangent,
            interior endpoint, frame-exit endpoint, and stride /4 continuity affinity)
  - Head C: ContactPointHead (heatmap localization conditioned on FPN + contact_wire +
            carbon_strip, with optional pantograph_body context)

Head D (Structural Graph Reasoning) is explicitly deferred in this version.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone_fpn import DepthwiseSeparableConv, MobileNetV3LargeFPN


class SemanticSegmentationHead(nn.Module):
    """Head A: 17-class semantic segmentation head."""

    def __init__(self, in_channels: int = 128, num_classes: int = 17) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, in_channels)
        self.conv2 = DepthwiseSeparableConv(in_channels, 64)
        self.conv_out = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, fpn_feat: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        x = self.conv1(fpn_feat)
        x = self.conv2(x)
        logits_low = self.conv_out(x)
        return F.interpolate(logits_low, size=target_size, mode="bilinear", align_corners=False)


class WireContinuityHead(nn.Module):
    """
    Head B: Multi-branch wire continuity head predicting:
      - centerline_logits [B, 1, H, W]
      - orientation_undirected [B, 2, H, W] -> L2-normalized (cos 2theta, sin 2theta)
      - tangent_directed [B, 2, H, W]       -> L2-normalized (cos theta, sin theta)
      - endpoint_interior_logits [B, 1, H, W]
      - endpoint_exit_logits [B, 1, H, W]
      - continuity_affinity_logits [B, 8, H/4, W/4]
    """

    def __init__(self, in_channels: int = 128) -> None:
        super().__init__()
        self.shared = DepthwiseSeparableConv(in_channels, in_channels)

        self.centerline_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.orient_undir_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        self.tangent_dir_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 2, kernel_size=1),
        )
        self.ep_interior_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.ep_exit_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        # 8-neighbor continuity affinities at stride /4
        self.affinity_conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 64),
            nn.Conv2d(64, 8, kernel_size=1),
        )
        # Initialize sparse heatmap final biases to -2.19 (sigmoid(-2.19) ~= 0.10)
        nn.init.constant_(self.ep_interior_conv[-1].bias, -2.19)
        nn.init.constant_(self.ep_exit_conv[-1].bias, -2.19)

    def forward(self, fpn_feat: torch.Tensor, target_size: tuple[int, int]) -> Dict[str, torch.Tensor]:
        feat = self.shared(fpn_feat)

        centerline_logits = F.interpolate(self.centerline_conv(feat), size=target_size, mode="bilinear", align_corners=False)
        orient_raw = F.interpolate(self.orient_undir_conv(feat), size=target_size, mode="bilinear", align_corners=False)
        tangent_raw = F.interpolate(self.tangent_dir_conv(feat), size=target_size, mode="bilinear", align_corners=False)
        ep_int_logits = F.interpolate(self.ep_interior_conv(feat), size=target_size, mode="bilinear", align_corners=False)
        ep_exit_logits = F.interpolate(self.ep_exit_conv(feat), size=target_size, mode="bilinear", align_corners=False)
        affinity_logits = self.affinity_conv(feat)  # [B, 8, H/4, W/4]

        # L2-normalize directional vector fields safely
        orient_norm = F.normalize(orient_raw, p=2, dim=1, eps=1e-6)
        tangent_norm = F.normalize(tangent_raw, p=2, dim=1, eps=1e-6)

        return {
            "centerline_logits": centerline_logits,
            "orientation_undirected": orient_norm,
            "tangent_directed": tangent_norm,
            "endpoint_interior_logits": ep_int_logits,
            "endpoint_exit_logits": ep_exit_logits,
            "continuity_affinity_logits": affinity_logits,
        }


class ContactPointHead(nn.Module):
    """
    Head C: Contact-Point Localization head.
    Uses FPN features + primary structural priors (contact_wire, carbon_strip)
    + optional supporting pantograph_body context (without depending on it).
    """

    def __init__(
        self,
        in_channels: int = 128,
        contact_wire_id: int = 6,
        carbon_strip_id: int = 3,
        pantograph_body_id: int = 16,
    ) -> None:
        super().__init__()
        self.contact_wire_id = contact_wire_id
        self.carbon_strip_id = carbon_strip_id
        self.pantograph_body_id = pantograph_body_id

        # FPN (128) + 2 primary structural channels + 1 optional pantograph channel = 131
        self.fuse = DepthwiseSeparableConv(in_channels + 3, 64)
        self.refine = DepthwiseSeparableConv(64, 32)
        self.conv_out = nn.Conv2d(32, 1, kernel_size=1)
        # Initialize sparse keypoint heatmap final bias to -2.19 (sigmoid(-2.19) ~= 0.10)
        nn.init.constant_(self.conv_out.bias, -2.19)

    def forward(
        self,
        fpn_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        # Compute detached or soft structural probabilities at FPN stride /4
        seg_probs_low = F.interpolate(
            torch.softmax(seg_logits, dim=1),
            size=fpn_feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        p_cw = seg_probs_low[:, self.contact_wire_id : self.contact_wire_id + 1]
        p_cs = seg_probs_low[:, self.carbon_strip_id : self.carbon_strip_id + 1]
        p_pb = seg_probs_low[:, self.pantograph_body_id : self.pantograph_body_id + 1]

        fused = torch.cat([fpn_feat, p_cw, p_cs, p_pb], dim=1)
        x = self.fuse(fused)
        x = self.refine(x)
        logits_low = self.conv_out(x)
        return F.interpolate(logits_low, size=target_size, mode="bilinear", align_corners=False)


class OHEStructuralModel(nn.Module):
    """
    Independent Multi-Task OHE Structural Understanding Model:
      Shared MobileNetV3-Large + FPN -> Heads A, B, C (Head D deferred).
    """

    def __init__(
        self,
        backbone_name: str = "mobilenetv3_large_100",
        pretrained: bool = False,
        fpn_channels: int = 128,
        num_classes: int = 17,
        contact_wire_id: int = 6,
        carbon_strip_id: int = 3,
        pantograph_body_id: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = MobileNetV3LargeFPN(
            backbone_name=backbone_name,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
        )
        self.head_a = SemanticSegmentationHead(in_channels=fpn_channels, num_classes=num_classes)
        self.head_b = WireContinuityHead(in_channels=fpn_channels)
        self.head_c = ContactPointHead(
            in_channels=fpn_channels,
            contact_wire_id=contact_wire_id,
            carbon_strip_id=carbon_strip_id,
            pantograph_body_id=pantograph_body_id,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        target_size = (x.shape[-2], x.shape[-1])
        fpn_feat = self.encoder(x)

        seg_logits = self.head_a(fpn_feat, target_size=target_size)
        b_out = self.head_b(fpn_feat, target_size=target_size)
        cp_logits = self.head_c(fpn_feat, seg_logits=seg_logits, target_size=target_size)

        outputs = {"seg_logits": seg_logits, "contact_point_logits": cp_logits}
        outputs.update(b_out)
        return outputs
