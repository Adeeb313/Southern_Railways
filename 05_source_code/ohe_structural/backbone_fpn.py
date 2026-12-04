"""
backbone_fpn.py
---------------
Lightweight Pretrained MobileNetV3-Large Backbone + Feature Pyramid Network (FPN)
for OHE Structural Understanding & Contact-Point Localization.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("ohe_structural_backbone")


def is_backbone_cached_locally(backbone_name: str = "mobilenetv3_large_100") -> bool:
    """
    Checks standard HuggingFace / PyTorch / timm local cache directories
    to avoid unauthorized weight downloads during offline execution.
    """
    home = Path.home()
    for sub in (".cache/huggingface", ".cache/torch", ".cache/timm"):
        root = home / sub
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and backbone_name.split("_")[0] in p.name.lower():
                return True
            if p.is_dir() and backbone_name in p.name.lower():
                return True
    return False


class DepthwiseSeparableConv(nn.Module):
    """CPU-efficient 3x3 depthwise-separable convolution block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class MobileNetV3LargeFPN(nn.Module):
    """
    Shared feature extractor using timm's MobileNetV3-Large (`mobilenetv3_large_100`)
    with a lightweight top-down FPN outputting stride /4 features (120x160 for 480x640 input).
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        fpn_channels: int = 128,
    ) -> None:
        super().__init__()
        if pretrained and not is_backbone_cached_locally(backbone_name):
            raise RuntimeError(
                f"Pretrained weights for '{backbone_name}' are NOT cached locally. "
                "Silent fallback to random initialization is disabled. "
                "Authorize download or use a locally cached backbone."
            )

        # Extract feature maps at strides /4, /8, /16, /32
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        in_channels: List[int] = self.backbone.feature_info.channels()

        # 1x1 lateral projections
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_channels, kernel_size=1) for c in in_channels])
        # Smoothing 3x3 depthwise-separable conv at final stride /4 output
        self.smooth = DepthwiseSeparableConv(fpn_channels, fpn_channels, kernel_size=3, padding=1)
        self.out_channels = fpn_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] normalized RGB tensor.
        Returns:
            fpn_p2: [B, fpn_channels, H/4, W/4] fused multi-scale feature map.
        """
        feats = self.backbone(x)  # [C2 (/4), C3 (/8), C4 (/16), C5 (/32)]
        lat = [l(f) for l, f in zip(self.laterals, feats)]

        # Top-down fusion
        p5 = lat[3]
        p4 = lat[2] + F.interpolate(p5, size=lat[2].shape[-2:], mode="bilinear", align_corners=False)
        p3 = lat[1] + F.interpolate(p4, size=lat[1].shape[-2:], mode="bilinear", align_corners=False)
        p2 = lat[0] + F.interpolate(p3, size=lat[0].shape[-2:], mode="bilinear", align_corners=False)

        return self.smooth(p2)
