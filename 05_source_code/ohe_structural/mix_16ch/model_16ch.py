"""Phase 4: 16-channel OHE Structural Model (no pantograph_body) and 17ch->16ch checkpoint initializer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from backbone_fpn import DepthwiseSeparableConv, MobileNetV3LargeFPN  # noqa: E402
from heads import SemanticSegmentationHead, WireContinuityHead  # noqa: E402


class ContactPointHead16(nn.Module):
    """Head C without pantograph_body dependency: uses FPN + contact_wire + carbon_strip priors."""

    def __init__(
        self,
        in_channels: int = 128,
        contact_wire_id: int = 6,
        carbon_strip_id: int = 3,
    ) -> None:
        super().__init__()
        self.contact_wire_id = contact_wire_id
        self.carbon_strip_id = carbon_strip_id
        # FPN (128) + 2 primary structural channels (contact_wire, carbon_strip) = 130
        self.fuse = DepthwiseSeparableConv(in_channels + 2, 64)
        self.refine = DepthwiseSeparableConv(64, 32)
        self.conv_out = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.constant_(self.conv_out.bias, -2.19)

    def forward(
        self,
        fpn_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        seg_probs_low = F.interpolate(
            torch.softmax(seg_logits, dim=1),
            size=fpn_feat.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        p_cw = seg_probs_low[:, self.contact_wire_id : self.contact_wire_id + 1]
        p_cs = seg_probs_low[:, self.carbon_strip_id : self.carbon_strip_id + 1]
        fused = torch.cat([fpn_feat, p_cw, p_cs], dim=1)
        x = self.fuse(fused)
        x = self.refine(x)
        logits_low = self.conv_out(x)
        return F.interpolate(logits_low, size=target_size, mode="bilinear", align_corners=False)


class OHEStructuralModel16(nn.Module):
    """16-channel OHE Structural Understanding Model (bg + 15 active OHE classes, no pantograph_body)."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = False,
        fpn_channels: int = 128,
        num_classes: int = 16,
        contact_wire_id: int = 6,
        carbon_strip_id: int = 3,
    ) -> None:
        super().__init__()
        if num_classes != 16:
            raise ValueError(f"OHEStructuralModel16 requires num_classes=16, got {num_classes}")
        self.encoder = MobileNetV3LargeFPN(
            backbone_name=backbone_name,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
        )
        self.head_a = SemanticSegmentationHead(in_channels=fpn_channels, num_classes=16)
        self.head_b = WireContinuityHead(in_channels=fpn_channels)
        self.head_c = ContactPointHead16(
            in_channels=fpn_channels,
            contact_wire_id=contact_wire_id,
            carbon_strip_id=carbon_strip_id,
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


def initialize_from_17ch_checkpoint(
    model: OHEStructuralModel16,
    ckpt_path: Path,
) -> Dict[str, Any]:
    """
    Loads compatible encoder, FPN, Head A conv1/conv2, Head B, and Head C refine/conv_out
    weights from the 17-channel checkpoint. Explicitly skips incompatible 17-ch
    `head_a.conv_out.*` and 131-ch `head_c.fuse.*` layers and logs every tensor.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt)
    dst_state = model.state_dict()

    loaded_tensors: List[str] = []
    skipped_tensors: List[Dict[str, Any]] = []
    newly_initialized: List[str] = []

    to_load: Dict[str, torch.Tensor] = {}
    for name, dst_tensor in dst_state.items():
        if name.startswith("head_a.conv_out.") or name.startswith("head_c.fuse."):
            skipped_tensors.append({
                "name": name,
                "reason": "architecture_changed_17ch_to_16ch",
                "dst_shape": list(dst_tensor.shape),
                "src_shape": list(src_state[name].shape) if name in src_state else None,
            })
            newly_initialized.append(name)
            continue
        if name in src_state and src_state[name].shape == dst_tensor.shape:
            to_load[name] = src_state[name]
            loaded_tensors.append(name)
        else:
            skipped_tensors.append({
                "name": name,
                "reason": "missing_or_shape_mismatch",
                "dst_shape": list(dst_tensor.shape),
                "src_shape": list(src_state[name].shape) if name in src_state else None,
            })
            newly_initialized.append(name)

    model.load_state_dict(to_load, strict=False)
    return {
        "source_checkpoint": str(ckpt_path),
        "total_dst_tensors": len(dst_state),
        "loaded_count": len(loaded_tensors),
        "skipped_and_reinitialized_count": len(newly_initialized),
        "loaded_tensors": loaded_tensors,
        "skipped_tensors": skipped_tensors,
        "newly_initialized_tensors": newly_initialized,
    }
