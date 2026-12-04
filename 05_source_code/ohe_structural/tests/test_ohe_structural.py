"""
test_ohe_structural.py
----------------------
Comprehensive unit test suite for OHE Structural Understanding Model (Phase 2.1):
  1. All 17 segmentation output channels & COCO-to-model mapping.
  2. Real dataset alignment (with and without pantograph_body).
  3. Bias initialization (-2.19) on sparse heatmap heads.
  4. Pixel-level pantograph missing-label behavior:
     - When pantograph_valid=False, predicting class 16 on target==0 pixels is NOT penalized as background.
     - Verified OHE pixels (1..15) ARE penalized if predicted as class 16.
     - When pantograph_valid=True, target==0 is verified background and penalizes class 16.
  5. Heatmap loss resolution invariance (480x640 vs 240x320).
  6. Heatmap edge cases: no-positive-target, multiple positives, missing contact_point, validity masks.
  7. Forward pass, combined loss with ignore_index=255, finite gradients, checkpoint save/reload.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from dataset import OHEStructuralDataset, load_project_class_mapping
from heads import OHEStructuralModel
from losses import OHEStructuralLoss


def _make_synthetic_batch(bsz: int = 2, panto_valid: bool = False, cp_valid: bool = True):
    h, w = 480, 640
    gh, gw = 120, 160
    seg = torch.zeros((bsz, h, w), dtype=torch.long)
    seg[:, 100:120, 100:300] = 6  # contact_wire
    seg[:, 110:125, 150:250] = 3  # carbon_strip
    if panto_valid:
        seg[:, 200:300, 200:350] = 16

    skel = torch.zeros((bsz, h, w), dtype=torch.float32)
    skel[:, 110, 50:350] = 1.0
    skel[:, 90:130, 200] = 1.0  # branching cross

    undir = torch.zeros((bsz, 2, h, w), dtype=torch.float32)
    undir[:, 0, 110, 50:350] = 1.0
    tdir = torch.zeros((bsz, 2, h, w), dtype=torch.float32)
    tdir[:, 0, 110, 50:350] = 1.0

    cp_hm = torch.zeros((bsz, h, w), dtype=torch.float32)
    if cp_valid:
        cp_hm[:, 110, 200] = 1.0

    ep_hm = torch.zeros((bsz, h, w), dtype=torch.float32)
    ep_hm[:, 110, 50] = 1.0

    return {
        "image": torch.randn((bsz, 3, h, w), dtype=torch.float32),
        "seg_mask": seg,
        "pantograph_valid": torch.full((bsz,), panto_valid, dtype=torch.bool),
        "contact_point_valid": torch.full((bsz,), cp_valid, dtype=torch.bool),
        "wire_skeleton": skel,
        "wire_centerline": skel.clone(),
        "orientation_undirected": undir,
        "tangent_directed": tdir,
        "endpoint_interior_heatmap": ep_hm,
        "endpoint_frame_exit_mask": torch.zeros((bsz, h, w), dtype=torch.float32),
        "continuity_affinity": torch.zeros((bsz, 8, gh, gw), dtype=torch.float32),
        "contact_point_heatmap": cp_hm,
    }


def test_class_mapping_and_spelling() -> None:
    name_to_id, id_to_name = load_project_class_mapping()
    assert len(name_to_id) == 17
    assert name_to_id["__background__"] == 0
    assert "section _insulator_assembly" in name_to_id
    assert name_to_id["pantograph_body"] == 16
    assert id_to_name[16] == "pantograph_body"


def test_dataset_alignment_with_and_without_pantograph() -> None:
    ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / "04_datasets/mobilesam/iteration_3/val_coco_iter3.json",
        targets_dir=PROJECT_ROOT / "04_datasets/ohe_structural/targets",
    )
    assert len(ds) == 88
    idx_no_panto = next(i for i, im in enumerate(ds.images) if im["id"] == 243)
    idx_with_panto = next(i for i, im in enumerate(ds.images) if im["id"] == 427)

    s_no = ds[idx_no_panto]
    assert s_no["image"].shape == (3, 480, 640)
    assert s_no["continuity_affinity"].shape == (8, 120, 160)
    assert bool(s_no["pantograph_valid"].item()) is False
    assert (s_no["seg_mask"] == 16).sum().item() == 0

    s_yes = ds[idx_with_panto]
    assert bool(s_yes["pantograph_valid"].item()) is True
    assert (s_yes["seg_mask"] == 16).sum().item() > 10000


def test_heatmap_bias_initialization() -> None:
    model = OHEStructuralModel(pretrained=False)
    assert torch.allclose(model.head_b.ep_interior_conv[-1].bias, torch.tensor([-2.19]))
    assert torch.allclose(model.head_b.ep_exit_conv[-1].bias, torch.tensor([-2.19]))
    assert torch.allclose(model.head_c.conv_out.bias, torch.tensor([-2.19]))


def test_pixel_level_pantograph_partial_label_behavior() -> None:
    """
    Proves pixel-level partial-label semantics:
      1. When pantograph_valid=False, predicting class 16 on target==0 pixels
         gives near-zero CE loss (not treated as confirmed background).
      2. When pantograph_valid=True, predicting class 16 on target==0 pixels
         gives high CE loss (verified background).
      3. Verified OHE pixels (class 6) always penalize predicting class 16.
    """
    loss_fn = OHEStructuralLoss()
    # Case A: target==0 everywhere, model predicts class 16 strongly (logit_16 = 10.0)
    logits = torch.full((1, 17, 16, 16), -5.0)
    logits[:, 16] = 10.0
    target_zero = torch.zeros((1, 16, 16), dtype=torch.long)

    loss_unann = loss_fn._masked_partial_seg_loss(logits, target_zero, torch.tensor([False]))
    loss_verified_bg = loss_fn._masked_partial_seg_loss(logits, target_zero, torch.tensor([True]))
    assert loss_unann.item() < 1e-4
    assert loss_verified_bg.item() > 10.0

    # Case B: verified OHE pixel (class 6) predicted as class 16 must incur high loss even if pantograph_valid=False
    target_cw = torch.full((1, 16, 16), 6, dtype=torch.long)
    loss_cw = loss_fn._masked_partial_seg_loss(logits, target_cw, torch.tensor([False]))
    assert loss_cw.item() > 10.0


def test_heatmap_loss_resolution_invariance() -> None:
    """Proves heatmap loss does not grow proportionally with H*W."""
    loss_fn = OHEStructuralLoss()
    # Constant logits = -2.19, 1 positive peak at center
    logits_small = torch.full((1, 1, 240, 320), -2.19, requires_grad=True)
    target_small = torch.zeros((1, 240, 320), dtype=torch.float32)
    target_small[:, 120, 160] = 1.0

    logits_large = torch.full((1, 1, 480, 640), -2.19, requires_grad=True)
    target_large = torch.zeros((1, 480, 640), dtype=torch.float32)
    target_large[:, 240, 320] = 1.0

    l_small = loss_fn._heatmap_focal_loss(logits_small, target_small)
    l_large = loss_fn._heatmap_focal_loss(logits_large, target_large)
    # Ratio must be close to 1.0 (NOT 4.0x!)
    assert abs(l_large.item() - l_small.item()) < 0.05


def test_heatmap_edge_cases_and_validity_masks() -> None:
    loss_fn = OHEStructuralLoss()
    logits = torch.full((2, 1, 64, 64), -2.19, requires_grad=True)

    # 1. No positive targets
    t_empty = torch.zeros((2, 64, 64), dtype=torch.float32)
    l_empty = loss_fn._heatmap_focal_loss(logits, t_empty)
    assert torch.isfinite(l_empty) and l_empty.item() > 0.0 and l_empty.item() < 0.05

    # 2. Multiple positive targets
    t_multi = torch.zeros((2, 64, 64), dtype=torch.float32)
    t_multi[:, 10, 10] = 1.0
    t_multi[:, 40, 40] = 1.0
    l_multi = loss_fn._heatmap_focal_loss(logits, t_multi)
    assert torch.isfinite(l_multi) and l_multi.item() > 1.0

    # 3. Validity mask = False -> exact 0.0 loss and 0.0 gradient
    l_masked = loss_fn._heatmap_focal_loss(logits, t_multi, valid_mask=torch.tensor([False, False]))
    assert l_masked.item() == 0.0
    l_masked.backward()
    assert logits.grad.abs().max().item() == 0.0


def test_forward_backward_ignore_index_and_checkpoint(tmp_path: Path) -> None:
    model = OHEStructuralModel(pretrained=False)
    loss_fn = OHEStructuralLoss(ignore_index=255)
    batch = _make_synthetic_batch(bsz=2, panto_valid=False, cp_valid=False)
    batch["seg_mask"][0, 0:20, 0:20] = 255

    preds = model(batch["image"])
    total, breakdown = loss_fn(preds, batch)
    assert breakdown["raw_contact_point"] == 0.0
    assert torch.isfinite(total)

    model.zero_grad()
    total.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    ckpt_path = tmp_path / "ohe_structural_test.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    reloaded = OHEStructuralModel(pretrained=False)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reloaded.load_state_dict(loaded["model_state_dict"], strict=True)
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), reloaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
