"""
test_phase3_pipeline.py
-----------------------
Unit tests for Phase 3 training & evaluation pipeline:
  1. Strict offline pretrained EfficientNet-B0 loading (and RuntimeError on uncached backbone).
  2. Baseline mode (Head B disabled): Head B frozen, Head B losses == 0.0, Head B weights unchanged.
  3. Full Multi-Task mode (Head B enabled): Head B trainable, Head B losses > 0.0, Head B weights updated.
  4. Evaluation helpers (2-px centerline PRF, 5/10-px point matching).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from backbone_fpn import MobileNetV3LargeFPN
from evaluate_structural import compute_centerline_2px_prf, extract_peaks, match_points_pr
from losses import OHEStructuralLoss
from train_structural import build_model_and_optimizer


def _dummy_batch(bsz: int = 2):
    h, w = 480, 640
    seg = torch.zeros((bsz, h, w), dtype=torch.long)
    seg[:, 100:115, 100:300] = 6
    skel = torch.zeros((bsz, h, w), dtype=torch.float32)
    skel[:, 110, 50:350] = 1.0
    undir = torch.zeros((bsz, 2, h, w), dtype=torch.float32)
    undir[:, 0, 110, 50:350] = 1.0
    tdir = undir.clone()
    cp_hm = torch.zeros((bsz, h, w), dtype=torch.float32)
    cp_hm[:, 110, 200] = 1.0
    ep_hm = torch.zeros((bsz, h, w), dtype=torch.float32)
    ep_hm[:, 110, 50] = 1.0

    return {
        "image": torch.randn((bsz, 3, h, w), dtype=torch.float32),
        "seg_mask": seg,
        "pantograph_valid": torch.tensor([False, True][:bsz], dtype=torch.bool),
        "contact_point_valid": torch.tensor([True, True][:bsz], dtype=torch.bool),
        "wire_skeleton": skel,
        "wire_centerline": skel.clone(),
        "orientation_undirected": undir,
        "tangent_directed": tdir,
        "endpoint_interior_heatmap": ep_hm,
        "endpoint_frame_exit_mask": torch.zeros((bsz, h, w), dtype=torch.float32),
        "continuity_affinity": torch.zeros((bsz, 8, 120, 160), dtype=torch.float32),
        "contact_point_heatmap": cp_hm,
    }


def test_offline_efficientnet_loads_and_uncached_raises() -> None:
    enc = MobileNetV3LargeFPN(backbone_name="efficientnet_b0", pretrained=True, fpn_channels=128)
    out = enc(torch.randn(1, 3, 480, 640))
    assert out.shape == (1, 128, 120, 160)

    with pytest.raises(RuntimeError, match="NOT cached locally"):
        MobileNetV3LargeFPN(backbone_name="mobilenetv3_large_100", pretrained=True, fpn_channels=128)


def test_baseline_vs_full_head_b_isolation() -> None:
    batch = _dummy_batch(bsz=2)

    # 1. Baseline mode
    cfg_base = yaml.safe_load(open(PROJECT_ROOT / "configs/ohe_structural_baseline.yaml", encoding="utf-8"))
    model_b, opt_b, en_b = build_model_and_optimizer(cfg_base)
    assert en_b is False
    assert all(not p.requires_grad for p in model_b.head_b.parameters())

    loss_fn_b = OHEStructuralLoss(weights=cfg_base["loss_weights"], enable_head_b=False)
    b_w_before = model_b.head_b.centerline_conv[0].pointwise.weight.detach().clone()
    preds_b = model_b(batch["image"])
    loss_b, bd_b = loss_fn_b(preds_b, batch)
    assert bd_b["raw_centerline"] == 0.0
    assert bd_b["raw_affinity"] == 0.0
    opt_b.zero_grad()
    loss_b.backward()
    opt_b.step()
    assert torch.equal(b_w_before, model_b.head_b.centerline_conv[0].pointwise.weight.detach())

    # 2. Full Multi-Task mode
    cfg_full = yaml.safe_load(open(PROJECT_ROOT / "configs/ohe_structural_full.yaml", encoding="utf-8"))
    model_f, opt_f, en_f = build_model_and_optimizer(cfg_full)
    assert en_f is True
    assert all(p.requires_grad for p in model_f.head_b.parameters())

    loss_fn_f = OHEStructuralLoss(weights=cfg_full["loss_weights"], enable_head_b=True)
    f_w_before = model_f.head_b.centerline_conv[0].pointwise.weight.detach().clone()
    preds_f = model_f(batch["image"])
    loss_f, bd_f = loss_fn_f(preds_f, batch)
    assert bd_f["raw_centerline"] > 0.0
    opt_f.zero_grad()
    loss_f.backward()
    opt_f.step()
    assert not torch.equal(f_w_before, model_f.head_b.centerline_conv[0].pointwise.weight.detach())


def test_eval_metrics_helpers() -> None:
    gt = np.zeros((50, 50), dtype=bool)
    gt[25, 10:40] = True
    pred = np.zeros((50, 50), dtype=bool)
    pred[26, 10:40] = True  # 1-px shift -> within 2-px tolerance!
    tp_p, np_p, tp_r, ng_t = compute_centerline_2px_prf(pred, gt)
    assert tp_p == np_p and tp_r == ng_t

    hm = np.zeros((50, 50), dtype=np.float32)
    hm[20, 30] = 0.9
    peaks = extract_peaks(hm, threshold=0.3, min_dist=3)
    tp, fp, fn = match_points_pr(peaks, [(32, 20)], tol_px=5.0)
    assert (tp, fp, fn) == (1, 0, 0)
