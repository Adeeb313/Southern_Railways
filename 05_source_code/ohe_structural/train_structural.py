"""
train_structural.py
-------------------
Training pipeline for the independent OHE Structural Understanding Model.
Supports:
  - Offline pretrained `efficientnet_b0` backbone + FPN + Heads A, B, C.
  - Experiment A (Baseline: Head A + Head C; Head B frozen and losses disabled).
  - Experiment B (Full Multi-Task: Heads A + B + C all active).
  - Differential learning rates (backbone_lr vs heads_lr).
  - Epoch-level checkpointing, full resumability (--resume), and MLflow tracking
    under isolated experiment `OHE_Structural_Understanding`.
  - Controlled `--smoke-test` mode (1 train batch + 1 val batch + save/reload check).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psutil
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))
if str(MOBILESAM_SRC) not in sys.path:
    sys.path.append(str(MOBILESAM_SRC))

from dataset import OHEStructuralDataset
from heads import OHEStructuralModel
from losses import OHEStructuralLoss
from mlflow_utils import (
    log_artifact_file,
    log_metrics_dict,
    log_nested_dict_params,
    log_reproducibility_metadata,
    mlflow_run_context,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ohe_structural_train")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rng_states() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }


def set_rng_states(states: Dict[str, Any]) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"])


def build_model_and_optimizer(cfg: Dict[str, Any]) -> tuple[OHEStructuralModel, torch.optim.Optimizer, bool]:
    enable_head_b = bool(cfg["model"]["heads"]["head_b_wire_continuity"])
    model = OHEStructuralModel(
        backbone_name=cfg["model"]["backbone"],
        pretrained=bool(cfg["model"]["pretrained"]),
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=int(cfg["classes"]["num_classes"]),
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
        pantograph_body_id=int(cfg["classes"]["pantograph_class_id"]),
    )

    # In Baseline mode, freeze Head B and exclude it from optimizer updates
    if not enable_head_b:
        for p in model.head_b.parameters():
            p.requires_grad = False

    backbone_lr = float(cfg["training"]["backbone_lr"])
    heads_lr = float(cfg["training"]["heads_lr"])
    wd = float(cfg["training"]["weight_decay"])

    backbone_params = [p for p in model.encoder.backbone.parameters() if p.requires_grad]
    fpn_and_head_params = (
        list(model.encoder.laterals.parameters())
        + list(model.encoder.smooth.parameters())
        + list(model.head_a.parameters())
        + list(model.head_c.parameters())
        + (list(model.head_b.parameters()) if enable_head_b else [])
    )
    fpn_and_head_params = [p for p in fpn_and_head_params if p.requires_grad]

    param_groups = [
        {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
        {"params": fpn_and_head_params, "lr": heads_lr, "name": "fpn_and_heads"},
    ]

    opt_name = str(cfg["training"].get("optimizer", "AdamW")).upper()
    if opt_name == "ADAM":
        optimizer = torch.optim.Adam(param_groups, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)

    return model, optimizer, enable_head_b


def compute_quick_val_metrics(preds: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Computes fast batch validation IoU (verified classes 1..15) and contact-point L2 error."""
    seg_pred = preds["seg_logits"].argmax(dim=1).cpu().numpy()
    seg_gt = batch["seg_mask"].cpu().numpy()
    ious = []
    for c in range(1, 16):
        gt_c = seg_gt == c
        if not np.any(gt_c):
            continue
        p_c = seg_pred == c
        inter = np.logical_and(p_c, gt_c).sum()
        union = np.logical_or(p_c, gt_c).sum()
        ious.append(float(inter / max(1, union)))

    cp_errs = []
    cp_prob = torch.sigmoid(preds["contact_point_logits"].squeeze(1)).cpu().numpy()
    cp_gt = batch["contact_point_heatmap"].cpu().numpy()
    cp_valid = batch["contact_point_valid"].cpu().numpy()
    for b in range(len(cp_valid)):
        if not cp_valid[b] or cp_gt[b].max() < 0.5:
            continue
        gy, gx = np.unravel_index(np.argmax(cp_gt[b]), cp_gt[b].shape)
        py, px = np.unravel_index(np.argmax(cp_prob[b]), cp_prob[b].shape)
        cp_errs.append(float(np.hypot(px - gx, py - gy)))

    return {
        "mean_iou_15": float(np.mean(ious)) if ious else 0.0,
        "cp_mean_err_px": float(np.mean(cp_errs)) if cp_errs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OHE Structural Understanding Model.")
    parser.add_argument("--config", type=str, default="configs/ohe_structural_full.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 train + 1 val batch and verify checkpointing.")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    set_seed(int(cfg["training"]["random_seed"]))
    torch.set_num_threads(int(cfg["training"]["cpu_threads"]))

    save_dir = PROJECT_ROOT / cfg["training"]["save_dir"]
    out_dir = PROJECT_ROOT / cfg["outputs"]["output_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration snapshot
    with open(out_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    model, optimizer, enable_head_b = build_model_and_optimizer(cfg)
    epochs = int(cfg["training"]["epochs"])
    min_lr = float(cfg["training"]["min_lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)

    loss_fn = OHEStructuralLoss(
        weights=cfg["loss_weights"],
        ignore_index=int(cfg["dataset"]["ignore_index"]),
        pantograph_class_id=int(cfg["classes"]["pantograph_class_id"]),
        enable_head_b=enable_head_b,
    )

    train_ds = OHEStructuralDataset(
        split="train",
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["train_coco"],
        targets_dir=PROJECT_ROOT / cfg["dataset"]["targets_dir"],
    )
    val_ds = OHEStructuralDataset(
        split="val",
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["val_coco"],
        targets_dir=PROJECT_ROOT / cfg["dataset"]["targets_dir"],
    )

    batch_size = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Smoke-test mode: 1 train batch + 1 val batch + save/reload check (no MLflow clutter)
    if args.smoke_test:
        logger.info(f"=== SMOKE TEST MODE (Head B enabled={enable_head_b}) ===")
        proc = psutil.Process(os.getpid())
        batch = next(iter(train_loader))
        model.train()
        w_before = model.head_a.conv_out.weight.detach().clone()
        b_before = model.head_b.centerline_conv[0].pointwise.weight.detach().clone()

        t0 = time.perf_counter()
        preds = model(batch["image"])
        loss, breakdown = loss_fn(preds, batch)
        for k, v in breakdown.items():
            if not np.isfinite(v):
                raise RuntimeError(f"Non-finite loss component {k}={v}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float(cfg["training"]["grad_clip_norm"])
        )
        optimizer.step()
        t_train_batch = time.perf_counter() - t0

        head_a_changed = not torch.equal(w_before, model.head_a.conv_out.weight.detach())
        head_b_changed = not torch.equal(b_before, model.head_b.centerline_conv[0].pointwise.weight.detach())
        if not head_a_changed:
            raise RuntimeError("Head A weights did not update in smoke test!")
        if not enable_head_b and head_b_changed:
            raise RuntimeError("Head B weights updated in Baseline mode!")
        if enable_head_b and not head_b_changed:
            raise RuntimeError("Head B weights did not update in Full Multi-Task mode!")

        model.eval()
        val_batch = next(iter(val_loader))
        with torch.no_grad():
            v_preds = model(val_batch["image"])
            _, v_breakdown = loss_fn(v_preds, val_batch)
            v_metrics = compute_quick_val_metrics(v_preds, val_batch)

        smoke_ckpt = save_dir / "smoke_test_ckpt.pth"
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, smoke_ckpt)
        reloaded = torch.load(smoke_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(reloaded["model_state_dict"], strict=True)
        smoke_ckpt.unlink()

        peak_ram_mb = proc.memory_info().rss / (1024 * 1024)
        logger.info(
            f"SMOKE TEST PASSED | Batch time: {t_train_batch:.2f}s | Peak RAM: {peak_ram_mb:.1f} MB | "
            f"HeadA updated: {head_a_changed} | HeadB updated: {head_b_changed} | "
            f"Train total loss: {breakdown['loss_total']:.4f} | Val loss: {v_breakdown['loss_total']:.4f} | "
            f"Val quick IoU15: {v_metrics['mean_iou_15']:.4f}"
        )
        return

    # Resume handling
    start_epoch = 1
    best_val_iou = -1.0
    mlflow_run_id = None
    history: List[Dict[str, Any]] = []
    history_path = out_dir / "training_history.json"

    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.is_absolute():
            ckpt_path = PROJECT_ROOT / ckpt_path
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "rng_state" in ckpt:
            set_rng_states(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_iou = float(ckpt.get("best_val_iou", -1.0))
        mlflow_run_id = ckpt.get("mlflow_run_id")
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = [h for h in json.load(f) if h.get("epoch", 0) < start_epoch]
        logger.info(f"Resumed from epoch {start_epoch - 1} (best_val_iou={best_val_iou:.4f}).")

    run_name = cfg["experiment"]["run_name"]
    grad_clip = float(cfg["training"]["grad_clip_norm"])

    with mlflow_run_context(
        run_name=run_name,
        tracking_uri=cfg["experiment"]["tracking_uri"],
        experiment_name=cfg["experiment"]["name"],
        tags={
            "model_family": "ohe_structural",
            "model_architecture": str(cfg["model"]["backbone"]),
            "training_iteration": str(cfg["pipeline"]["version"]),
            "dataset_split": "train+val",
            "head_b_enabled": str(enable_head_b),
        },
        run_id=mlflow_run_id,
    ) as active_run:
        log_reproducibility_metadata(
            config_path=args.config,
            dataset_paths={
                "train_coco": PROJECT_ROOT / cfg["dataset"]["train_coco"],
                "val_coco": PROJECT_ROOT / cfg["dataset"]["val_coco"],
            },
            dvc_lock_path="dvc.lock",
        )
        if not args.resume:
            log_nested_dict_params(cfg)

        for epoch in range(start_epoch, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            train_losses: List[float] = []

            for step, batch in enumerate(train_loader, 1):
                preds = model(batch["image"])
                loss, breakdown = loss_fn(preds, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step}: {breakdown}")

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
                optimizer.step()
                train_losses.append(breakdown["loss_total"])

                if step % 25 == 0 or step == len(train_loader):
                    logger.info(f"Epoch [{epoch}/{epochs}] Step [{step}/{len(train_loader)}] - Loss: {breakdown['loss_total']:.4f}")

            scheduler.step()

            # Validation pass
            model.eval()
            val_losses: List[float] = []
            val_ious: List[float] = []
            val_cp_errs: List[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    preds = model(batch["image"])
                    _, v_bd = loss_fn(preds, batch)
                    qm = compute_quick_val_metrics(preds, batch)
                    val_losses.append(v_bd["loss_total"])
                    val_ious.append(qm["mean_iou_15"])
                    if qm["cp_mean_err_px"] > 0:
                        val_cp_errs.append(qm["cp_mean_err_px"])

            ep_time = time.perf_counter() - t_ep
            mean_tr_loss = float(np.mean(train_losses))
            mean_val_loss = float(np.mean(val_losses))
            mean_val_iou = float(np.mean(val_ious))
            mean_val_cp_err = float(np.mean(val_cp_errs)) if val_cp_errs else 0.0

            rec = {
                "epoch": epoch,
                "train_loss": round(mean_tr_loss, 4),
                "val_loss": round(mean_val_loss, 4),
                "val_mean_iou_15": round(mean_val_iou, 4),
                "val_cp_mean_err_px": round(mean_val_cp_err, 2),
                "epoch_time_s": round(ep_time, 1),
            }
            history.append(rec)
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            log_metrics_dict(
                {
                    "train_loss": mean_tr_loss,
                    "val_loss": mean_val_loss,
                    "val_mean_iou_15": mean_val_iou,
                    "val_cp_mean_err_px": mean_val_cp_err,
                },
                step=epoch,
            )
            logger.info(
                f"Epoch [{epoch}/{epochs}] ({ep_time:.1f}s) | Train Loss: {mean_tr_loss:.4f} | "
                f"Val Loss: {mean_val_loss:.4f} | Val IoU15: {mean_val_iou:.4f} | CP Err: {mean_val_cp_err:.2f}px"
            )

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": get_rng_states(),
                "best_val_iou": max(best_val_iou, mean_val_iou),
                "config": cfg,
                "mlflow_run_id": active_run.info.run_id,
            }
            torch.save(ckpt_payload, save_dir / "last_checkpoint.pth")

            if mean_val_iou > best_val_iou:
                best_val_iou = mean_val_iou
                torch.save(ckpt_payload, save_dir / "best_checkpoint.pth")
                logger.info(f"Updated best checkpoint (val_mean_iou_15={best_val_iou:.4f}).")

        log_artifact_file(history_path)
        log_artifact_file(out_dir / "config_snapshot.yaml")


if __name__ == "__main__":
    main()
