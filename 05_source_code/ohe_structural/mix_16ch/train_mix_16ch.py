"""Phase 6: Training entrypoint for OHE Structural Understanding — Mix Iteration (16-class)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
for p in (str(MIX_SRC), str(OHE_SRC), str(MOBILESAM_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from losses_16ch import OHEStructuralLoss16  # noqa: E402
from mlflow_utils import log_artifact_file, log_metrics_dict, log_nested_dict_params, mlflow_run_context  # noqa: E402
from model_16ch import OHEStructuralModel16, initialize_from_17ch_checkpoint  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("ohe_mix_16ch_train")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 16-channel OHE Structural Mix Model.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["training"]["cpu_threads"]))
    set_seed(int(cfg["training"]["random_seed"]))

    ds_root = PROJECT_ROOT / cfg["dataset"]["root_dir"]
    save_dir = PROJECT_ROOT / cfg["training"]["save_dir"]
    out_dir = PROJECT_ROOT / cfg["outputs"]["output_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = OHEStructuralMixDataset("train", dataset_root=ds_root)
    val_ds = OHEStructuralMixDataset("val", dataset_root=ds_root)
    bsz = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bsz, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bsz, shuffle=False, num_workers=0)

    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=bool(cfg["model"]["pretrained"]),
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=int(cfg["classes"]["num_classes"]),
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
    )
    init_ckpt = PROJECT_ROOT / cfg["model"]["init_from_checkpoint"]
    init_report = initialize_from_17ch_checkpoint(model, init_ckpt)
    (out_dir / "checkpoint_initialization_report.json").write_text(json.dumps(init_report, indent=2), encoding="utf-8")

    criterion = OHEStructuralLoss16(
        weights=cfg["loss_weights"],
        ignore_index=int(cfg["dataset"]["ignore_index"]),
        enable_head_b=bool(cfg["model"]["heads"]["head_b_wire_continuity"]),
    )

    backbone_params = list(model.encoder.backbone.parameters())
    head_params = (
        list(model.encoder.laterals.parameters())
        + list(model.encoder.smooth.parameters())
        + list(model.head_a.parameters())
        + list(model.head_b.parameters())
        + list(model.head_c.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["training"]["backbone_lr"])},
            {"params": head_params, "lr": float(cfg["training"]["heads_lr"])},
        ],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = 1 if args.smoke_test else int(args.epochs or cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(cfg["training"]["min_lr"])
    )

    best_val_loss = float("inf")
    with mlflow_run_context(
        experiment_name=cfg["experiment"]["name"],
        run_name=cfg["experiment"]["run_name"] + ("_smoke" if args.smoke_test else ""),
        tracking_uri=str(PROJECT_ROOT / cfg["experiment"]["tracking_uri"]),
    ):
        log_nested_dict_params(cfg)
        log_artifact_file(str(out_dir / "checkpoint_initialization_report.json"))

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tr_losses = []
            for b_idx, batch in enumerate(train_loader):
                optimizer.zero_grad()
                out = model(batch["image"])
                loss, _ = criterion(out, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                optimizer.step()
                tr_losses.append(float(loss.item()))
                if args.smoke_test and b_idx >= 0:
                    break

            model.eval()
            va_losses = []
            with torch.no_grad():
                for b_idx, batch in enumerate(val_loader):
                    out = model(batch["image"])
                    v_loss, _ = criterion(out, batch)
                    va_losses.append(float(v_loss.item()))
                    if args.smoke_test and b_idx >= 0:
                        break

            scheduler.step()
            tr_m = float(np.mean(tr_losses))
            va_m = float(np.mean(va_losses))
            log_metrics_dict({"train_loss": tr_m, "val_loss": va_m}, step=epoch)
            logger.info(f"Epoch {epoch}/{epochs} | train_loss={tr_m:.4f} | val_loss={va_m:.4f} | {time.perf_counter()-t0:.1f}s")

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": va_m,
                "num_classes": 16,
                "config": cfg,
            }
            torch.save(ckpt_payload, save_dir / "last_checkpoint.pth")
            if va_m < best_val_loss:
                best_val_loss = va_m
                torch.save(ckpt_payload, save_dir / "best_checkpoint.pth")


if __name__ == "__main__":
    main()
