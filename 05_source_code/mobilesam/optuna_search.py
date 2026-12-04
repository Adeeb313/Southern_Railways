"""
optuna_search.py
----------------
Optuna-based hyperparameter optimization runner for MobileSAM fine-tuning (Iteration 2).
Features:
  - Graceful conditional import: clear diagnostic if optuna is not installed.
  - Staged, computationally conservative search space tailored for 4-core CPU.
  - TPESampler with fixed seed (42) for reproducibility.
  - MedianPruner for early termination of underperforming trials after Epoch 1.
  - Full MLflow tracking under 'OHE_MobileSAM_FineTuning' with distinct trial run names.
  - Summary CSV and best-trial configuration export.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

# Check for Optuna dependency
try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    optuna = None
    MedianPruner = None
    TPESampler = None
    OPTUNA_AVAILABLE = False

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from dataset import MobileSAMDataset, mobilesam_collate_fn
from loss import CompositeMobileSAMLoss
from metrics import SegmentationMetricsAccumulator
from mlflow_utils import (
    log_artifact_file,
    log_metrics_dict,
    log_nested_dict_params,
    mlflow_run_context,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_optuna")


def run_single_trial(
    trial: Any,
    base_cfg: Dict[str, Any],
    trial_num: int,
    stage: str = "stage1_optimizer",
) -> float:
    """
    Executes a single Optuna trial over a bounded epoch budget (default: 3 epochs).
    Reports validation Mean IoU after each epoch to enable MedianPruner.
    """
    cfg = copy.deepcopy(base_cfg)

    # 1. Sample Hyperparameters based on Stage
    if stage == "stage1_optimizer":
        optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])
        learning_rate = trial.suggest_float("learning_rate", 3e-5, 3e-4, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        cfg["training"]["optimizer"] = optimizer_name
        cfg["training"]["learning_rate"] = learning_rate
        cfg["training"]["weight_decay"] = weight_decay
        # Fixed baseline loss for Stage 1
        cfg["loss"]["type"] = "bce_dice_iou"
        cfg["loss"]["bce_weight"] = 1.0
        cfg["loss"]["dice_weight"] = 1.0
        cfg["loss"]["iou_weight"] = 0.2

    elif stage == "stage2_loss":
        # Keep best optimizer from Stage 1 or config, search loss weights
        focal_weight = trial.suggest_float("focal_weight", 0.5, 2.0)
        focal_gamma = trial.suggest_categorical("focal_gamma", [1.5, 2.0])
        dice_weight = trial.suggest_float("dice_weight", 0.5, 2.0)
        boundary_weight = trial.suggest_float("boundary_weight", 0.1, 0.75)

        cfg["loss"]["type"] = "focal_dice_boundary_iou"
        cfg["loss"]["bce_weight"] = 0.0
        cfg["loss"]["focal_weight"] = focal_weight
        cfg["loss"]["focal_gamma"] = focal_gamma
        cfg["loss"]["dice_weight"] = dice_weight
        cfg["loss"]["boundary_weight"] = boundary_weight
        cfg["loss"]["iou_weight"] = 0.2

    # Restrict trial epochs to manage CPU computation budget
    max_epochs = cfg.get("optuna", {}).get("max_epochs_per_trial", 3)
    cfg["training"]["epochs"] = max_epochs
    cfg["training"]["batch_size"] = 2  # Hardware safe

    run_name = f"iter2_optuna_trial_{trial_num:03d}_{cfg['training'].get('optimizer', 'opt')}"
    logger.info(f"--- Starting Optuna Trial {trial_num} [{run_name}] ---")

    device = torch.device("cpu")
    model_type = cfg["model"]["architecture"]
    ckpt_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]

    # Load Model (Frozen TinyViT Encoder)
    model = sam_model_registry[model_type](checkpoint=str(ckpt_path))
    model.to(device=device)

    for p in model.image_encoder.parameters():
        p.requires_grad = False
    for p in model.prompt_encoder.parameters():
        p.requires_grad = True
    for p in model.mask_decoder.parameters():
        p.requires_grad = True

    lr_decoder = cfg["training"]["learning_rate"]
    trainable_params = [
        {"params": model.mask_decoder.parameters(), "lr": lr_decoder},
        {"params": model.prompt_encoder.parameters(), "lr": lr_decoder * 0.2},
    ]

    opt_choice = str(cfg["training"]["optimizer"]).upper()
    wd = cfg["training"]["weight_decay"]
    if opt_choice == "ADAM":
        optimizer = torch.optim.Adam(trainable_params, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(trainable_params, weight_decay=wd)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    loss_cfg = cfg["loss"]
    loss_fn = CompositeMobileSAMLoss(
        loss_type=loss_cfg.get("type", "focal_dice_boundary_iou"),
        bce_weight=loss_cfg.get("bce_weight", 0.0),
        focal_weight=loss_cfg.get("focal_weight", 1.0),
        focal_gamma=loss_cfg.get("focal_gamma", 2.0),
        dice_weight=loss_cfg.get("dice_weight", 1.0),
        boundary_weight=loss_cfg.get("boundary_weight", 0.25),
        iou_weight=loss_cfg.get("iou_weight", 0.2),
    )

    prompt_mode = cfg.get("prompts", {}).get("mode", "box").lower()
    cache_dir = PROJECT_ROOT / cfg["caching"]["cache_dir"]

    train_dataset = MobileSAMDataset(
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["train_coco"],
        project_root=PROJECT_ROOT,
        split="train",
        cache_dir=cache_dir,
        is_train=True,
        box_jitter_ratio=0.05,
        max_prompts_per_image=16,
        prompt_mode=prompt_mode,
    )
    val_dataset = MobileSAMDataset(
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["val_coco"],
        project_root=PROJECT_ROOT,
        split="val",
        cache_dir=cache_dir,
        is_train=False,
        prompt_mode=prompt_mode,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=mobilesam_collate_fn, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1, shuffle=False, collate_fn=mobilesam_collate_fn, num_workers=0
    )

    grad_accum_steps = cfg["training"].get("gradient_accumulation_steps", 2)
    grad_clip = cfg["training"].get("grad_clip_norm", 1.0)

    best_trial_iou = 0.0

    with mlflow_run_context(
        run_name=run_name,
        tracking_uri=cfg["experiment"]["tracking_uri"],
        experiment_name=cfg["experiment"]["name"],
        tags={"optuna.trial_num": str(trial_num), "optuna.stage": stage, "iteration": "2"},
    ) as active_run:
        log_nested_dict_params(cfg)

        for epoch in range(1, max_epochs + 1):
            epoch_t0 = time.perf_counter()
            model.train()
            model.image_encoder.eval()

            train_losses = []
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, 1):
                batch_loss = torch.tensor(0.0, device=device)
                for item in batch:
                    n_prompts = len(item["boxes"])
                    if n_prompts == 0:
                        continue

                    boxes = item["boxes"].to(device)
                    target_masks = item["masks"].to(device)
                    image_embedding = item["image_embedding"].to(device)
                    if image_embedding.dim() == 3:
                        image_embedding = image_embedding.unsqueeze(0)

                    if prompt_mode == "box_point" and "points" in item and item["points"] is not None:
                        pts = (item["points"].to(device), item["point_labels"].to(device))
                        sparse_emb, dense_emb = model.prompt_encoder(points=pts, boxes=boxes, masks=None)
                    else:
                        sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=boxes, masks=None)

                    low_res_masks, iou_preds = model.mask_decoder(
                        image_embeddings=image_embedding,
                        image_pe=model.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_emb,
                        dense_prompt_embeddings=dense_emb,
                        multimask_output=False,
                    )

                    pred_logits = model.postprocess_masks(
                        low_res_masks, input_size=(768, 1024), original_size=(480, 640)
                    ).squeeze(1)

                    loss, _ = loss_fn(pred_logits, target_masks, iou_preds)
                    batch_loss = batch_loss + (loss / len(batch))

                loss_scaled = batch_loss / grad_accum_steps
                loss_scaled.backward()
                train_losses.append(float(batch_loss.item()))

                if step % grad_accum_steps == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()

            scheduler.step()
            mean_train_loss = float(np.mean(train_losses)) if train_losses else 0.0

            # Validation pass
            model.eval()
            accumulator = SegmentationMetricsAccumulator()
            with torch.no_grad():
                for batch in val_loader:
                    for item in batch:
                        n_prompts = len(item["boxes"])
                        if n_prompts == 0:
                            continue
                        boxes = item["boxes"].to(device)
                        target_masks = item["masks"].cpu().numpy()
                        meta = item["metadata"]
                        image_embedding = item["image_embedding"].to(device)
                        if image_embedding.dim() == 3:
                            image_embedding = image_embedding.unsqueeze(0)

                        if prompt_mode == "box_point" and "points" in item and item["points"] is not None:
                            pts = (item["points"].to(device), item["point_labels"].to(device))
                            sparse_emb, dense_emb = model.prompt_encoder(points=pts, boxes=boxes, masks=None)
                        else:
                            sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=boxes, masks=None)

                        low_res_masks, _ = model.mask_decoder(
                            image_embeddings=image_embedding,
                            image_pe=model.prompt_encoder.get_dense_pe(),
                            sparse_prompt_embeddings=sparse_emb,
                            dense_prompt_embeddings=dense_emb,
                            multimask_output=False,
                        )

                        pred_logits = model.postprocess_masks(
                            low_res_masks, input_size=(768, 1024), original_size=(480, 640)
                        ).squeeze(1)
                        pred_binary = (pred_logits > model.mask_threshold).cpu().numpy()

                        for i in range(n_prompts):
                            accumulator.update(
                                pred_mask=pred_binary[i],
                                gt_mask=target_masks[i],
                                class_name=meta[i]["class_name"],
                                scenario=meta[i]["scenario"],
                            )

            summary = accumulator.get_summary()
            val_iou = summary["overall"]["mean_iou"]
            val_dice = summary["overall"]["mean_dice"]
            best_trial_iou = max(best_trial_iou, val_iou)

            epoch_dur = time.perf_counter() - epoch_t0
            logger.info(
                f"Trial {trial_num} Epoch [{epoch}/{max_epochs}] ({epoch_dur:.1f}s) | "
                f"Train Loss: {mean_train_loss:.4f} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}"
            )

            log_metrics_dict(
                {
                    "train_loss": mean_train_loss,
                    "val_iou": val_iou,
                    "val_dice": val_dice,
                    "epoch_time_seconds": epoch_dur,
                },
                step=epoch,
            )

            # Report intermediate metric to Optuna for pruning
            trial.report(val_iou, step=epoch)

            # Handle pruning after Epoch 1
            if trial.should_prune():
                logger.warning(f"Trial {trial_num} pruned by MedianPruner at epoch {epoch} (Val IoU: {val_iou:.4f}).")
                raise optuna.TrialPruned()

    return best_trial_iou


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter optimization for MobileSAM Iteration 2")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training_iter2.yaml")
    parser.add_argument("--n-trials", type=int, default=4, help="Number of trials to run (default: 4)")
    parser.add_argument("--stage", type=str, choices=["stage1_optimizer", "stage2_loss"], default="stage1_optimizer")
    args = parser.parse_args()

    if not OPTUNA_AVAILABLE:
        logger.error(
            "Optuna is not installed in the active Conda environment.\n"
            "To enable automated hyperparameter optimization, run:\n"
            "    pip install optuna\n"
            "Manual optimizer comparisons and loss evaluations can be run directly via train_mobilesam.py."
        )
        sys.exit(1)

    cfg_path = PROJECT_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = PROJECT_ROOT / cfg["evaluation"]["output_dir"] / "optuna"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_trials = args.n_trials or cfg.get("optuna", {}).get("n_trials", 4)
    seed = cfg.get("optuna", {}).get("seed", 42)

    logger.info("==================================================================")
    logger.info(f"STARTING MOBILESAM ITERATION 2 OPTUNA SEARCH [{args.stage.upper()}]")
    logger.info(f"Budget: {n_trials} trials | Seed: {seed} | Output Dir: {out_dir}")
    logger.info("==================================================================")

    sampler = TPESampler(seed=seed)
    pruner = MedianPruner(
        n_startup_trials=cfg.get("optuna", {}).get("pruner_startup_trials", 2),
        n_warmup_steps=cfg.get("optuna", {}).get("pruner_warmup_steps", 1),
        interval_steps=1,
    )

    study = optuna.create_study(
        study_name=f"{cfg.get('optuna', {}).get('study_name', 'mobilesam_optuna')}_{args.stage}",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    trial_counter = 1

    def objective(trial: Any) -> float:
        nonlocal trial_counter
        t_num = trial_counter
        trial_counter += 1
        return run_single_trial(trial, cfg, t_num, stage=args.stage)

    try:
        study.optimize(objective, n_trials=n_trials)
    except KeyboardInterrupt:
        logger.warning("Optuna study interrupted by user. Preserving completed trials...")

    logger.info("==================================================================")
    logger.info("OPTUNA STUDY COMPLETE")
    logger.info(f"Best Trial Value (Val IoU): {study.best_value:.4f}")
    logger.info(f"Best Parameters: {study.best_params}")
    logger.info("==================================================================")

    # Save best parameters to YAML
    best_config_path = out_dir / f"best_params_{args.stage}.yaml"
    with open(best_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "best_value_val_iou": float(study.best_value),
                "best_params": study.best_params,
                "completed_trials": len(study.trials),
            },
            f,
        )
    logger.info(f"Saved best configuration to: {best_config_path}")

    # Export trials dataframe to CSV
    trials_df = study.trials_dataframe()
    trials_csv = out_dir / f"trials_summary_{args.stage}.csv"
    trials_df.to_csv(trials_csv, index=False)
    logger.info(f"Saved trials summary CSV: {trials_csv}")


if __name__ == "__main__":
    main()
