"""
train_mobilesam.py
------------------
Stage 4: Trains MobileSAM (Prompt Encoder + Mask Decoder) on the Southern Railway OHE dataset.
Supports Experiment A (Frozen TinyViT image encoder with cached FP16 embeddings)
and Experiment B (Partial encoder fine-tuning).
Tracks all parameters, losses, metrics, and checkpoints via MLflow.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from dataset import MobileSAMDataset, mobilesam_collate_fn
from loss import CompositeMobileSAMLoss
from metrics import SegmentationMetricsAccumulator
from mlflow_utils import (
    find_latest_experiment_run,
    log_artifact_file,
    log_metrics_dict,
    log_nested_dict_params,
    mlflow_run_context,
    log_reproducibility_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileSAM on OHE dataset.")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pth file to resume training from.")
    parser.add_argument("--experiment-mode", type=str, choices=["frozen_encoder", "partial_encoder"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", type=str, choices=["Adam", "AdamW", "adam", "adamw"], default=None)
    parser.add_argument("--prompt-mode", type=str, choices=["box", "box_point"], default=None)
    parser.add_argument("--loss-type", type=str, default=None)
    parser.add_argument("--best-checkpoint-name", type=str, default=None, help="Custom filename for best checkpoint.")
    parser.add_argument("--last-checkpoint-name", type=str, default=None, help="Custom filename for last checkpoint.")
    parser.add_argument("--run-name", type=str, default=None, help="Custom MLflow run name.")
    return parser.parse_args()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_states() -> Dict[str, Any]:
    """Captures Python, NumPy, and PyTorch CPU/CUDA RNG states."""
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: Dict[str, Any]) -> None:
    """Restores Python, NumPy, and PyTorch CPU/CUDA RNG states."""
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in states:
        torch.cuda.set_rng_state_all(states["torch_cuda"])


class SAMLoss(torch.nn.Module):
    """
    Combined Segmentation Loss:
      L = bce_weight * BCE + dice_weight * Dice + iou_weight * IoU_Prediction_MSE
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, iou_weight: float = 0.2):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.iou_weight = iou_weight

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_masks: torch.Tensor,
        pred_ious: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # 1. Binary Cross Entropy with Logits
        target_float = target_masks.float()
        bce_loss = F.binary_cross_entropy_with_logits(pred_logits, target_float)

        # 2. Dice Loss
        probs = torch.sigmoid(pred_logits)
        numerator = 2.0 * (probs * target_float).sum(dim=(-2, -1))
        denominator = probs.sum(dim=(-2, -1)) + target_float.sum(dim=(-2, -1)) + 1e-6
        dice_loss = (1.0 - (numerator / denominator)).mean()

        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss

        # 3. Optional IoU Prediction Loss
        iou_loss_val = 0.0
        if pred_ious is not None and self.iou_weight > 0.0:
            pred_binary = probs > 0.5
            inter = (pred_binary & target_masks).sum(dim=(-2, -1)).float()
            union = (pred_binary | target_masks).sum(dim=(-2, -1)).float() + 1e-6
            true_iou = inter / union
            iou_loss = F.mse_loss(pred_ious.squeeze(-1), true_iou.detach())
            total_loss = total_loss + self.iou_weight * iou_loss
            iou_loss_val = float(iou_loss.item())

        loss_dict = {
            "total_loss": float(total_loss.item()),
            "bce_loss": float(bce_loss.item()),
            "dice_loss": float(dice_loss.item()),
            "iou_loss": iou_loss_val,
        }
        return total_loss, loss_dict


def run_training() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Overrides
    if args.experiment_mode:
        cfg["training"]["experiment_mode"] = args.experiment_mode
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr
    if args.optimizer:
        cfg["training"]["optimizer"] = args.optimizer
    if args.prompt_mode:
        if "prompts" not in cfg:
            cfg["prompts"] = {}
        cfg["prompts"]["mode"] = args.prompt_mode
    if args.loss_type:
        if "loss" not in cfg:
            cfg["loss"] = {}
        cfg["loss"]["type"] = args.loss_type
    if args.best_checkpoint_name:
        cfg["training"]["best_checkpoint_name"] = args.best_checkpoint_name
    if args.last_checkpoint_name:
        cfg["training"]["last_checkpoint_name"] = args.last_checkpoint_name
    if args.run_name:
        if "experiment" not in cfg:
            cfg["experiment"] = {}
        cfg["experiment"]["run_name"] = args.run_name

    prompt_mode = cfg.get("prompts", {}).get("mode", "box").lower()
    exp_mode = cfg["training"]["experiment_mode"]
    seed = cfg["training"].get("random_seed", 42)
    set_seed(seed)

    cpu_threads = cfg["training"].get("cpu_threads", 4)
    torch.set_num_threads(cpu_threads)

    device = torch.device(cfg["model"].get("device", "cpu"))
    checkpoint_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    model_type = cfg["model"]["architecture"]
    save_dir = PROJECT_ROOT / cfg["training"]["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = PROJECT_ROOT / cfg["caching"]["cache_dir"] if exp_mode == "frozen_encoder" else None

    logger.info("==================================================================")
    logger.info(f"STARTING MOBILESAM FINE-TUNING [{exp_mode.upper()}]")
    logger.info(f"Target Device: CPU ({cpu_threads} threads) | Checkpoint: {checkpoint_path}")
    logger.info(f"Cache Mode: {'Disk FP16 Cached' if cache_dir else 'On-the-fly Image Encoding'}")
    logger.info(f"Prompt Mode: {prompt_mode.upper()} | Optimizer: {cfg['training'].get('optimizer', 'AdamW')}")
    logger.info("==================================================================")

    # 1. Load Model
    model = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    model.to(device=device)

    # 2. Configure Trainable Parameters
    trainable_params = []
    if exp_mode == "frozen_encoder":
        # Strictly freeze image encoder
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
        logger.info("Experiment A: TinyViT encoder frozen. Training Prompt Encoder & Mask Decoder.")
    else:
        # Experiment B: Unfreeze final TinyViT block
        for p in model.image_encoder.parameters():
            p.requires_grad = False
        # Unfreeze last layer of TinyViT if available
        if hasattr(model.image_encoder, "layers") and len(model.image_encoder.layers) > 0:
            for p in model.image_encoder.layers[-1].parameters():
                p.requires_grad = True

        for p in model.prompt_encoder.parameters():
            p.requires_grad = True
        for p in model.mask_decoder.parameters():
            p.requires_grad = True

        lr_decoder = cfg["training"]["learning_rate"]
        lr_encoder = cfg["training"].get("encoder_learning_rate", 1e-5)
        trainable_params = [
            {"params": model.mask_decoder.parameters(), "lr": lr_decoder},
            {"params": model.prompt_encoder.parameters(), "lr": lr_decoder * 0.2},
            {"params": [p for p in model.image_encoder.parameters() if p.requires_grad], "lr": lr_encoder},
        ]
        logger.info("Experiment B: Partial TinyViT encoder fine-tuning enabled.")

    # Optimizer selection: Adam vs AdamW
    opt_choice = str(cfg["training"].get("optimizer", "AdamW")).upper()
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    if opt_choice == "ADAM":
        optimizer = torch.optim.Adam(
            trainable_params,
            weight_decay=weight_decay,
        )
        logger.info(f"Optimizer: Adam (lr_decoder={lr_decoder}, weight_decay={weight_decay})")
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            weight_decay=weight_decay,
        )
        logger.info(f"Optimizer: AdamW (lr_decoder={lr_decoder}, weight_decay={weight_decay})")

    epochs = cfg["training"]["epochs"]
    min_lr = cfg["training"].get("min_lr", 1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)

    # Loss selection
    loss_cfg = cfg.get("loss", {})
    if "type" in loss_cfg:
        loss_fn = CompositeMobileSAMLoss(
            loss_type=loss_cfg.get("type", "focal_dice_boundary_iou"),
            bce_weight=loss_cfg.get("bce_weight", 0.0),
            focal_weight=loss_cfg.get("focal_weight", 1.0),
            focal_gamma=loss_cfg.get("focal_gamma", 2.0),
            dice_weight=loss_cfg.get("dice_weight", 1.0),
            boundary_weight=loss_cfg.get("boundary_weight", 0.25),
            iou_weight=loss_cfg.get("iou_weight", 0.2),
        )
        logger.info(f"Loss Function: CompositeMobileSAMLoss (type={loss_cfg.get('type')})")
    else:
        loss_fn = SAMLoss(
            bce_weight=loss_cfg.get("bce_weight", 1.0),
            dice_weight=loss_cfg.get("dice_weight", 1.0),
            iou_weight=loss_cfg.get("iou_weight", 0.2),
        )
        logger.info("Loss Function: Standard SAMLoss (BCE + Dice + IoU)")

    # 3. Resume from Checkpoint if requested
    start_epoch = 1
    completed_epoch = 0
    best_val_iou = 0.0
    mlflow_run_id = None
    resume_path = None
    best_ckpt_path = save_dir / cfg["training"]["best_checkpoint_name"]

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        logger.info("==================================================================")
        logger.info(f"RESUMING MOBILESAM TRAINING FROM CHECKPOINT: {resume_path}")
        logger.info("==================================================================")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)

        # A. Restore Model State Dict
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Restored model weights from checkpoint.")

        # B. Restore Optimizer State Dict
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Restored optimizer state (momentum buffers and step counts).")

        # C. Restore Completed Epoch and Set start_epoch
        completed_epoch = checkpoint.get("epoch", 0)
        start_epoch = completed_epoch + 1
        logger.info(f"Checkpoint completed epoch: {completed_epoch} | Resuming at epoch: {start_epoch} of {epochs}")

        # D. Reconstruct / Restore CosineAnnealingLR Scheduler
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            logger.info(f"Restored scheduler state from checkpoint (last_epoch={scheduler.last_epoch}).")
        else:
            logger.info(f"Reconstructing CosineAnnealingLR progression for {completed_epoch} completed epochs...")
            base_lrs = [group["lr"] for group in trainable_params]
            scheduler.base_lrs = base_lrs
            for _ in range(completed_epoch):
                scheduler.step()
            logger.info(f"Scheduler fast-forwarded to epoch {completed_epoch}. Current LR: {scheduler.get_last_lr()}")

        # E. Restore or Inspect RNG States
        if "rng_state" in checkpoint:
            set_rng_states(checkpoint["rng_state"])
            logger.info("Restored Python, NumPy, and PyTorch RNG states from checkpoint.")
        else:
            logger.warning(
                f"Checkpoint does not contain saved RNG states. Initialized RNG from random seed ({seed}); "
                "exact data-loader shuffle and augmentation reproducibility from the prior run cannot be guaranteed."
            )

        # F. Preserve Existing Best Validation IoU
        if best_ckpt_path.exists():
            try:
                best_data = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                best_val_iou = float(best_data.get("val_iou", checkpoint.get("val_iou", 0.0)))
            except Exception:
                best_val_iou = float(checkpoint.get("val_iou", 0.0))
        else:
            best_val_iou = float(checkpoint.get("val_iou", 0.0))
        logger.info(f"Preserved best validation IoU threshold: {best_val_iou:.4f}")

        # G. Resolve MLflow Run ID
        mlflow_run_id = checkpoint.get("mlflow_run_id")
        if not mlflow_run_id:
            mlflow_run_id = find_latest_experiment_run(
                experiment_name=cfg["experiment"]["name"],
                run_name_prefix=f"mobilesam_finetune_{exp_mode}",
                tracking_uri=cfg["experiment"]["tracking_uri"],
            )
            if mlflow_run_id:
                logger.info(f"Discovered matching prior MLflow run ID in experiment: {mlflow_run_id}")

        # H. Verify start_epoch <= epochs
        if start_epoch > epochs:
            logger.warning(
                f"Checkpoint has already completed epoch {completed_epoch}, which is >= total epochs ({epochs}). "
                f"Nothing to train. Specify a higher --epochs value to train for additional epochs."
            )
            return

    # 4. Create Datasets & DataLoaders
    train_dataset = MobileSAMDataset(
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["train_coco"],
        project_root=PROJECT_ROOT,
        split="train",
        cache_dir=cache_dir,
        is_train=True,
        box_jitter_ratio=cfg["augmentation"]["box_jitter"].get("max_jitter_ratio", 0.05),
        max_prompts_per_image=cfg["training"].get("max_prompts_per_image", 16),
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

    batch_size = cfg["training"]["batch_size"]
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=mobilesam_collate_fn,
        num_workers=cfg["training"].get("num_workers", 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=mobilesam_collate_fn,
        num_workers=0,
    )

    grad_accum_steps = cfg["training"].get("gradient_accumulation_steps", 1)
    grad_clip = cfg["training"].get("grad_clip_norm", 1.0)

    # Load existing history if resuming, to maintain complete epoch records
    history_path = save_dir / "training_history.json"
    history: List[Dict[str, Any]] = []
    if resume_path and history_path.exists():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                loaded_hist = json.load(f)
            history = [h for h in loaded_hist if h.get("epoch", 0) <= completed_epoch]
            logger.info(f"Loaded existing training history with {len(history)} completed epochs.")
        except Exception as e:
            logger.warning(f"Could not load existing history file ({e}). Starting fresh history.")

    # 5. MLflow Context Management (Resume or Linked Continuation)
    run_name = args.run_name or cfg.get("experiment", {}).get("run_name") or f"mobilesam_finetune_{exp_mode}"
    run_tags = {"experiment_mode": exp_mode}
    if resume_path:
        run_tags["resumed"] = "true"
        run_tags["resumed_from_epoch"] = str(completed_epoch)
        run_tags["resume_checkpoint_path"] = str(resume_path)
        if mlflow_run_id:
            run_tags["original_run_id"] = str(mlflow_run_id)

    with mlflow_run_context(
        run_name=run_name,
        tracking_uri=cfg["experiment"]["tracking_uri"],
        experiment_name=cfg["experiment"]["name"],
        tags={
            **run_tags,
            "model_architecture": str(cfg["model"]["architecture"]),
            "training_iteration": str(cfg["pipeline"]["version"]),
            "dataset_split": "train+val",
        },
        run_id=mlflow_run_id,
    ) as run:
        log_reproducibility_metadata(
            config_path=config_path,
            dataset_paths={
                "train_coco": PROJECT_ROOT / cfg["dataset"]["train_coco"],
                "val_coco": PROJECT_ROOT / cfg["dataset"]["val_coco"],
            },
            dvc_lock_path="dvc.lock",
        )
        if not resume_path:
            log_nested_dict_params(cfg)
        else:
            log_nested_dict_params({
                "resume.checkpoint_path": str(resume_path),
                "resume.resumed_from_epoch": completed_epoch,
                "resume.start_epoch": start_epoch,
                "resume.original_run_id": str(mlflow_run_id) if mlflow_run_id else "none",
            })

        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            if exp_mode == "frozen_encoder":
                model.image_encoder.eval()

            train_losses = []
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, 1):
                batch_loss = torch.tensor(0.0, device=device)

                for item in batch:
                    n_prompts = len(item["boxes"])
                    if n_prompts == 0:
                        continue

                    # Bounding boxes in SAM coordinates
                    boxes = item["boxes"].to(device)  # shape (N, 4)
                    target_masks = item["masks"].to(device)  # shape (N, 480, 640)

                    # Get image embedding
                    if item.get("cached", False):
                        image_embedding = item["image_embedding"].to(device)  # (1, 256, 64, 64)
                    else:
                        img = item["image"].to(device).unsqueeze(0)
                        norm_img = (img - model.pixel_mean.to(device)) / model.pixel_std.to(device)
                        image_embedding = model.image_encoder(norm_img)

                    if image_embedding.dim() == 3:
                        image_embedding = image_embedding.unsqueeze(0)

                    # Prompt Encoder (supports Box or Box + Interior Point)
                    if prompt_mode == "box_point" and "points" in item and item["points"] is not None:
                        pts = (item["points"].to(device), item["point_labels"].to(device))
                        sparse_emb, dense_emb = model.prompt_encoder(points=pts, boxes=boxes, masks=None)
                    else:
                        sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=boxes, masks=None)

                    # Mask Decoder (multimask_output=False for single-mask training)
                    image_pe = model.prompt_encoder.get_dense_pe()
                    low_res_masks, iou_preds = model.mask_decoder(
                        image_embeddings=image_embedding,
                        image_pe=image_pe,
                        sparse_prompt_embeddings=sparse_emb,
                        dense_prompt_embeddings=dense_emb,
                        multimask_output=False,
                    )

                    # Upsample logits to original canvas (480, 640)
                    pred_logits = model.postprocess_masks(
                        low_res_masks,
                        input_size=(768, 1024),
                        original_size=(480, 640),
                    ).squeeze(1)

                    loss, loss_dict = loss_fn(pred_logits, target_masks, iou_preds)
                    batch_loss = batch_loss + (loss / len(batch))

                # Gradient accumulation
                loss_scaled = batch_loss / grad_accum_steps
                loss_scaled.backward()
                train_losses.append(float(batch_loss.item()))

                if step % grad_accum_steps == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )
                    optimizer.step()
                    optimizer.zero_grad()

                if step % 20 == 0 or step == len(train_loader):
                    logger.info(
                        f"Epoch [{epoch}/{epochs}] Batch [{step}/{len(train_loader)}] - "
                        f"Loss: {float(batch_loss.item()):.4f}"
                    )

            scheduler.step()
            epoch_time = time.perf_counter() - epoch_start
            mean_train_loss = float(np.mean(train_losses)) if train_losses else 0.0

            # 5. Validation Evaluation
            logger.info(f"Evaluating validation split for Epoch {epoch}...")
            val_start = time.perf_counter()
            model.eval()
            val_accumulator = SegmentationMetricsAccumulator()

            with torch.no_grad():
                for batch in val_loader:
                    for item in batch:
                        n_prompts = len(item["boxes"])
                        if n_prompts == 0:
                            continue

                        boxes = item["boxes"].to(device)
                        target_masks = item["masks"].cpu().numpy()
                        meta = item["metadata"]

                        if item.get("cached", False):
                            image_embedding = item["image_embedding"].to(device)
                        else:
                            img = item["image"].to(device).unsqueeze(0)
                            norm_img = (img - model.pixel_mean.to(device)) / model.pixel_std.to(device)
                            image_embedding = model.image_encoder(norm_img)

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
                            low_res_masks,
                            input_size=(768, 1024),
                            original_size=(480, 640),
                        ).squeeze(1)

                        pred_binary = (pred_logits > model.mask_threshold).cpu().numpy()

                        for i in range(n_prompts):
                            val_accumulator.update(
                                pred_mask=pred_binary[i],
                                gt_mask=target_masks[i],
                                class_name=meta[i]["class_name"],
                                scenario=meta[i]["scenario"],
                            )

            val_summary = val_accumulator.get_summary()
            val_time = time.perf_counter() - val_start
            val_iou = val_summary["overall"]["mean_iou"]
            val_dice = val_summary["overall"]["mean_dice"]

            logger.info(
                f"Epoch [{epoch}/{epochs}] Complete ({epoch_time:.1f}s) | "
                f"Train Loss: {mean_train_loss:.4f} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}"
            )

            # Log to MLflow
            log_metrics_dict({
                "train_loss": mean_train_loss,
                "val_mean_iou": val_iou,
                "val_mean_dice": val_dice,
                "val_precision": val_summary["overall"]["mean_precision"],
                "val_recall": val_summary["overall"]["mean_recall"],
                "epoch_time_seconds": epoch_time,
            }, step=epoch)

            # Checkpoint management
            current_rng = get_rng_states()
            last_ckpt_path = save_dir / cfg["training"]["last_checkpoint_name"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": current_rng,
                "val_iou": val_iou,
                "val_dice": val_dice,
                "config": cfg,
                "mlflow_run_id": run.info.run_id,
            }, last_ckpt_path)

            is_best = val_iou > best_val_iou
            if is_best:
                best_val_iou = val_iou
                best_ckpt_path = save_dir / cfg["training"]["best_checkpoint_name"]
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "rng_state": current_rng,
                    "val_iou": val_iou,
                    "val_dice": val_dice,
                    "config": cfg,
                    "mlflow_run_id": run.info.run_id,
                }, best_ckpt_path)
                logger.info(f"★ Saved new best checkpoint (Val IoU: {val_iou:.4f}) -> {best_ckpt_path}")
                # Mirror to 06_models/mobilesam/ for command-line convenience
                mirror_dir = PROJECT_ROOT / "06_models" / "mobilesam"
                if mirror_dir.exists():
                    try:
                        shutil.copy2(best_ckpt_path, mirror_dir / cfg["training"]["best_checkpoint_name"])
                    except Exception as e:
                        logger.warning(f"Could not mirror checkpoint to {mirror_dir}: {e}")

            history.append({
                "epoch": epoch,
                "train_loss": round(mean_train_loss, 4),
                "val_iou": round(val_iou, 4),
                "val_dice": round(val_dice, 4),
                "epoch_time_seconds": round(epoch_time, 2),
            })

        # Save training history JSON
        history_path = save_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        log_artifact_file(last_ckpt_path, artifact_path="checkpoints")
        log_artifact_file(save_dir / cfg["training"]["best_checkpoint_name"], artifact_path="checkpoints")
        log_artifact_file(history_path, artifact_path="metrics")

    logger.info("MobileSAM fine-tuning finished successfully.")


if __name__ == "__main__":
    run_training()
