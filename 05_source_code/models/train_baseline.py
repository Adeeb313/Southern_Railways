"""
Phase 3B.2: Complete One-Epoch Baseline Training Pipeline.

Trains Mask R-CNN ResNet-50-FPN for 1 complete epoch over all 412 training images
on CPU, computes validation loss on 88 validation images, logs all parameters,
metrics, and artifacts to MLflow, and saves the baseline checkpoint.

Usage:
    python 05_source_code/models/train_baseline.py
"""

import sys
import os
import time
import json
import logging
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import yaml
import psutil
import numpy as np
import torch
import torchvision
import mlflow

project_root = Path(r"C:\AiSpry")
source_code_dir = project_root / "05_source_code"
if str(source_code_dir) not in sys.path:
    sys.path.insert(0, str(source_code_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models.dataset import get_ohe_dataloader
from models.model_factory import get_ohe_maskrcnn_model
from mobilesam.mlflow_utils import log_reproducibility_metadata


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("Phase3B2_Baseline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)
    return logger


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_baseline_training(config_rel_path: str = "configs/train_baseline_config.yaml"):
    config_path = project_root / config_rel_path
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = project_root / config["checkpoint"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = project_root / config["checkpoint"]["save_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "training.log"
    logger = setup_logger(log_file)

    logger.info("=" * 70)
    logger.info("STARTING PHASE 3B.2 ONE-EPOCH BASELINE TRAINING")
    logger.info("=" * 70)

    seed = config["training"].get("random_seed", 42)
    set_seed(seed)

    # MLflow setup
    mlruns_dir = project_root / config["experiment"]["tracking_uri"]
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(config["experiment"]["name"])

    device = torch.device(config["training"].get("device", "cpu"))
    batch_size = config["training"].get("batch_size", 1)
    num_workers = config["training"].get("num_workers", 0)
    epochs = config["training"].get("epochs", 1)
    log_interval = config["training"].get("log_interval_batches", 25)
    grad_clip = config["training"].get("grad_clip_norm", 10.0)

    train_loader = get_ohe_dataloader(
        split="train",
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        use_model_ready_json=True,
        project_root=str(project_root),
    )
    val_loader = get_ohe_dataloader(
        split="val",
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        use_model_ready_json=True,
        project_root=str(project_root),
    )

    num_classes = config["model"]["num_classes"]
    pretrained = config["model"].get("pretrained", True)
    model = get_ohe_maskrcnn_model(num_classes=num_classes, pretrained=pretrained)
    model.to(device)

    opt_cfg = config["optimizer"]
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        momentum=float(opt_cfg["momentum"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    process = psutil.Process()
    start_time = time.time()

    with mlflow.start_run(run_name=config["experiment"]["run_name"]) as run:
        run_id = run.info.run_id
        logger.info(f"MLflow Run ID: {run_id}")
        log_reproducibility_metadata(
            config_path=project_root / "configs" / "train_baseline_config.yaml",
            dataset_paths={
                "train_coco": project_root / "04_datasets" / "model_ready" / "train_coco_model_ready.json",
                "val_coco": project_root / "04_datasets" / "model_ready" / "val_coco_model_ready.json",
            },
            dvc_lock_path=project_root / "dvc.lock",
        )
        mlflow.set_tags({
            "model_architecture": str(config["model"]["architecture"]),
            "training_iteration": "baseline",
            "dataset_split": "train+val",
        })

        mlflow.log_params({
            "architecture": config["model"]["architecture"],
            "backbone": config["model"]["backbone"],
            "pretrained_weights": config["model"]["pretrained_weights"],
            "num_classes": num_classes,
            "num_foreground_classes": config["model"]["num_foreground_classes"],
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": opt_cfg["lr"],
            "optimizer": opt_cfg["type"],
            "momentum": opt_cfg["momentum"],
            "weight_decay": opt_cfg["weight_decay"],
            "random_seed": seed,
            "image_dimensions": "640x480",
            "training_dataset_image_count": len(train_loader.dataset),
            "validation_dataset_image_count": len(val_loader.dataset),
            "dataset_split_version": config["data"]["dataset_version"],
            "pytorch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "python_version": sys.version.split()[0],
            "device_type": str(device),
        })

        epoch_losses = []
        peak_ram_mb = 0.0

        for epoch in range(1, epochs + 1):
            model.train()
            running = {
                "total_loss": 0.0,
                "loss_classifier": 0.0,
                "loss_box_reg": 0.0,
                "loss_mask": 0.0,
                "loss_objectness": 0.0,
                "loss_rpn_box_reg": 0.0,
            }
            total_batches = len(train_loader)
            logger.info(f"Epoch {epoch}/{epochs} | Total Train Batches: {total_batches}")

            for batch_idx, (images, targets) in enumerate(train_loader, start=1):
                batch_t0 = time.time()
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)
                total_loss = sum(loss_dict.values())
                total_loss_val = total_loss.item()

                if not np.isfinite(total_loss_val):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {batch_idx}: {total_loss_val}")

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

                running["total_loss"] += total_loss_val
                for k in ["loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"]:
                    running[k] += loss_dict[k].item()

                ram_mb = process.memory_info().rss / (1024 * 1024)
                peak_ram_mb = max(peak_ram_mb, ram_mb)

                if batch_idx % log_interval == 0 or batch_idx == total_batches:
                    avg_so_far = running["total_loss"] / batch_idx
                    elapsed = time.time() - batch_t0
                    logger.info(
                        f"Epoch {epoch} | Batch {batch_idx:03d}/{total_batches} | "
                        f"Loss: {total_loss_val:.4f} (Avg: {avg_so_far:.4f}) | "
                        f"RAM: {ram_mb:.1f}MB | Step: {elapsed:.2f}s"
                    )
                    mlflow.log_metric("train_batch_total_loss", round(total_loss_val, 5), step=batch_idx)

            epoch_avg = {k: round(v / total_batches, 5) for k, v in running.items()}
            epoch_losses.append(epoch_avg)

            for k, v in epoch_avg.items():
                mlflow.log_metric(f"train_epoch_{k}", v, step=epoch)

            # Validation loss pass (Mask R-CNN returns losses only in train() mode)
            val_running_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    val_loss_dict = model(images, targets)
                    val_running_loss += sum(val_loss_dict.values()).item()

            val_avg_loss = round(val_running_loss / max(1, len(val_loader)), 5)
            mlflow.log_metric("val_epoch_total_loss", val_avg_loss, step=epoch)
            logger.info(f"Epoch {epoch} Complete | Train Avg Loss: {epoch_avg['total_loss']:.4f} | Val Avg Loss: {val_avg_loss:.4f}")

        total_time = round(time.time() - start_time, 2)
        mlflow.log_metric("total_training_time_seconds", total_time)
        mlflow.log_metric("peak_ram_rss_mb", round(peak_ram_mb, 2))

        checkpoint_path = checkpoint_dir / config["checkpoint"]["checkpoint_name"]
        torch.save({
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "train_epoch_losses": epoch_losses[-1],
            "val_epoch_total_loss": val_avg_loss,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, checkpoint_path)
        logger.info(f"Saved baseline checkpoint: {checkpoint_path}")

        summary = {
            "run_id": run_id,
            "experiment_name": config["experiment"]["name"],
            "epochs_completed": epochs,
            "total_training_time_seconds": total_time,
            "peak_ram_rss_mb": round(peak_ram_mb, 2),
            "train_epoch_losses": epoch_losses[-1],
            "val_epoch_total_loss": val_avg_loss,
            "checkpoint_path": str(checkpoint_path),
        }
        summary_path = project_root / config["checkpoint"]["save_summary_json"]
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        mlflow.log_artifact(str(config_path), artifact_path="configs")
        mlflow.log_artifact(str(project_root / config["data"]["mapping_file"]), artifact_path="mappings")
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(log_file), artifact_path="logs")
        mlflow.log_artifact(str(summary_path), artifact_path="reports")
        logger.info("Phase 3B.2 Baseline Training Complete!")


if __name__ == "__main__":
    run_baseline_training()
