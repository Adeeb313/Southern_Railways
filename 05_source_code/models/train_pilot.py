"""
Phase 3B.1: Initial Training Pipeline and MLflow Pilot.

Performs:
1. Loads configs/train_config.yaml.
2. Initializes MLflow tracking with local experiment 'OHE_MaskRCNN_Baseline'.
3. Loads Mask R-CNN ResNet-50-FPN with COCO pretrained weights and 16-class head.
4. Executes exactly 10 training batches on CPU with batch_size=1.
5. Verifies finite losses and active parameter updates via optimizer.step().
6. Tracks CPU execution time, RAM consumption, and per-batch metrics.
7. Saves pilot checkpoint to 06_models/checkpoints/pilot_checkpoint.pth.
8. Logs all parameters, per-batch/summary metrics, and artifacts to MLflow.
9. Exports pilot summary JSON to 08_outputs/phase3b1_pilot/pilot_summary.json.
"""

import sys
import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any

# Enable MLflow filesystem tracking backend and silence agent hints
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import yaml
import psutil
import numpy as np
import torch
import torchvision

# Ensure 05_source_code is in sys.path
project_root = Path(r"C:\AiSpry")
source_code_dir = project_root / "05_source_code"
if str(source_code_dir) not in sys.path:
    sys.path.insert(0, str(source_code_dir))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from mobilesam.mlflow_utils import log_reproducibility_metadata

from models.dataset import OHEDataset, get_ohe_dataloader, ohe_collate_fn
from models.model_factory import get_ohe_maskrcnn_model

def setup_logger(log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("Phase3B1_Pilot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    # File handler
    fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh_fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh.setFormatter(fh_fmt)
    logger.addHandler(fh)
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_fmt = logging.Formatter("%(message)s")
    ch.setFormatter(ch_fmt)
    logger.addHandler(ch)
    
    return logger

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_pilot():
    config_path = project_root / "configs" / "train_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    output_dir = project_root / "08_outputs" / "phase3b1_pilot"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = project_root / config["checkpoint"]["save_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = output_dir / "training.log"
    logger = setup_logger(log_file)
    
    logger.info("=" * 70)
    logger.info("STARTING PHASE 3B.1 TRAINING PIPELINE & MLFLOW PILOT")
    logger.info("=" * 70)
    
    # Set seed
    seed = config["training"].get("random_seed", 42)
    set_seed(seed)
    logger.info(f"Random seed set to {seed}")
    
    # MLflow Setup
    import mlflow
    mlruns_dir = project_root / config["experiment"]["tracking_uri"]
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    
    # Use standard file URI for local tracking
    tracking_uri = mlruns_dir.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = config["experiment"]["name"]
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow Tracking URI: {tracking_uri}")
    logger.info(f"MLflow Experiment: {experiment_name}")
    
    # Setup Device
    device_str = config["training"].get("device", "cpu")
    device = torch.device(device_str)
    logger.info(f"Execution Device: {device} (threads={torch.get_num_threads()})")
    
    # Load Dataset & DataLoader
    logger.info("Initializing OHEDataset and DataLoader...")
    batch_size = config["training"].get("batch_size", 1)
    train_loader = get_ohe_dataloader(
        split="train",
        batch_size=batch_size,
        shuffle=False,  # deterministic order for reproducible pilot
        num_workers=config["training"].get("num_workers", 0),
        use_model_ready_json=True,
        project_root=str(project_root)
    )
    logger.info(f"DataLoader ready: batch_size={batch_size}, total_batches={len(train_loader)}")
    
    # Model Construction
    num_classes = config["model"]["num_classes"]
    pretrained = config["model"].get("pretrained", True)
    logger.info(f"Constructing Mask R-CNN ResNet-50-FPN (num_classes={num_classes}, pretrained={pretrained})...")
    model = get_ohe_maskrcnn_model(num_classes=num_classes, pretrained=pretrained)
    model.to(device)
    model.train()
    
    # Optimizer
    opt_cfg = config["optimizer"]
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        momentum=float(opt_cfg["momentum"]),
        weight_decay=float(opt_cfg["weight_decay"])
    )
    logger.info(f"Optimizer: SGD (lr={opt_cfg['lr']}, momentum={opt_cfg['momentum']}, weight_decay={opt_cfg['weight_decay']})")
    
    max_batches = config["training"].get("max_pilot_batches", 10)
    logger.info(f"Executing Pilot: {max_batches} batches...")
    
    process = psutil.Process()
    batch_records = []
    pilot_start_time = time.time()
    
    with mlflow.start_run(run_name="Phase3B1_CPU_Pilot_10batches") as run:
        run_id = run.info.run_id
        logger.info(f"Active MLflow Run ID: {run_id}")
        log_reproducibility_metadata(
            config_path=project_root / "configs" / "train_config.yaml",
            dataset_paths={
                "train_coco": project_root / "04_datasets" / "model_ready" / "train_coco_model_ready.json",
            },
            dvc_lock_path=project_root / "dvc.lock",
        )
        mlflow.set_tags({
            "model_architecture": str(config["model"]["architecture"]),
            "training_iteration": "pilot",
            "dataset_split": "train",
        })
        
        # Log Parameters to MLflow
        mlflow.log_params({
            "architecture": config["model"]["architecture"],
            "backbone": config["model"]["backbone"],
            "pretrained_weights": config["model"]["pretrained_weights"],
            "num_classes": num_classes,
            "num_foreground_classes": config["model"]["num_foreground_classes"],
            "batch_size": batch_size,
            "learning_rate": opt_cfg["lr"],
            "optimizer": opt_cfg["type"],
            "momentum": opt_cfg["momentum"],
            "weight_decay": opt_cfg["weight_decay"],
            "random_seed": seed,
            "image_dimensions": "640x480",
            "training_dataset_image_count": config["data"]["total_training_images"],
            "validation_dataset_image_count": config["data"]["total_validation_images"],
            "dataset_split_version": config["data"]["dataset_version"],
            "pytorch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "python_version": sys.version.split()[0],
            "device_type": device_str,
            "max_pilot_batches": max_batches
        })
        
        # Training Loop across max_batches
        for batch_idx, (images, targets) in enumerate(train_loader):
            if batch_idx >= max_batches:
                break
                
            batch_start_t = time.time()
            
            # Transfer to device
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Parameter snapshot to verify gradient update
            weight_before = model.roi_heads.box_predictor.cls_score.weight.clone().detach()
            
            # Forward pass (losses)
            loss_dict = model(images, targets)
            
            # Sum individual losses
            losses = {k: v.item() for k, v in loss_dict.items()}
            total_loss = sum(loss_dict.values())
            total_loss_val = total_loss.item()
            
            # Assert loss sanity
            assert np.isfinite(total_loss_val), f"Non-finite loss encountered at batch {batch_idx+1}: {total_loss_val}"
            
            # Backward pass & optimizer step
            optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping for numerical stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            
            optimizer.step()
            
            # Verify parameter update
            weight_after = model.roi_heads.box_predictor.cls_score.weight.detach()
            weight_diff = torch.abs(weight_after - weight_before).sum().item()
            assert weight_diff > 0.0, f"No parameter update observed at batch {batch_idx+1}"
            
            batch_elapsed = time.time() - batch_start_t
            
            # Memory measurement
            ram_rss_mb = process.memory_info().rss / (1024 * 1024)
            sys_ram_pct = psutil.virtual_memory().percent
            
            record = {
                "batch_index": batch_idx + 1,
                "batch_time_seconds": round(batch_elapsed, 4),
                "ram_rss_mb": round(ram_rss_mb, 2),
                "system_ram_percent": sys_ram_pct,
                "weight_delta": round(weight_diff, 6),
                "total_loss": round(total_loss_val, 5),
                "loss_classifier": round(losses["loss_classifier"], 5),
                "loss_box_reg": round(losses["loss_box_reg"], 5),
                "loss_mask": round(losses["loss_mask"], 5),
                "loss_objectness": round(losses["loss_objectness"], 5),
                "loss_rpn_box_reg": round(losses["loss_rpn_box_reg"], 5)
            }
            batch_records.append(record)
            
            # Log per-batch metrics to MLflow
            for metric_k in ["loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg", "total_loss"]:
                mlflow.log_metric(metric_k, record[metric_k], step=batch_idx + 1)
            mlflow.log_metric("batch_time_seconds", record["batch_time_seconds"], step=batch_idx + 1)
            mlflow.log_metric("ram_rss_mb", record["ram_rss_mb"], step=batch_idx + 1)
            
            logger.info(
                f"Batch {batch_idx+1:02d}/{max_batches:02d} | "
                f"Time: {batch_elapsed:.2f}s | "
                f"RAM: {ram_rss_mb:.1f}MB ({sys_ram_pct:.1f}%) | "
                f"Loss: {total_loss_val:.4f} "
                f"(cls: {losses['loss_classifier']:.3f}, box: {losses['loss_box_reg']:.3f}, mask: {losses['loss_mask']:.3f}, obj: {losses['loss_objectness']:.3f}, rpn: {losses['loss_rpn_box_reg']:.3f}) | "
                f"dParam: {weight_diff:.5f}"
            )
            
        total_pilot_time = time.time() - pilot_start_time
        avg_batch_time = np.mean([r["batch_time_seconds"] for r in batch_records])
        logger.info("-" * 70)
        logger.info(f"Pilot Complete! Total Time: {total_pilot_time:.2f}s | Avg Batch Time: {avg_batch_time:.2f}s")
        
        # Log Summary Metrics to MLflow
        mlflow.log_metric("avg_batch_execution_time_seconds", round(avg_batch_time, 4))
        mlflow.log_metric("total_pilot_execution_time_seconds", round(total_pilot_time, 4))
        mlflow.log_metric("successful_optimizer_updates", len(batch_records))
        mlflow.log_metric("final_total_loss", batch_records[-1]["total_loss"])
        
        # Save Checkpoint
        checkpoint_path = checkpoint_dir / config["checkpoint"]["checkpoint_name"]
        checkpoint_payload = {
            "epoch": 1,
            "pilot_batches_completed": len(batch_records),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "final_total_loss": batch_records[-1]["total_loss"],
            "batch_records": batch_records,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        torch.save(checkpoint_payload, checkpoint_path)
        logger.info(f"Saved pilot checkpoint: {checkpoint_path} ({checkpoint_path.stat().st_size / (1024*1024):.2f} MB)")
        
        # Summary Dict
        summary_payload = {
            "pilot_run_info": {
                "experiment_name": experiment_name,
                "run_id": run_id,
                "tracking_uri": str(mlruns_dir),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "SUCCESS"
            },
            "environment": {
                "python_version": sys.version.split()[0],
                "pytorch_version": torch.__version__,
                "torchvision_version": torchvision.__version__,
                "device": device_str,
                "threads": torch.get_num_threads(),
                "os": sys.platform
            },
            "configuration": config,
            "performance": {
                "total_batches_completed": len(batch_records),
                "successful_optimizer_updates": len(batch_records),
                "total_pilot_time_seconds": round(total_pilot_time, 2),
                "avg_batch_time_seconds": round(avg_batch_time, 3),
                "initial_total_loss": batch_records[0]["total_loss"],
                "final_total_loss": batch_records[-1]["total_loss"],
                "peak_ram_rss_mb": round(max(r["ram_rss_mb"] for r in batch_records), 2)
            },
            "batch_history": batch_records,
            "artifacts": {
                "checkpoint": str(checkpoint_path),
                "log_file": str(log_file),
                "config_file": str(config_path),
                "mapping_file": str(project_root / "model_class_mapping.json")
            }
        }
        
        summary_path = project_root / config["checkpoint"]["save_summary_json"]
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        logger.info(f"Saved pilot summary: {summary_path}")
        
        # Log Artifacts to MLflow
        logger.info("Logging artifacts to MLflow run...")
        mlflow.log_artifact(str(config_path), artifact_path="configs")
        mlflow.log_artifact(str(project_root / "model_class_mapping.json"), artifact_path="mappings")
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(log_file), artifact_path="logs")
        mlflow.log_artifact(str(summary_path), artifact_path="reports")
        logger.info("All artifacts successfully logged to MLflow!")
        
    logger.info("=" * 70)
    logger.info("PHASE 3B.1 PILOT COMPLETED SUCCESSFULLY!")
    logger.info("=" * 70)
    return summary_payload

if __name__ == "__main__":
    run_pilot()
