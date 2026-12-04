"""
evaluate_mobilesam.py
---------------------
Stages 3, 5, 7: Evaluates MobileSAM on Validation or Test splits.
Computes Mean IoU, Dice, Precision, Recall, Per-Class, and Per-Scenario metrics.
Supports both Pretrained baseline checkpoint and Fine-Tuned checkpoints.
Logs all evaluation artifacts to MLflow.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
import torch
import yaml
from torch.utils.data import DataLoader

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from dataset import MobileSAMDataset, mobilesam_collate_fn
from metrics import SegmentationMetricsAccumulator
from mlflow_utils import (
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
logger = logging.getLogger("mobilesam_eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MobileSAM on OHE dataset.")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint. If omitted, uses config.")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    parser.add_argument("--eval-type", type=str, choices=["baseline", "finetuned", "test"], default=None)
    parser.add_argument("--mode", type=str, choices=["baseline", "finetuned", "test"], default=None, help="Alias for --eval-type")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--perturbation-ratio", type=float, default=0.0, help="Box jitter perturbation ratio for robustness test.")
    parser.add_argument("--prompt-mode", type=str, choices=["box", "box_point"], default=None, help="Oracle prompt mode.")
    args = parser.parse_args()
    if args.eval_type is None and args.mode is not None:
        args.eval_type = args.mode
    elif args.eval_type is None and args.mode is None:
        args.eval_type = "finetuned"
    return args


def resolve_checkpoint_path(ckpt_str: Optional[str], default_path: Path) -> Path:
    """
    Flexibly resolves checkpoint path across candidate model folders.
    Supports 06_models/mobilesam/ or 06_models/mobilesam_finetuned/.
    """
    if not ckpt_str:
        return default_path

    raw_path = Path(ckpt_str)
    candidates = [
        raw_path,
        PROJECT_ROOT / raw_path,
        PROJECT_ROOT / "06_models" / "mobilesam_iter2" / raw_path.name,
        PROJECT_ROOT / "06_models" / "mobilesam_finetuned" / raw_path.name,
        PROJECT_ROOT / "06_models" / "mobilesam" / raw_path.name,
        PROJECT_ROOT / "06_models" / raw_path.name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()

    return (PROJECT_ROOT / raw_path) if not raw_path.is_absolute() else raw_path


def run_evaluation() -> Dict[str, Any]:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["model"].get("device", "cpu"))
    model_type = cfg["model"]["architecture"]

    # Resolve checkpoint
    if args.checkpoint:
        default_p = PROJECT_ROOT / args.checkpoint
        checkpoint_path = resolve_checkpoint_path(args.checkpoint, default_p)
    elif args.eval_type == "baseline":
        checkpoint_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    else:
        checkpoint_path = PROJECT_ROOT / cfg["training"]["save_dir"] / cfg["training"]["best_checkpoint_name"]

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Resolve split COCO file
    split = args.split
    coco_key = f"{split}_coco"
    coco_json_path = PROJECT_ROOT / cfg["dataset"][coco_key]

    output_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / cfg["evaluation"]["output_dir"] / f"{args.eval_type}_{split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("==================================================================")
    logger.info(f"STARTING MOBILESAM EVALUATION [{args.eval_type.upper()} on {split.upper()}]")
    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Dataset:    {coco_json_path}")
    logger.info(f"Prompt Box Perturbation Ratio: {args.perturbation_ratio}")
    logger.info(f"Output:     {output_dir}")
    logger.info("==================================================================")

    # 1. Load Model
    logger.info("Loading MobileSAM model...")
    t_load_start = time.perf_counter()
    model = sam_model_registry[model_type](checkpoint=None)

    # Check whether checkpoint is official state_dict or our fine-tuned dict
    ckpt_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt_obj, dict) and "model_state_dict" in ckpt_obj:
        model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
    else:
        model.load_state_dict(ckpt_obj, strict=True)

    model.to(device=device)
    model.eval()
    t_load = time.perf_counter() - t_load_start
    ckpt_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)

    # 2. Setup Dataset
    prompt_mode = (args.prompt_mode or cfg.get("prompts", {}).get("mode", "box")).lower()
    cache_dir = PROJECT_ROOT / cfg["caching"]["cache_dir"] if split != "test" else None
    dataset = MobileSAMDataset(
        coco_json_path=coco_json_path,
        project_root=PROJECT_ROOT,
        split=split,
        cache_dir=cache_dir,
        is_train=False,
        box_jitter_ratio=args.perturbation_ratio,
        prompt_mode=prompt_mode,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=mobilesam_collate_fn,
        num_workers=0,
    )

    # 3. Evaluate Instances
    accumulator = SegmentationMetricsAccumulator()
    total_prompt_time = 0.0
    total_prompts = 0
    instance_rows = []

    logger.info(f"Evaluating {len(dataset)} images ({sum(len(v) for v in dataset.image_to_anns.values())} instances, prompt_mode={prompt_mode})...")
    eval_start = time.perf_counter()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, 1):
            for item in batch:
                n_prompts = len(item["boxes"])
                if n_prompts == 0:
                    continue

                boxes = item["boxes"].to(device)
                target_masks = item["masks"].cpu().numpy()
                meta = item["metadata"]

                # Image embedding
                t0_prompt = time.perf_counter()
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

                low_res_masks, iou_preds = model.mask_decoder(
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
                t_batch_prompt = time.perf_counter() - t0_prompt
                total_prompt_time += t_batch_prompt
                total_prompts += n_prompts

                for i in range(n_prompts):
                    m = accumulator.update(
                        pred_mask=pred_binary[i],
                        gt_mask=target_masks[i],
                        class_name=meta[i]["class_name"],
                        scenario=meta[i]["scenario"],
                    )
                    instance_rows.append({
                        "image_id": meta[i]["image_id"],
                        "ann_id": meta[i]["ann_id"],
                        "class_name": meta[i]["class_name"],
                        "scenario": meta[i]["scenario"],
                        "iou": m["iou"],
                        "dice": m["dice"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "boundary_iou_2px": m["boundary_iou_2px"],
                        "boundary_iou_4px": m["boundary_iou_4px"],
                        "pred_area": m["pred_area"],
                        "gt_area": m["gt_area"],
                    })

            if batch_idx % 25 == 0 or batch_idx == len(loader):
                logger.info(f"  Processed {batch_idx}/{len(loader)} images ({total_prompts} prompts evaluated)")

    total_eval_time = time.perf_counter() - eval_start
    summary = accumulator.get_summary()

    # Peak RAM usage
    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    # 4. Save CSV Reports
    # Instances CSV
    instances_csv_path = output_dir / "instance_level_metrics.csv"
    with open(instances_csv_path, "w", newline="", encoding="utf-8") as f:
        instance_fieldnames = [
            "image_id",
            "ann_id",
            "class_name",
            "scenario",
            "iou",
            "dice",
            "precision",
            "recall",
            "boundary_iou_2px",
            "boundary_iou_4px",
            "pred_area",
            "gt_area",
        ]
        writer = csv.DictWriter(f, fieldnames=instance_fieldnames)
        writer.writeheader()
        writer.writerows(instance_rows)

    # Class-wise CSV
    class_csv_path = output_dir / "class_metrics.csv"
    with open(class_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "instance_count", "mean_iou", "mean_dice", "mean_boundary_iou_2px"])
        for cname, cstats in summary["by_class"].items():
            writer.writerow([
                cname,
                cstats["count"],
                cstats["mean_iou"],
                cstats["mean_dice"],
                cstats.get("mean_boundary_iou_2px", 0.0),
            ])

    # Scenario-wise CSV
    scenario_csv_path = output_dir / "scenario_metrics.csv"
    with open(scenario_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "instance_count", "mean_iou", "mean_dice", "mean_boundary_iou_2px"])
        for scen, sstats in summary["by_scenario"].items():
            writer.writerow([
                scen,
                sstats["count"],
                sstats["mean_iou"],
                sstats["mean_dice"],
                sstats.get("mean_boundary_iou_2px", 0.0),
            ])

    # 5. Save Comprehensive JSON Report
    report_json = {
        "evaluation_type": args.eval_type,
        "split": split,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_size_mb": round(ckpt_size_mb, 2),
        "model_architecture": model_type,
        "prompt_perturbation_ratio": args.perturbation_ratio,
        "total_images_evaluated": len(dataset),
        "total_instances_evaluated": summary["total_instances"],
        "valid_mask_count": summary["total_instances"] - summary.get("empty_mask_count", 0),
        "empty_mask_count": summary.get("empty_mask_count", 0),
        "empty_mask_rate": summary.get("empty_mask_rate", 0.0),
        "excluded_instances_count": len(dataset.excluded_instances),
        "overall_metrics": summary["overall"],
        "scenario_metrics": summary["by_scenario"],
        "class_metrics": summary["by_class"],
        "timing_and_system": {
            "model_load_time_s": round(t_load, 3),
            "total_evaluation_time_s": round(total_eval_time, 2),
            "mean_time_per_image_ms": round((total_eval_time / max(1, len(dataset))) * 1000.0, 2),
            "mean_prompt_time_ms": round((total_prompt_time / max(1, total_prompts)) * 1000.0, 2),
            "peak_process_ram_mb": round(ram_mb, 1),
        },
    }

    report_json_path = output_dir / "evaluation_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)
    logger.info(f"Saved evaluation report: {report_json_path}")

    # 6. Log to MLflow
    run_name = f"mobilesam_{args.eval_type}_{split}"
    with mlflow_run_context(
        run_name=run_name,
        tracking_uri=cfg["experiment"]["tracking_uri"],
        experiment_name=cfg["experiment"]["name"],
        tags={
            "eval_type": args.eval_type,
            "dataset_split": split,
            "model_architecture": str(cfg["model"]["architecture"]),
            "training_iteration": str(cfg["pipeline"]["version"]),
        },
    ):
        log_reproducibility_metadata(
            config_path=config_path,
            dataset_paths={coco_key: coco_json_path},
            dvc_lock_path="dvc.lock",
        )
        log_nested_dict_params({
            "checkpoint": str(checkpoint_path.name),
            "split": split,
            "perturbation_ratio": args.perturbation_ratio,
            "instances": summary["total_instances"],
        })
        log_metrics_dict({
            f"{split}_mean_iou": summary["overall"]["mean_iou"],
            f"{split}_mean_dice": summary["overall"]["mean_dice"],
            f"{split}_precision": summary["overall"]["mean_precision"],
            f"{split}_recall": summary["overall"]["mean_recall"],
            f"{split}_mean_prompt_ms": report_json["timing_and_system"]["mean_prompt_time_ms"],
        })
        log_artifact_file(report_json_path, artifact_path="reports")
        log_artifact_file(instances_csv_path, artifact_path="reports")
        log_artifact_file(class_csv_path, artifact_path="reports")
        log_artifact_file(scenario_csv_path, artifact_path="reports")

    logger.info("==================================================================")
    logger.info(f"EVALUATION COMPLETE | Mean IoU: {summary['overall']['mean_iou']:.4f} | Mean Dice: {summary['overall']['mean_dice']:.4f}")
    logger.info("==================================================================")
    return report_json


if __name__ == "__main__":
    run_evaluation()
