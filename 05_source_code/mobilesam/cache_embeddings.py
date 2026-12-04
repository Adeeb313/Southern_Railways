"""
cache_embeddings.py
-------------------
Stage 2: Generates disk-backed FP16 image embeddings for Train and Validation splits
using the official frozen MobileSAM TinyViT encoder.
Eliminates repeated CPU image encoding during training.
Strictly ignores the test split.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from PIL import Image

# Setup project roots
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mobile_sam import sam_model_registry
from mask_utils import resize_longest_side

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("mobilesam_cache_embeddings")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache MobileSAM TinyViT image embeddings.")
    parser.add_argument("--config", type=str, default="configs/mobilesam_training.yaml")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to cache (e.g. train val).")
    return parser.parse_args()


def resolve_image_path(file_name: str, project_root: Path) -> Path:
    candidates = [
        project_root / file_name,
        project_root / Path(file_name).name,
        project_root / "04_datasets" / "detection" / "images" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_normal" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_bridge" / Path(file_name).name,
        project_root / "02_raw_data" / "label_studio_frames" / "label_studio_mast" / Path(file_name).name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError(f"Image not found: {file_name}")


def cache_split_embeddings(
    coco_json_path: Path,
    split_name: str,
    output_dir: Path,
    model: torch.nn.Module,
    device: torch.device,
    target_resolution: int = 1024,
) -> Dict[str, Any]:
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    images = coco_data.get("images", [])
    output_split_dir = output_dir / split_name
    output_split_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Caching embeddings for [{split_name.upper()}]: {len(images)} images -> {output_split_dir}")

    cached_count = 0
    total_time = 0.0

    # MobileSAM pixel normalization constants
    pixel_mean = model.pixel_mean.to(device)
    pixel_std = model.pixel_std.to(device)

    with torch.no_grad():
        for idx, img_info in enumerate(images, 1):
            img_id = img_info["id"]
            cache_file = output_split_dir / f"{img_id}.pt"

            # If already cached, skip re-computation
            if cache_file.exists():
                cached_count += 1
                continue

            file_name = img_info["file_name"]
            phys_path = resolve_image_path(file_name, PROJECT_ROOT)

            t0 = time.perf_counter()
            orig_pil = Image.open(phys_path).convert("RGB")
            img_np = np.array(orig_pil)

            # 1. Resize longest side to 1024
            resized_img, _ = resize_longest_side(img_np, target_length=target_resolution)
            img_tensor = torch.as_tensor(resized_img, dtype=torch.float32, device=device).permute(2, 0, 1)

            # 2. Normalize
            norm_img = (img_tensor - pixel_mean) / pixel_std

            # 3. Pad to 1024x1024 square
            pad_h = target_resolution - resized_img.shape[0]
            pad_w = target_resolution - resized_img.shape[1]
            padded_img = torch.nn.functional.pad(norm_img, (0, pad_w, 0, pad_h)).unsqueeze(0)  # (1, 3, 1024, 1024)

            # 4. Forward through frozen TinyViT image encoder
            features = model.image_encoder(padded_img)  # (1, 256, 64, 64)
            features_fp16 = features.to(torch.float16).cpu()

            # 5. Save disk-backed FP16 tensor
            torch.save({"image_id": img_id, "embedding": features_fp16}, cache_file)
            t_elapsed = time.perf_counter() - t0
            total_time += t_elapsed
            cached_count += 1

            if idx % 50 == 0 or idx == len(images):
                logger.info(f"  [{split_name.upper()}] Processed {idx}/{len(images)} images ({t_elapsed*1000:.1f} ms/img)")

    return {
        "split": split_name,
        "total_images": len(images),
        "cached_embeddings_count": cached_count,
        "total_time_seconds": round(total_time, 2),
        "mean_time_ms": round((total_time / max(1, len(images))) * 1000.0, 2),
        "storage_format": "float16",
    }


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    checkpoint_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
    model_type = cfg["model"]["architecture"]
    device = torch.device(cfg["model"].get("device", "cpu"))
    cache_dir = PROJECT_ROOT / cfg["caching"]["cache_dir"]
    train_coco = PROJECT_ROOT / cfg["dataset"]["train_coco"]
    val_coco = PROJECT_ROOT / cfg["dataset"]["val_coco"]

    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading official MobileSAM ({model_type}) checkpoint: {checkpoint_path}")
    model = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
    model.to(device=device)
    model.eval()

    # Freeze all parameters
    for p in model.parameters():
        p.requires_grad = False

    logger.info("Generating disk-backed FP16 embeddings for specified splits...")
    splits_to_cache = [s.lower() for s in args.splits]
    train_res = None
    val_res = None
    if "train" in splits_to_cache:
        train_res = cache_split_embeddings(train_coco, "train", cache_dir, model, device)
    if "val" in splits_to_cache:
        val_res = cache_split_embeddings(val_coco, "val", cache_dir, model, device)

    manifest = {
        "status": "CACHED",
        "model_architecture": model_type,
        "checkpoint_path": str(checkpoint_path),
        "embedding_dimensions": [1, 256, 64, 64],
        "storage_dtype": "float16",
        "train": train_res,
        "val": val_res,
        "test_cached": False,
        "note": "Test split embeddings are strictly excluded to preserve blind evaluation.",
    }

    manifest_path = cache_dir / "cache_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved embedding cache manifest: {manifest_path}")


if __name__ == "__main__":
    main()
