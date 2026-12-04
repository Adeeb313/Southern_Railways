"""
benchmark_cpu_batch.py
----------------------
Controlled single-batch CPU benchmark comparing:
  1. Approved `mobilenetv3_large_100` (pretrained=False; weights not cached locally)
  2. Cached `efficientnet_b0` (pretrained=True, loaded 100% offline)
Reports parameter count, peak RAM, forward/backward timing, raw & weighted losses,
per-head gradient norms, and estimated epoch duration.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import psutil
import torch
import yaml
from torch.utils.data import DataLoader

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from backbone_fpn import is_backbone_cached_locally
from dataset import OHEStructuralDataset
from heads import OHEStructuralModel
from losses import OHEStructuralLoss


def grad_norm(module: torch.nn.Module) -> float:
    norms = [p.grad.detach().norm().item() ** 2 for p in module.parameters() if p.grad is not None]
    return float(sum(norms) ** 0.5)


def run_one_backbone(backbone_name: str, pretrained: bool, batch: dict, cfg: dict, ds_len: int) -> None:
    print(f"\n=== BENCHMARK: {backbone_name} (pretrained={pretrained}) ===")
    model = OHEStructuralModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        fpn_channels=cfg["model"]["fpn_channels"],
        num_classes=cfg["classes"]["num_classes"],
    )
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    loss_fn = OHEStructuralLoss(ignore_index=cfg["dataset"]["ignore_index"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"])
    proc = psutil.Process(os.getpid())

    t0 = time.perf_counter()
    preds = model(batch["image"])
    t_fwd = time.perf_counter() - t0

    total_loss, breakdown = loss_fn(preds, batch)
    optimizer.zero_grad()
    t1 = time.perf_counter()
    total_loss.backward()
    t_bwd = time.perf_counter() - t1

    all_finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    peak_ram_mb = proc.memory_info().rss / (1024 * 1024)
    bsz = batch["image"].shape[0]
    batches_per_epoch = (ds_len + bsz - 1) // bsz
    est_epoch_s = (t_fwd + t_bwd) * batches_per_epoch

    print(f"Forward: {t_fwd:.3f}s | Backward: {t_bwd:.3f}s | Total batch: {t_fwd + t_bwd:.3f}s")
    print(f"Peak RAM: {peak_ram_mb:.1f} MB | Finite grads: {all_finite}")
    print(f"Est. 1 epoch ({batches_per_epoch} batches): {est_epoch_s:.1f}s ({est_epoch_s / 60.0:.2f} min)")
    print(
        f"Grad norms -> Encoder: {grad_norm(model.encoder):.4f} | "
        f"Head A: {grad_norm(model.head_a):.4f} | "
        f"Head B: {grad_norm(model.head_b):.4f} | "
        f"Head C: {grad_norm(model.head_c):.4f}"
    )
    print("Loss breakdown (weights:", loss_fn.weights, "):")
    for k in ("seg", "centerline", "orientation_undir", "tangent_dir", "endpoint_interior", "endpoint_exit", "affinity", "contact_point"):
        print(f"  {k:18s}: raw={breakdown[f'raw_{k}']:.4f} | weighted={breakdown[f'weighted_{k}']:.4f}")
    print(f"  loss_total        : {breakdown['loss_total']:.4f}")


def main() -> None:
    with open(PROJECT_ROOT / "configs/ohe_structural_model.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.set_num_threads(cfg["training"].get("cpu_threads", 4))
    batch_size = cfg["training"].get("batch_size", 4)

    ds = OHEStructuralDataset(
        split="train",
        coco_json_path=PROJECT_ROOT / cfg["dataset"]["train_coco"],
        targets_dir=PROJECT_ROOT / cfg["dataset"]["targets_dir"],
    )
    batch = next(iter(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)))

    print("mobilenetv3_large_100 cached locally:", is_backbone_cached_locally("mobilenetv3_large_100"))
    print("efficientnet_b0 cached locally:", is_backbone_cached_locally("efficientnet_b0"))

    run_one_backbone("mobilenetv3_large_100", pretrained=False, batch=batch, cfg=cfg, ds_len=len(ds))
    run_one_backbone("efficientnet_b0", pretrained=True, batch=batch, cfg=cfg, ds_len=len(ds))


if __name__ == "__main__":
    main()
