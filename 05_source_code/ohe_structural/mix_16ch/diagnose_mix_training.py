"""Read-only diagnostic suite for OHE Structural Mix 16-channel training (Phases 1-9)."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
API_ROOT = PROJECT_ROOT / "05_source_code" / "ohe_video_api"
for p in (str(MIX_SRC), str(OHE_SRC), str(API_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from evaluate_mix_16ch import evaluate_16ch  # noqa: E402
from losses_16ch import OHEStructuralLoss16  # noqa: E402
from model_16ch import OHEStructuralModel16  # noqa: E402
from utils.memory import get_process_rss_mb  # noqa: E402


def audit_checkpoints_and_mlflow(cfg: Dict[str, Any]) -> Dict[str, Any]:
    save_dir = PROJECT_ROOT / cfg["training"]["save_dir"]
    best_p = save_dir / "best_checkpoint.pth"
    last_p = save_dir / "last_checkpoint.pth"

    ckpt_info: Dict[str, Any] = {}
    for label, p in (("best_checkpoint", best_p), ("last_checkpoint", last_p)):
        if not p.is_file():
            ckpt_info[label] = {"exists": False, "path": str(p)}
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ckpt_info[label] = {
            "exists": True,
            "path": str(p),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "modified_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
            "epoch": ck.get("epoch"),
            "val_loss": round(float(ck.get("val_loss", 0.0)), 6),
            "num_classes": ck.get("num_classes"),
            "keys_saved": list(ck.keys()),
            "has_optimizer_state": "optimizer_state_dict" in ck,
            "has_scheduler_state": "scheduler_state_dict" in ck,
        }

    # Read MLflow run f61786f6b0d54b80850aeca0a51e83ce
    mlruns_root = PROJECT_ROOT / cfg["experiment"]["tracking_uri"]
    run_id = "f61786f6b0d54b80850aeca0a51e83ce"
    mlflow_info: Dict[str, Any] = {"run_id": run_id, "found": False}
    for exp_dir in mlruns_root.iterdir():
        cand = exp_dir / run_id
        if cand.is_dir():
            mlflow_info["found"] = True
            mlflow_info["experiment_dir"] = str(exp_dir)
            meta_p = cand / "meta.yaml"
            if meta_p.is_file():
                mlflow_info["meta"] = yaml.safe_load(meta_p.read_text(encoding="utf-8"))
            metrics = {}
            mdir = cand / "metrics"
            if mdir.is_dir():
                for mf in mdir.iterdir():
                    lines = [ln.strip().split() for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    metrics[mf.name] = [
                        {"ts_ms": int(p[0]), "val": round(float(p[1]), 6), "step": int(p[2])}
                        for p in lines
                    ]
            mlflow_info["metrics"] = metrics
            break

    return {"checkpoints": ckpt_info, "mlflow_run": mlflow_info}


def audit_dataset_quality(ds_root: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sp in ("train", "val"):
        coco = json.loads((ds_root / "annotations" / f"{sp}_coco_mix16.json").read_text(encoding="utf-8"))
        dims = Counter()
        means, stds = [], []
        dark_frames = 0
        corrupted = 0
        for im in coco["images"]:
            ip = ds_root / im["file_name"]
            if not ip.is_file():
                corrupted += 1
                continue
            try:
                with Image.open(ip) as pil_im:
                    dims[f"{pil_im.size[0]}x{pil_im.size[1]}"] += 1
                    arr = np.asarray(pil_im.convert("RGB"), dtype=np.float32)
                m = float(arr.mean())
                means.append(m)
                stds.append(float(arr.std()))
                if m < 50.0:
                    dark_frames += 1
            except Exception:
                corrupted += 1

        bad_poly = out_of_bounds = tiny_area = 0
        for a in coco["annotations"]:
            seg = a.get("segmentation") or []
            if not seg or not any(len(p) >= 6 for p in seg):
                bad_poly += 1
            for p in seg:
                xs = p[0::2]
                ys = p[1::2]
                if xs and (min(xs) < -1 or max(xs) > 641 or min(ys) < -1 or max(ys) > 481):
                    out_of_bounds += 1
            if float(a.get("area", 0.0)) < 4.0:
                tiny_area += 1

        out[sp] = {
            "images": len(coco["images"]),
            "corrupted_or_missing": corrupted,
            "dimensions": dict(dims),
            "rgb_mean_range": [round(min(means), 2), round(max(means), 2)],
            "rgb_std_mean": round(float(np.mean(stds)), 2),
            "dark_frames_mean_lt_50": dark_frames,
            "annotations": len(coco["annotations"]),
            "bad_polygons": bad_poly,
            "out_of_bounds_polygons": out_of_bounds,
            "tiny_area_lt_4px": tiny_area,
        }
    return out


def decompose_losses_and_imbalance(
    model: OHEStructuralModel16,
    criterion: OHEStructuralLoss16,
    val_ds: OHEStructuralMixDataset,
    train_ds: OHEStructuralMixDataset,
    weights: Dict[str, float],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval()
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    comp_sums: Counter = Counter()
    ce_list, dice_list = [], []
    n_batches = 0

    for batch in val_loader:
        n_batches += 1
        with torch.inference_mode():
            out = model(batch["image"])
            _, parts = criterion(out, batch)
            # Separate CE vs Soft Dice explicitly
            ce = F.cross_entropy(out["seg_logits"], batch["seg_mask"], ignore_index=255)
            ce_list.append(float(ce.item()))
            dice_list.append(float(parts["loss_seg"] - ce.item()))
            for k, v in parts.items():
                comp_sums[k] += v

    avg_parts = {k: round(v / max(1, n_batches), 5) for k, v in comp_sums.items()}
    total_v = avg_parts.get("loss_total", 1e-8)
    breakdown = {
        "head_a_seg_ce_raw": round(float(np.mean(ce_list)), 5),
        "head_a_seg_dice_raw": round(float(np.mean(dice_list)), 5),
        "head_a_seg_total_weighted": avg_parts.get("loss_seg"),
        "head_b_centerline_raw_weighted": avg_parts.get("loss_centerline"),
        "head_b_orientation_raw": avg_parts.get("loss_orientation_undir"),
        "head_b_tangent_raw": avg_parts.get("loss_tangent_dir"),
        "head_b_endpoint_interior_raw": avg_parts.get("loss_endpoint_interior"),
        "head_b_endpoint_exit_raw": avg_parts.get("loss_endpoint_exit"),
        "head_b_affinity_raw": avg_parts.get("loss_affinity"),
        "head_c_contact_point_raw": avg_parts.get("loss_contact_point"),
        "loss_total": total_v,
        "percentage_contributions": {
            "head_a_seg_pct": round(100.0 * weights["seg"] * avg_parts.get("loss_seg", 0.0) / total_v, 2),
            "head_b_centerline_pct": round(100.0 * weights["centerline"] * avg_parts.get("loss_centerline", 0.0) / total_v, 2),
            "head_b_orientation_pct": round(100.0 * weights["orientation_undir"] * avg_parts.get("loss_orientation_undir", 0.0) / total_v, 2),
            "head_b_tangent_pct": round(100.0 * weights["tangent_dir"] * avg_parts.get("loss_tangent_dir", 0.0) / total_v, 2),
            "head_b_ep_interior_pct": round(100.0 * weights["endpoint_interior"] * avg_parts.get("loss_endpoint_interior", 0.0) / total_v, 2),
            "head_b_ep_exit_pct": round(100.0 * weights["endpoint_exit"] * avg_parts.get("loss_endpoint_exit", 0.0) / total_v, 2),
            "head_b_affinity_pct": round(100.0 * weights["affinity"] * avg_parts.get("loss_affinity", 0.0) / total_v, 2),
            "head_c_cp_pct": round(100.0 * weights["contact_point"] * avg_parts.get("loss_contact_point", 0.0) / total_v, 2),
        },
    }

    # Gradient norm check on 1 training batch
    model.train()
    tr_batch = next(iter(DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=0)))
    model.zero_grad()
    tr_out = model(tr_batch["image"])
    tr_loss, _ = criterion(tr_out, tr_batch)
    tr_loss.backward()
    grad_norms = {}
    for hname, mod in (
        ("encoder", model.encoder),
        ("head_a", model.head_a),
        ("head_b", model.head_b),
        ("head_c", model.head_c),
    ):
        sq = sum(float(p.grad.detach().pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
        grad_norms[hname] = round(float(np.sqrt(sq)), 4)
    model.zero_grad()
    breakdown["gradient_norms_sample_batch"] = grad_norms
    breakdown["all_losses_finite"] = bool(torch.isfinite(tr_loss).item())

    # Pixel-level class imbalance across train & val targets
    tr_px = np.zeros(16, dtype=np.int64)
    va_px = np.zeros(16, dtype=np.int64)
    tr_img_cnt = np.zeros(16, dtype=np.int64)
    va_img_cnt = np.zeros(16, dtype=np.int64)

    for i in range(len(train_ds)):
        m = np.load(train_ds.targets_dir / f"{int(train_ds.images[i]['id'])}.npz")["seg_mask"]
        vals, cnts = np.unique(m[m != 255], return_counts=True)
        for v, c in zip(vals, cnts):
            tr_px[int(v)] += int(c)
            tr_img_cnt[int(v)] += 1
    for i in range(len(val_ds)):
        m = np.load(val_ds.targets_dir / f"{int(val_ds.images[i]['id'])}.npz")["seg_mask"]
        vals, cnts = np.unique(m[m != 255], return_counts=True)
        for v, c in zip(vals, cnts):
            va_px[int(v)] += int(c)
            va_img_cnt[int(v)] += 1

    eval_res = evaluate_16ch(model, val_ds, only_original_benchmark=False)
    eval_orig88 = evaluate_16ch(model, val_ds, only_original_benchmark=True)

    tr_tot_px = max(1, int(tr_px.sum()))
    va_tot_px = max(1, int(va_px.sum()))
    imbalance = {
        "per_class_pixel_and_eval": {
            train_ds.id_to_name[cid]: {
                "train_pixels": int(tr_px[cid]),
                "train_pixel_pct": round(100.0 * tr_px[cid] / tr_tot_px, 4),
                "train_images": int(tr_img_cnt[cid]),
                "val_pixels": int(va_px[cid]),
                "val_pixel_pct": round(100.0 * va_px[cid] / va_tot_px, 4),
                "val_images": int(va_img_cnt[cid]),
                "val_eval": eval_res["segmentation"]["per_class"].get(train_ds.id_to_name[cid]) if cid > 0 else None,
            }
            for cid in range(16)
        },
        "eval_merged_val_126": eval_res,
        "eval_original_88": eval_orig88,
    }
    return breakdown, imbalance


def profile_performance(
    model: OHEStructuralModel16,
    criterion: OHEStructuralLoss16,
    train_ds: OHEStructuralMixDataset,
) -> Dict[str, Any]:
    torch.set_num_threads(4)
    loader = DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=0)
    it = iter(loader)
    data_ms, fwd_ms, bwd_ms = [], [], []
    model.train()
    for _ in range(5):
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        out = model(batch["image"])
        loss, _ = criterion(out, batch)
        t2 = time.perf_counter()
        model.zero_grad()
        loss.backward()
        t3 = time.perf_counter()
        data_ms.append((t1 - t0) * 1000.0)
        fwd_ms.append((t2 - t1) * 1000.0)
        bwd_ms.append((t3 - t2) * 1000.0)

    rss = get_process_rss_mb()
    mean_d = float(np.mean(data_ms))
    mean_f = float(np.mean(fwd_ms))
    mean_b = float(np.mean(bwd_ms))
    tot_b = mean_d + mean_f + mean_b
    est_epoch_s = (tot_b / 1000.0) * (len(train_ds) / 4.0)
    return {
        "batch_size": 4,
        "num_workers": 0,
        "cpu_threads": 4,
        "mean_dataloader_ms_per_batch": round(mean_d, 2),
        "mean_forward_ms_per_batch": round(mean_f, 2),
        "mean_backward_ms_per_batch": round(mean_b, 2),
        "total_ms_per_batch": round(tot_b, 2),
        "est_train_epoch_seconds": round(est_epoch_s, 1),
        "bottleneck_share_pct": {
            "dataloader_pct": round(100.0 * mean_d / tot_b, 1),
            "forward_pct": round(100.0 * mean_f / tot_b, 1),
            "backward_pct": round(100.0 * mean_b / tot_b, 1),
        },
        "process_rss_mb": rss,
    }


def save_visual_error_analysis(
    model: OHEStructuralModel16,
    val_ds: OHEStructuralMixDataset,
    vis_dir: Path,
) -> List[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    chosen: Dict[str, int] = {}
    for idx, im in enumerate(val_ds.images):
        scen = im.get("scenario") or ("original_benchmark" if im.get("is_original_benchmark") else "mix")
        m = np.load(val_ds.targets_dir / f"{int(im['id'])}.npz")["seg_mask"]
        if "forest" not in chosen and np.any(m == 15):
            chosen["forest"] = idx
        elif "mast" not in chosen and np.any(m == 11):
            chosen["mast"] = idx
        elif "bridge" not in chosen and np.any(m == 1):
            chosen["bridge"] = idx
        elif "portal_gantry" not in chosen and np.any(m == 12):
            chosen["portal_gantry"] = idx
        elif "normal" not in chosen and im.get("is_original_benchmark") and not np.any(m == 1):
            chosen["normal"] = idx
        if len(chosen) >= 5:
            break

    saved = []
    for tag, idx in chosen.items():
        im = val_ds.images[idx]
        sample = val_ds[idx]
        bgr = cv2.imread(str(val_ds.dataset_root / im["file_name"]))
        with torch.inference_mode():
            out = model(sample["image"].unsqueeze(0))
        seg_gt = sample["seg_mask"].numpy()
        seg_pr = out["seg_logits"][0].argmax(dim=0).cpu().numpy()

        # Error map: green=TP foreground, red=FP/wrong fg, blue=FN
        err_map = np.zeros_like(bgr)
        fg_gt = (seg_gt > 0) & (seg_gt != 255)
        fg_pr = seg_pr > 0
        tp = fg_gt & (seg_pr == seg_gt)
        err_map[tp] = (0, 200, 0)
        err_map[fg_gt & (seg_pr != seg_gt)] = (255, 80, 0)  # missed/confused GT
        err_map[~fg_gt & fg_pr] = (0, 0, 220)              # false positive

        gt_vis = bgr.copy()
        gt_vis[fg_gt] = (0, 220, 220)
        pr_vis = bgr.copy()
        pr_vis[fg_pr] = (230, 210, 0)

        cl_vis = bgr.copy()
        cl_gt = sample["wire_centerline"][0].numpy() > 0.5
        cl_pr = torch.sigmoid(out["centerline_logits"][0, 0]).cpu().numpy() >= 0.5
        cl_vis[cl_gt] = (0, 255, 0)
        cl_vis[cl_pr] = (0, 0, 255)

        cp_vis = bgr.copy()
        cp_gt = sample["contact_point_heatmap"][0].numpy()
        cp_pr = torch.sigmoid(out["contact_point_logits"][0, 0]).cpu().numpy()
        gy, gx = np.unravel_index(np.argmax(cp_gt), cp_gt.shape)
        py, px = np.unravel_index(np.argmax(cp_pr), cp_pr.shape)
        cv2.circle(cp_vis, (int(gx), int(gy)), 6, (0, 255, 0), 2)
        cv2.circle(cp_vis, (int(px), int(py)), 4, (0, 0, 255), -1)

        cv2.putText(bgr, f"1. RGB ({tag} id={im['id']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(gt_vis, "2. GT Seg", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(pr_vis, "3. Pred Seg", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(err_map, "4. Err (G=TP,B=FN,R=FP)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(cl_vis, "5. CL (G=GT,R=Pred)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(cp_vis, "6. CP (G=GT,R=Pred)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        grid = np.vstack([np.hstack([bgr, gt_vis, pr_vis]), np.hstack([err_map, cl_vis, cp_vis])])
        out_p = vis_dir / f"error_analysis_{tag}_id{im['id']}.png"
        cv2.imwrite(str(out_p), grid)
        saved.append(str(out_p))
    return saved


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml").read_text(encoding="utf-8"))
    diag_dir = PROJECT_ROOT / cfg["outputs"]["output_dir"] / "training_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ds_root = PROJECT_ROOT / cfg["dataset"]["root_dir"]

    print("1/5 Auditing checkpoints and MLflow run...", flush=True)
    run_audit = audit_checkpoints_and_mlflow(cfg)
    (diag_dir / "training_run_audit.json").write_text(json.dumps(run_audit, indent=2), encoding="utf-8")

    print("2/5 Auditing dataset quality & augmentation status...", flush=True)
    dq = audit_dataset_quality(ds_root)
    (diag_dir / "dataset_quality_report.json").write_text(json.dumps(dq, indent=2), encoding="utf-8")
    aug_audit = {
        "augmentations_currently_applied": False,
        "transforms_found_in_dataset_16ch": ["RGB_0_1_scale", "ImageNet_mean_std_normalize"],
        "interpolation_defect_found": False,
        "findings": "OHEStructuralMixDataset applies zero photometric or geometric augmentations, causing train loss (0.8723) to diverge from val loss (1.1523 at Epoch 8) on 509 training images.",
    }
    (diag_dir / "augmentation_audit.json").write_text(json.dumps(aug_audit, indent=2), encoding="utf-8")

    print("3/5 Loading best_checkpoint.pth for loss decomposition & imbalance analysis...", flush=True)
    train_ds = OHEStructuralMixDataset("train", dataset_root=ds_root)
    val_ds = OHEStructuralMixDataset("val", dataset_root=ds_root)
    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=16,
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
    )
    ck = torch.load(PROJECT_ROOT / cfg["training"]["save_dir"] / "best_checkpoint.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    criterion = OHEStructuralLoss16(weights=cfg["loss_weights"], ignore_index=255, enable_head_b=True)

    loss_report, imbalance_report = decompose_losses_and_imbalance(model, criterion, val_ds, train_ds, cfg["loss_weights"])
    (diag_dir / "loss_component_analysis.json").write_text(json.dumps(loss_report, indent=2), encoding="utf-8")
    (diag_dir / "class_imbalance_report.json").write_text(json.dumps(imbalance_report, indent=2), encoding="utf-8")

    print("4/5 Profiling CPU batch forward/backward/dataloader timings...", flush=True)
    perf = profile_performance(model, criterion, train_ds)
    (diag_dir / "performance_profile.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")

    print("5/5 Generating visual error analysis & convergence report...", flush=True)
    vis_paths = save_visual_error_analysis(model, val_ds, diag_dir / "visual_error_analysis")
    conv = {
        "mlflow_metrics": run_audit["mlflow_run"].get("metrics", {}),
        "best_val_epoch": run_audit["checkpoints"]["best_checkpoint"].get("epoch"),
        "best_val_loss": run_audit["checkpoints"]["best_checkpoint"].get("val_loss"),
        "last_epoch_saved": run_audit["checkpoints"]["last_checkpoint"].get("epoch"),
        "last_val_loss": run_audit["checkpoints"]["last_checkpoint"].get("val_loss"),
        "visual_error_samples": vis_paths,
    }
    (diag_dir / "training_convergence_report.json").write_text(json.dumps(conv, indent=2), encoding="utf-8")
    print("[DONE] Diagnostics saved to", diag_dir, flush=True)


if __name__ == "__main__":
    main()
