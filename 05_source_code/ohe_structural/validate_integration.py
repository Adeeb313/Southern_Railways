"""Phase 8/9/10 validation & smoke-test suite for OpenVINO FP32 integration in ohe_video_api."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = PROJECT_ROOT / "05_source_code" / "ohe_video_api"
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
for p in (str(API_ROOT), str(OHE_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402
from dataset import OHEStructuralDataset  # noqa: E402
from main import app  # noqa: E402
from models.model_loader import RESOLUTION_SPECS, model_registry  # noqa: E402
from services.inference_service import run_batch_model_frames  # noqa: E402
from utils.memory import get_process_rss_mb  # noqa: E402
from video_reader import preprocess_frame_for_model  # noqa: E402
from visualize_predictions import resolve_image_path  # noqa: E402


def _eval_api_inference_on_val(
    val_ds: OHEStructuralDataset,
    val_bgr_list: List[np.ndarray],
    model_name: str,
    runtime: str,
    model_variant: str,
    resolution: str,
) -> Dict[str, Any]:
    target_hw, bs, _ = RESOLUTION_SPECS[resolution]
    cp_errs: List[float] = []
    coord_diffs_vs_gt = []
    cs_ious: List[float] = []
    inf_ms: List[float] = []
    cp_det = cp_gt_cnt = 0

    n = len(val_ds)
    for start in range(0, n, bs):
        end = min(start + bs, n)
        indices = list(range(start, end))
        tensors, tfms = [], []
        for idx in indices:
            t, tfm = preprocess_frame_for_model(val_bgr_list[idx], target_size=target_hw)
            tensors.append(t)
            tfms.append(tfm)
        import torch

        batch_t = torch.cat(tensors, dim=0)
        dets = run_batch_model_frames(
            model_name=model_name,
            batch_tensor=batch_t,
            transforms=tfms,
            runtime=runtime,
            model_variant=model_variant,
            resolution=resolution,
        )
        for b_i, ds_i in enumerate(indices):
            sample = val_ds[ds_i]
            seg_gt = sample["seg_mask"].numpy()
            cp_valid = bool(sample["contact_point_valid"].item())
            cp_gt_hm = sample["contact_point_heatmap"].numpy()
            det = dets[b_i]
            inf_ms.append(det["inference_time_ms"])

            # Carbon-strip mask IoU at original 640x480 resolution
            gt_cs = seg_gt == 3
            if gt_cs.any():
                pred_cs = det["carbon_strip_mask"] > 0
                inter = int(np.logical_and(pred_cs, gt_cs).sum())
                union = int(np.logical_or(pred_cs, gt_cs).sum())
                cs_ious.append(inter / max(1, union))

            if cp_valid and cp_gt_hm.max() >= 0.9:
                cp_gt_cnt += 1
                gy, gx = np.unravel_index(np.argmax(cp_gt_hm), cp_gt_hm.shape)
                if det["detected"] and det["raw_x"] is not None and det["raw_y"] is not None:
                    cp_det += 1
                    err = float(np.hypot(det["raw_x"] - gx, det["raw_y"] - gy))
                    cp_errs.append(err)
                    coord_diffs_vs_gt.append((det["raw_x"], det["raw_y"]))

    return {
        "runtime": runtime,
        "model_name": model_name,
        "model_variant": model_variant,
        "resolution": resolution,
        "batch_size": bs,
        "frames_evaluated": n,
        "carbon_strip_iou": round(float(np.mean(cs_ious)), 4) if cs_ious else None,
        "cp_mean_error_px": round(float(np.mean(cp_errs)), 2) if cp_errs else None,
        "cp_median_error_px": round(float(np.median(cp_errs)), 2) if cp_errs else None,
        "cp_detection_rate": round(cp_det / max(1, cp_gt_cnt), 4),
        "mean_inference_ms_per_frame": round(float(np.mean(inf_ms)), 2),
    }


def _run_smoke_video_job(
    client: TestClient,
    clip_bytes: bytes,
    runtime: str,
    model_mode: str,
    model_variant: str,
    resolution: str,
    stride: int,
) -> Dict[str, Any]:
    uid = client.post(
        "/uploads/init",
        json={"filename": "smoke_10frames.avi", "total_size_bytes": len(clip_bytes), "total_chunks": 1},
    ).json()["upload_id"]
    client.put(
        f"/uploads/{uid}/chunks/0",
        files={"file": ("chunk_0", io.BytesIO(clip_bytes), "application/octet-stream")},
    )
    client.post(f"/uploads/{uid}/complete", json={"expected_size_bytes": len(clip_bytes)})

    t0 = time.perf_counter()
    jr = client.post(
        "/jobs",
        json={
            "upload_id": uid,
            "model_mode": model_mode,
            "runtime": runtime,
            "model_variant": model_variant,
            "resolution": resolution,
            "start_frame": 0,
            "end_frame": 9,
            "stride": stride,
        },
    )
    assert jr.status_code == 200, jr.text
    job_id = jr.json()["job_id"]
    for _ in range(180):
        pr = client.get(f"/jobs/{job_id}/progress").json()
        if pr["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.25)
    assert pr["status"] == "COMPLETED", pr
    res = client.get(f"/jobs/{job_id}/results").json()
    wall_s = round(time.perf_counter() - t0, 3)

    rows = res["frame_preview_rows"]
    expected_indices = list(range(0, 10, stride))
    actual_indices = [r["frame_idx"] for r in rows]
    assert actual_indices == expected_indices, (actual_indices, expected_indices)
    assert all("timestamp_s" in r and r["timestamp_s"] >= 0.0 for r in rows)

    return {
        "job_id": job_id,
        "runtime": res["runtime"],
        "model_variant": res["model_variant"],
        "resolution": res["resolution"],
        "stride": stride,
        "frames_processed": res["processing_metadata"]["frames_processed"],
        "frame_indices": actual_indices,
        "timestamps_s": [r["timestamp_s"] for r in rows],
        "avg_inference_time_ms": res["processing_metadata"]["avg_inference_time_ms"],
        "processing_fps": res["processing_metadata"]["processing_fps"],
        "total_processing_time_s": res["processing_metadata"]["total_processing_time_s"],
        "wall_time_s": wall_s,
        "memory_stats_mb": res["processing_metadata"]["memory_stats_mb"],
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "performance_optimization" / "integration"
    out_dir.mkdir(parents=True, exist_ok=True)

    startup_rss = model_registry.startup_rss
    with TestClient(app) as client:
        health = client.get("/health").json()
        model_loaded_rss = model_registry.model_loaded_rss

        full_cfg = yaml.safe_load(open(PROJECT_ROOT / "configs/ohe_structural_full.yaml", encoding="utf-8"))
        val_ds = OHEStructuralDataset(
            split="val",
            coco_json_path=PROJECT_ROOT / full_cfg["dataset"]["val_coco"],
            targets_dir=PROJECT_ROOT / full_cfg["dataset"]["targets_dir"],
        )
        val_bgr_list = [
            cv2.cvtColor(np.array(Image.open(resolve_image_path(im["file_name"], PROJECT_ROOT)).convert("RGB")), cv2.COLOR_RGB2BGR)
            for im in val_ds.images
        ]

        print("1/3 Running 88-frame API validation (PyTorch vs OpenVINO, 480x640 & 384x512)...", flush=True)
        val_results = []
        mem_snapshots: Dict[str, Any] = {
            "startup_rss_mb": startup_rss,
            "model_loaded_rss_mb": model_loaded_rss,
        }

        for rt in ("openvino", "pytorch"):
            for mname, mvar in (("full_multitask", "full_multitask_head_ac"), ("baseline", "baseline_head_ac")):
                for res_str in ("480x640", "384x512"):
                    rec = _eval_api_inference_on_val(val_ds, val_bgr_list, mname, rt, mvar, res_str)
                    val_results.append(rec)
                    if rt == "openvino" and mname == "full_multitask":
                        key = "batch1_480x640_rss" if res_str == "480x640" else "batch2_384x512_rss"
                        mem_snapshots[key] = get_process_rss_mb()
                    print(
                        f"[VAL] {rt} {mvar} ({res_str}): cs_iou={rec['carbon_strip_iou']}, "
                        f"cp_err={rec['cp_mean_error_px']} px, det={rec['cp_detection_rate']}, "
                        f"inf={rec['mean_inference_ms_per_frame']} ms/f",
                        flush=True,
                    )

        print("2/3 Running 10-frame video smoke test via FastAPI...", flush=True)
        src_vid = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
        with tempfile.TemporaryDirectory() as td:
            clip_path = Path(td) / "smoke_10frames.avi"
            cap = cv2.VideoCapture(str(src_vid))
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (640, 480))
            for _ in range(10):
                ok, frm = cap.read()
                assert ok
                writer.write(frm)
            cap.release()
            writer.release()
            clip_bytes = clip_path.read_bytes()

        smoke_runs = [
            _run_smoke_video_job(client, clip_bytes, "openvino", "full_multitask", "full_multitask_head_ac", "480x640", stride=1),
            _run_smoke_video_job(client, clip_bytes, "openvino", "full_multitask", "full_multitask_head_ac", "384x512", stride=2),
            _run_smoke_video_job(client, clip_bytes, "pytorch", "full_multitask", "full_multitask_head_ac", "480x640", stride=1),
        ]

        mem_snapshots["peak_inference_rss_mb"] = get_process_rss_mb()

    with open(out_dir / "integration_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "health": health,
                "validation_88_frames": val_results,
                "smoke_test_10_frames": smoke_runs,
            },
            f,
            indent=2,
        )

    with open(out_dir / "memory_report.json", "w", encoding="utf-8") as f:
        json.dump(mem_snapshots, f, indent=2)

    print(f"[DONE] Saved integration validation and memory reports to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
