"""Comprehensive unit, API, E2E, and benchmark tests for ohe_video_api."""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
API_ROOT = PROJECT_ROOT / "05_source_code" / "ohe_video_api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from config import settings  # noqa: E402
from main import app  # noqa: E402
from services.inference_service import run_single_model_frame  # noqa: E402
from services.tracking_service import ContactPointTracker  # noqa: E402
from services.upload_service import UploadService  # noqa: E402
from utils.validators import sanitize_filename, validate_upload_params  # noqa: E402
from video_reader import preprocess_frame_for_model  # noqa: E402


def test_upload_validation_and_2gb_limits():
    for ext in ("test.mp4", "test.avi", "test.mov", "test.mkv"):
        ok, err = validate_upload_params(ext, 1024)
        assert ok and err == ""
    ok_bad, _ = validate_upload_params("bad.txt", 1024)
    assert not ok_bad
    ok_over, _ = validate_upload_params("huge.mp4", (2 * 1024 * 1024 * 1024) + 1)
    assert not ok_over
    assert sanitize_filename("../../evil video?.mp4") == "evil_video.mp4"


def test_streamlit_config_and_api_client_integration():
    import importlib.util

    doc_dir = PROJECT_ROOT / "01_documentation"
    toml_text = (doc_dir / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "maxUploadSize = 2048" in toml_text

    cfg_spec = importlib.util.spec_from_file_location("st_config", str(doc_dir / "config.py"))
    st_cfg = importlib.util.module_from_spec(cfg_spec)
    cfg_spec.loader.exec_module(st_cfg)
    assert st_cfg.MAX_UPLOAD_SIZE_MB == 2048

    sys.modules["config"] = st_cfg
    api_spec = importlib.util.spec_from_file_location("st_api_client", str(doc_dir / "utils" / "api_client.py"))
    api_client = importlib.util.module_from_spec(api_spec)
    api_spec.loader.exec_module(api_client)
    assert hasattr(api_client, "upload_video_chunked")
    assert hasattr(api_client, "create_job")
    assert hasattr(api_client, "get_job_progress")


def test_chunked_upload_session_and_edge_cases(tmp_path: Path):
    svc = UploadService(tmp_dir=tmp_path)
    payload = b"0123456789ABCDEF"
    meta = svc.init_upload("sample.avi", total_size_bytes=len(payload), total_chunks=2)
    uid = meta["upload_id"]

    # Incomplete check
    svc.save_chunk(uid, 0, payload[:8])
    try:
        svc.complete_upload(uid)
        assert False, "Expected ValueError on incomplete upload"
    except ValueError:
        pass

    # Duplicate chunk idempotency + completion
    svc.save_chunk(uid, 0, payload[:8])
    svc.save_chunk(uid, 1, payload[8:])
    done = svc.complete_upload(uid)
    assert done["status"] == "UPLOADED"
    assert Path(done["assembled_path"]).read_bytes() == payload


def test_kalman_tracker_lifecycle():
    trk = ContactPointTracker(max_missed_frames=2, max_jump_px=50.0)
    r1 = trk.update(True, 300.0, 150.0, 0.95)
    assert r1["track_id"] == 1 and r1["tracking_status"] == "TRACKING"
    r2 = trk.update(True, 304.0, 151.0, 0.92)
    assert r2["track_id"] == 1 and r2["tracking_status"] == "TRACKING"
    # 1 missed frame -> PREDICTING
    r3 = trk.update(False, None, None, 0.10)
    assert r3["tracking_status"] == "PREDICTING" and r3["tracked_x"] is not None
    # Exceed max_missed_frames -> LOST
    trk.update(False, None, None, 0.10)
    r5 = trk.update(False, None, None, 0.10)
    assert r5["tracking_status"] == "LOST" and r5["tracked_x"] is None
    # Sudden jump -> new track_id + track_reset
    r6 = trk.update(True, 100.0, 100.0, 0.90)
    assert r6["track_id"] == 2 and r6["track_reset"] is True


def test_models_and_pantograph_suppression():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, tfm = preprocess_frame_for_model(frame)
    for mode in ("baseline", "full_multitask"):
        res = run_single_model_frame(mode, tensor, tfm)
        assert res["carbon_strip_mask"].shape == (480, 640)
        assert settings.pantograph_class_id not in res["internal_active_class_ids"]


def test_fastapi_e2e_real_video_clip_and_benchmark(tmp_path: Path):
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Extract a 6-frame real AVI clip from the inspection video
    src_vid = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
    clip_path = tmp_path / "real_6frames.avi"
    cap = cv2.VideoCapture(str(src_vid))
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (640, 480))
    for _ in range(6):
        ok, frm = cap.read()
        assert ok
        writer.write(frm)
    cap.release()
    writer.release()

    raw_bytes = clip_path.read_bytes()
    t0 = time.perf_counter()
    init_r = client.post("/uploads/init", json={
        "filename": "real_6frames.avi",
        "total_size_bytes": len(raw_bytes),
        "total_chunks": 1,
    })
    assert init_r.status_code == 200
    uid = init_r.json()["upload_id"]

    put_r = client.put(
        f"/uploads/{uid}/chunks/0",
        files={"file": ("chunk_0", io.BytesIO(raw_bytes), "application/octet-stream")},
    )
    assert put_r.status_code == 200
    comp_r = client.post(f"/uploads/{uid}/complete", json={"expected_size_bytes": len(raw_bytes)})
    assert comp_r.status_code == 200
    upload_s = time.perf_counter() - t0

    t_job_req = time.perf_counter()
    job_r = client.post("/jobs", json={"upload_id": uid, "model_mode": "both", "start_frame": 0, "end_frame": 5, "stride": 1})
    assert job_r.status_code == 200
    ack_ms = (time.perf_counter() - t_job_req) * 1000.0
    job_id = job_r.json()["job_id"]

    # Poll until completed
    for _ in range(120):
        pr = client.get(f"/jobs/{job_id}/progress").json()
        if pr["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.5)
    assert pr["status"] == "COMPLETED", pr

    res_r = client.get(f"/jobs/{job_id}/results")
    assert res_r.status_code == 200
    res = res_r.json()
    assert res["processing_metadata"]["frames_processed"] == 6

    for key in ("video", "csv", "metadata", "summary_json", "report", "all"):
        dl = client.get(f"/jobs/{job_id}/download/{key}")
        assert dl.status_code == 200 and len(dl.content) > 0

    zf = zipfile.ZipFile(io.BytesIO(client.get(f"/jobs/{job_id}/download/all").content))
    assert "annotated_output.mp4" in zf.namelist()
    assert "detection_tracking.csv" in zf.namelist()

    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    print(f"BENCHMARK: upload_s={upload_s:.3f} ack_ms={ack_ms:.1f} proc_s={res['processing_metadata']['total_processing_time_s']} avg_inf_ms={res['processing_metadata']['avg_inference_time_ms']} rss_mb={rss_mb:.1f}")


def test_openvino_startup_and_fast_mode_e2e(tmp_path: Path):
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["default_runtime"] == "openvino"
        assert hj["openvino_verified"] is True
        assert hj["startup_rss_mb"] > 0
        assert hj["model_loaded_rss_mb"] > 0

        src_vid = PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi"
        clip_path = tmp_path / "real_5frames.avi"
        cap = cv2.VideoCapture(str(src_vid))
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (640, 480))
        for _ in range(5):
            ok, frm = cap.read()
            assert ok
            writer.write(frm)
        cap.release()
        writer.release()

        raw_bytes = clip_path.read_bytes()
        uid = client.post("/uploads/init", json={
            "filename": "real_5frames.avi",
            "total_size_bytes": len(raw_bytes),
            "total_chunks": 1,
        }).json()["upload_id"]
        client.put(
            f"/uploads/{uid}/chunks/0",
            files={"file": ("chunk_0", io.BytesIO(raw_bytes), "application/octet-stream")},
        )
        client.post(f"/uploads/{uid}/complete", json={"expected_size_bytes": len(raw_bytes)})

        job_r = client.post("/jobs", json={
            "upload_id": uid,
            "model_mode": "full_multitask",
            "runtime": "openvino",
            "model_variant": "full_multitask_head_ac",
            "resolution": "384x512",
            "start_frame": 0,
            "end_frame": 4,
            "stride": 2,
        })
        assert job_r.status_code == 200
        job_id = job_r.json()["job_id"]

        for _ in range(120):
            pr = client.get(f"/jobs/{job_id}/progress").json()
            if pr["status"] in ("COMPLETED", "FAILED"):
                break
            time.sleep(0.3)
        assert pr["status"] == "COMPLETED", pr

        res = client.get(f"/jobs/{job_id}/results").json()
        assert res["runtime"] == "openvino"
        assert res["model_variant"] == "full_multitask_head_ac"
        assert res["resolution"] == "384x512"
        assert res["processing_metadata"]["frames_processed"] == 3
        assert [r["frame_idx"] for r in res["frame_preview_rows"]] == [0, 2, 4]
        assert res["processing_metadata"]["memory_stats_mb"]["peak_inference_rss_mb"] > 0


def test_no_silent_runtime_fallback_on_error():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, tfm = preprocess_frame_for_model(frame)
    try:
        run_single_model_frame(
            "full_multitask",
            tensor,
            tfm,
            runtime="openvino",
            model_variant="nonexistent_variant",
            resolution="480x640",
        )
        assert False, "Expected ValueError without silent fallback"
    except ValueError:
        pass

