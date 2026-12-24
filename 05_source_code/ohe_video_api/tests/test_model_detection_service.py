"""Phase 1 tests: ModelDetectionService statelessness, class mapping, Head C independence, and OpenVINO/PyTorch coordinate parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

API_DIR = Path(__file__).resolve().parents[1]
OHE_SRC = API_DIR.parent / "ohe_structural"
for p in (API_DIR, OHE_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.inference_service import run_batch_model_frames
from services.model_detection_service import ModelDetectionService, load_active_class_mapping
from utils.video_decoder import stream_video_frames
from video_reader import LetterboxTransform


def _gaussian_heatmap(h: int, w: int, px: int, py: int, peak: float = 0.94) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (peak * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * 2.8 ** 2))).astype(np.float32)


def test_class_mapping_statelessness_and_schema() -> None:
    cids = load_active_class_mapping()
    assert cids["bridge_structure"] == 1
    assert cids["cantilever_assembly"] == 2
    assert cids["carbon_strip"] == 3
    assert cids["contact_wire"] == 6
    assert cids["ohe_mast"] == 11

    svc = ModelDetectionService()
    seg = np.zeros((480, 640), dtype=np.uint8)
    seg[120:136, 180:460] = cids["carbon_strip"]
    seg[20:122, 358:362] = cids["contact_wire"]
    cp_hm = _gaussian_heatmap(480, 640, 360, 122, 0.93)
    tfm = LetterboxTransform(orig_width=640, orig_height=480, target_width=640, target_height=480, scale=1.0, pad_x=0, pad_y=0)

    out1 = svc.detect_frame(seg, cp_hm, tfm, "full_multitask", "openvino", "full_multitask_head_ac")
    required_keys = (
        "carbon_strip_valid",
        "carbon_strip_mask",
        "carbon_strip_endpoints",
        "carbon_strip_centerline",
        "carbon_strip_orientation",
        "carbon_strip_width_px",
        "carbon_strip_confidence",
        "contact_point_valid",
        "contact_point_x",
        "contact_point_y",
        "contact_point_confidence",
        "model_variant",
        "inference_status",
    )
    for k in required_keys:
        assert k in out1
    assert out1["carbon_strip_valid"] is True
    assert out1["carbon_strip_width_px"] == 280.0
    # Contact point must reflect Head C (360, 122), NOT strip midpoint (320, 120)
    assert out1["contact_point_valid"] is True
    assert abs(out1["contact_point_x"] - 360.0) < 0.6
    assert abs(out1["contact_point_y"] - 122.0) < 0.6
    assert out1["inference_status"] == "OK"

    # Immediately pass an empty frame -> must return invalid with ZERO holding or fabrication
    empty_seg = np.zeros((480, 640), dtype=np.uint8)
    empty_hm = np.zeros((480, 640), dtype=np.float32)
    out2 = svc.detect_frame(empty_seg, empty_hm, tfm, "full_multitask", "openvino", "full_multitask_head_ac")
    assert out2["carbon_strip_valid"] is False
    assert out2["contact_point_valid"] is False
    assert out2["contact_point_x"] is None
    assert out2["carbon_strip_width_px"] is None


def test_letterbox_640x480_coordinate_restoration_and_runtime_parity() -> None:
    svc = ModelDetectionService()
    cids = svc.class_ids
    # 384x512 scaled space (scale=0.8) -> original 640x480
    tfm_384 = LetterboxTransform(orig_width=640, orig_height=480, target_width=512, target_height=384, scale=0.8, pad_x=0, pad_y=0)
    seg_384 = np.zeros((384, 512), dtype=np.uint8)
    seg_384[96:109, 144:368] = cids["carbon_strip"]  # 180..460 x, 120..136 y in original 640x480
    hm_384 = _gaussian_heatmap(384, 512, 256, 98, 0.92)  # (320, 122.5) in original
    out = svc.detect_frame(seg_384, hm_384, tfm_384, "full_multitask", "openvino", "full_multitask_head_ac")
    assert out["carbon_strip_valid"] is True
    assert abs(out["carbon_strip_width_px"] - 280.0) <= 3.0
    assert out["contact_point_valid"] is True
    assert abs(out["contact_point_x"] - 320.0) <= 1.0
    assert abs(out["contact_point_y"] - 122.5) <= 1.0

    # Real frame OpenVINO FP32 vs PyTorch FP32 parity check
    vpath = Path(r"C:\AiSpry\02_raw_data\raw_videos\24_MAS-AJJ DN fast line-19_Dec_2025_02_48_28_PM.avi")
    if vpath.is_file():
        for _, _, _, tensor, tfm in stream_video_frames(vpath, start_frame=25220, end_frame=25220, stride=1, target_size=(480, 640)):
            ov = run_batch_model_frames("full_multitask", tensor, [tfm], runtime="openvino", model_variant="full_multitask_head_ac", resolution="480x640")[0]
            pt = run_batch_model_frames("full_multitask", tensor, [tfm], runtime="pytorch", model_variant="full_multitask_head_ac", resolution="480x640")[0]
            assert ov["carbon_strip_valid"] == pt["carbon_strip_valid"] is True
            assert abs(ov["carbon_strip_width_px"] - pt["carbon_strip_width_px"]) <= 1.0
            assert ov["contact_point_valid"] == pt["contact_point_valid"] is True
            assert abs(ov["contact_point_x"] - pt["contact_point_x"]) <= 0.5
            assert abs(ov["contact_point_y"] - pt["contact_point_y"]) <= 0.5
