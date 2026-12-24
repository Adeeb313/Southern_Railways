"""Unit tests for Phase 1 OHE Structural video reader and inference decoding."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from video_inference import decode_contact_point
from video_reader import (
    LetterboxTransform,
    extract_video_metadata,
    iter_video_frames,
    preprocess_frame_for_model,
)


def test_letterbox_preprocessing_and_inverse_mapping():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tensor, tfm = preprocess_frame_for_model(frame)
    assert tensor.shape == (1, 3, 480, 640)
    assert tfm.scale == 640 / 1920
    assert tfm.pad_x == 0
    assert tfm.pad_y == 60  # (480 - 360) // 2
    xo, yo = tfm.map_point_to_original(320.0, 240.0)
    assert abs(xo - 960.0) < 1e-3
    assert abs(yo - 540.0) < 1e-3


def test_decode_contact_point_detection_and_failure():
    tfm = LetterboxTransform(640, 480, 640, 480, 1.0, 0, 0)
    low_logits = torch.full((1, 1, 480, 640), -5.0)  # sigmoid < 0.01 < 0.30
    _, x, y, conf, det = decode_contact_point(low_logits, tfm)
    assert det is False
    assert x is None and y is None
    assert conf < 0.30

    high_logits = torch.full((1, 1, 480, 640), -5.0)
    high_logits[0, 0, 120, 300] = 3.0  # sigmoid ~= 0.95
    _, x2, y2, conf2, det2 = decode_contact_point(high_logits, tfm)
    assert det2 is True
    assert x2 == 300.0 and y2 == 120.0
    assert conf2 > 0.9


def test_synthetic_avi_metadata_and_stride(tmp_path: Path):
    vid = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (640, 480))
    for i in range(6):
        img = np.full((480, 640, 3), i * 30, dtype=np.uint8)
        writer.write(img)
    writer.release()

    meta = extract_video_metadata(vid, stride=2, max_frames=2)
    assert meta.width == 640 and meta.height == 480
    assert meta.fps == 10.0
    frames = list(iter_video_frames(vid, stride=2, max_frames=2))
    assert [(idx, ts) for idx, ts, _ in frames] == [(0, 0.0), (2, 0.2)]
