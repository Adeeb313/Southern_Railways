"""Streaming video validation, metadata extraction, and frame decoding."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Generator, Optional, Tuple

import cv2
import numpy as np

from config import settings

OHE_SRC = settings.project_root / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from video_reader import LetterboxTransform, preprocess_frame_for_model  # noqa: E402


def _decode_fourcc(fourcc_int: int) -> str:
    if fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    s = "".join(c if 32 <= ord(c) < 127 else "" for c in chars).strip()
    return s or "unknown"


def probe_and_validate_video(video_path: Path) -> Dict[str, Any]:
    """Validates that the video opens, has valid dimensions, and decodes at least 1 frame."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV/FFmpeg could not open video container: {video_path.name}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC)))
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(f"Video contains no decodable frames: {video_path.name}")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
    finally:
        cap.release()

    duration_s = round(total_frames / fps, 3) if fps > 0 and total_frames > 0 else 0.0
    return {
        "filename": video_path.name,
        "file_size_bytes": video_path.stat().st_size,
        "container_format": video_path.suffix.lstrip(".").lower(),
        "video_codec": fourcc,
        "width": width,
        "height": height,
        "fps": round(fps, 3) if fps > 0 else 20.0,
        "total_frames": total_frames if total_frames > 0 else None,
        "duration_s": duration_s,
    }


def stream_video_frames(
    video_path: Path,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    stride: int = 1,
    target_size: Tuple[int, int] = (480, 640),
) -> Generator[Tuple[int, float, np.ndarray, Any, LetterboxTransform], None, None]:
    """
    Streams (frame_idx, timestamp_s, bgr_frame, model_tensor, letterbox_tfm)
    one frame at a time without holding decoded frames in RAM.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for streaming: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 20.0
    try:
        idx = 0
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if pos >= 0 and pos <= start_frame:
                idx = pos

        while True:
            if end_frame is not None and idx > end_frame:
                break
            if idx < start_frame or (idx - start_frame) % stride != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None:
                break
            tensor, tfm = preprocess_frame_for_model(bgr_frame, target_size=target_size)
            ts = round(idx / fps, 4)
            yield idx, ts, bgr_frame, tensor, tfm
            idx += 1
    finally:
        cap.release()
