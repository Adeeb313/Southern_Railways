"""
video_reader.py
---------------
Video metadata extraction, frame sampling, aspect-ratio-preserving preprocessing
(reusing ImageNet normalization from `dataset.py`), and inverse coordinate mapping
for the OHE Structural Understanding video inference pipeline.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Generator, Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from dataset import IMAGENET_MEAN, IMAGENET_STD

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov"}
MODEL_INPUT_HEIGHT = 480
MODEL_INPUT_WIDTH = 640


@dataclass
class VideoMetadata:
    video_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    stride: int
    start_frame: int
    max_frames: Optional[int]


@dataclass
class LetterboxTransform:
    orig_width: int
    orig_height: int
    target_width: int
    target_height: int
    scale: float
    pad_x: int
    pad_y: int

    def map_point_to_original(self, x_model: float, y_model: float) -> Tuple[float, float]:
        """Maps a coordinate in model (640x480) space back to original video resolution."""
        x_orig = (x_model - self.pad_x) / self.scale
        y_orig = (y_model - self.pad_y) / self.scale
        x_orig = float(np.clip(x_orig, 0.0, max(0, self.orig_width - 1)))
        y_orig = float(np.clip(y_orig, 0.0, max(0, self.orig_height - 1)))
        return x_orig, y_orig


def extract_video_metadata(
    video_path: Path,
    stride: int = 1,
    start_frame: int = 0,
    max_frames: Optional[int] = None,
) -> VideoMetadata:
    """Opens video and reads width, height, FPS, frame count, and duration."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{video_path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    if stride < 1:
        raise ValueError(f"Stride must be >= 1, got {stride}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = round(total_frames / fps, 4) if fps > 0 and total_frames > 0 else 0.0
    finally:
        cap.release()

    return VideoMetadata(
        video_path=str(video_path.resolve()),
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_s=duration_s,
        stride=stride,
        start_frame=start_frame,
        max_frames=max_frames,
    )


def save_video_metadata(meta: VideoMetadata, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=2)


def preprocess_frame_for_model(
    bgr_frame: np.ndarray,
    target_size: Tuple[int, int] = (MODEL_INPUT_HEIGHT, MODEL_INPUT_WIDTH),
) -> Tuple[torch.Tensor, LetterboxTransform]:
    """
    Converts BGR frame to normalized [1, 3, 480, 640] tensor using the exact
    ImageNet mean/std from `dataset.py`. Preserves aspect ratio via letterboxing
    when input dimensions differ from (640, 480).
    """
    orig_h, orig_w = bgr_frame.shape[:2]
    target_h, target_w = target_size
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    if (orig_h, orig_w) == (target_h, target_w):
        resized = rgb
        transform = LetterboxTransform(orig_w, orig_h, target_w, target_h, 1.0, 0, 0)
    else:
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        resized = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        resized[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = scaled
        transform = LetterboxTransform(orig_w, orig_h, target_w, target_h, scale, pad_x, pad_y)

    rgb_f32 = resized.astype(np.float32) / 255.0
    img_chw = rgb_f32.transpose(2, 0, 1)
    img_norm = (img_chw - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_norm).unsqueeze(0)
    return tensor, transform


def iter_video_frames(
    video_path: Path,
    stride: int = 1,
    start_frame: int = 0,
    max_frames: Optional[int] = None,
) -> Generator[Tuple[int, float, np.ndarray], None, None]:
    """Yields (original_frame_idx, timestamp_s, bgr_frame) in strict sequential order."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    try:
        frame_idx = 0
        yielded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx >= start_frame and (frame_idx - start_frame) % stride == 0:
                timestamp_s = round(frame_idx / fps, 6)
                yield frame_idx, timestamp_s, frame
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()
