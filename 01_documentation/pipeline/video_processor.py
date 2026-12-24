"""
video_processor.py
==================
STEP 1 - video input.

Reads the source video frame by frame, preserving the ORIGINAL frame number and
timestamp. No frame is dropped because detection looks hard; the only skipping
possible is an explicit, user-requested frame_stride (default 1 = every frame).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class FramePacket:
    """One frame plus its immutable identity."""
    frame_number: int          # index in the ORIGINAL file, 0-based
    timestamp_s: float         # seconds from start of the ORIGINAL file
    frame: np.ndarray          # BGR image at native resolution
    proc_frame: np.ndarray     # BGR image used for processing (may be scaled)
    scale: float               # proc_frame -> native multiplier

    @property
    def timestamp_str(self) -> str:
        ms = int(round(self.timestamp_s * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


class VideoReader:
    def __init__(self, path: str, cfg: Config):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Input video not found: {path}")
        self.path = path
        self.cfg = cfg
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"OpenCV could not open the video: {path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 0.1:
            log.warning("Source FPS unavailable, falling back to %.2f",
                        cfg.video.fallback_fps)
            self.fps = cfg.video.fallback_fps

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        log.info("Video: %s", os.path.basename(path))
        log.info("  resolution : %dx%d", self.width, self.height)
        log.info("  fps        : %.3f", self.fps)
        log.info("  frames     : %s",
                 self.total_frames if self.total_frames > 0 else "unknown")

    # ------------------------------------------------------------------
    def __iter__(self) -> Iterator[FramePacket]:
        vc = self.cfg.video
        scale = max(0.1, min(1.0, vc.process_scale))
        index = -1

        if vc.start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, vc.start_frame)
            index = vc.start_frame - 1

        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            index += 1

            if index < vc.start_frame:
                continue
            if vc.end_frame >= 0 and index > vc.end_frame:
                break
            if vc.frame_stride > 1 and ((index - vc.start_frame) % vc.frame_stride):
                continue

            # Timestamp from the container when available, else from fps.
            pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms and pos_ms > 0:
                ts = pos_ms / 1000.0
            else:
                ts = index / self.fps

            if scale < 0.999:
                proc = cv2.resize(frame, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA)
            else:
                proc = frame

            yield FramePacket(
                frame_number=index,
                timestamp_s=ts,
                frame=frame,
                proc_frame=proc,
                scale=1.0 / scale if scale > 0 else 1.0,
            )

    # ------------------------------------------------------------------
    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class VideoWriter:
    """Thin wrapper that opens lazily on the first frame."""

    def __init__(self, path: str, fps: float, fourcc: str = "mp4v"):
        self.path = path
        self.fps = fps if fps > 0.1 else 25.0
        self.fourcc = fourcc
        self.writer: Optional[cv2.VideoWriter] = None
        self.size: Optional[Tuple[int, int]] = None
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        if self.writer is None:
            h, w = frame.shape[:2]
            self.size = (w, h)
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
            self.writer = cv2.VideoWriter(self.path, fourcc, self.fps, self.size)
            if not self.writer.isOpened():
                raise RuntimeError(
                    f"Could not open VideoWriter for {self.path}. "
                    f"Try a different fourcc (output.fourcc), e.g. 'avc1' or 'XVID'."
                )
            log.info("Writing annotated video -> %s (%dx%d @ %.2f fps)",
                     self.path, w, h, self.fps)
        self.writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
