"""
utils/video_utils.py
=====================
Video metadata probing and browser-compatibility conversion.

The CV pipeline can create an OpenCV `mp4v`/MPEG-4 Part 2 file. VLC may play
that file while Chrome/Edge/Safari fail to play it in an HTML5 video element.
The application therefore creates a separate H.264 + yuv420p + faststart MP4
for browser playback.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from utils.logging_utils import get_logger

log = get_logger("video_utils")


@dataclass
class VideoInfo:
    ok: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_s: float = 0.0
    error: str = ""

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}" if self.ok else "--"

    @property
    def duration_str(self) -> str:
        if not self.ok or self.duration_s <= 0:
            return "--"
        s = int(self.duration_s)
        h, s = divmod(s, 3600)
        m, s = divmod(s, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def probe_video(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return VideoInfo(ok=False, error="OpenCV could not open this file.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (
            frame_count / fps if fps > 0.1 and frame_count > 0 else 0.0
        )

        if width <= 0 or height <= 0:
            return VideoInfo(
                ok=False,
                error=(
                    "Could not read video dimensions; the file may be corrupt "
                    "or use an unsupported codec."
                ),
            )

        return VideoInfo(
            ok=True,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_s=duration,
        )
    except Exception as exc:
        log.exception("probe_video failed for %s", path)
        return VideoInfo(ok=False, error=str(exc))
    finally:
        cap.release()


def _find_ffmpeg() -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_browser_compatible_video(path: str) -> Optional[str]:
    """
    Create `<name>_web.mp4` encoded as H.264/yuv420p with +faststart.

    The source is never overwritten. If conversion cannot be performed, the
    source path is returned so the analysis result remains downloadable.
    """
    if not path or not os.path.isfile(path):
        log.warning("Processed video does not exist: %s", path)
        return None

    source = os.path.abspath(path)
    src = Path(source)
    target = src.with_name(f"{src.stem}_web.mp4")

    if target.is_file() and target.stat().st_size > 0:
        return str(target)

    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        log.error(
            "FFmpeg unavailable. Install imageio-ffmpeg or add ffmpeg to PATH."
        )
        return source

    temp_target = Path(str(target) + ".tmp.mp4")
    if temp_target.exists():
        try:
            temp_target.unlink()
        except OSError:
            pass

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", source,
        "-map", "0:v:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(temp_target),
    ]

    try:
        completed = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        if (
            completed.returncode != 0
            or not temp_target.is_file()
            or temp_target.stat().st_size <= 0
        ):
            log.error(
                "Browser conversion failed for %s: %s",
                source,
                completed.stderr[-3000:],
            )
            try:
                temp_target.unlink()
            except OSError:
                pass
            return source

        os.replace(temp_target, target)
        log.info("Browser-compatible video created: %s", target)
        return str(target)

    except Exception:
        log.exception("Unexpected browser video conversion error for %s", source)
        try:
            temp_target.unlink()
        except OSError:
            pass
        return source
