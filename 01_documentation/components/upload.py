"""
components/upload.py
======================
The "Upload Video" section: file picker (any of the supported formats,
never restricted to just MP4), validation, metadata display, and the
Start Analysis button.

This module only handles the UI + validation + saving to disk. It never
calls the detection pipeline itself -- app.py does that via
pipeline.run_analysis.run_analysis(), keeping this component reusable even
if the orchestration changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import streamlit as st

import config
from utils import file_handler
from utils.video_utils import VideoInfo, probe_video


@dataclass
class UploadOutcome:
    ready_to_analyze: bool
    video_path: Optional[str] = None
    video_name: Optional[str] = None
    video_info: Optional[VideoInfo] = None
    start_frame: int = 0
    end_frame: Optional[int] = None
    model_mode: str = "full_multitask"
    stride: int = 1
    runtime: str = "openvino"
    model_variant: str = "full_multitask_head_ac"
    resolution: str = "480x640"


def render_upload() -> UploadOutcome:
    st.subheader("Upload Video")
    st.caption(
        "Supported formats: " +
        ", ".join(f.upper() for f in config.SUPPORTED_VIDEO_FORMATS) +
        "  ·  Max size: 2 GB (2,048 MB)")

    uploaded = st.file_uploader(
        "Drag and drop a locomotive-mounted OHE monitoring video",
        type=config.SUPPORTED_VIDEO_FORMATS,
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">🎬</div>
                <div>No video uploaded yet. Drop a file above to begin.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return UploadOutcome(ready_to_analyze=False)

    size_bytes = uploaded.size
    validation = file_handler.validate_upload(uploaded.name, size_bytes)
    if not validation.ok:
        st.error(f"⚠️ Unable to process this video. {validation.reason}")
        return UploadOutcome(ready_to_analyze=False)

    # Save immediately so we can probe real metadata (duration/resolution/fps).
    session_id = st.session_state.get("session_id")
    if session_id is None:
        st.error("Internal error: no active session. Click **New Analysis** "
                 "to start one.")
        return UploadOutcome(ready_to_analyze=False)

    cache_key = f"{session_id}:{uploaded.name}:{size_bytes}"
    cached_path = st.session_state.get("_uploaded_video_path") or ""
    if st.session_state.get("_upload_cache_key") != cache_key or not os.path.isfile(cached_path):
        video_path = file_handler.save_uploaded_file(uploaded, session_id)
        st.session_state["_upload_cache_key"] = cache_key
        st.session_state["_uploaded_video_path"] = video_path
        st.session_state["_uploaded_video_name"] = uploaded.name
    video_path = st.session_state["_uploaded_video_path"]
    video_name = st.session_state["_uploaded_video_name"]

    info = probe_video(video_path)

    st.success("✅ Video uploaded")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("File name", _truncate(video_name, 18))
    with c2:
        st.metric("File size", file_handler.human_size(size_bytes))
    with c3:
        st.metric("Format", validation.extension.upper())
    with c4:
        st.metric("Resolution", info.resolution if info.ok else "Unknown")

    c5, c6, c7 = st.columns(3)
    with c5:
        st.metric("Duration", info.duration_str if info.ok else "Unknown")
    with c6:
        st.metric("FPS", f"{info.fps:.1f}" if info.ok and info.fps else "Unknown")
    with c7:
        st.metric("Frames", f"{info.frame_count:,}" if info.ok and info.frame_count
                  else "Unknown")

    if not info.ok:
        st.warning(
            "⚠️ Could not fully read this video's metadata "
            f"({info.error or 'unknown reason'}). You can still try to "
            "analyze it.")

    # Manual frame range. Frame 0 is the first frame and both endpoints
    # are inclusive. This replaces the old 2,500/whole-video radio choice.
    max_frame = max(0, int(info.frame_count) - 1) if info.ok and info.frame_count else 0

    f1, f2 = st.columns(2)
    with f1:
        start_frame = st.number_input(
            "Start frame",
            min_value=0,
            max_value=max_frame if info.ok and info.frame_count else 10_000_000,
            value=0,
            step=1,
            key=f"start_frame_{session_id}",
            help="First frame to process. Frame 0 is the first video frame.",
        )
    with f2:
        default_end = max_frame if info.ok and info.frame_count else 2_499
        end_frame = st.number_input(
            "End frame",
            min_value=0,
            max_value=max_frame if info.ok and info.frame_count else 10_000_000,
            value=default_end,
            step=1,
            key=f"end_frame_{session_id}",
            help="Last frame to process. The end frame is included.",
        )

    start_frame = int(start_frame)
    end_frame = int(end_frame)

    c_mode, c_stride = st.columns([2, 1])
    with c_mode:
        model_label = st.radio(
            "OHE Structural Model Mode",
            options=[
                "Full Multi-Task (Fast Head A+C)",
                "Baseline (Head A+C)",
                "Full Multi-Task (All Heads A+B+C)",
                "Both Models Comparison",
            ],
            index=0,
            horizontal=True,
            key=f"model_mode_{session_id}",
            help="Select Baseline (Head A+C), Full Multi-Task fast Head A+C, Full Multi-Task All Heads (includes Head B), or side-by-side Comparison.",
        )
    with c_stride:
        stride = st.selectbox(
            "Frame Stride (1 = Every Frame)",
            options=[1, 2, 5, 10, 20],
            index=0,
            key=f"stride_{session_id}",
            help="Default 1 processes every frame for smooth, continuous tracking. Higher strides (2, 5, 10, 20) run as fast preview.",
        )

    c_rt, c_res = st.columns(2)
    with c_rt:
        rt_label = st.radio(
            "Inference Runtime",
            options=["OpenVINO CPU (Fast Default)", "PyTorch CPU"],
            index=0,
            horizontal=True,
            key=f"runtime_{session_id}",
            help="OpenVINO FP32 on CPU provides ~2.3x speedup with identical accuracy. PyTorch CPU is available as fallback.",
        )
    with c_res:
        res_label = st.radio(
            "Processing Resolution",
            options=["480 × 640 (Default, Batch 1)", "384 × 512 (Fast Mode, Batch 2)"],
            index=0,
            horizontal=True,
            key=f"resolution_{session_id}",
            help="480x640 preserves native accuracy; 384x512 (Batch 2) runs ~1.4x faster while restoring coordinates to original video size.",
        )

    mode_map = {
        "Baseline (Head A+C)": ("baseline", "baseline_head_ac"),
        "Full Multi-Task (Fast Head A+C)": ("full_multitask", "full_multitask_head_ac"),
        "Full Multi-Task (All Heads A+B+C)": ("full_multitask", "full_multitask_all_heads"),
        "Both Models Comparison": ("both", "full_multitask_head_ac"),
    }
    selected_model_mode, selected_variant = mode_map[model_label]
    selected_runtime = "openvino" if rt_label.startswith("OpenVINO") else "pytorch"
    selected_resolution = "384x512" if res_label.startswith("384") else "480x640"

    if end_frame < start_frame:
        st.error("End frame must be greater than or equal to Start frame.")
        start = False
    else:
        frame_count_selected = ((end_frame - start_frame) // int(stride)) + 1
        if selected_runtime == "openvino":
            sec_per_frame = 0.16 if selected_resolution == "384x512" else 0.23
        else:
            sec_per_frame = 0.35 if selected_resolution == "384x512" else 0.54
        if selected_model_mode == "both":
            sec_per_frame *= 2.0
        est_sec = frame_count_selected * sec_per_frame
        est_min = est_sec / 60.0
        st.info(
            f"Selected range: frames {start_frame:,} → {end_frame:,} · Stride: **{stride}** "
            f"(**{frame_count_selected:,}** frames, est. ~{est_min:.1f} min) · "
            f"Runtime: **{selected_runtime}** · Model: **{selected_variant}** · Resolution: **{selected_resolution}**."
        )
        start = st.button(
            "▶️  Start Analysis",
            type="primary",
            use_container_width=True,
        )

    return UploadOutcome(
        ready_to_analyze=start,
        video_path=video_path,
        video_name=video_name,
        video_info=info,
        start_frame=start_frame,
        end_frame=end_frame,
        model_mode=selected_model_mode,
        stride=int(stride),
        runtime=selected_runtime,
        model_variant=selected_variant,
        resolution=selected_resolution,
    )


def _truncate(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"
