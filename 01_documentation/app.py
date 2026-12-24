"""
app.py
======
Railway Contact Wire Monitoring & Detection System -- main entrypoint.

Run with:
    streamlit run app.py

This file only handles page layout, navigation and session-state routing.
All detection happens behind pipeline.run_analysis.run_analysis(); all UI
pieces live in components/. See README.md for setup and architecture notes.
"""

from __future__ import annotations

import os

import streamlit as st

import config
from components import alerts, dashboard, header, results, sidebar, upload
from database import history
from utils import file_handler
from utils.logging_utils import get_logger

log = get_logger("app")

st.set_page_config(
    page_title=config.APP_NAME,
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

history.init_db()
header.inject_global_styles()


# --------------------------------------------------------------------------
# Session-state bootstrap
# --------------------------------------------------------------------------
def _start_new_session() -> None:
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.session_state["session_id"] = file_handler.new_session_id()
    st.session_state["active_mode"] = "live"
    st.session_state["view"] = "upload"
    st.session_state["result"] = None
    st.session_state["historical_session_id"] = None
    st.session_state["historical_result"] = None
    st.session_state["_upload_cache_key"] = None
    st.session_state["_uploaded_video_path"] = None
    st.session_state["_uploaded_video_name"] = None
    st.session_state["_pending_video_path"] = None
    st.session_state["_pending_video_name"] = None
    st.session_state["_pending_start_frame"] = 0
    st.session_state["_pending_end_frame"] = None
    st.session_state["_pending_model_mode"] = "full_multitask"
    st.session_state["_pending_stride"] = 1
    st.session_state["_pending_runtime"] = "openvino"
    st.session_state["_pending_model_variant"] = "full_multitask_head_ac"
    st.session_state["_pending_resolution"] = "480x640"


if "session_id" not in st.session_state:
    _start_new_session()


# --------------------------------------------------------------------------
# Sidebar (may request navigation)
# --------------------------------------------------------------------------
nav_action = sidebar.render_sidebar()

if nav_action == "new_analysis":
    _start_new_session()
    st.rerun()

elif nav_action and nav_action.startswith("rename:"):
    session_id = nav_action.split(":", 1)[1]
    record = history.get_session(session_id)
    if record and session_id == st.session_state.get("session_id"):
        st.session_state["result"] = record.result
    st.rerun()

elif nav_action and nav_action.startswith("delete:"):
    session_id = nav_action.split(":", 1)[1]
    if session_id == st.session_state.get("session_id"):
        _start_new_session()
    st.rerun()

elif nav_action and nav_action.startswith("load:"):
    historical_id = nav_action.split(":", 1)[1]
    record = history.get_session(historical_id)
    if record is None:
        st.warning("That session could not be found; it may have been removed.")
    else:
        st.session_state["active_mode"] = "historical"
        st.session_state["historical_session_id"] = record.session_id
        st.session_state["historical_result"] = record.result
        st.session_state["result"] = record.result
        st.session_state["_upload_cache_key"] = None
        st.session_state["_uploaded_video_path"] = None
        st.session_state["_uploaded_video_name"] = None
        st.session_state["_pending_video_path"] = None
        st.session_state["_pending_video_name"] = None
        st.session_state["_pending_start_frame"] = 0
        st.session_state["_pending_end_frame"] = None
        st.session_state["view"] = (
            "results" if record.status in ("COMPLETED", "FAILED") and record.result
            else "upload"
        )
    st.rerun()


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
result = st.session_state.get("result")
current_view = st.session_state.get("view", "upload")

if current_view == "processing":
    header.render_header(status="processing")
elif result is not None:
    status = "completed" if result.get("status") == "completed" else "failed"
    header.render_header(status=status, mode=result.get("mode"))
else:
    header.render_header(status="idle")


# --------------------------------------------------------------------------
# Main routing
# --------------------------------------------------------------------------
if current_view == "upload":
    outcome = upload.render_upload()

    if outcome.ready_to_analyze and outcome.video_path:
        st.session_state["view"] = "processing"
        st.session_state["active_mode"] = "live"
        st.session_state["_pending_video_path"] = outcome.video_path
        st.session_state["_pending_video_name"] = outcome.video_name
        st.session_state["_pending_start_frame"] = outcome.start_frame
        st.session_state["_pending_end_frame"] = outcome.end_frame
        st.session_state["_pending_model_mode"] = outcome.model_mode
        st.session_state["_pending_stride"] = outcome.stride
        st.session_state["_pending_runtime"] = outcome.runtime
        st.session_state["_pending_model_variant"] = outcome.model_variant
        st.session_state["_pending_resolution"] = outcome.resolution
        st.rerun()

elif current_view == "processing":
    video_path = st.session_state.get("_pending_video_path")
    video_name = st.session_state.get("_pending_video_name")
    start_frame = st.session_state.get("_pending_start_frame", 0)
    end_frame = st.session_state.get("_pending_end_frame")
    model_mode = st.session_state.get("_pending_model_mode", "full_multitask")
    stride = st.session_state.get("_pending_stride", 1)
    runtime = st.session_state.get("_pending_runtime", "openvino")
    model_variant = st.session_state.get("_pending_model_variant", "full_multitask_head_ac")
    resolution = st.session_state.get("_pending_resolution", "480x640")
    session_id = st.session_state["session_id"]

    if not video_path or not os.path.isfile(video_path):
        st.error("The uploaded video could not be found. Please upload it again.")
        if st.button("Back to Upload"):
            _start_new_session()
            st.rerun()
    else:
        history.create_session(session_id, video_name)
        history.update_session(session_id, status="PROCESSING")

        paths = file_handler.session_paths(session_id)
        try:
            run_result = dashboard.render_processing(
                video_path, video_name, paths["output_dir"],
                start_frame=start_frame,
                end_frame=end_frame,
                model_mode=model_mode,
                stride=stride,
                runtime=runtime,
                model_variant=model_variant,
                resolution=resolution)
        except Exception as exc:  # last-resort guard so the UI never hard-crashes
            log.exception("Unhandled error during analysis")
            run_result = {
                "status": "failed",
                "error": f"Unexpected error: {exc}",
                "mode": "REAL",
                "video_name": video_name,
                "video_info": {}, "processing_duration_s": 0.0,
                "total_frames": 0, "contact_wire_detections": 0,
                "contact_point_detections": 0, "mast_detections": 0,
                "metrics": {}, "alerts": [],
                "alert_summary": {"total": 0, "critical": 0, "warning": 0},
                "outputs": {}, "frame_rows": [],
            }
        finally:
            # Always clean up the temporary source video, even on failure, and clear stale cache keys
            st.session_state.pop("_upload_cache_key", None)
            st.session_state.pop("_uploaded_video_path", None)
            if hasattr(file_handler, "cleanup_temporary_source"):
                try:
                    file_handler.cleanup_temporary_source(session_id)
                except Exception:
                    pass

        db_status = "COMPLETED" if run_result.get("status") == "completed" else "FAILED"
        history.update_session(
            session_id, status=db_status, mode=run_result.get("mode", "REAL"),
            error_message=run_result.get("error") or "", result=run_result)

        # Persist session metadata
        if hasattr(file_handler, "save_session_metadata"):
            try:
                file_handler.save_session_metadata(session_id, {
                    "session_id": session_id,
                    "video_name": video_name,
                    "status": db_status,
                    "mode": run_result.get("mode", "REAL"),
                    "processing_duration_s": run_result.get("processing_duration_s", 0.0),
                    "outputs": run_result.get("outputs", {}),
                    "metrics": run_result.get("metrics", {}),
                    "alert_summary": run_result.get("alert_summary", {}),
                })
            except Exception:
                pass

        st.session_state["result"] = run_result
        st.session_state["active_mode"] = "live"
        st.session_state["view"] = "results"
        st.rerun()

elif current_view == "results" and result is not None:
    if st.session_state.get("active_mode") == "historical":
        st.info(f"📖 **Historical Inspection Record** (Read-Only) · Session ID: `{st.session_state.get('historical_session_id')}`")

    tab_labels = [
        "📊 Overview", "🎞️ Processed Video", "🔍 Detection Results",
        "🚨 Alerts",
    ]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        results.render_overview(result)
    with tabs[1]:
        results.render_processed_video(result)
    with tabs[2]:
        results.render_detection_results(result)
    with tabs[3]:
        alerts.render_alerts_table(result)

else:
    st.info("Start a new analysis from the sidebar to continue.")
