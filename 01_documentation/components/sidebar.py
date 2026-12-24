"""
components/sidebar.py
=====================
Sidebar navigation and persistent analysis history.

Every history entry is a self-contained card. Its Open/Rename/Delete menu
belongs to that card only; there is no separate global history action column.
"""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

import config
from database import history
from utils import file_handler


def render_sidebar() -> Optional[str]:
    action: Optional[str] = None

    with st.sidebar:
        logo_html = ""
        try:
            import base64
            with open(config.COMPANY_LOGO_PATH, "rb") as fh:
                logo_html = base64.b64encode(fh.read()).decode("ascii")
        except Exception:
            pass

        st.html(f"""
        <div class="sidebar-logo-wrap">
            {'<img src="data:image/png;base64,' + logo_html + '"/>' if logo_html else ''}
            <div>
                <div class="name">{html.escape(config.COMPANY_NAME)}</div>
                <div class="tagline">{html.escape(config.COMPANY_TAGLINE)}</div>
            </div>
        </div>
        """)

        st.caption(config.APP_NAME)

        if st.button("➕ New Analysis", use_container_width=True, type="primary"):
            action = "new_analysis"

        st.markdown(
            '<div class="sidebar-section-title">History</div>',
            unsafe_allow_html=True,
        )

        sessions = history.list_sessions(limit=25)
        if not sessions:
            st.caption("No previous analyses yet.")
        else:
            for s in sessions:
                status_icon = {
                    "COMPLETED": "✅",
                    "FAILED": "❌",
                    "PROCESSING": "⏳",
                    "QUEUED": "🕘",
                }.get(s.status, "•")
                mode_tag = " · Demo" if s.mode == "MOCK" else ""
                label = f"{status_icon} {html.escape(s.video_name[:32])}"

                # One card = one history item. All controls are inside it.
                with st.container(border=True):
                    c_main, c_menu = st.columns([0.84, 0.16], gap="small")

                    with c_main:
                        st.markdown(
                            f"""
                            <div class="history-item">
                                <div class="h-name">{label}</div>
                                <div class="h-meta">
                                    {html.escape(s.created_display)}{mode_tag}
                                    · {s.num_alerts} alert(s)
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with c_menu:
                        with st.popover("⋮", use_container_width=True):
                            if st.button(
                                "Open",
                                key=f"open_{s.session_id}",
                                use_container_width=True,
                            ):
                                action = f"load:{s.session_id}"

                            new_name = st.text_input(
                                "Rename",
                                value=s.video_name,
                                key=f"rename_name_{s.session_id}",
                            )
                            if st.button(
                                "Rename",
                                key=f"rename_{s.session_id}",
                                use_container_width=True,
                            ):
                                cleaned_name = new_name.strip()
                                if not cleaned_name:
                                    st.error("Enter a name before renaming.")
                                elif history.rename_session(
                                    s.session_id, cleaned_name
                                ):
                                    action = f"rename:{s.session_id}"

                            if st.button(
                                "Delete",
                                key=f"delete_{s.session_id}",
                                use_container_width=True,
                            ):
                                if history.delete_session(s.session_id):
                                    file_handler.cleanup_session(s.session_id)
                                    action = f"delete:{s.session_id}"

        st.markdown(
            '<div class="sidebar-section-title">More</div>',
            unsafe_allow_html=True,
        )

        with st.expander("⚙️ Settings"):
            st.caption(f"Max upload size: 1 GB ({config.MAX_UPLOAD_SIZE_MB} MB)")
            st.caption(
                "Supported formats: "
                + ", ".join(f.upper() for f in config.SUPPORTED_VIDEO_FORMATS)
            )
            st.caption(
                f"Height range: {config.HEIGHT_MIN_MM:.0f}-"
                f"{config.HEIGHT_MAX_MM:.0f} mm"
            )
            st.caption(
                f"Stagger normal limit: {config.STAGGER_NORMAL_MAX_MM:.0f} mm · "
                f"critical beyond: {config.STAGGER_WARN_MAX_MM:.0f} mm"
            )

        with st.expander("ℹ️ About"):
            st.caption(
                f"{config.APP_TITLE}\n\n"
                f"Built by {config.COMPANY_NAME}. Uses computer vision to "
                "detect the pantograph carbon strip, OHE contact wire, contact "
                "point and nearby masts, then calculates stagger, height and "
                "abnormal events."
            )

    return action
