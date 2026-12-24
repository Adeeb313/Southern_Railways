"""
components/header.py
====================
Top-of-page branding header.

Uses Streamlit's native HTML renderer (`st.html`) for the header itself.
This prevents the raw <div>/<p> markup from ever appearing as visible text.
"""

from __future__ import annotations

import base64
import os

import streamlit as st

import config


@st.cache_data(show_spinner=False)
def _logo_b64() -> str:
    if not os.path.isfile(config.COMPANY_LOGO_PATH):
        return ""
    with open(config.COMPANY_LOGO_PATH, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def inject_global_styles() -> None:
    css_path = os.path.join(config.ASSETS_DIR, "style.css")
    if not os.path.isfile(css_path):
        return
    with open(css_path, "r", encoding="utf-8") as fh:
        # st.html is used intentionally: the CSS must be interpreted as CSS,
        # not displayed as Markdown/code.
        st.html(f"<style>{fh.read()}</style>")


_STATUS_LABELS = {
    "idle": ("Idle", "status-idle"),
    "processing": ("Processing…", "status-processing"),
    "completed": ("Analysis Completed", "status-completed"),
    "failed": ("Analysis Failed", "status-failed"),
}


def render_header(status: str = "idle", mode: str | None = None) -> None:
    logo_b64 = _logo_b64()
    logo_html = (
        f'<img src="data:image/png;base64,{logo_b64}" alt="AI SPRY logo"/>'
        if logo_b64 else ""
    )

    label, css_class = _STATUS_LABELS.get(status, _STATUS_LABELS["idle"])

    mode_html = ""
    if mode == "MOCK":
        mode_html = (
            '<div><span class="status-pill status-mock">'
            'Demo / Mock Data</span></div>'
        )

    html = f"""
    <div class="brand-header">
        {logo_html}
        <div class="brand-copy">
            <div class="brand-title">{config.APP_TITLE}</div>
            <div class="brand-subtitle">{config.APP_DESCRIPTION}</div>
        </div>
        <div class="brand-status">
            <div><span class="status-pill {css_class}">{label}</span></div>
            {mode_html}
        </div>
    </div>
    """

    # Native HTML rendering avoids the literal-markup problem seen in the UI.
    st.html(html)
