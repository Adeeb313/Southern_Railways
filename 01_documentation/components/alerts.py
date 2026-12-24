"""
components/alerts.py
======================
Tab 4 - Alerts & Abnormalities: summary counts plus a searchable/filterable
table of every abnormal event, each with clear text labels (not colour
alone) for severity.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st


_SEVERITY_BADGE = {
    "Critical": '<span class="badge badge-critical">🔴 Critical</span>',
    "Warning": '<span class="badge badge-warning">🟠 Warning</span>',
}


def render_alert_summary(result: Dict) -> None:
    summ = result.get("alert_summary", {}) or {}
    total = summ.get("total", 0)
    critical = summ.get("critical", 0)
    warning = summ.get("warning", 0)
    normal_events = max(0, result.get("total_frames", 0) - total)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alerts", total)
    c2.metric("Critical", critical)
    c3.metric("Warnings", warning)
    c4.metric("Normal Frames", f"{normal_events:,}")

    if total == 0:
        st.success("✅ No abnormal events detected during this analysis.")


def render_alerts_table(result: Dict) -> None:
    st.subheader("Alerts & Abnormalities")
    render_alert_summary(result)

    alerts = result.get("alerts", []) or []
    if not alerts:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">✅</div>
                <div>No abnormal events detected during this analysis.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(alerts)

    c1, c2 = st.columns([2, 1])
    with c1:
        search = st.text_input(
            "🔍 Search alerts",
            placeholder="e.g. stagger, height, A-0003, Critical")
    with c2:
        severities = ["All"] + sorted(df["severity"].unique().tolist())
        severity_filter = st.selectbox("Severity", severities)

    filtered = df.copy()
    if severity_filter != "All":
        filtered = filtered[filtered["severity"] == severity_filter]
    if search:
        s = search.lower()
        # Search across all meaningful alert fields
        searchable_cols = [
            c for c in ["alert_id", "event_type", "description",
                         "value", "frame", "status", "threshold",
                         "timestamp", "severity"]
            if c in filtered.columns
        ]
        mask = filtered[searchable_cols].astype(str).apply(
            lambda col: col.str.lower().str.contains(s, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} alert(s)")

    if len(filtered) == 0:
        st.info("No alerts match the current filter criteria.")
    elif len(filtered) > 50:
        # Use dataframe for large result sets to avoid rendering thousands
        # of individual containers which freezes the Streamlit UI.
        display_cols = [
            c for c in ["alert_id", "frame", "timestamp", "event_type",
                         "severity", "value", "threshold", "description", "status"]
            if c in filtered.columns
        ]
        st.dataframe(
            filtered[display_cols].reset_index(drop=True),
            use_container_width=True,
            height=520,
        )
    else:
        # Card-style rendering for small result sets
        for _, row in filtered.iterrows():
            badge = _SEVERITY_BADGE.get(row["severity"], row["severity"])
            with st.container(border=True):
                top = st.columns([1, 1, 1, 2, 1])
                top[0].markdown(f"**{row['alert_id']}**")
                top[1].markdown(f"⏱ {row['timestamp']}")
                top[2].markdown(f"Frame {row['frame']}")
                top[3].markdown(f"**{row['event_type']}**")
                top[4].markdown(badge, unsafe_allow_html=True)

                bottom = st.columns([1, 1, 3, 1])
                bottom[0].caption(f"Value: **{row['value']}**")
                bottom[1].caption(f"Threshold: **{row['threshold']}**")
                bottom[2].caption(row["description"])
                bottom[3].caption(f"Status: {row['status']}")
