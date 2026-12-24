"""
database/history.py
===================
SQLite-backed persistent analysis history for the Railway Contact Wire
Monitoring Streamlit application (`config.DB_PATH`).
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import config


@dataclass
class SessionRecord:
    session_id: str
    video_name: str
    status: str
    mode: str
    error_message: str
    result: Optional[Dict[str, Any]]
    created_at: str
    created_display: str
    num_alerts: int


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(config.DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                video_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'QUEUED',
                mode TEXT NOT NULL DEFAULT 'REAL',
                error_message TEXT NOT NULL DEFAULT '',
                result_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_record(row: sqlite3.Row) -> SessionRecord:
    result_obj: Optional[Dict[str, Any]] = None
    if row["result_json"]:
        try:
            result_obj = json.loads(row["result_json"])
        except Exception:
            result_obj = None

    num_alerts = 0
    if result_obj:
        summ = result_obj.get("alert_summary") or {}
        num_alerts = int(summ.get("total", 0) or 0)

    created_raw = row["created_at"]
    try:
        dt = datetime.fromisoformat(created_raw)
        created_display = dt.strftime(getattr(config, "DATE_DISPLAY_FORMAT", "%Y-%m-%d %H:%M"))
    except Exception:
        created_display = created_raw[:16]

    return SessionRecord(
        session_id=row["session_id"],
        video_name=row["video_name"],
        status=row["status"],
        mode=row["mode"],
        error_message=row["error_message"] or "",
        result=result_obj,
        created_at=created_raw,
        created_display=created_display,
        num_alerts=num_alerts,
    )


def create_session(
    session_id: str,
    video_name: str,
    status: str = "QUEUED",
    mode: str = "REAL",
) -> None:
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (session_id, video_name, status, mode, error_message, result_json, created_at)
            VALUES (?, ?, ?, ?, '', NULL, ?)
            """,
            (session_id, video_name, status, mode, now_iso),
        )
        conn.commit()


def update_session(
    session_id: str,
    status: Optional[str] = None,
    mode: Optional[str] = None,
    error_message: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> None:
    fields: List[str] = []
    params: List[Any] = []
    if status is not None:
        fields.append("status = ?")
        params.append(status)
    if mode is not None:
        fields.append("mode = ?")
        params.append(mode)
    if error_message is not None:
        fields.append("error_message = ?")
        params.append(error_message)
    if result is not None:
        fields.append("result_json = ?")
        params.append(json.dumps(result))

    if not fields:
        return
    params.append(session_id)
    with _connect() as conn:
        conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE session_id = ?", params)
        conn.commit()


def get_session(session_id: str) -> Optional[SessionRecord]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    return _row_to_record(row) if row is not None else None


def list_sessions(limit: int = 25) -> List[SessionRecord]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_row_to_record(r) for r in rows]


def rename_session(session_id: str, new_name: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("UPDATE sessions SET video_name = ? WHERE session_id = ?", (new_name, session_id))
        conn.commit()
        return cur.rowcount > 0


def delete_session(session_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0
