"""
config.py
=========
Central configuration for the Railway Contact Wire Monitoring web app.
Nothing here is the detection pipeline's own tuning (that lives in
pipeline/ohe_core/config.py) -- this file is strictly the Streamlit
application's own settings: branding, limits, paths, and the thresholds the
UI itself uses when it labels an event as Normal / Warning / Critical.
"""

from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(BASE_DIR, "runtime")
SESSIONS_DIR = os.path.join(RUNTIME_DIR, "sessions")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOG_DIR = os.path.join(BASE_DIR, "logs")
DB_PATH = os.path.join(BASE_DIR, "database", "history.db")

for _d in (RUNTIME_DIR, SESSIONS_DIR, UPLOAD_DIR, OUTPUT_DIR, ASSETS_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

COMPANY_LOGO_PATH = os.path.join(ASSETS_DIR, "company_logo.png")

# --------------------------------------------------------------------------
# Branding
# --------------------------------------------------------------------------
COMPANY_NAME = "AI SPRY"
COMPANY_TAGLINE = "Stay SPRY. Stay Smart."
APP_NAME = "Railway Contact Wire Monitoring"
APP_TITLE = "Railway Contact Wire Monitoring & Detection System"
APP_DESCRIPTION = (
    "AI-based video analysis for contact wire, contact point and "
    "abnormal-event detection."
)

# --------------------------------------------------------------------------
# Upload constraints
# --------------------------------------------------------------------------
MAX_UPLOAD_SIZE_MB = 2048
SUPPORTED_VIDEO_FORMATS = [
    "mp4", "avi", "mov", "mkv", "wmv", "flv", "mpeg", "mpg", "webm", "m4v",
]

# --------------------------------------------------------------------------
# Pipeline integration
# --------------------------------------------------------------------------
# If the real OHE detection pipeline (pipeline/ohe_core) cannot be imported
# or fails for any reason, the app transparently falls back to the mock
# pipeline so the UI/UX can still be demonstrated end-to-end. The active mode
# is always shown to the user -- never silently substituted without saying so.
FORCE_MOCK_PIPELINE = False

# Default frame-selection option exposed in the upload UI.
FRAME_SELECTION_LIMIT = 2500

# FastAPI video-processing backend settings
API_BASE_URL = os.getenv("OHE_VIDEO_API_URL", "http://127.0.0.1:8000")
API_CHUNK_SIZE_BYTES = 8 * 1024 * 1024

# --------------------------------------------------------------------------
# Abnormality thresholds used by the UI's alert summary. These mirror the
# pipeline's own alerting where possible but are kept independent so the UI
# can be adjusted without editing the detection engine's tuning file.
# --------------------------------------------------------------------------
HEIGHT_MIN_MM = 4800.0
HEIGHT_MAX_MM = 5800.0
HEIGHT_WARN_MARGIN_MM = 150.0     # within this of a limit -> WARNING, not OK

NORMAL_LIMIT_MM = 200.0
NEAR_ABNORMAL_LIMIT_MM = 300.0
REFERENCE_HALF_RANGE_MM = 460.0

STAGGER_NORMAL_MAX_MM = NORMAL_LIMIT_MM
STAGGER_WARN_MAX_MM = NEAR_ABNORMAL_LIMIT_MM
STAGGER_MAX_RANGE_MM = REFERENCE_HALF_RANGE_MM

ALERT_WARN_ABS_STAGGER_MM = NORMAL_LIMIT_MM
ALERT_MAX_ABS_STAGGER_MM = REFERENCE_HALF_RANGE_MM

LOW_CONFIDENCE_THRESHOLD = 0.35

# --------------------------------------------------------------------------
# Output file names produced per analysis session
# --------------------------------------------------------------------------
OUTPUT_FILENAMES = {
    "processed_video": "annotated.mp4",
    "csv": "measurements.csv",
    "excel": "analysis_report.xlsx",
    "pdf": "analysis_report.pdf",
    "json": "analysis_result.json",
    "alerts_csv": "alerts_report.csv",
    "summary_txt": "summary_report.txt",
    "run_config": "run_config.json",
}

# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
SESSION_ID_PREFIX = "session"
DATE_DISPLAY_FORMAT = "%Y-%m-%d %H:%M"
