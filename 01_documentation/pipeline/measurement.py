"""
measurement.py
==============
STEP 12 - the per-frame output record.

One row exists for EVERY processed frame. There is no "Reject" value anywhere
in this schema: when something could not be detected in the current frame, the
value is carried forward and the corresponding *_source column says so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Column order used for the CSV. Keep in sync with FrameMeasurement.
CSV_COLUMNS: List[str] = [
    "frame_number",
    "timestamp",
    "timestamp_s",
    "carbon_left_x",
    "carbon_right_x",
    "carbon_center_x",
    "carbon_width_px",
    "carbon_top_y",
    "carbon_source",
    "wire_x",
    "wire_source",
    "contact_x",
    "contact_y",
    "contact_method",
    "mast_x",
    "mast_side",
    "offset_px",
    "mm_per_px_x",
    "offset_mm",
    "stagger_magnitude_mm",
    "sign_factor",
    "stagger_mm",
    "stagger_direction",
    "zone_pct",
    "safety_state",
    "contact_side",
    "height_mm",
    "relative_height_mm",
    "detection_confidence",
    "carbon_confidence",
    "wire_confidence",
    "mast_confidence",
    "mast_detected_current_frame",
    "mast_side_source",
    "carried_forward_frames",
    "alert_level",
    "alert_message",
    "explanation",
    # Diagnostic / stabilization additions (appended to preserve existing column indices)
    "scene_type",
    "carbon_stabilization_status",
    "raw_carbon_top_y",
]


@dataclass
class FrameMeasurement:
    frame_number: int
    timestamp: str
    timestamp_s: float

    carbon_left_x: Optional[float] = None
    carbon_right_x: Optional[float] = None
    carbon_center_x: Optional[float] = None
    carbon_width_px: Optional[float] = None
    carbon_top_y: Optional[float] = None
    carbon_source: str = "NONE"
    reference_contact_x: Optional[float] = None
    contact_reference_x: Optional[float] = None

    wire_x: Optional[float] = None
    wire_source: str = "NONE"

    contact_x: Optional[float] = None
    contact_y: Optional[float] = None
    contact_method: str = "NONE"

    mast_x: Optional[float] = None
    mast_side: str = "LEFT"

    offset_px: Optional[float] = None
    mm_per_px_x: Optional[float] = None
    offset_mm: Optional[float] = None
    stagger_magnitude_mm: Optional[float] = None
    sign_factor: Optional[int] = None
    stagger_mm: Optional[float] = None
    stagger_direction: str = ""
    zone_pct: Optional[float] = None
    safety_state: str = "NORMAL"
    contact_side: str = ""          # L / R of the pantograph centre

    height_mm: Optional[float] = None
    relative_height_mm: Optional[float] = None

    detection_confidence: float = 0.0
    carbon_confidence: float = 0.0
    wire_confidence: float = 0.0
    mast_confidence: float = 0.0

    mast_detected_current_frame: str = "NO"     # YES / NO
    mast_side_source: str = "DEFAULT_LEFT"      # CURRENT_FRAME / PREVIOUS_FRAME / DEFAULT_LEFT
    carried_forward_frames: int = 0

    alert_level: str = "OK"
    alert_message: str = ""
    explanation: str = ""

    # Scene & stabilization diagnostic fields
    scene_type: str = "OPEN_SKY"
    carbon_stabilization_status: str = "LIVE"
    raw_carbon_top_y: Optional[float] = None


    # ------------------------------------------------------------------
    def to_row(self) -> Dict[str, Any]:
        data = asdict(self)
        out: Dict[str, Any] = {}
        for col in CSV_COLUMNS:
            value = data.get(col)
            if isinstance(value, float):
                out[col] = f"{value:.3f}"
            elif value is None:
                out[col] = ""
            else:
                out[col] = value
        return out
