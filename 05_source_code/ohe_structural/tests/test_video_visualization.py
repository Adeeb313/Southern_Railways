"""Unit tests for Phase 2 OHE Structural video visualization and reporting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from visualize_video_comparison import (
    draw_contact_point_marker,
    render_comparison_frame,
    select_representative_indices,
)


def test_failed_detection_does_not_draw_false_marker():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_contact_point_marker(img, detected=False, x=None, y=None, color_bgr=(0, 0, 255), label_prefix="Baseline")
    # Text is drawn near bottom; top/center remains black
    assert out[240, 320].sum() == 0
    assert out[455:, :200].sum() > 0


def test_comparison_frame_dimensions_and_representative_selection():
    left = np.zeros((480, 640, 3), dtype=np.uint8)
    right = np.zeros((480, 640, 3), dtype=np.uint8)
    comb = {
        "frame_idx": 5,
        "timestamp_s": 0.25,
        "baseline_detected": True,
        "full_detected": True,
        "cp_difference_px": 2.5,
    }
    comp = render_comparison_frame(left, right, comb)
    assert comp.shape == (508, 1280, 3)

    comb_list = [
        {"baseline_detected": True, "full_detected": True, "cp_difference_px": 1.0, "baseline_confidence": 0.9, "full_confidence": 0.9},
        {"baseline_detected": False, "full_detected": True, "cp_difference_px": None, "baseline_confidence": 0.2, "full_confidence": 0.8},
        {"baseline_detected": True, "full_detected": True, "cp_difference_px": 12.0, "baseline_confidence": 0.7, "full_confidence": 0.7},
    ]
    full_list = [
        {"centerline_pixel_count": 500},
        {"centerline_pixel_count": 50},
        {"centerline_pixel_count": 900},
    ]
    sel = dict(select_representative_indices(comb_list, full_list))
    assert 0 in sel and 1 in sel and 2 in sel
