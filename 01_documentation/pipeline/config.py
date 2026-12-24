"""
config.py
=========
Single place for every tunable number in the pipeline.

Nothing in this project hard-codes an X coordinate for the contact wire or the
mast. The values below are *search ranges*, *scoring weights* and *physical
calibration constants* only -- all positions are derived from the image.

Edit values here, or override any of them from the command line with
    --set carbon.search_top_frac=0.10
or load a JSON file with --config my_config.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Tuple


# --------------------------------------------------------------------------
# STEP 1 - video input
# --------------------------------------------------------------------------
@dataclass
class VideoConfig:
    # Process EVERY frame by default (requirement: do not skip frames).
    frame_stride: int = 1
    start_frame: int = 0
    end_frame: int = -1          # -1 = until end of file
    # If the source fps is missing/0 we fall back to this for timestamps.
    fallback_fps: float = 25.0
    # Optional downscale ONLY for speed. 1.0 = native resolution.
    # All reported pixel values are rescaled back to native coordinates.
    process_scale: float = 1.0


# --------------------------------------------------------------------------
# STEP 2 - pantograph carbon strip
# --------------------------------------------------------------------------
@dataclass
class CarbonStripConfig:
    """
    v2 silhouette method. See carbon_strip_detector.py for the reasoning.
    """
    # Picture-area detection (the source is pillarboxed).
    black_level: int = 40          # anything below this is letterbox black
    active_inset_px: int = 16      # inset so the bar edge is not a "structure"

    open_kernel_px: int = 3        # despeckle the silhouette
    bottom_touch_tolerance_px: int = 4   # component must reach the bottom

    # Upper edge of the strip = topmost row this wide, relative to the widest row.
    top_width_frac: float = 0.35
    # The horn-tip row is searched within this depth below the upper edge.
    horn_search_depth_frac: float = 0.25

    # ---- flat plateau (the WORKING carbon strip, excludes the horns) -----
    # How far below the top edge the flat/solid plateau is allowed to run
    # before it is assumed to be flaring out into a horn.
    max_flat_depth_frac: float = 0.06
    flat_fill_frac: float = 0.55          # row must stay this solid
    flat_width_growth: float = 1.35       # row must not widen past this x top_row

    # Horn-to-horn width is physically constant -> guard it with a median.
    width_median_frames: int = 45
    max_width_deviation: float = 0.12    # 12% -> reject, rebuild from median

    # A candidate row must be SOLID, not a thin wire crossing the frame.
    min_row_fill: float = 0.45
    # The strip's upper edge moves slowly; reject rows further than this from
    # the previous frame's edge (a mast cantilever crossing overhead was the
    # failure that motivated this gate).
    max_row_jump_px: int = 45

    min_width_frac: float = 0.25         # of frame width, sanity floor

    # Thickness of the upper bar.
    max_thickness_frac: float = 0.12
    thickness_fill_frac: float = 0.35
    min_thickness_px: int = 8

    # Temporal gating / smoothing
    max_center_jump_frac: float = 0.06
    max_y_jump_frac: float = 0.06
    smoothing_alpha: float = 0.40
    hold_frames: int = 45

    # Mast freeze & top-Y stabilization
    freeze_top_y_on_mast: bool = False
    post_mast_recovery_frames: int = 5   # blend back to live detection after mast exits
    max_top_y_rate_px: float = 8.0       # physical vertical speed limit
    max_downward_step_px: float = 12.0   # reject isolated downward jumps exceeding this threshold


@dataclass
class WireConfig:
    """
    v2 column-occupancy + candidate-corridor method with multi-wire discrimination.
    """
    search_height_above_strip_frac: float = 0.22   # band height above the strip
    gap_above_strip_px: int = 6                    # keep clear of the bar itself

    # Dark mask of the band.
    dark_percentile: float = 12.0   # percentile of the band used as threshold
    dark_min_level: int = 45
    dark_max_level: int = 140
    close_vertical_px: int = 9      # bridge small gaps along the wire

    # Column occupancy -> candidates
    min_occupancy: float = 0.40     # fraction of band rows that must be dark
    group_gap_px: int = 4
    min_wire_thickness_px: int = 1
    max_wire_thickness_px: int = 8   # wider than 8px is a mast, horn or structural strut
    min_contact_wire_thickness_px: float = 1.8   # catenary wires and droppers are thinner than this
    thickness_preference_threshold_px: float = 0.6  # prefer thicker contact wire over thinner catenary
    centroid_pad_px: int = 3
    min_fit_rows_frac: float = 0.30

    # Candidate corridor & band evaluation
    corridor_half_width_px: int = 3
    upper_band_frac: float = 0.50
    lower_band_frac: float = 0.50
    bottom_evidence_max_gap_px: float = 10.0          # near-strip physical evidence requirement
    catenary_bottom_gap_threshold_px: float = 16.0   # candidate with gap > this is classified as catenary

    # Contact-region evidence: the bottom portion of the search band where
    # an actual contact wire MUST have real detected dark pixels.
    # A fitted/extrapolated line reaching the strip is NOT sufficient.
    contact_region_depth_frac: float = 0.20          # bottom 20% of band = contact region
    min_contact_region_support: float = 0.25         # minimum corridor hits fraction in contact region

    # Must land on (or near) the carbon strip.
    landing_tolerance_frac: float = 0.08   # generous candidate admission, classified downstream
    landing_inset_frac: float = 0.08       # reject horn/edge-only landings
    max_angle_from_vertical_deg: float = 38.0

    # Scoring weights (sum to 1.0)
    w_landing: float = 0.18            # lands on the carbon strip?
    w_occupancy: float = 0.05          # dark column fraction (supporting, not decisive)
    w_continuity: float = 0.08         # evidence extends toward strip
    w_verticality: float = 0.06        # near-vertical angle
    w_thickness: float = 0.15          # contact wire is thicker than catenary wire
    w_darkness: float = 0.03           # how dark the pixels are (dark pixel strategy)
    w_temporal: float = 0.10           # proximity to previous frame
    w_bottom_proximity: float = 0.20   # distance of lowest evidence to strip
    w_contact_region: float = 0.15     # actual detected pixels in contact region

    max_x_jump_frac: float = 0.12
    smoothing_alpha: float = 0.35
    hold_frames: int = 45              # increased from 8 to hold through momentary dropouts/hallucinations
    last_hold_frames: int = 90         # last hold strategy for dropout or hallucination recovery
    bridge_hold_frames: int = 180      # extended hold under dark bridges

    # Wire identity tracking (WireIdentityTracker) & Handover State Machine
    identity_switch_min_advantage: float = 0.15   # score margin to trigger handover
    identity_min_track_frames: int = 3             # frames before track can be contact wire
    identity_max_missing_frames: int = 8           # frames before track is LOST
    identity_ambiguity_threshold: float = 0.12     # gap below which = ambiguous
    recovery_validation_frames: int = 3            # consistent frames to reacquire
    handover_min_frames: int = 8                   # consecutive frames to complete handover (6-10 range)
    handover_max_bottom_gap_px: float = 10.0        # challenger must touch strip to take over
    handover_min_contact_region: float = 0.20      # challenger must have contact-region support
    overlap_spatial_window_px: float = 40.0        # candidates within this span participate in overlap
    trajectory_consistency_weight: float = 0.15    # weight given to trajectory consistency in challenger evaluation


@dataclass
class ContactPointConfig:
    """
    The contact point is the geometric intersection of the wire line with the
    carbon strip, refined by looking for the darkest column (the wire's
    footprint / wear groove) in a narrow window on the strip's upper edge.
    A bounding-box centre is NEVER used.
    """
    # Half width of the refinement search window, in pixels.
    # Keep the geometric wire intersection. Photometric refinement can jump
    # to a darker adjacent catenary or structural member.
    refine_window_px: int = 0
    # Rows of the strip used for the intensity profile (from the strip top).
    profile_rows: int = 7
    # Enable sub-pixel parabola fit around the darkest column.
    subpixel: bool = True
    # If the refined position disagrees with the geometric one by more than
    # this, keep the geometric intersection (refinement is rejected).
    max_refine_shift_px: float = 0.0
    # Clamp the contact point into the physical strip span. DEFAULT FALSE:
    # clamping would silently pull an abnormal point back inside the box and
    # hide it. Leave the true position (and therefore the true zone_pct) so an
    # ABNORMAL frame is visible both in the CSV and as a dot outside the box.
    clamp_to_strip: bool = False
    # y is taken on the strip's upper edge plus this offset.
    contact_y_offset_px: int = 0


# --------------------------------------------------------------------------
# STEP 5 - mast / pole
# --------------------------------------------------------------------------
@dataclass
class MastConfig:
    """
    v2 outside-the-span density method. See mast_detector.py for the reasoning.
    """
    rows_above_strip_px: int = 60        # start a little above the strip
    open_kernel_px: int = 3
    bottom_touch_tolerance_px: int = 8
    # Bridges gaps in a lattice/cantilever mast before density is measured.
    vertical_close_px: int = 15

    # Ignore the pantograph's own span plus this margin.
    exclusion_margin_frac: float = 0.02  # of frame width

    min_column_density: float = 0.18     # fraction of searched rows that are dark
    group_gap_px: int = 10
    min_thickness_px: int = 8
    min_length_frac: float = 0.15        # of frame height

    w_thickness: float = 0.20
    w_length: float = 0.30
    w_density: float = 0.30
    w_grounded: float = 0.20
    min_score: float = 0.35

    side_switch_debounce_frames: int = 2

    # Bridge-aware mast validation
    bridge_min_score_multiplier: float = 1.5  # raise min_score during bridge scenes
    max_mast_jump_frac: float = 0.15          # max x-jump per frame (frac of width)
    suppress_in_bridge_scenes: bool = True    # suppress mast detection during BRIDGE, ENTRY and EXIT
    max_mast_hold_frames: int = 30            # maximum consecutive frames to carry forward a mast
    min_mast_confidence: float = 0.45         # minimum confidence to accept mast as measurement reference


@dataclass
class CalibrationConfig:
    """
    Horizontal calibration.

    AUTO mode (default): the measured working carbon collector strip width has a
    known physical length (1000.0 mm total working length, 500.0 mm half-length
    from center), so the detected working carbon strip is its own dynamic ruler:

        mm_per_px = carbon_strip_length_mm / measured_carbon_strip_width_px

    Do NOT use horn-to-horn width. The calibration uses the detected flat working
    plateau width only.
    """
    mode: str = "auto"                      # "auto" | "fixed"
    # Total physical length of the flat working carbon collector strip insert = 1000 mm.
    # Half-distance from center is 500 mm.
    carbon_strip_length_mm: float = 1000.0
    mm_per_px_x_fixed: float = 1.2
    scale_smoothing_alpha: float = 0.30
    min_mm_per_px: float = 0.5
    max_mm_per_px: float = 12.0

    # ---- height -------------------------------------------------------------
    # Height is derived from how high the STRIP sits in the frame: as the wire
    # rises the pantograph rises with it and the strip moves up the picture.
    enable_height: bool = True
    reference_height_mm: float = 5500.0
    # Reference row: learned from the first `reference_learn_frames` frames if
    # left at -1, otherwise pin it to a surveyed row.
    reference_row_y: float = -1.0
    reference_learn_frames: int = 30
    # Vertical scale; -1 = use the horizontal auto scale (square pixels).
    mm_per_px_y_fixed: float = -1.0
    height_smoothing_alpha: float = 0.6


@dataclass
class StaggerConfig:
    """
    STEP 7 sign rule (mast-side rule):
        NEGATIVE = contact point is TOWARD / NEAR the mast side
        POSITIVE = contact point is AWAY from the mast side
    """
    # Dead band: |offset| below this is reported as CENTERED.
    center_deadband_mm: float = 3.0
    default_mast_side: str = "LEFT"        # STEP 10 - before any mast is seen
    # Optional light smoothing of the reported mm value (0 = raw).
    smoothing_alpha: float = 0.0

    # ---- zone-based safety classification (see stagger_calculator.py) -----
    # Visual reference line distance is around ±500mm each side from the centre (total 1000mm span).
    # Symmetrical regions:
    #   0 to 200 mm     -> NORMAL (Green)
    #   201 to 300 mm   -> NEAR_ABNORMAL (Yellow)
    #   301 to 500 mm   -> ABNORMAL (Red)
    #   > 500 mm        -> ABNORMAL (out of reference range)
    normal_limit_mm: float = 200.0
    near_abnormal_limit_mm: float = 300.0
    reference_half_range_mm: float = 500.0

    zone_normal_max_mm: float = 200.0
    zone_near_abnormal_max_mm: float = 300.0
    zone_abnormal_reference_mm: float = 500.0
    zone_normal_max_pct: float = 40.0        # (200 / 500) * 100
    zone_near_abnormal_max_pct: float = 60.0  # (300 / 500) * 100
    zone_ruler_normal_pct: float = 40.0
    zone_ruler_abnormal_pct: float = 60.0


# --------------------------------------------------------------------------
# Alerts
# --------------------------------------------------------------------------
@dataclass
class AlertConfig:
    max_abs_stagger_mm: float = 500.0         # beyond 500mm -> out-of-range critical
    warn_abs_stagger_mm: float = 200.0        # beyond 200mm -> warning
    min_height_mm: float = 4800.0
    max_height_mm: float = 5800.0
    low_confidence_threshold: float = 0.35
    max_carry_forward_frames: int = 30     # warn if carried this long


# --------------------------------------------------------------------------
# Overlay / outputs
# --------------------------------------------------------------------------
@dataclass
class OverlayConfig:
    """Controls visual annotations on output video.
    In normal production mode (calibration_mode=False), ONLY the contact point
    and horizontal reference ruler are rendered on the video.
    """
    enabled: bool = True
    calibration_mode: bool = False       # False = clean production output, True = full diagnostic calibration overlay
    draw_carbon_strip: bool = False      # detection remains active in backend
    draw_carbon_center: bool = False     # replaced by the compact centre marker
    draw_carbon_center_point: bool = False # red dot on the strip's centre
    draw_reference_line: bool = False    # hide the full-width contact row
    draw_wire: bool = False              # False in production mode (clean output: only contact point + reference ruler)
    draw_contact_point: bool = True      # marker on the ruler/strip
    draw_mast: bool = False              # False in production mode (clean output)
    draw_panel: bool = False             # legacy top-left HUD banner disabled in production (uses clean _measurement_panel)
    draw_candidates_debug: bool = False  # False in production mode
    debug_mode: bool = False             # Show diagnostic banner with top-Y delta & scene info
    reference_line_tilt_deg: float = 1.35 # tilt for horizontal reference line (1.35 deg)
    outer_red_visual_fraction: float = 0.85 # visual extension fraction for outer red zones (15% clipped)

    font_scale: float = 0.55
    thickness: int = 1
    panel_alpha: float = 0.48

    # BGR colours, matched to the reference clip
    color_carbon: Tuple[int, int, int] = (255, 0, 255)        # magenta
    color_carbon_center: Tuple[int, int, int] = (0, 200, 0)   # green
    color_reference: Tuple[int, int, int] = (0, 230, 230)     # yellow
    color_wire: Tuple[int, int, int] = (255, 120, 0)          # blue
    color_contact: Tuple[int, int, int] = (0, 0, 255)         # red
    color_mast: Tuple[int, int, int] = (0, 165, 255)          # orange
    color_text: Tuple[int, int, int] = (255, 255, 255)
    color_headline: Tuple[int, int, int] = (0, 255, 0)
    color_alert: Tuple[int, int, int] = (0, 0, 255)
    color_carried: Tuple[int, int, int] = (0, 165, 255)

    # Zone-based safety state colours (BGR):
    # green / orange / red.
    color_normal: Tuple[int, int, int] = (0, 200, 0)          # green
    color_near_abnormal: Tuple[int, int, int] = (0, 165, 255) # orange
    color_abnormal: Tuple[int, int, int] = (0, 0, 255)        # red

    # Draw the safety bands separately above the reference contact row.
    draw_zone_ruler: bool = True
    ruler_offset_px: int = 0         # 0 eliminates gap so ruler sits directly on carbon strip top edge
    ruler_thickness: int = 4         # prominent bar thickness
    ruler_tick_height_px: int = 14   # clearly visible upward tick height


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    log_dir: str = "logs"
    annotated_video_name: str = "annotated.mp4"
    csv_name: str = "measurements.csv"
    summary_name: str = "analysis_summary.txt"
    config_dump_name: str = "run_config.json"
    fourcc: str = "mp4v"
    write_video: bool = True
    # Flush the CSV every N frames so a long run is never lost.
    csv_flush_interval: int = 50


# --------------------------------------------------------------------------
# Bridge / tunnel scene detection
# --------------------------------------------------------------------------
@dataclass
class BridgeConfig:
    """
    Detect when the camera is under a bridge/overpass and hold measurements
    rather than producing garbage from the inverted contrast.
    """
    enabled: bool = True
    # Top portion of the active region treated as the "sky zone".
    sky_region_frac: float = 0.30
    # Pixels darker than this count as "dark" in the sky zone.
    dark_threshold: int = 110
    # Fraction of sky-zone pixels that must be dark to classify as bridge.
    min_dark_frac: float = 0.35
    # Temporal debounce: need N consecutive bridge frames before activating.
    enter_debounce_frames: int = 2
    # Require N consecutive clear frames with bright sky to exit bridge.
    exit_clear_frames: int = 8
    # After exiting bridge, hold for N frames while detection stabilises and smoothly reacquires.
    exit_hold_frames: int = 20
    # Frames over which to blend held geometry back to live detection during exit
    bridge_exit_recovery_frames: int = 10


# --------------------------------------------------------------------------
# Root
# --------------------------------------------------------------------------
@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    carbon: CarbonStripConfig = field(default_factory=CarbonStripConfig)
    wire: WireConfig = field(default_factory=WireConfig)
    contact: ContactPointConfig = field(default_factory=ContactPointConfig)
    mast: MastConfig = field(default_factory=MastConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    stagger: StaggerConfig = field(default_factory=StaggerConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)

    # ---------------- serialisation ----------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        cfg = cls()
        for section, values in data.items():
            if not hasattr(cfg, section):
                continue
            target = getattr(cfg, section)
            for key, value in values.items():
                if hasattr(target, key):
                    setattr(target, key, value)
        return cfg

    def apply_override(self, dotted: str) -> None:
        """Apply 'section.key=value' from the command line."""
        if "=" not in dotted:
            raise ValueError(f"Override must look like section.key=value: {dotted}")
        path, raw = dotted.split("=", 1)
        if "." not in path:
            raise ValueError(f"Override must include a section: {dotted}")
        section, key = path.split(".", 1)
        if not hasattr(self, section):
            raise ValueError(f"Unknown config section: {section}")
        target = getattr(self, section)
        if not hasattr(target, key):
            raise ValueError(f"Unknown key '{key}' in section '{section}'")
        current = getattr(target, key)
        if isinstance(current, bool):
            value: Any = raw.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(current, int):
            value = int(float(raw))
        elif isinstance(current, float):
            value = float(raw)
        else:
            value = raw
        setattr(target, key, value)


def default_config() -> Config:
    return Config()
