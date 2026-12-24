# Stabilization of Carbon-Strip Top-Y and Bridge/Mast Pipeline Integration

## Overview
The railway OHE measurement pipeline currently exhibits vertical fluctuations in carbon-strip top-Y near mast/cantilever intersections and around bridge entrances, transits, and exits. This plan integrates the uploaded `carbon_strip_detector.py`, `bridge_detector.py`, and `run_pipeline(4).py` stabilization logic to protect top-Y from jumping while preserving physical strip geometry, keeping the current wire detector, contact point calculation, reference line system, and stagger/height calculations intact.

---

## User Review Required
> [!IMPORTANT]
> - The carbon-strip detector (`carbon_strip_detector.py`) remains the **sole source** of raw strip detection. Neither mast nor bridge detector will act as a replacement strip detector.
> - The processing order is adjusted so that **mast detection occurs before wire detection**, allowing the mast context to freeze/stabilize carbon top-Y before the wire search band is established.
> - Under bridges and during bridge transitions, carbon geometry is held using extended hold (`bridge_hold_frames = 180`) and smoothly recovered on bridge exit rather than abruptly jumping to raw detection.
> - The reference line remains independent of carbon stabilization, with configurable tilt (`reference_line_tilt_deg = 1.75`).
> - Debug overlay fields (Raw Strip Y, Final Strip Y, Mast YES/NO, Scene, Stabilization) are shown only when debug mode is enabled.

---

## Proposed Changes

### 1. Carbon Strip Detector

#### [MODIFY] [carbon_strip_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/carbon_strip_detector.py)
- Replace with the uploaded detector implementation:
  - Add running medians for center (`center_median`) and top_y (`topy_median`) alongside `width_median`.
  - Enforce physical top-Y rate limiting (`max_top_y_rate_px = 2.5` px/frame) and temporal EMA smoothing.
  - Implement straight horizontal bar plateau detection (`bar_rows = range(top_row + 4, min(rh, top_row + 14))`) to measure working carbon insert width accurately without horn distortion.
  - Rebuild center/width/top_y from running medians when masts or diagonal cantilever structures merge into the silhouette.

---

### 2. Bridge Scene Detector

#### [NEW] [bridge_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/bridge_detector.py)
- Implement `BridgeDetector` with 4 states:
  - `SCENE_OPEN_SKY`: Normal clear running.
  - `SCENE_BRIDGE_ENTRY`: Dark structure starts entering sky zone during debounce window (`1 <= consecutive_dark < enter_debounce_frames`).
  - `SCENE_BRIDGE`: Under bridge/overpass (`consecutive_dark >= enter_debounce_frames`).
  - `SCENE_BRIDGE_EXIT`: Clear sky re-emerging (`consecutive_clear >= exit_clear_frames`), counting down `exit_hold_frames`.
- Methods:
  - `update(frame, active_region)`: computes sky zone dark fraction and mean luminance, updates debounce counters, and returns current scene state.
  - `should_hold`: returns True when under bridge or during bridge exit hold.

---

### 3. Pipeline Configuration

#### [MODIFY] [config.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/config.py)
- Add `BridgeConfig`:
  - `enabled: bool = True`
  - `sky_region_frac: float = 0.30`
  - `dark_threshold: int = 110`
  - `min_dark_frac: float = 0.35`
  - `enter_debounce_frames: int = 2`
  - `exit_clear_frames: int = 8`
  - `exit_hold_frames: int = 20`
  - `bridge_exit_recovery_frames: int = 10`
- Update `CarbonStripConfig`:
  - `freeze_top_y_on_mast: bool = True`
  - `post_mast_recovery_frames: int = 5`
  - `max_top_y_rate_px: float = 2.5`
- Update `WireConfig`:
  - `bridge_hold_frames: int = 180`
- Update `OverlayConfig`:
  - `debug_mode: bool = False`
  - `reference_line_tilt_deg: float = 1.75`

---

### 4. Tracking & Hold Mechanics

#### [MODIFY] [tracking.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/tracking.py)
- Update `TrackedValue.update()` to accept:
  - `max_hold: Optional[int] = None`: allows dynamic extended hold duration under bridges (`bridge_hold_frames`) while retaining normal `hold_frames` during open sky.
  - `is_low_confidence: bool = False` and `candidate_scalar: Optional[float] = None` for low-confidence candidate protection.
- Ensure `MastSideTracker` persistence:
  - Tolerates 1-frame missed mast detection during a sighting cluster.
  - Retains last known mast side and mast X during gaps.

---

### 5. Measurement Records & Debug State

#### [MODIFY] [measurement.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/measurement.py)
- Update `FrameMeasurement` with stabilization and scene fields:
  - `carbon_source`: `CURRENT_FRAME`, `PREVIOUS_FRAME`, `MAST_HOLD`, `BRIDGE_HOLD`, `BRIDGE_EXIT_RECOVERY`, `NONE`.
  - `carbon_stabilization_status`: `LIVE`, `MAST_FROZEN`, `BRIDGE_HELD`, `BRIDGE_EXIT_RECOVERY`, `TEMPORAL_GATED`.
  - `scene_type`: `OPEN_SKY`, `BRIDGE_ENTRY`, `BRIDGE`, `BRIDGE_EXIT`.
  - `raw_carbon_top_y: Optional[float] = None`
- Append these diagnostic fields to `CSV_COLUMNS` without altering the order of existing columns 1..38.

---

### 6. Pipeline Execution & State Machine

#### [MODIFY] [run_pipeline.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/run_pipeline.py)
- Initialize `BridgeDetector(cfg)`, `_frozen_top_y: Optional[float] = None`, `_mast_exit_countdown: int = 0`, and bridge exit tracking state.
- In `_process_frame`, implement the exact required processing order:
  1. **Frame Packet & Active Region**: extract gray ROI and compute active region.
  2. **Scene & Bridge Detection**: classify frame (`OPEN_SKY`, `BRIDGE_ENTRY`, `BRIDGE`, `BRIDGE_EXIT`).
  3. **Raw Carbon Strip Detection**: run `CarbonStripDetector.detect()`, record `raw_carbon_top_y`.
  4. **Mast Detection**: run `MastDetector.detect()` using the raw/tracked strip geometry.
  5. **Mast Side Determination**: determine mast side, update `MastSideTracker`.
  6. **Carbon Top-Y Stabilization Stage**:
     - **Bridge State**:
       - Under `BRIDGE` or initial `BRIDGE_EXIT` hold: pass `None` to tracker with `max_hold = bridge_hold_frames`. Hold stable geometry; set `carbon_source = "BRIDGE_HOLD"`, `carbon_stabilization_status = "BRIDGE_HELD"`.
       - During `BRIDGE_EXIT` recovery frames: detect candidate strip, blend `held_top_y` to `raw_top_y` smoothly across recovery frames. Set `carbon_source = "BRIDGE_EXIT_RECOVERY"`, `carbon_stabilization_status = "BRIDGE_EXIT_RECOVERY"`.
       - During `BRIDGE_ENTRY`: gate/freeze top-Y so dark overhead structures cannot drag the strip row before confirmation.
     - **Mast State**:
       - Mast visible (or 1-frame cluster gap): if `_frozen_top_y is None`, capture clean `strip.top_y`. Freeze `strip.top_y = _frozen_top_y`, adjust `bottom_y` and `widest_row_y` by delta while preserving X and width. Set `carbon_source = "MAST_HOLD"`, `carbon_stabilization_status = "MAST_FROZEN"`.
       - Mast disappears: blend `_frozen_top_y` to `strip.top_y` over `post_mast_recovery_frames`. Once countdown reaches 0, clear `_frozen_top_y`.
     - **Normal Open Sky**:
       - Apply physical rate limiting and running median protection.
       - Set `carbon_stabilization_status = "LIVE"` (or `"TEMPORAL_GATED"` if rate-clamped / median-rebuilt).
  7. **Final Stabilized Strip**: produce the final `strip` passed to downstream stages.
  8. **Current Horizontal Reference Line**: keep independent visual reference geometry, applying configurable tilt (`reference_line_tilt_deg`).
  9. **Contact-Wire Detection**: run `WireDetector.detect()` anchored to the **stabilized** strip.
  10. **Wire Temporal Tracking**: track wire with `max_hold` support.
  11. **Contact Point**: intersect wire with **stabilized** strip.
  12. **Mast Side / Sign**: apply mast-side rule and sign factor.
  13. **Stagger Calculation**: calculate stagger from contact point and stabilized center.
  14. **Height Calculation**: calculate height from stabilized `strip.top_y` (eliminating height spikes during mast/bridge).
  15. **Alerts & Overlay**: render overlay banner with debug info when debug mode is enabled.
  16. **CSV / Report**: write measurement row.
- Add `--debug-overlay` flag to CLI `parse_args`.

---

### 7. Overlay Debug Display

#### [MODIFY] [overlay.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/overlay.py)
- In `_banner()`:
  - If `self.o.debug_mode` is enabled:
    - Display:
      - `Raw Strip Y: {m.raw_carbon_top_y:.0f}`
      - `Final Strip Y: {m.carbon_top_y:.0f}`
      - `Mast: {m.mast_detected_current_frame}`
      - `Scene: {m.scene_type}`
      - `Stabilization: {m.carbon_stabilization_status}`
- In `_zone_reference_line()`:
  - Apply `self.o.reference_line_tilt_deg` (1.75 deg) to compute end-point Y coordinates.

---

## Verification Plan

### Automated / Headless Verification
1. Run syntax and import checks across all modules:
   ```powershell
   python -c "import pipeline.run_pipeline; import pipeline.carbon_strip_detector; import pipeline.bridge_detector; print('Imports successful!')"
   ```
2. Run pipeline on a short segment of `Sample_2.mp4` (e.g. 150 frames) with `--no-video`:
   ```powershell
   python -m pipeline.run_pipeline --input Sample_2.mp4 --no-video --end-frame 150
   ```
3. Verify that `measurements.csv`, `run_config.json`, and `summary_report.txt` are created, non-empty, and contain the new stabilization status and scene columns.
4. Verify tests from user prompt:
   - **Test 1**: Normal open sky frames -> carbon strip follows real motion smoothly.
   - **Test 2, 3, 4**: Mast approach, intersection, exit -> top-Y frozen, no vertical jump, smooth recovery.
   - **Test 5, 6, 7, 8**: Bridge entry debounce, bridge transit hold, bridge exit hold, gradual reintroduction.
   - **Test 9**: False dark structures near pantograph do not redefine carbon strip.
   - **Test 10**: Wire detection search region follows stabilized strip.
   - **Test 11**: Contact point computed on stabilized strip.
   - **Test 12**: Height remains smooth without artificial spikes.
   - **Test 13**: Stagger continues using correct mast-side sign.
5. Verify `--debug-overlay` produces the expected 5-line debug block.
6. Verify `app.py` runs without errors.
