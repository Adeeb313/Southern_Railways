# Railway OHE Video Pipeline Improvements - Implementation Plan

## Codebase Assessment

After thorough inspection of every pipeline module, here is what exists and what needs to change:

### ✅ DO NOT TOUCH (Already Correct)
| File | Reason |
|------|--------|
| [stagger_calculator.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/stagger_calculator.py) | Stagger formulas, sign convention, coordinate system — all correct |
| [height_calculator.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/height_calculator.py) | Height calculation logic — correct |
| [measurement.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/measurement.py) | Data schema — already has all needed fields |
| [video_processor.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/video_processor.py) | Reads FPS, resolution, sequential frames — correct |
| [mast_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/mast_detector.py) | Already works well with bridge suppression |
| [bridge_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/bridge_detector.py) | Scene classification — already works |
| [contact_point_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/contact_point_detector.py) | Geometric intersection — correct |
| [carbon_strip_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/carbon_strip_detector.py) | Raw detection — correct |
| [tracking.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/tracking.py) | TrackedValue + MastSideTracker — correct |
| [utils.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/utils.py) | All helpers — correct |
| [app.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/app.py) | Streamlit routing — correct |

### 🔧 FILES THAT NEED TARGETED CHANGES

#### 1. [wire_detector.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/wire_detector.py)
**Current state:** Good wire candidate generation + scoring, but the single-frame scoring can select catenary over contact wire when catenary has more dark pixels.

**Changes needed:**
- Strengthen the catenary/contact discrimination in candidate classification
- Add more weight to bottom-gap evidence in scoring
- Ensure `wire_type` classification uses the actual gap + lower occupancy more decisively
- Add `contact_region_support` feature: does the candidate have real dark pixels in the bottom 15% near the strip?

#### 2. [wire_identity_tracker.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/wire_identity_tracker.py)
**Current state:** Already has multi-track association, handover state machine, bridge hold. Good architecture.

**Changes needed:**
- Strengthen the challenger validation: require actual contact-region evidence (small g_bottom + lower_occ), not just highest score
- Add trajectory consistency check when evaluating challenger
- Increase handover hysteresis: don't switch on one-frame score advantage
- Improve the contact wire initial selection to prefer candidates with actual strip contact evidence

#### 3. [overlay.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/overlay.py)
**Current state:** Already has production vs calibration rendering. Ruler is drawn at `strip.top_y - ruler_offset_px`.

**Changes needed:**
- The ruler already anchors to `strip.top_y` which is the **stabilized** strip passed from `run_pipeline.py`. This should already track correctly if the stabilization in `run_pipeline.py` works.
- Verify ruler labels display `500 300 200 0 200 300 500` (already done — no ± signs)
- Ensure production mode shows ONLY contact point + ruler + measurement panel (already done)

#### 4. [run_pipeline.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/run_pipeline.py)
**Current state:** Already has sophisticated carbon strip stabilization with bridge hold, mast freeze, rate limiting, temporal gating.

**Changes needed:**
- The stabilization logic is already quite thorough. Verify that `final_strip` is always the stabilized strip passed to the overlay (it is).
- The ruler already uses `strip.top_y` from `final_strip`. This should be correct.
- Minor: ensure the wire identity tracker's held wire is used during bridge hold (already done via `is_bridge_hold`)

#### 5. [config.py](file:///c:/Users/mohda/Documents/Southern%20railways/534/pipeline/config.py)
**Changes needed:**
- Add `contact_region_depth_frac` config for the bottom-portion evidence check
- Add `min_contact_region_support` threshold

---

## Implementation Order

1. **wire_detector.py** — Improve candidate features (contact-region support scoring)
2. **wire_identity_tracker.py** — Strengthen handover and selection logic
3. **config.py** — Add new config parameters
4. **run_pipeline.py** — Minor refinements to stabilization (if needed after testing)
5. **overlay.py** — Verify ruler alignment (likely no changes needed)

## Key Principle
The existing architecture is solid. The changes are **targeted refinements** to:
- Wire candidate scoring (better contact-region evidence)
- Wire identity tracking (stronger hysteresis + trajectory)
- Not touching stagger/height/coordinate logic at all
