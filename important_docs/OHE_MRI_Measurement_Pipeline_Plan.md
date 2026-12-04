# OHE Contact Wire Measurement Pipeline — Technical Plan
### From pantograph video to validated stagger/height readings (AIBOHSH upgrade path → MRI)

**Context:** Southern Railway, Electrical/TRD Chennai — building the measurement pipeline referenced in
Slides 2–4 of the MRI deck (existing AIBOHSH accuracy: 0.5–7% error; goal: validated, tighter accuracy
ahead of the MAS–AJJ trial and the eventual LiDAR-based MRI rollout).

---

## 1. Goal and success criteria

| Metric | Current (AIBOHSH) | Target |
|---|---|---|
| Stagger error | 0.5%–7% | Fill in Slide 4's blank — aim for consistently <2%, stretch <1% |
| Height error | Same order | Same target band |
| Location tagging | GPS @ 100m interval | GPS/chainage per frame (continuous) |
| Output | Numeric report | Numeric report **+** visual envelope overlay (Slide 3) |
| Validation | Ad hoc | Statistically defined against manual site readings |

Everything below is designed to hit that "fill in the blank" number with a defensible error analysis, not just a plausible-looking video.

---

## 2. System architecture

```
[Camera on tower car] → [Raw video + timestamp]
                                │
                    ┌───────────┴───────────┐
                    │   GPS/IMU/odometer     │  (synced by timestamp)
                    └───────────┬───────────┘
                                │
                     Frame Extraction & Sync
                                │
                     Camera Calibration (one-time + periodic)
                                │
              Contact Wire & Pan-Head Detection (per frame)
                                │
                Geometric Conversion → Stagger (mm), Height (mm)
                                │
                 Kalman/temporal smoothing across frames
                                │
        ┌───────────────────────┴───────────────────────┐
        │                                                 │
  Location-tagged CSV/DB                     Envelope overlay video + report
        │                                                 │
        └───────────────── Validation module ─────────────┘
                     (compare vs manual ground truth)
```

---

## 3. Phase 1 — Camera & rig calibration

This is the phase that determines whether your final numbers are trustworthy, so it gets the most detail.

### 3.1 Intrinsic calibration (lens distortion, focal length)
- Shoot a standard checkerboard (e.g. 9×6, 25mm squares) with the same camera/lens used on the tower car, from several angles.
- Run OpenCV's `cv2.calibrateCamera()` to get the intrinsic matrix `K` and distortion coefficients `(k1, k2, p1, p2, k3)`.
- Undistort every frame (`cv2.undistort`) **before** any measurement — wide-angle lenses (likely, given the upward FOV needed to catch the full pan head) introduce enough barrel distortion to bias stagger readings near the frame edges by several mm.

### 3.2 Extrinsic calibration (camera pose relative to the pantograph/track)
- Measure and fix: camera mounting height above rail level, its offset from track centerline, and its tilt angle relative to vertical.
- These three values, combined with `K`, let you build a **homography** (or full 3D projection if you use stereo/ToF later) that maps image pixels → real-world millimeters in the plane of the contact wire.

### 3.3 Reference-object calibration (the practical shortcut)
Because the pantograph itself is a known, rigid, standard geometry, use it as a built-in ruler in every frame:
- Indian Railways pantograph pan head width is standardized (bow/horn span — confirm exact spec for the pantograph model in use, typically in the 1450–1600mm range depending on type).
- In each frame, detect the two horn tips (Phase 3), measure their pixel distance `d_px`, and compute a live scale factor:

  `scale (mm/px) = known_horn_width_mm / d_px`

- This **self-calibrates per frame**, which automatically compensates for small changes in camera-to-pantograph distance (pantograph height varies with wire height!) — this is the single biggest accuracy lever, more important than the one-time intrinsic calibration.

### 3.4 Height reference
- Height needs a *vertical* real-world reference, which the horn width doesn't give you.
- Fix this with either:
  - **(a)** A known vertical fiducial mark painted on the pantograph mast/frame at a measured height, visible in-frame, or
  - **(b)** Triangulation using the fixed camera-to-rail-datum distance (from 3.2) plus the pantograph's own known collapsed/working height range as a sanity check, or
  - **(c)** — most robust — add a second reference camera or a laser rangefinder/ToF sensor purely for the vertical axis. This is effectively a low-cost stepping stone toward the LiDAR approach in Slide 7.
- Recommend (a) as the fast path for this trial, (c) as the bridge to the future MRI system.

---

## 4. Phase 2 — Video preprocessing

1. **Frame extraction:** `ffmpeg -i input.mp4 -vf fps=<match your GPS/odometer pulse rate>` — don't sample arbitrarily; sample at a rate you can time-sync.
2. **Deinterlacing/rolling shutter check:** confirm sensor type; rolling shutter on a fast-moving train can skew the wire's apparent position slightly — global-shutter cameras are strongly preferred for this application if you get to specify hardware.
3. **Stabilization:** track a fixed image feature (e.g. the pantograph frame's static structural members, not the wire) frame-to-frame using optical flow (`cv2.calcOpticalFlowPyrLK`) and subtract that jitter from the wire position before computing stagger — this separates real stagger (wire moving) from camera vibration (everything moving).
4. **Time-sync table:** build a frame_index → timestamp → GPS_lat/lon/chainage lookup table once, up front, so every later measurement can be joined to a location without recomputing sync.

---

## 5. Phase 3 — Detection: contact wire + pan-head horns

### 5.1 Classical CV baseline (fast to build, good starting point)
- Convert to grayscale, apply CLAHE (contrast-limited adaptive histogram equalization) — the wire is thin and often low-contrast against sky.
- Edge detection: Canny, then probabilistic Hough transform (`cv2.HoughLinesP`) constrained to near-horizontal lines in the expected wire zone (region-of-interest above the pan head).
- Horn detection: since horns are the pan head's dark, high-contrast, roughly symmetric endpoints, template matching or simple contour/corner detection on the pan head silhouette works well — your sample frames show strong silhouette contrast, which helps a lot here.

### 5.2 ML-based upgrade (recommended once you have labeled data)
- Label ~300–500 frames (bounding box or pixel mask for wire + two horn-tip keypoints) using a tool like CVAT or Label Studio.
- Train a lightweight segmentation model (U-Net or a keypoint-detection head on a MobileNet/ResNet-18 backbone) — this generalizes far better than classical CV across:
  - dusk/dawn lighting (your sample clip),
  - overcast/bright sky,
  - wire crossovers/overlaps and turnouts (Slide 8's harder cases, where two wires appear in frame),
  - birds, insulator hardware, or droppers crossing the wire.
- Run classical CV in parallel as a sanity-check/fallback when model confidence is low — don't fully retire it.

### 5.3 Temporal filtering
- Apply a Kalman filter (or simple moving-average with outlier rejection) across consecutive frames' wire position — contact wire position changes smoothly frame-to-frame at normal train speed, so a single-frame detection glitch (e.g. from a bird or dropper clamp) should be flagged and smoothed rather than reported as a real stagger spike.

---

## 6. Phase 4 — Measurement computation

### 6.1 Stagger
```
horn_left_px, horn_right_px  → pan_head_center_px = midpoint
wire_px                       → detected wire x-position (px)
scale_mm_per_px               → known_horn_width_mm / |horn_right_px − horn_left_px|

stagger_mm = (wire_px − pan_head_center_px) × scale_mm_per_px
```
Sign convention: positive = wire offset toward one rail (define a fixed convention, e.g. "+ve = toward Up line"), so results are comparable across the whole section.

### 6.2 Height
```
Using the vertical reference from Phase 1.4:
height_mm = rail_datum_to_camera_mm − (wire_px_y − reference_px_y) × vertical_scale_mm_per_px
```
Where `vertical_scale_mm_per_px` comes from your chosen vertical reference method (3.4a/b/c).

### 6.3 Error budget (build this explicitly — this is what makes the accuracy number defensible)
Sum the contributing error sources instead of only reporting a single blended number:
- Lens distortion residual (post-calibration, typically sub-mm to a few mm)
- Horn-width measurement tolerance (mechanical wear/manufacturing tolerance on the actual pantograph, usually <5mm)
- Pixel quantization error at your working resolution/distance (compute: `scale_mm_per_px` itself is your pixel resolution limit)
- Vibration/stabilization residual
- Detection model confidence/localization error (measure this directly from validation labels)

Reporting this breakdown alongside the headline number is what turns "we improved from 7% to X%" into something an engineering review will actually accept.

---

## 7. Phase 5 — Location tagging

- Join each frame's measurement to the GPS/chainage lookup table from Phase 2.4.
- Under-canopy/OHE-mast GPS dropout is common — cross-reference with train odometer/tachometer pulses or known mast-spacing (masts are at fixed, surveyed intervals) as a fallback position source, exactly the kind of redundancy Slide 6/9's "mast identification system" implies for the future MRI.
- Store as a structured table: `[timestamp, chainage_km, lat, lon, stagger_mm, height_mm, confidence_score, frame_ref]`.

---

## 8. Phase 6 — Envelope overlay & reporting (Slide 3's requirement)

- Define the permissible stagger/height envelope per applicable OHE design standard (this is a fixed spec value your team already has — pull from the design manual, not the video).
- Draw it as a fixed graphic overlay (rectangle or curve) on each output frame, with the detected wire position plotted live against it — green/amber/red coding for within-tolerance / marginal / out-of-tolerance.
- Auto-flag and timestamp/geotag every out-of-tolerance frame into a separate exceptions report — this is the actionable output for maintenance teams, not the raw CSV.

---

## 9. Phase 7 — Validation against ground truth (the Slide 4 trial)

1. Select a sample of locations along the MAS–AJJ UP/DN trial section.
2. Take manual readings with a calibrated stagger gauge and height gauge at each sampled location — this is your ground truth.
3. Match each manual reading to the nearest chainage-tagged pipeline output.
4. Compute:
   - **MAE** (mean absolute error) and **RMSE** — headline accuracy numbers.
   - **Max error** — worst case, important for a safety-critical measurement.
   - **Bias** (mean signed error) — checks for systematic calibration offset vs random noise; a consistent bias points back to a calibration fix (Phase 1), while random scatter points to a detection/stabilization fix (Phase 3).
5. Report accuracy as **% of the permissible tolerance band**, matching how Slide 2's "0.5–7% error" is presumably expressed, so the comparison is apples-to-apples.

---

## 10. Phase 8 — Iteration loop

| Symptom | Likely cause | Fix |
|---|---|---|
| Consistent offset (bias) in one direction | Calibration/mounting geometry drift | Re-run Phase 1.1–1.2, check camera mount hasn't shifted |
| Scatter increases at higher speed | Rolling shutter / stabilization lag | Upgrade to global shutter, tighten optical-flow window |
| Errors cluster at crossovers/overlaps | Two-wire ambiguity | Add crossover-specific training data, use zone-based ROI switching |
| Errors cluster at dusk/dawn/backlight | Low contrast | CLAHE tuning, consider IR-assisted camera, retrain model on low-light samples (your uploaded clip is a good source) |
| Occasional spike, isolated frames | Birds, droppers, insulators occluding wire | Kalman smoothing + confidence-based frame rejection |

---

## 11. Suggested tech stack

- **Video/CV:** Python, OpenCV, ffmpeg
- **ML (if pursuing 5.2):** PyTorch, a small U-Net/keypoint model, CVAT for labeling
- **Filtering:** `filterpy` (Kalman) or simple pandas rolling-window smoothing
- **Data pipeline:** pandas/CSV to start; move to a proper time-series DB (e.g. TimescaleDB) once running section-wide, not just a trial clip
- **Reporting:** generate the overlay video with OpenCV's drawing functions; generate the tabular/exception report as a spreadsheet (xlsx) or PDF for the validation review

---

## 12. Suggested milestone sequence

1. **Week 1–2:** Camera calibration rig + intrinsic/extrinsic calibration; classical CV baseline detector running on your existing clip.
2. **Week 2–3:** Stagger/height computation + temporal smoothing; sanity-check numbers against a handful of manual readings.
3. **Week 3–4:** Label a training set from field footage; train the ML detector; compare accuracy vs classical baseline.
4. **Week 4–5:** GPS/chainage tagging pipeline; envelope overlay + exceptions report.
5. **Week 5–6:** Full MAS–AJJ trial run; formal validation against manual readings; write up the error budget and final accuracy number for Slide 4.

---

## 13. Where this connects to the future MRI (Slides 6–9)

This camera-based pipeline is functionally a **cheaper, faster-to-deploy version** of what the LiDAR-based MRI will do natively:
- LiDAR gives direct 3D point coordinates (Slide 7), removing the need for the horn-width self-calibration trick in §3.3 and the vertical-reference workaround in §3.4 — height and stagger fall out directly from the point cloud.
- The envelope overlay, GPS tagging, and exceptions-report logic you build here (Phases 5–6) carry over almost unchanged as the reporting layer for the LiDAR system.
- The validation methodology in Phase 7 (MAE/RMSE/bias against manual ground truth) is exactly what you'd re-run to qualify the LiDAR system once procured (Slide 10) — so this trial isn't throwaway work, it's the validation template for the bigger investment.
