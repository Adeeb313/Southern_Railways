# Railway Contact Wire Monitoring — A-to-Z Pipeline

## End-to-end flow

1. **Video input** — OpenCV reads every selected frame at native coordinates.
2. **Active image region** — pillarbox/letterbox black borders are excluded.
3. **Pantograph carbon-strip detection** — inverse-Otsu silhouette segmentation,
   connected-component selection, per-row extents, flat plateau extraction and
   running-median width guard.
4. **OHE/contact-wire detection** — search the region above the strip, build a
   dark-pixel column-occupancy profile, form candidates, fit a line and score
   candidates using strip reach, continuity, geometry, darkness and temporal
   consistency.
5. **Contact point** — intersect the detected wire line with the detected strip
   contact row; optional local intensity refinement is constrained by the
   geometric result.
6. **Mast detection** — detect vertical structures outside the pantograph span.
7. **Mast side state** — classify LEFT/RIGHT and carry the previous side through
   temporary missed mast frames.
8. **Temporal tracking** — gate implausible jumps, smooth valid detections and
   carry the last good value for a bounded number of frames.
9. **Pixel-to-mm calibration** — convert the horizontal offset using the
   configured pantograph/strip calibration.
10. **Stagger sign** — apply the configured mast-side sign convention.
11. **Height estimation** — estimate wire height from the strip reference row and
    configured physical reference/calibration.
12. **Abnormality evaluation** — apply configured stagger/height/confidence rules.
13. **Overlay rendering** — draw contact wire, contact point, strip/reference
    geometry, mast and safety-state indicators.
14. **Frame-level records** — write a CSV row for every processed frame.
15. **Summary/report outputs** — write summary/config and available report files.
16. **Browser video conversion** — convert the OpenCV `mp4v` output to H.264,
    `yuv420p`, MP4 with `+faststart` before displaying it in Streamlit.
17. **History** — persist the analysis session, status, outputs and summary in
    SQLite.

## Streamlit result tabs

- Overview
- Processed Video
- Detection Results
- Alerts
- Downloads

The visualization tab has been intentionally removed.
