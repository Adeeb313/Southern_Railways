# Railway Contact Wire Monitoring & Detection System

## Run

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline

Video upload → frame-range selection → carbon-strip detection → contact-wire
candidate detection → contact-point detection → mast/side tracking → stagger
calculation → height estimation → confidence/alert evaluation → annotated
video + CSV + summary → Streamlit results/history/downloads.

The upload screen uses an inclusive `Start frame` / `End frame` range. Frame 0
is the first frame.

## CLI

```bash
python -m pipeline.run_pipeline --input path/to/video.mp4
```

## Important

The height values in the current POC are estimates tied to the configured
calibration/reference model and require field validation before being treated
as surveyed measurements.


## Current UI / playback fixes

- The **Visualizations** tab and visualization renderer were removed.
- Every History item is a self-contained card. Its **⋮ menu contains Open,
  Rename and Delete**, with no external history action column.
- The header uses `st.html()` instead of Markdown HTML, so the raw `<div>` /
  `<p>` markup cannot appear as visible page text.
- Processed video is converted to **H.264 + yuv420p + faststart MP4** using
  system FFmpeg or the `imageio-ffmpeg` dependency before Streamlit playback.
- Upload supports an inclusive **Start frame / End frame** range.
- Reference screenshots and available frame samples are included under
  `reference/`; available sample video material is under `data/sample/`.
