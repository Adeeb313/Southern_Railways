"""
Extract frames from videos at a fixed sampling rate.

Default: 2 FPS (one frame every 0.5 seconds).
Input:  02_Data/raw_videos/
Output: 02_Data/extracted_frames/video_01, video_02, ...
Manifest: 02_Data/data_manifest.csv

Examples:
  # 1. Run all videos sequentially (default):
  python e_f.py

  # 2. Run all videos SIMULTANEOUSLY (in parallel using multiple CPU workers):
  python e_f.py --parallel

  # 3. Run an INDIVIDUAL video (by index 1, 2, 3 or by name):
  python e_f.py --video 1
  python e_f.py --video video_02
  python e_f.py --video "8_AJJ"
"""

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "02_Data" / "raw_videos"
OUTPUT_ROOT = PROJECT_ROOT / "02_Data" / "extracted_frames"
MANIFEST_PATH = PROJECT_ROOT / "02_Data" / "data_manifest.csv"
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".m4v", ".mpeg", ".mpg"}


def safe_stem(name):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return cleaned or "video"


def load_existing_manifest(path):
    if not path.exists():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))
    except (OSError, csv.Error):
        return []


def extract_single_video(task):
    """Worker function to extract frames for a single video."""
    video_number, video_path, fps, overwrite = task
    video_id = f"video_{video_number:02d}"
    output_dir = OUTPUT_ROOT / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path.name}")
        rows.append({
            "source_video": video_path.name, "video_id": video_id,
            "output_filename": "", "timestamp_seconds": "",
            "source_fps": "", "source_frame_index": "", "width": "",
            "height": "", "status": "ERROR: could not open video"
        })
        cap.release()
        return video_id, video_path.name, 0, 0, 1, rows

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if source_fps <= 0 or frame_count <= 0:
        print(f"[ERROR] Invalid video metadata for {video_path.name}")
        rows.append({
            "source_video": video_path.name, "video_id": video_id,
            "output_filename": "", "timestamp_seconds": "",
            "source_fps": source_fps, "source_frame_index": "",
            "width": width, "height": height,
            "status": "ERROR: invalid video metadata"
        })
        cap.release()
        return video_id, video_path.name, 0, 0, 1, rows

    duration = frame_count / source_fps
    interval = 1.0 / fps
    target_count = int(duration * fps + 1e-9)
    saved = skipped = errors = 0

    print(f"[{video_id}] Starting: {video_path.name} | FPS={source_fps:.2f} | frames={frame_count} | duration={duration:.2f}s")

    for target_index in range(target_count):
        timestamp = target_index * interval
        frame_index = min(int(round(timestamp * source_fps)), frame_count - 1)
        extracted_frame_number = target_index + 1
        output_name = (
            f"{video_id}_{safe_stem(video_path.stem)}_"
            f"t{int(round(timestamp * 1000)):09d}ms_f{extracted_frame_number:06d}.jpg"
        )
        output_path = output_dir / output_name

        if output_path.exists() and not overwrite:
            skipped += 1
            status = "SKIPPED_EXISTING"
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                errors += 1
                status = "ERROR: frame read failed"
            elif not cv2.imwrite(str(output_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                errors += 1
                status = "ERROR: image write failed"
            else:
                saved += 1
                status = "SAVED"

        rows.append({
            "source_video": video_path.name,
            "video_id": video_id,
            "output_filename": str(output_path.relative_to(PROJECT_ROOT))
                if status in {"SAVED", "SKIPPED_EXISTING"} else output_name,
            "timestamp_seconds": f"{timestamp:.3f}",
            "source_fps": f"{source_fps:.6f}",
            "source_frame_index": frame_index,
            "extracted_frame_number": extracted_frame_number,
            "width": width,
            "height": height,
            "status": status,
        })

    cap.release()
    print(f"[{video_id}] Finished: {video_path.name} (Saved: {saved}, Skipped: {skipped}, Errors: {errors})")
    return video_id, video_path.name, saved, skipped, errors, rows


def main():
    parser = argparse.ArgumentParser(description="Extract video frames sequentially, simultaneously, or individually.")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Frames to extract per second of video (default: 2.0).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite matching frame images; otherwise existing images are skipped.")
    parser.add_argument("--video", "-v", type=str, default=None,
                        help="Extract an INDIVIDUAL video by index (1, 2, 3), video ID (video_01), or filename.")
    parser.add_argument("--parallel", "-p", action="store_true",
                        help="Run extraction for all videos SIMULTANEOUSLY using multiple processes.")
    parser.add_argument("--workers", "-w", type=int, default=None,
                        help="Number of parallel worker processes (default: number of videos or CPU cores).")
    args = parser.parse_args()

    if args.fps <= 0:
        raise SystemExit("--fps must be greater than zero.")
    if not INPUT_DIR.exists():
        raise SystemExit(
            f"Input folder does not exist: {INPUT_DIR}\n"
            "Run python folders.py first."
        )

    all_videos = sorted(p for p in INPUT_DIR.iterdir()
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not all_videos:
        raise SystemExit(
            f"No supported videos found in {INPUT_DIR}. "
            "Copy AVI/MP4/MOV/MKV files into 02_Data/raw_videos/."
        )

    # Map indexed entries: list of (video_number, video_path)
    indexed_videos = list(enumerate(all_videos, start=1))

    # Filter if individual video is requested
    if args.video is not None:
        target = args.video.strip()
        selected = []
        # Check if integer index
        if target.isdigit():
            idx = int(target)
            selected = [(num, path) for num, path in indexed_videos if num == idx]
        else:
            # Check for video_XX format or filename substring match
            for num, path in indexed_videos:
                video_id = f"video_{num:02d}"
                if target.lower() == video_id.lower() or target.lower() in path.name.lower():
                    selected.append((num, path))

        if not selected:
            available_list = "\n".join(f"  [{num}] video_{num:02d} -> {path.name}" for num, path in indexed_videos)
            raise SystemExit(
                f"No video matching '{args.video}'. Available videos:\n{available_list}"
            )
        videos_to_process = selected
    else:
        videos_to_process = indexed_videos

    tasks = [
        (num, path, args.fps, args.overwrite)
        for num, path in videos_to_process
    ]

    print(f"Input Directory: {INPUT_DIR}")
    print(f"Sampling Rate:   {args.fps:g} frames/second")
    print(f"Videos to process: {len(tasks)}")
    mode = "SIMULTANEOUS (Parallel)" if (args.parallel or (args.workers and args.workers > 1)) else "SEQUENTIAL"
    print(f"Execution Mode:  {mode}\n")

    results = []

    # Execute either simultaneously or sequentially
    if args.parallel or (args.workers and args.workers > 1):
        num_workers = args.workers if args.workers else min(len(tasks), 4)
        print(f"Starting ProcessPoolExecutor with {num_workers} parallel workers...\n")
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_task = {executor.submit(extract_single_video, t): t for t in tasks}
            for future in as_completed(future_to_task):
                try:
                    res = future.result()
                    results.append(res)
                except Exception as exc:
                    print(f"[EXCEPTION] Task failed: {exc}")
    else:
        for t in tasks:
            res = extract_single_video(t)
            results.append(res)

    # Sort results by video_id
    results.sort(key=lambda r: r[0])

    # Aggregate manifest rows
    new_rows = []
    total_saved = total_skipped = total_errors = 0
    processed_names = {r[1] for r in results}

    for _, _, saved, skipped, errors, rows in results:
        total_saved += saved
        total_skipped += skipped
        total_errors += errors
        new_rows.extend(rows)

    # Preserve any previous manifest entries for videos not re-processed in this run
    old_rows = load_existing_manifest(MANIFEST_PATH)
    preserved_rows = [row for row in old_rows if row.get("source_video", "") not in processed_names]

    fields = ["source_video", "video_id", "output_filename", "timestamp_seconds",
              "source_fps", "source_frame_index", "extracted_frame_number", "width", "height", "status"]
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(preserved_rows + new_rows)

    print("\n--------------------------------------------------")
    print(f"Finished: {total_saved} saved, {total_skipped} skipped, {total_errors} errors.")
    print(f"Manifest updated: {MANIFEST_PATH}")
    print("--------------------------------------------------")


if __name__ == "__main__":
    main()

