from pathlib import Path

# Creates the project structure relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent

FOLDERS = [
    "01_documentation",
    "02_data/raw_videos",
    "02_data/extracted_frames/video_01",
    "02_data/extracted_frames/video_02",
    "02_data/extracted_frames/video_03",
    "02_data/hard_negative_frames",
    "03_annotations",
    "04_datasets",
    "05_source_code",
    "06_models",
    "07_experiments",
    "08_outputs",
    "09_archive",
]

def main():
    print(f"Project root: {PROJECT_ROOT}")
    for relative_folder in FOLDERS:
        path = PROJECT_ROOT / relative_folder
        was_present = path.exists()
        path.mkdir(parents=True, exist_ok=True)
        print(f"[{'EXISTS' if was_present else 'CREATED'}] {relative_folder}")

    print("\nFolder structure is ready.")
    print("Copy your original videos into:")
    print(PROJECT_ROOT / "02_data" / "raw_videos")

if __name__ == "__main__":
    main()
