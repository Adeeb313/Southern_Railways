
import json
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime

PROJECT_ROOT = Path(r"C:\AiSpry")

IMAGE_ROOT = (
    PROJECT_ROOT / "02_data" / "extracted_frames"
    / "label_studio_frames"
)

ANNOTATION_ROOT = PROJECT_ROOT / "03_annotations"
OUTPUT_ROOT = PROJECT_ROOT / "04_datasets"

PROJECTS = {
    "normal": {
        "image_folder": "label_studio_normal",
        "annotation_file": "normal_coco.json",
    },
    "bridge": {
        "image_folder": "label_studio_bridge",
        "annotation_file": "bridge_coco.json",
    },
    "mast": {
        "image_folder": "label_studio_mast",
        "annotation_file": "mast_coco.json",
    },
}


def extract_identity(filename):
    name = Path(filename).stem.lower()

    # COCO filename format
    coco = re.search(
        r"video__?(\d+)__.*?__(\d{8})t(\d{6})__t(\d+)ms__f(\d+)",
        name
    )

    if coco:
        video_number = coco.group(1)
        date = datetime.strptime(coco.group(2), "%Y%m%d").date()
        time = datetime.strptime(coco.group(3), "%H%M%S").time()

        return (
            video_number,
            date.isoformat(),
            time.strftime("%H:%M:%S"),
            coco.group(4),
            coco.group(5),
        )

    # Local filename format
    local = re.search(
        r"video_(\d+)_.*?-(\d{1,2})_([a-z]{3})_(\d{4})_"
        r"(\d{1,2})_(\d{2})_(\d{2})_(am|pm)_t(\d+)ms_f(\d+)",
        name
    )

    if local:
        video_number = local.group(1)

        date = datetime.strptime(
            f"{local.group(2)} {local.group(3)} {local.group(4)}",
            "%d %b %Y"
        ).date()

        hour = int(local.group(5))
        minute = int(local.group(6))
        second = int(local.group(7))
        period = local.group(8)

        if period == "pm" and hour != 12:
            hour += 12
        elif period == "am" and hour == 12:
            hour = 0

        time = datetime.strptime(
            f"{hour:02d}:{minute:02d}:{second:02d}",
            "%H:%M:%S"
        ).time()

        return (
            video_number,
            date.isoformat(),
            time.strftime("%H:%M:%S"),
            local.group(9),
            local.group(10),
        )

    return None


def index_local_images(folder):
    index = defaultdict(list)

    for path in folder.rglob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        identity = extract_identity(path.name)

        if identity:
            index[identity].append(path)

    return index


def process_project(project_name, config):
    print(f"\n{'=' * 60}")
    print(f"Processing: {project_name.upper()}")
    print(f"{'=' * 60}")

    image_folder = IMAGE_ROOT / config["image_folder"]
    annotation_file = ANNOTATION_ROOT / config["annotation_file"]

    output_folder = OUTPUT_ROOT / project_name
    output_folder.mkdir(parents=True, exist_ok=True)

    with open(annotation_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    local_index = index_local_images(image_folder)

    prepared_images = []
    matched_ids = set()

    missing = []
    ambiguous = []
    matched = []

    for image in coco["images"]:
        coco_filename = image["file_name"]
        identity = extract_identity(coco_filename)

        if identity is None:
            missing.append({
                "coco_filename": coco_filename,
                "reason": "Could not parse filename"
            })
            continue

        candidates = local_index.get(identity, [])

        if len(candidates) == 0:
            missing.append({
                "coco_filename": coco_filename,
                "identity": identity
            })

        elif len(candidates) > 1:
            ambiguous.append({
                "coco_filename": coco_filename,
                "identity": identity,
                "local_matches": [str(p) for p in candidates]
            })

        else:
            local_path = candidates[0]

            prepared_image = image.copy()
            prepared_image["file_name"] = str(local_path)

            prepared_images.append(prepared_image)
            matched_ids.add(image["id"])

            matched.append({
                "coco_filename": coco_filename,
                "local_filename": str(local_path)
            })

    prepared_annotations = [
        ann for ann in coco["annotations"]
        if ann["image_id"] in matched_ids
    ]

    prepared_coco = {
        "images": prepared_images,
        "annotations": prepared_annotations,
        "categories": coco["categories"]
    }

    with open(
        output_folder / "annotations.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(prepared_coco, f, indent=2)

    report = {
        "project": project_name,
        "source_images": len(coco["images"]),
        "source_annotations": len(coco["annotations"]),
        "local_images_indexed": sum(
            len(paths) for paths in local_index.values()
        ),
        "matched_images": len(prepared_images),
        "missing_matches": len(missing),
        "ambiguous_matches": len(ambiguous),
        "prepared_annotations": len(prepared_annotations),
        "missing": missing,
        "ambiguous_matches": ambiguous,
        "matched": matched
    }

    with open(
        output_folder / "preparation_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    print("Source images       :", len(coco["images"]))
    print("Matched images      :", len(prepared_images))
    print("Missing matches     :", len(missing))
    print("Ambiguous matches   :", len(ambiguous))
    print("Prepared annotations:", len(prepared_annotations))


def main():
    for project_name, config in PROJECTS.items():
        process_project(project_name, config)


if __name__ == "__main__":
    main()
