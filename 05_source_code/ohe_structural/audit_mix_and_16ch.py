"""Phase 1 & Phase 3 Read-Only Audit: Existing 17-ch OHE Structural Pipeline + Mix Dataset."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_DISK_INDEX: Optional[Dict[Tuple[str, str], Path]] = None


def _build_disk_index(project_root: Path) -> Dict[Tuple[str, str], Path]:
    idx: Dict[Tuple[str, str], Path] = {}
    ls_root = project_root / "02_raw_data" / "label_studio_frames"
    for p in ls_root.rglob("*.jpg"):
        m = re.search(r"video_?(\d+).+?(t\d+ms_f\d+)", p.name.replace("__", "_"), re.IGNORECASE)
        if m:
            idx[(m.group(1), m.group(2).lower())] = p
    return idx


def resolve_image_path(file_name: str, project_root: Path) -> Path:
    global _DISK_INDEX
    base = Path(file_name).name
    candidates = [
        project_root / file_name,
        project_root / "02_raw_data" / "label_studio_frames" / "all" / base,
    ]
    for c in candidates:
        if c.is_file():
            return c
    if _DISK_INDEX is None:
        _DISK_INDEX = _build_disk_index(project_root)
    m = re.search(r"video_?(\d+).+?(t\d+ms_f\d+)", base.replace("__", "_"), re.IGNORECASE)
    if m:
        hit = _DISK_INDEX.get((m.group(1), m.group(2).lower()))
        if hit is not None:
            return hit
    return candidates[-1]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_video_group(file_name: str) -> str:
    base = Path(file_name).name
    m = re.match(r"(.+?)__t\d+ms__f\d+", base)
    return m.group(1) if m else base


def audit_coco_file(path: Path, resolve_images: bool = True) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    imgs = data.get("images", [])
    anns = data.get("annotations", [])
    cats = data.get("categories", [])
    cat_map = {c["id"]: c["name"] for c in cats}

    img_ids = [im["id"] for im in imgs]
    ann_ids = [a["id"] for a in anns]
    cat_counts = Counter(cat_map.get(a["category_id"], str(a["category_id"])) for a in anns)

    resolved_count = 0
    missing_images: List[str] = []
    sha_map: Dict[str, List[str]] = defaultdict(list)
    dims: Counter = Counter()
    video_groups: Counter = Counter()

    if resolve_images:
        for im in imgs:
            fn = im.get("file_name", "")
            video_groups[_extract_video_group(fn)] += 1
            try:
                rp = resolve_image_path(fn, PROJECT_ROOT)
                if rp.is_file():
                    resolved_count += 1
                    sha = _sha256_file(rp)
                    sha_map[sha].append(fn)
                    with Image.open(rp) as pil_im:
                        dims[pil_im.size] += 1
                else:
                    missing_images.append(fn)
            except Exception:
                missing_images.append(fn)

    # Polygon & bbox validity
    malformed_anns = 0
    empty_seg = 0
    bad_bbox = 0
    img_by_id = {im["id"]: im for im in imgs}
    for a in anns:
        seg = a.get("segmentation")
        bbox = a.get("bbox")
        if not seg or not isinstance(seg, list) or not any(isinstance(poly, list) and len(poly) >= 6 for poly in seg):
            empty_seg += 1
            malformed_anns += 1
        if not bbox or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            bad_bbox += 1
            malformed_anns += 1
        if a.get("image_id") not in img_by_id:
            malformed_anns += 1

    internal_dups = {k: v for k, v in sha_map.items() if len(v) > 1}
    return {
        "path": str(path),
        "images": len(imgs),
        "unique_image_ids": len(set(img_ids)),
        "annotations": len(anns),
        "unique_annotation_ids": len(set(ann_ids)),
        "categories": cats,
        "category_counts": dict(cat_counts),
        "resolved_on_disk": resolved_count,
        "missing_on_disk": len(missing_images),
        "missing_sample": missing_images[:5],
        "image_dimensions": {f"{w}x{h}": c for (w, h), c in dims.items()},
        "internal_sha256_duplicates": len(internal_dups),
        "malformed_annotations": malformed_anns,
        "empty_segmentation": empty_seg,
        "bad_bbox": bad_bbox,
        "video_groups": dict(video_groups),
        "sha_to_files": {k: v[0] for k, v in sha_map.items()},
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "mix_iteration"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Auditing Mix dataset (03_annotations/mix_coco.json)...", flush=True)
    mix_audit = audit_coco_file(PROJECT_ROOT / "03_annotations" / "mix_coco.json", resolve_images=True)

    print("2/3 Auditing existing train/val/test datasets...", flush=True)
    iter3_train = audit_coco_file(PROJECT_ROOT / "04_datasets" / "mobilesam" / "iteration_3" / "train_coco_iter3.json", resolve_images=True)
    iter3_val = audit_coco_file(PROJECT_ROOT / "04_datasets" / "mobilesam" / "iteration_3" / "val_coco_iter3.json", resolve_images=True)
    mr_train = audit_coco_file(PROJECT_ROOT / "04_datasets" / "model_ready" / "train_coco_model_ready.json", resolve_images=False)
    mr_val = audit_coco_file(PROJECT_ROOT / "04_datasets" / "model_ready" / "val_coco_model_ready.json", resolve_images=False)
    mr_test = audit_coco_file(PROJECT_ROOT / "04_datasets" / "model_ready" / "test_coco_model_ready.json", resolve_images=True)

    # Cross-dataset SHA-256 overlap check
    mix_shas = set(mix_audit["sha_to_files"].keys())
    train_shas = set(iter3_train["sha_to_files"].keys())
    val_shas = set(iter3_val["sha_to_files"].keys())
    test_shas = set(mr_test["sha_to_files"].keys())

    overlap = {
        "mix_vs_iter3_train": len(mix_shas & train_shas),
        "mix_vs_iter3_val": len(mix_shas & val_shas),
        "mix_vs_model_ready_test": len(mix_shas & test_shas),
        "mix_vs_iter3_train_files": [mix_audit["sha_to_files"][s] for s in (mix_shas & train_shas)][:10],
        "mix_vs_iter3_val_files": [mix_audit["sha_to_files"][s] for s in (mix_shas & val_shas)][:10],
        "mix_vs_test_files": [mix_audit["sha_to_files"][s] for s in (mix_shas & test_shas)][:10],
    }

    # Check scenario coverage in Mix
    mix_data = json.loads((PROJECT_ROOT / "03_annotations" / "mix_coco.json").read_text(encoding="utf-8"))
    mix_cat_map = {c["id"]: c["name"] for c in mix_data["categories"]}
    img_cats: Dict[int, set] = defaultdict(set)
    for a in mix_data["annotations"]:
        img_cats[a["image_id"]].add(mix_cat_map.get(a["category_id"], ""))

    scenario_counts = {
        "forest_tree_vegetation_images": sum(1 for cs in img_cats.values() if "tree_vegetation" in cs),
        "mast_ohe_mast_images": sum(1 for cs in img_cats.values() if "ohe_mast" in cs),
        "cantilever_assembly_images": sum(1 for cs in img_cats.values() if "cantilever_assembly" in cs),
        "bridge_structure_images": sum(1 for cs in img_cats.values() if "bridge_structure" in cs),
        "portal_gantry_images": sum(1 for cs in img_cats.values() if "ohe_portal_gantry" in cs),
        "contact_point_images": sum(1 for cs in img_cats.values() if "contact_point" in cs),
        "contact_wire_images": sum(1 for cs in img_cats.values() if "contact_wire" in cs),
        "carbon_strip_images": sum(1 for cs in img_cats.values() if "carbon_strip" in cs),
    }

    # Strip large sha_to_files maps before saving JSON
    for d in (mix_audit, iter3_train, iter3_val, mr_train, mr_val, mr_test):
        d.pop("sha_to_files", None)

    report = {
        "mix_coco": mix_audit,
        "mix_scenario_image_counts": scenario_counts,
        "cross_dataset_sha256_overlap": overlap,
        "existing_datasets": {
            "iter3_train": iter3_train,
            "iter3_val": iter3_val,
            "model_ready_train": mr_train,
            "model_ready_val": mr_val,
            "model_ready_test": mr_test,
        },
    }
    out_path = out_dir / "phase1_phase3_dataset_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("3/3 Audit complete ->", out_path, flush=True)
    print("MIX SUMMARY:", json.dumps({
        "images": mix_audit["images"],
        "annotations": mix_audit["annotations"],
        "resolved_on_disk": mix_audit["resolved_on_disk"],
        "missing_on_disk": mix_audit["missing_on_disk"],
        "internal_sha256_duplicates": mix_audit["internal_sha256_duplicates"],
        "malformed_annotations": mix_audit["malformed_annotations"],
        "scenario_counts": scenario_counts,
        "overlap": overlap,
        "video_groups": mix_audit["video_groups"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
