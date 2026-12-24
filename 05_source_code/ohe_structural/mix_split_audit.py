"""Read-only revised Mix split audit: deduplication, raw-AVI frame verification, manifest, and class distribution."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audit_mix_and_16ch import resolve_image_path  # noqa: E402

ACTIVE_15_CLASSES = [
    "bridge_structure",
    "cantilever_assembly",
    "carbon_strip",
    "catenary_wire",
    "contact_point",
    "contact_wire",
    "cross_span_wire",
    "dropper",
    "jumper_wire",
    "ohe_insulator",
    "ohe_mast",
    "ohe_portal_gantry",
    "other_background",
    "section _insulator_assembly",
    "tree_vegetation",
]

RAW_VIDEO_MAP = {
    "01": PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_43_28_PM.avi",
    "02": PROJECT_ROOT / "02_raw_data" / "raw_videos" / "24_MAS-AJJ DN fast line-19_Dec_2025_02_48_28_PM.avi",
    "03": PROJECT_ROOT / "02_raw_data" / "raw_videos" / "8_AJJ-JTJ DN LINE-19_Dec_2025_05_09_34_PM.avi",
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_cat_name(name: str) -> str:
    if name == "section_insulator_assembly":
        return "section _insulator_assembly"
    return name


def _parse_video_frame(file_name: str) -> Tuple[str, Optional[int], Optional[int]]:
    base = Path(file_name).name.replace("__", "_")
    mv = re.search(r"video_?(\d+)", base, re.IGNORECASE)
    mt = re.search(r"_t(\d+)ms", base, re.IGNORECASE)
    mf = re.search(r"_f(\d+)", base, re.IGNORECASE)
    vid_num = mv.group(1).zfill(2) if mv else "unknown"
    ts_ms = int(mt.group(1)) if mt else None
    f_idx = int(mf.group(1)) if mf else None
    return vid_num, ts_ms, f_idx


def _scenario_label(cat_counts: Dict[str, int]) -> str:
    tags = []
    if cat_counts.get("tree_vegetation", 0) > 0:
        tags.append("forest")
    if cat_counts.get("ohe_portal_gantry", 0) > 0:
        tags.append("portal_gantry")
    if cat_counts.get("cantilever_assembly", 0) > 0:
        tags.append("cantilever")
    if cat_counts.get("bridge_structure", 0) > 0:
        tags.append("bridge")
    if cat_counts.get("ohe_mast", 0) > 0:
        tags.append("mast")
    return "+".join(tags) if tags else "normal_ohe"


def _verify_against_raw_video(
    disk_path: Path,
    vid_num: str,
    f_idx: Optional[int],
    ts_ms: Optional[int],
    caps: Dict[str, cv2.VideoCapture],
) -> Optional[float]:
    if vid_num not in caps:
        return None
    cap = caps[vid_num]
    if not cap.isOpened():
        return None
    img_bgr = cv2.imread(str(disk_path))
    if img_bgr is None:
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 20.0
    cand_indices = []
    if ts_ms is not None:
        raw_f = int(round((ts_ms / 1000.0) * fps))
        cand_indices.extend([raw_f, max(0, raw_f - 1), raw_f + 1])
    if f_idx is not None:
        cand_indices.extend([f_idx, max(0, f_idx - 1)])
    best_mad: Optional[float] = None
    for cand_idx in cand_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cand_idx)
        ok, frm = cap.read()
        if ok and frm is not None and frm.shape == img_bgr.shape:
            mad = float(np.mean(np.abs(frm.astype(np.float32) - img_bgr.astype(np.float32))))
            if best_mad is None or mad < best_mad:
                best_mad = mad
                if best_mad <= 2.0:
                    break
    return round(best_mad, 3) if best_mad is not None else None


def main() -> None:
    out_dir = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "mix_iteration"
    out_dir.mkdir(parents=True, exist_ok=True)

    mix_data = json.loads((PROJECT_ROOT / "03_annotations" / "mix_coco.json").read_text(encoding="utf-8"))
    mix_cat_map = {c["id"]: _normalize_cat_name(c["name"]) for c in mix_data["categories"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in mix_data["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    caps = {k: cv2.VideoCapture(str(v)) for k, v in RAW_VIDEO_MAP.items() if v.is_file()}

    records: List[Dict[str, Any]] = []
    sha_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    try:
        for im in mix_data["images"]:
            im_id = im["id"]
            fn = im["file_name"]
            disk_path = resolve_image_path(fn, PROJECT_ROOT)
            sha = _sha256(disk_path)
            vid_num, ts_ms, f_idx = _parse_video_frame(fn)
            mad = _verify_against_raw_video(disk_path, vid_num, f_idx, ts_ms, caps)

            im_anns = anns_by_img[im_id]
            cls_counts = Counter(mix_cat_map[a["category_id"]] for a in im_anns)
            cls_dict = {c: int(cls_counts.get(c, 0)) for c in ACTIVE_15_CLASSES}

            rec = {
                "image_id": im_id,
                "file_name": fn,
                "disk_name": disk_path.name,
                "sha256": sha,
                "source_video": f"video_{vid_num}",
                "raw_video_file": RAW_VIDEO_MAP[vid_num].name if vid_num in RAW_VIDEO_MAP else "unknown",
                "frame_index": f_idx,
                "timestamp_ms": ts_ms,
                "video_frame_mad": mad,
                "scenario": _scenario_label(cls_dict),
                "annotation_count": len(im_anns),
                "has_contact_point": cls_dict["contact_point"] > 0,
                "has_carbon_strip": cls_dict["carbon_strip"] > 0,
                "class_counts": cls_dict,
                "annotations": im_anns,
            }
            records.append(rec)
            sha_groups[sha].append(rec)
    finally:
        for cap in caps.values():
            cap.release()

    # 1. Inspect duplicates & decide retention
    duplicate_reports = []
    excluded_ids = set()
    for sha, grp in sha_groups.items():
        if len(grp) > 1:
            # Retain the copy with higher annotation_count (tie-breaker: lower image_id)
            grp_sorted = sorted(grp, key=lambda r: (-r["annotation_count"], r["image_id"]))
            kept = grp_sorted[0]
            for dropped in grp_sorted[1:]:
                excluded_ids.add(dropped["image_id"])
            duplicate_reports.append({
                "sha256": sha,
                "copies": [
                    {
                        "image_id": r["image_id"],
                        "file_name": r["file_name"],
                        "source_video": r["source_video"],
                        "frame_index": r["frame_index"],
                        "annotation_count": r["annotation_count"],
                        "nonzero_classes": {k: v for k, v in r["class_counts"].items() if v > 0},
                    }
                    for r in grp_sorted
                ],
                "retained_image_id": kept["image_id"],
                "excluded_image_ids": [d["image_id"] for d in grp_sorted[1:]],
            })

    # 2. Assign proposed split (Video 01 + Video 03 -> train; Video 02 -> val)
    manifest_rows = []
    mix_train_cls = Counter()
    mix_val_cls = Counter()
    mix_train_cnt = mix_val_cnt = 0
    missing_cp_images = []
    missing_cs_images = []
    video_continuity: Dict[str, List[int]] = defaultdict(list)

    for r in records:
        if r["image_id"] in excluded_ids:
            split = "excluded_duplicate"
        elif r["source_video"] in ("video_01", "video_03"):
            split = "train"
            mix_train_cnt += 1
            for k, v in r["class_counts"].items():
                mix_train_cls[k] += v
        elif r["source_video"] == "video_02":
            split = "val"
            mix_val_cnt += 1
            for k, v in r["class_counts"].items():
                mix_val_cls[k] += v
        else:
            split = "unassigned"

        if r["image_id"] not in excluded_ids:
            if r["frame_index"] is not None:
                video_continuity[r["source_video"]].append(r["frame_index"])
            if not r["has_contact_point"]:
                missing_cp_images.append({"image_id": r["image_id"], "file_name": r["disk_name"], "split": split})
            if not r["has_carbon_strip"]:
                missing_cs_images.append({"image_id": r["image_id"], "file_name": r["disk_name"], "split": split})

        row_flat = {
            "image_id": r["image_id"],
            "file_name": r["disk_name"],
            "sha256": r["sha256"],
            "source_video": r["source_video"],
            "frame_index": r["frame_index"],
            "timestamp_ms": r["timestamp_ms"],
            "video_frame_mad": r["video_frame_mad"],
            "scenario": r["scenario"],
            "annotation_count": r["annotation_count"],
            "has_contact_point": r["has_contact_point"],
            "has_carbon_strip": r["has_carbon_strip"],
            "proposed_split": split,
        }
        for c in ACTIVE_15_CLASSES:
            row_flat[f"cls_{c}"] = r["class_counts"][c]
        manifest_rows.append(row_flat)

    # Save manifest CSV
    manifest_csv = out_dir / "revised_mix_split_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Original 412 / 88 / 89 per-class counts from 04_datasets/model_ready/
    def _coco_cls_counts(p: Path) -> Tuple[int, int, Counter]:
        d = json.loads(p.read_text(encoding="utf-8"))
        cmap = {c["id"]: _normalize_cat_name(c["name"]) for c in d["categories"]}
        cnt = Counter(cmap[a["category_id"]] for a in d["annotations"])
        return len(d["images"]), len(d["annotations"]), cnt

    mr_dir = PROJECT_ROOT / "04_datasets" / "model_ready"
    orig_tr_im, orig_tr_ann, orig_tr_cls = _coco_cls_counts(mr_dir / "train_coco_model_ready.json")
    orig_va_im, orig_va_ann, orig_va_cls = _coco_cls_counts(mr_dir / "val_coco_model_ready.json")
    orig_te_im, orig_te_ann, orig_te_cls = _coco_cls_counts(mr_dir / "test_coco_model_ready.json")

    merged_tr_cls = {c: orig_tr_cls[c] + mix_train_cls[c] for c in ACTIVE_15_CLASSES}
    merged_va_cls = {c: orig_va_cls[c] + mix_val_cls[c] for c in ACTIVE_15_CLASSES}
    low_rep_classes = [c for c in ACTIVE_15_CLASSES if merged_tr_cls[c] < 50]

    continuity_report = {}
    for vname, fidxs in sorted(video_continuity.items()):
        f_sorted = sorted(fidxs)
        gaps = [f_sorted[i] - f_sorted[i - 1] for i in range(1, len(f_sorted))]
        continuity_report[vname] = {
            "unique_frames": len(f_sorted),
            "min_frame_idx": f_sorted[0],
            "max_frame_idx": f_sorted[-1],
            "min_step": min(gaps) if gaps else 0,
            "max_step": max(gaps) if gaps else 0,
            "median_step": float(np.median(gaps)) if gaps else 0.0,
        }

    audit_summary = {
        "duplicates": duplicate_reports,
        "source_video_verification": {
            "total_mix_records": len(records),
            "unique_mix_images": len(records) - len(excluded_ids),
            "verified_with_raw_avi_mad_le_10": sum(
                1 for r in records if r["video_frame_mad"] is not None and r["video_frame_mad"] <= 10.0
            ),
            "max_mad_observed": max(
                (r["video_frame_mad"] for r in records if r["video_frame_mad"] is not None),
                default=None,
            ),
        },
        "recording_continuity": continuity_report,
        "proposed_split_counts": {
            "original_model_ready_15ch": {"train": orig_tr_im, "val": orig_va_im, "test_untouched": orig_te_im},
            "mix_deduplicated_135": {"train_video01_03": mix_train_cnt, "val_video02": mix_val_cnt, "excluded_duplicates": len(excluded_ids)},
            "merged_16ch_final": {
                "train": orig_tr_im + mix_train_cnt,
                "val": orig_va_im + mix_val_cnt,
                "test_untouched": orig_te_im,
            },
        },
        "per_class_annotation_counts": {
            c: {
                "original_train": orig_tr_cls[c],
                "mix_train": mix_train_cls[c],
                "merged_train": merged_tr_cls[c],
                "original_val": orig_va_cls[c],
                "mix_val": mix_val_cls[c],
                "merged_val": merged_va_cls[c],
                "original_test_untouched": orig_te_cls[c],
            }
            for c in ACTIVE_15_CLASSES
        },
        "insufficient_representation_classes_merged_train_lt_50": low_rep_classes,
        "annotation_completeness": {
            "mix_missing_contact_point_images": missing_cp_images,
            "mix_missing_carbon_strip_images": missing_cs_images,
            "head_c_loss_mask_required_count": len(missing_cp_images),
        },
    }

    summary_json = out_dir / "revised_mix_split_audit.json"
    summary_json.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print("[DONE] Saved:", manifest_csv, "and", summary_json, flush=True)


if __name__ == "__main__":
    main()
