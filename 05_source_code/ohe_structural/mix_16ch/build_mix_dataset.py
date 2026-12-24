"""Phase 1 & 2: Build isolated 16-class OHE Structural Mix dataset under 04_datasets/ohe_structural_mix/."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from audit_mix_and_16ch import resolve_image_path  # noqa: E402

ACTIVE_15_CLASSES: List[str] = [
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


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_name(name: str) -> str:
    if name == "section_insulator_assembly":
        return "section _insulator_assembly"
    return name


def build_16ch_class_mapping(out_path: Path) -> Dict[str, Any]:
    name_to_id = {"__background__": 0}
    categories_coco = []
    for idx, cname in enumerate(ACTIVE_15_CLASSES, start=1):
        name_to_id[cname] = idx
        categories_coco.append({"id": idx, "name": cname, "supercategory": "ohe_railway"})
    id_to_name = {str(v): k for k, v in name_to_id.items()}
    payload = {
        "num_classes": 16,
        "background_id": 0,
        "active_classes": ACTIVE_15_CLASSES,
        "name_to_id": name_to_id,
        "id_to_name": id_to_name,
        "explicit_aliases": {
            "forest": "tree_vegetation",
            "mast": "ohe_mast",
            "bridge": "bridge_structure",
            "portal_gantry": "ohe_portal_gantry",
            "section_insulator_assembly": "section _insulator_assembly",
        },
        "pantograph_body_removed": True,
        "coco_categories": categories_coco,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ds_root = PROJECT_ROOT / "04_datasets" / "ohe_structural_mix"
    for sub in (
        "images/train",
        "images/val",
        "annotations",
        "targets/train",
        "targets/val",
        "metadata",
        "visualizations",
    ):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)

    mapping = build_16ch_class_mapping(ds_root / "metadata" / "model_class_mapping_16ch.json")
    name_to_id: Dict[str, int] = mapping["name_to_id"]
    coco_cats = mapping["coco_categories"]

    # Load approved Mix split manifest
    manifest_csv = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "revised_mix_split_manifest.csv"
    mix_split_by_id: Dict[int, Dict[str, str]] = {}
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mix_split_by_id[int(row["image_id"])] = row

    mr_dir = PROJECT_ROOT / "04_datasets" / "model_ready"
    orig_train = json.loads((mr_dir / "train_coco_model_ready.json").read_text(encoding="utf-8"))
    orig_val = json.loads((mr_dir / "val_coco_model_ready.json").read_text(encoding="utf-8"))
    mix_coco = json.loads((PROJECT_ROOT / "03_annotations" / "mix_coco.json").read_text(encoding="utf-8"))

    mix_cat_map = {c["id"]: _normalize_name(c["name"]) for c in mix_coco["categories"]}
    mix_anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in mix_coco["annotations"]:
        mix_anns_by_img[a["image_id"]].append(a)

    # Track max IDs across original train & val so new Mix IDs are strictly unique
    max_img_id = max(im["id"] for im in orig_train["images"] + orig_val["images"])
    max_ann_id = max(a["id"] for a in orig_train["annotations"] + orig_val["annotations"])
    next_img_id = max(1000, max_img_id + 100)
    next_ann_id = max(100000, max_ann_id + 1000)

    seen_shas: Dict[str, int] = {}
    final_manifest_rows: List[Dict[str, Any]] = []
    class_dist: Dict[str, Counter] = {"train": Counter(), "val": Counter()}

    def _process_original(orig_coco: Dict[str, Any], split_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        orig_cmap = {c["id"]: _normalize_name(c["name"]) for c in orig_coco["categories"]}
        anns_by_im: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for a in orig_coco["annotations"]:
            anns_by_im[a["image_id"]].append(a)

        out_imgs, out_anns = [], []
        for im in orig_coco["images"]:
            im_id = int(im["id"])
            src_path = resolve_image_path(im["file_name"], PROJECT_ROOT)
            if not src_path.is_file():
                raise FileNotFoundError(f"Original image missing on disk: {im['file_name']}")
            sha = _sha256(src_path)
            if sha in seen_shas:
                raise RuntimeError(f"Unexpected SHA-256 duplicate in original {split_name}: {im_id} vs {seen_shas[sha]}")
            seen_shas[sha] = im_id

            dst_rel = f"images/{split_name}/{src_path.name}"
            dst_path = ds_root / dst_rel
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

            with Image.open(dst_path) as pil_im:
                w, h = pil_im.size

            im_anns = anns_by_im[im_id]
            kept_cnt = 0
            for a in im_anns:
                cname = orig_cmap[a["category_id"]]
                if cname == "pantograph_body" or cname not in name_to_id:
                    continue
                new_cid = name_to_id[cname]
                out_anns.append({
                    "id": int(a["id"]),
                    "image_id": im_id,
                    "category_id": new_cid,
                    "segmentation": a["segmentation"],
                    "bbox": a["bbox"],
                    "area": a.get("area", 0.0),
                    "iscrowd": int(a.get("iscrowd", 0)),
                })
                class_dist[split_name][cname] += 1
                kept_cnt += 1

            out_imgs.append({
                "id": im_id,
                "file_name": dst_rel,
                "orig_file_name": im["file_name"],
                "width": w,
                "height": h,
                "source_dataset": "original_15ch",
                "is_original_benchmark": (split_name == "val"),
                "sha256": sha,
            })
            final_manifest_rows.append({
                "image_id": im_id,
                "split": split_name,
                "source_dataset": "original_15ch",
                "is_original_benchmark": (split_name == "val"),
                "source_video": "original_split",
                "file_name": dst_rel,
                "sha256": sha,
                "annotation_count": kept_cnt,
            })
        return out_imgs, out_anns

    tr_imgs, tr_anns = _process_original(orig_train, "train")
    va_imgs, va_anns = _process_original(orig_val, "val")

    # Integrate deduplicated Mix images
    for im in mix_coco["images"]:
        orig_mix_id = int(im["id"])
        m_row = mix_split_by_id[orig_mix_id]
        split_name = m_row["proposed_split"]
        if split_name == "excluded_duplicate":
            continue
        if split_name not in ("train", "val"):
            raise ValueError(f"Unexpected proposed_split '{split_name}' for mix image {orig_mix_id}")

        src_path = resolve_image_path(im["file_name"], PROJECT_ROOT)
        if not src_path.is_file():
            raise FileNotFoundError(f"Mix image missing on disk: {im['file_name']}")
        sha = _sha256(src_path)
        if sha in seen_shas:
            raise RuntimeError(f"Duplicate SHA-256 encountered for Mix image {orig_mix_id}: matches {seen_shas[sha]}")

        new_im_id = next_img_id
        next_img_id += 1
        seen_shas[sha] = new_im_id

        dst_rel = f"images/{split_name}/{src_path.name}"
        dst_path = ds_root / dst_rel
        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)

        with Image.open(dst_path) as pil_im:
            w, h = pil_im.size

        kept_cnt = 0
        for a in mix_anns_by_img[orig_mix_id]:
            cname = mix_cat_map[a["category_id"]]
            if cname == "pantograph_body" or cname not in name_to_id:
                continue
            new_cid = name_to_id[cname]
            new_ann = {
                "id": next_ann_id,
                "image_id": new_im_id,
                "category_id": new_cid,
                "segmentation": a["segmentation"],
                "bbox": a["bbox"],
                "area": a.get("area", 0.0),
                "iscrowd": int(a.get("iscrowd", 0)),
            }
            next_ann_id += 1
            if split_name == "train":
                tr_anns.append(new_ann)
            else:
                va_anns.append(new_ann)
            class_dist[split_name][cname] += 1
            kept_cnt += 1

        img_rec = {
            "id": new_im_id,
            "file_name": dst_rel,
            "orig_file_name": im["file_name"],
            "orig_mix_image_id": orig_mix_id,
            "width": w,
            "height": h,
            "source_dataset": "mix",
            "source_video": m_row["source_video"],
            "scenario": m_row["scenario"],
            "is_original_benchmark": False,
            "sha256": sha,
        }
        if split_name == "train":
            tr_imgs.append(img_rec)
        else:
            va_imgs.append(img_rec)

        final_manifest_rows.append({
            "image_id": new_im_id,
            "split": split_name,
            "source_dataset": "mix",
            "is_original_benchmark": False,
            "source_video": m_row["source_video"],
            "file_name": dst_rel,
            "sha256": sha,
            "annotation_count": kept_cnt,
        })

    for sp_name, imgs, anns in (("train", tr_imgs, tr_anns), ("val", va_imgs, va_anns)):
        coco_out = {
            "info": {"description": f"OHE Structural Mix 16-Channel {sp_name} split"},
            "categories": coco_cats,
            "images": imgs,
            "annotations": anns,
        }
        (ds_root / "annotations" / f"{sp_name}_coco_mix16.json").write_text(
            json.dumps(coco_out, indent=2), encoding="utf-8"
        )

    manifest_out = ds_root / "metadata" / "final_split_manifest.csv"
    with open(manifest_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final_manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(final_manifest_rows)

    dist_payload = {
        c: {"train": int(class_dist["train"][c]), "val": int(class_dist["val"][c])}
        for c in ACTIVE_15_CLASSES
    }
    (ds_root / "metadata" / "class_distribution.json").write_text(
        json.dumps(dist_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "train_images": len(tr_imgs),
        "train_annotations": len(tr_anns),
        "val_images": len(va_imgs),
        "val_annotations": len(va_anns),
        "val_original_benchmark_images": sum(1 for im in va_imgs if im["is_original_benchmark"]),
        "val_mix_images": sum(1 for im in va_imgs if not im["is_original_benchmark"]),
        "test_untouched_path": str(mr_dir / "test_coco_model_ready.json"),
        "num_classes": 16,
        "pantograph_body_removed": True,
    }
    (ds_root / "metadata" / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("[DONE] Built 04_datasets/ohe_structural_mix:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
