"""
extract_bridge_pantograph_dataset.py
------------------------------------
Extracts qualifying Bridge scenario frames where `bridge_structure` covers all four
image borders, automatically derives `pantograph_body` segmentation masks from the
enclosed interior residual, copies qualifying images and preserved COCO metadata into
`04_datasets/bridge_pantograph_candidates/`, and generates per-frame verification PNGs.

Strict safeguards:
  - Never modifies original COCO annotations, splits, or raw images.
  - Never modifies the existing 15-class/19-class original mapping.
  - Adds `pantograph_body` (category_id=19) ONLY to the derived COCO JSON.
  - Preserves original image IDs, annotation IDs, category IDs, and filenames.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mask_utils import polygon_to_binary_mask
from visualize_predictions import CLASS_COLORS, resolve_image_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("extract_bridge_pantograph")


def compute_enclosed_and_pantograph_mask(
    bridge_mask: np.ndarray,
    union_existing_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    1. Identifies the enclosed interior region bounded by `bridge_structure`.
    2. Computes residual:
         pantograph_body_mask = enclosed_interior_mask - union_of_existing_annotation_masks
    3. Filters out tiny sub-pixel rasterization artifacts and 1-3px border tracing slivers,
       preserving all genuine disconnected pantograph-body components.
    """
    h, w = bridge_mask.shape
    sealed = bridge_mask.copy().astype(np.uint8)

    # Seal minor (< 5px) polygon-tracing gaps along Top, Left, Right borders
    for c in range(w):
        if sealed[:5, c].any():
            sealed[0, c] = 1
    for r in range(h):
        if sealed[r, :5].any():
            sealed[r, 0] = 1
        if sealed[r, -5:].any():
            sealed[r, w - 1] = 1

    # Seal bottom border across the pantograph exit (to the right of the left corner insulator)
    # where bridge_structure encloses both sides of the pantograph arms.
    right_bottom_cols = np.where(sealed[-6:, 100:].any(axis=0))[0]
    if len(right_bottom_cols) > 0:
        left_anchor = 100 + int(right_bottom_cols[0])
        right_anchor = w - 1 if sealed[-6:, -10:].any() else (100 + int(right_bottom_cols[-1]))
        sealed[h - 1, left_anchor : right_anchor + 1] = 1

    # Floodfill exterior from padded 1px border
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = sealed
    ff = padded.copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    exterior = ff[1:-1, 1:-1] == 2
    enclosed_interior_mask = ~exterior

    # Residual mask strictly inside enclosed interior
    raw_residual = enclosed_interior_mask & (~union_existing_mask)

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_residual.astype(np.uint8), connectivity=8
    )
    clean_mask = np.zeros((h, w), dtype=bool)
    kept_components: List[Dict[str, Any]] = []

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        if area < 25:
            continue
        # Exclude 1-3px outer-border tracing slivers
        if (y <= 1 and bh <= 4) or (y + bh >= h and bh <= 2) or (x <= 1 and bw <= 4) or (x + bw >= w and bw <= 4):
            continue

        clean_mask |= labels == cid
        kept_components.append({"area": area, "bbox_xywh": [x, y, bw, bh]})

    return enclosed_interior_mask, clean_mask, kept_components


def mask_to_coco_polygons(mask: np.ndarray, min_area: float = 20.0) -> List[List[float]]:
    """Converts a binary mask (possibly multi-component) into COCO polygon lists."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: List[List[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area or len(cnt) < 3:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=1.0, closed=True)
        if len(approx) < 3:
            approx = cnt
        flat = approx.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


def render_verification_image(
    rgb: np.ndarray,
    bridge_mask: np.ndarray,
    ohe_masks_by_class: Dict[str, np.ndarray],
    pantograph_mask: np.ndarray,
    img_id: int,
    split: str,
    p_area: int,
    output_path: Path,
) -> None:
    """
    Generates a 4-panel verification image:
      1. Original Image
      2. Existing bridge_structure + OHE annotations
      3. Automatically Generated pantograph_body Mask
      4. Final Combined Annotation Overlay (distinct magenta for pantograph_body)
    """
    bridge_overlay = rgb.copy().astype(np.float32)
    bridge_overlay[bridge_mask] = bridge_overlay[bridge_mask] * 0.50 + np.array([30, 144, 255]) * 0.50

    ohe_overlay = bridge_overlay.copy()
    for cname, m in ohe_masks_by_class.items():
        if cname == "bridge_structure":
            continue
        hex_c = CLASS_COLORS.get(cname, "#32dc32").lstrip("#")
        c_rgb = np.array([int(hex_c[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)
        ohe_overlay[m] = ohe_overlay[m] * 0.35 + c_rgb * 0.65

    panto_only = rgb.copy().astype(np.float32)
    panto_color = np.array([255, 20, 147], dtype=np.float32)  # Deep Magenta
    panto_only[pantograph_mask] = panto_only[pantograph_mask] * 0.35 + panto_color * 0.65

    combined = ohe_overlay.copy()
    combined[pantograph_mask] = combined[pantograph_mask] * 0.30 + panto_color * 0.70

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=140)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(f"1. Original Frame (ID: {img_id} | Split: {split.upper()})", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(np.clip(ohe_overlay, 0, 255).astype(np.uint8))
    axes[0, 1].set_title("2. Existing Bridge (Blue) + OHE Annotations", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(np.clip(panto_only, 0, 255).astype(np.uint8))
    axes[1, 0].set_title(f"3. Derived pantograph_body Mask (Area: {p_area} px)", fontsize=11, fontweight="bold", color="#b0006d")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(np.clip(combined, 0, 255).astype(np.uint8))
    axes[1, 1].set_title("4. Combined Overlay (Zero Overlap Verified)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    fig.suptitle(f"Bridge Pantograph Body Extraction Verification | Image ID {img_id}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_root = PROJECT_ROOT / "04_datasets" / "bridge_pantograph_candidates"
    img_dir = out_root / "images"
    ann_dir = out_root / "annotations"
    vis_dir = out_root / "visualizations"
    meta_dir = out_root / "metadata"
    for d in (img_dir, ann_dir, vis_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    unified = json.load(open(PROJECT_ROOT / "04_datasets/processed/unified_coco.json", encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in unified["categories"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in unified["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    split_map: Dict[int, str] = {}
    for sname in ("train", "val", "test"):
        sp = json.load(open(PROJECT_ROOT / f"04_datasets/splits/{sname}_coco.json", encoding="utf-8"))
        for im in sp["images"]:
            split_map[im["id"]] = sname

    bridge_imgs = [
        im for im in unified["images"]
        if im.get("original_subset", "").lower() == "bridge" or "bridge" in im.get("file_name", "").lower()
    ]

    qualifying_images: List[Dict[str, Any]] = []
    derived_annotations: List[Dict[str, Any]] = []
    candidate_metadata_rows: List[Dict[str, Any]] = []
    excluded_records: List[Dict[str, Any]] = []

    max_existing_ann_id = max(a["id"] for a in unified["annotations"])
    next_derived_ann_id = max_existing_ann_id + 1
    pantograph_cat_id = max(c["id"] for c in unified["categories"]) + 1  # 19 (keeps 0..18 unchanged)

    total_panto_components = 0

    for im in bridge_imgs:
        img_id = im["id"]
        w, h = im["width"], im["height"]
        split = split_map.get(img_id, "unknown")
        anns = anns_by_img.get(img_id, [])

        bridge_mask = np.zeros((h, w), dtype=bool)
        union_mask = np.zeros((h, w), dtype=bool)
        ohe_masks_by_class: Dict[str, np.ndarray] = {}

        for ann in anns:
            cname = cats[ann["category_id"]]
            m = polygon_to_binary_mask(ann.get("segmentation", []), height=h, width=w)
            union_mask |= m
            if cname == "bridge_structure":
                bridge_mask |= m
            else:
                if cname not in ohe_masks_by_class:
                    ohe_masks_by_class[cname] = np.zeros((h, w), dtype=bool)
                ohe_masks_by_class[cname] |= m

        t_cov = float(bridge_mask[:5, :].mean() * 100.0)
        b_cov = float(bridge_mask[-5:, :].mean() * 100.0)
        l_cov = float(bridge_mask[:, :5].mean() * 100.0)
        r_cov = float(bridge_mask[:, -5:].mean() * 100.0)

        # Qualifying rule: bridge_structure covers all 4 outer image borders
        is_enclosed = (t_cov >= 30.0) and (b_cov >= 30.0) and (l_cov >= 50.0) and (r_cov >= 50.0)
        if not is_enclosed:
            missing_borders = []
            if t_cov < 30.0:
                missing_borders.append(f"top({t_cov:.1f}%)")
            if b_cov < 30.0:
                missing_borders.append(f"bottom({b_cov:.1f}%)")
            if l_cov < 50.0:
                missing_borders.append(f"left({l_cov:.1f}%)")
            if r_cov < 50.0:
                missing_borders.append(f"right({r_cov:.1f}%)")
            excluded_records.append({
                "image_id": img_id,
                "split": split,
                "file_name": Path(im["file_name"]).name,
                "reason": f"Bridge structure does not enclose all 4 borders: {', '.join(missing_borders)}",
            })
            continue

        enclosed_mask, panto_mask, kept_ccs = compute_enclosed_and_pantograph_mask(bridge_mask, union_mask)
        p_area = int(panto_mask.sum())
        if p_area < 5000:
            excluded_records.append({
                "image_id": img_id,
                "split": split,
                "file_name": Path(im["file_name"]).name,
                "reason": f"Residual interior mask too small ({p_area} px) to represent pantograph body",
            })
            continue

        polygons = mask_to_coco_polygons(panto_mask)
        if not polygons:
            excluded_records.append({
                "image_id": img_id,
                "split": split,
                "file_name": Path(im["file_name"]).name,
                "reason": "Failed to convert residual mask to valid COCO polygons",
            })
            continue

        ys, xs = np.where(panto_mask)
        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)
        p_bbox = [float(bx), float(by), float(bw), float(bh)]

        # Copy original image preserving original filename
        src_img_path = resolve_image_path(im["file_name"], PROJECT_ROOT)
        dst_img_path = img_dir / src_img_path.name
        shutil.copy2(src_img_path, dst_img_path)

        # Preserve original image entry (updating derived relative path in a separate field, keeping file_name intact)
        img_record = dict(im)
        img_record["derived_file_name"] = src_img_path.name
        img_record["source_split"] = split
        qualifying_images.append(img_record)

        # Preserve all original annotations for this frame untouched
        orig_ann_ids = []
        for ann in anns:
            derived_annotations.append(dict(ann))
            orig_ann_ids.append(ann["id"])

        # Add derived pantograph_body annotation
        p_ann_id = next_derived_ann_id
        next_derived_ann_id += 1
        derived_annotations.append({
            "id": p_ann_id,
            "image_id": img_id,
            "category_id": pantograph_cat_id,
            "category_name": "pantograph_body",
            "segmentation": polygons,
            "area": float(p_area),
            "bbox": p_bbox,
            "iscrowd": 0,
            "derived_method": "enclosed_bridge_interior_residual",
        })
        total_panto_components += len(kept_ccs)

        # Generate verification PNG
        rgb = np.array(Image.open(src_img_path).convert("RGB"))
        vis_path = vis_dir / f"verify_id_{img_id}_{split}_{src_img_path.stem}.png"
        render_verification_image(
            rgb=rgb,
            bridge_mask=bridge_mask,
            ohe_masks_by_class=ohe_masks_by_class,
            pantograph_mask=panto_mask,
            img_id=img_id,
            split=split,
            p_area=p_area,
            output_path=vis_path,
        )

        candidate_metadata_rows.append({
            "image_id": img_id,
            "split": split,
            "file_name": src_img_path.name,
            "source_path": str(src_img_path),
            "copied_path": str(dst_img_path),
            "existing_ann_count": len(orig_ann_ids),
            "existing_ann_ids": ";".join(map(str, orig_ann_ids)),
            "pantograph_ann_id": p_ann_id,
            "pantograph_area_px": p_area,
            "pantograph_bbox_xywh": json.dumps(p_bbox),
            "pantograph_components": len(kept_ccs),
            "polygon_count": len(polygons),
        })

    # Write derived COCO JSON
    derived_categories = [dict(c) for c in unified["categories"]] + [
        {"id": pantograph_cat_id, "name": "pantograph_body", "supercategory": "pantograph_derived"}
    ]
    derived_coco = {
        "info": {
            "description": "Derived Bridge Pantograph Body Candidate Dataset (Original 19 COCO Categories Preserved + pantograph_body id=19)",
            "source_dataset": "04_datasets/processed/unified_coco.json",
        },
        "licenses": unified.get("licenses", []),
        "categories": derived_categories,
        "images": qualifying_images,
        "annotations": derived_annotations,
    }
    coco_out = ann_dir / "bridge_pantograph_coco.json"
    with open(coco_out, "w", encoding="utf-8") as f:
        json.dump(derived_coco, f, indent=2)

    # Write metadata CSV & extraction summary JSON
    csv_out = meta_dir / "candidates_metadata.csv"
    if candidate_metadata_rows:
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(candidate_metadata_rows[0].keys()))
            writer.writeheader()
            writer.writerows(candidate_metadata_rows)

    split_counts = Counter(r["split"] for r in candidate_metadata_rows)
    report = {
        "total_bridge_frames_inspected": len(bridge_imgs),
        "qualifying_frames_count": len(qualifying_images),
        "excluded_frames_count": len(excluded_records),
        "qualifying_by_split": dict(split_counts),
        "pantograph_category_id": pantograph_cat_id,
        "total_pantograph_annotations_generated": len(candidate_metadata_rows),
        "total_disconnected_components_preserved": total_panto_components,
        "output_directories": {
            "images": str(img_dir),
            "annotations": str(ann_dir),
            "visualizations": str(vis_dir),
            "metadata": str(meta_dir),
        },
        "excluded_frames": excluded_records,
    }
    report_out = meta_dir / "extraction_report.json"
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        f"Extraction complete: {len(qualifying_images)}/{len(bridge_imgs)} Bridge frames qualified "
        f"({dict(split_counts)}), {len(excluded_records)} excluded."
    )


if __name__ == "__main__":
    main()
