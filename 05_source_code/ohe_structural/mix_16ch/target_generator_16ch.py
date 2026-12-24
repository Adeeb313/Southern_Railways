"""Phase 3: 16-Class Target Generation for 04_datasets/ohe_structural_mix/ (no pantograph_body)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
for p in (str(OHE_SRC), str(MOBILESAM_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mask_utils import extract_interior_point_distance_transform, polygon_to_binary_mask  # noqa: E402
from target_generator import (  # noqa: E402
    NEIGHBOR_OFFSETS,
    compute_component_tangents,
    morphological_thinning,
    render_gaussian_point,
)

WIRE_CLASSES = {"contact_wire", "catenary_wire", "dropper", "jumper_wire", "cross_span_wire"}
DRAW_ORDER_LAST = {"contact_wire", "catenary_wire", "dropper", "jumper_wire", "cross_span_wire", "carbon_strip", "contact_point"}


def _save_target_vis(
    rgb: np.ndarray,
    seg_mask: np.ndarray,
    wire_centerline: np.ndarray,
    cp_hm: np.ndarray,
    out_path: Path,
) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    seg_vis = bgr.copy()
    seg_vis[seg_mask == 1] = (128, 128, 255)   # bridge
    seg_vis[seg_mask == 2] = (255, 0, 255)     # cantilever
    seg_vis[seg_mask == 3] = (230, 210, 0)     # carbon_strip
    seg_vis[seg_mask == 4] = (255, 255, 0)     # catenary_wire
    seg_vis[seg_mask == 6] = (0, 255, 255)     # contact_wire
    seg_vis[seg_mask == 11] = (0, 140, 255)    # ohe_mast
    seg_vis[seg_mask == 12] = (255, 140, 0)    # portal_gantry
    seg_vis[seg_mask == 15] = (34, 139, 34)    # tree_vegetation
    seg_blend = cv2.addWeighted(seg_vis, 0.55, bgr, 0.45, 0)

    b_vis = bgr.copy()
    b_vis[wire_centerline > 0] = (0, 255, 255)

    hm_u8 = np.clip(cp_hm * 255.0, 0, 255).astype(np.uint8)
    c_vis = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)

    grid = np.hstack([bgr, seg_blend, b_vis, c_vis])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def generate_split_targets_16ch(
    ds_root: Path,
    split_name: str,
    id_to_name: Dict[int, str],
) -> Dict[str, Any]:
    coco_path = ds_root / "annotations" / f"{split_name}_coco_mix16.json"
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    split_out = ds_root / "targets" / split_name
    split_out.mkdir(parents=True, exist_ok=True)

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    h, w = 480, 640
    gh, gw = h // 4, w // 4
    cp_sigma = 4.0
    ep_sigma = 3.0
    tangent_r = 4
    margin = 4
    min_comp_area = 8
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    dilate_kernel = np.ones((3, 3), dtype=np.uint8)

    stats = {
        "split": split_name,
        "images_processed": 0,
        "contact_point_valid_images": 0,
        "missing_contact_point_images": 0,
        "carbon_strip_valid_images": 0,
        "missing_carbon_strip_images": 0,
        "ignore_pixel_images": 0,
        "wire_components_processed": 0,
        "interior_endpoints": 0,
        "frame_exit_endpoints": 0,
    }

    vis_saved = set()
    for im in coco["images"]:
        img_id = int(im["id"])
        im_anns = anns_by_img[img_id]

        seg_mask = np.zeros((h, w), dtype=np.uint8)
        wire_skeleton = np.zeros((h, w), dtype=bool)
        orient_undir = np.zeros((2, h, w), dtype=np.float32)
        tangent_dir = np.zeros((2, h, w), dtype=np.float32)
        ep_int_hm = np.zeros((h, w), dtype=np.float32)
        ep_exit_mask = np.zeros((h, w), dtype=np.uint8)
        affinity = np.zeros((8, gh, gw), dtype=np.float32)
        cp_hm = np.zeros((h, w), dtype=np.float32)

        has_cp = False
        has_cs = False
        has_ignore = False

        sorted_anns = sorted(
            im_anns,
            key=lambda a: (1 if id_to_name.get(int(a["category_id"]), "") in DRAW_ORDER_LAST else 0, a["id"]),
        )
        for ann in sorted_anns:
            cid = int(ann["category_id"])
            cname = id_to_name.get(cid, "")
            if cid < 1 or cid > 15 or not cname:
                raise ValueError(f"Invalid 16-ch category_id={cid} in {split_name} image_id={img_id}")

            m = polygon_to_binary_mask(ann.get("segmentation", []), height=h, width=w)
            if not np.any(m):
                continue

            seg_mask[m] = cid
            if cname == "carbon_strip":
                has_cs = True
            if cname == "contact_point":
                has_cp = True
                cx, cy = extract_interior_point_distance_transform(m)
                render_gaussian_point(cp_hm, cx, cy, sigma=cp_sigma)

            if cname in WIRE_CLASSES:
                num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
                for cc_id in range(1, num_cc):
                    if int(cc_stats[cc_id, cv2.CC_STAT_AREA]) < min_comp_area:
                        continue
                    stats["wire_components_processed"] += 1
                    comp_mask = cc_labels == cc_id
                    skel = morphological_thinning(comp_mask)
                    if not np.any(skel):
                        continue
                    wire_skeleton |= skel

                    ys, xs = np.where(skel)
                    cos2t, sin2t, cost, sint = compute_component_tangents(skel, radius=tangent_r)
                    orient_undir[0, ys, xs] = cos2t
                    orient_undir[1, ys, xs] = sin2t
                    tangent_dir[0, ys, xs] = cost
                    tangent_dir[1, ys, xs] = sint

                    nbrs = cv2.filter2D(skel.astype(np.uint8), -1, neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
                    ep_ys, ep_xs = np.where(skel & (nbrs <= 1))
                    for ey, ex in zip(ep_ys, ep_xs):
                        if ex <= margin or ex >= (w - 1 - margin) or ey <= margin or ey >= (h - 1 - margin):
                            ep_exit_mask[ey, ex] = 1
                            stats["frame_exit_endpoints"] += 1
                        else:
                            render_gaussian_point(ep_int_hm, float(ex), float(ey), sigma=ep_sigma)
                            stats["interior_endpoints"] += 1

                    comp_grid = cv2.resize(comp_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
                    for k, (dy, dx) in enumerate(NEIGHBOR_OFFSETS):
                        shifted = np.zeros_like(comp_grid)
                        y_src_0, y_src_1 = max(0, -dy), min(gh, gh - dy)
                        x_src_0, x_src_1 = max(0, -dx), min(gw, gw - dx)
                        y_dst_0, y_dst_1 = max(0, dy), min(gh, gh + dy)
                        x_dst_0, x_dst_1 = max(0, dx), min(gw, gw + dx)
                        shifted[y_dst_0:y_dst_1, x_dst_0:x_dst_1] = comp_grid[y_src_0:y_src_1, x_src_0:x_src_1]
                        affinity[k] = np.maximum(affinity[k], (comp_grid & shifted).astype(np.float32))

        wire_centerline = cv2.dilate(wire_skeleton.astype(np.uint8), dilate_kernel) > 0

        np.savez_compressed(
            split_out / f"{img_id}.npz",
            seg_mask=seg_mask,
            contact_point_valid=np.uint8(1 if has_cp else 0),
            carbon_strip_valid=np.uint8(1 if has_cs else 0),
            wire_skeleton=wire_skeleton.astype(np.uint8),
            wire_centerline=wire_centerline.astype(np.uint8),
            orientation_undirected=orient_undir,
            tangent_directed=tangent_dir,
            endpoint_interior_heatmap=ep_int_hm,
            endpoint_frame_exit_mask=ep_exit_mask,
            continuity_affinity=affinity,
            contact_point_heatmap=cp_hm,
        )

        stats["images_processed"] += 1
        if has_cp:
            stats["contact_point_valid_images"] += 1
        else:
            stats["missing_contact_point_images"] += 1
        if has_cs:
            stats["carbon_strip_valid_images"] += 1
        else:
            stats["missing_carbon_strip_images"] += 1
        if has_ignore:
            stats["ignore_pixel_images"] += 1

        # Save representative visual overlays for val (original + mix scenarios)
        if split_name == "val":
            tag = "orig" if im.get("is_original_benchmark") else im.get("scenario", "mix")
            if tag not in vis_saved and len(vis_saved) < 6:
                vis_saved.add(tag)
                rgb = np.array(Image.open(ds_root / im["file_name"]).convert("RGB"))
                _save_target_vis(
                    rgb,
                    seg_mask,
                    wire_centerline,
                    cp_hm,
                    ds_root / "visualizations" / f"target_vis_{split_name}_{tag}_id{img_id}.png",
                )

    return stats


def main() -> None:
    ds_root = PROJECT_ROOT / "04_datasets" / "ohe_structural_mix"
    mapping = json.loads((ds_root / "metadata" / "model_class_mapping_16ch.json").read_text(encoding="utf-8"))
    id_to_name = {int(k): v for k, v in mapping["id_to_name"].items()}

    tr_stats = generate_split_targets_16ch(ds_root, "train", id_to_name)
    va_stats = generate_split_targets_16ch(ds_root, "val", id_to_name)
    report = {"train": tr_stats, "val": va_stats, "pantograph_body_removed": True}
    (ds_root / "metadata" / "target_generation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("[DONE] Target generation complete:", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
