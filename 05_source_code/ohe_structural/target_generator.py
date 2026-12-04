"""
target_generator.py
-------------------
Phase 1: Annotation-Derived Supervision Target Generator for OHE Structural Understanding.

Generates isolated training and validation targets (strictly excluding test split)
from `train_coco_iter3.json` and `val_coco_iter3.json` without modifying original
annotations or images.

Derived targets per image (640x480, affinity at stride /4 = 120x160):
  1. `seg_mask` (uint8, 480x640): 17-class semantic mask (0=bg, 1..15 active, 16=pantograph_body, 255=ignore).
  2. `pantograph_valid` (uint8 scalar): 1 if `pantograph_body` is annotated in this frame, else 0.
  3. `contact_point_valid` (uint8 scalar): 1 if `contact_point` is annotated in this frame, else 0.
  4. `wire_skeleton` (uint8, 480x640): 1-px skeleton of all wire components.
  5. `wire_centerline` (uint8, 480x640): 1-px dilated centerline for stable supervision.
  6. `orientation_undirected` (float32, 2x480x640): (cos(2*theta), sin(2*theta)) on skeleton pixels.
  7. `tangent_directed` (float32, 2x480x640): (cos(theta), sin(theta)) oriented top-to-bottom.
  8. `endpoint_interior_heatmap` (float32, 480x640): 2D Gaussian heatmap of interior endpoints.
  9. `endpoint_frame_exit_mask` (uint8, 480x640): Binary mask of frame-boundary exit endpoints.
 10. `continuity_affinity` (float32, 8x120x160): 8-neighbor same-component affinities at stride /4.
 11. `contact_point_heatmap` (float32, 480x640): 2D Gaussian heatmap centered on DT peak.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(MOBILESAM_SRC) not in sys.path:
    sys.path.insert(0, str(MOBILESAM_SRC))

from mask_utils import extract_interior_point_distance_transform, polygon_to_binary_mask
from visualize_predictions import resolve_image_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ohe_target_generator")

# 8-connected neighbor offsets (dy, dx)
NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def morphological_thinning(binary_mask: np.ndarray) -> np.ndarray:
    """
    Pure-OpenCV iterative morphological skeletonization (no skimage required).
    Produces a clean 1-pixel-wide skeleton while preserving connectivity.
    """
    img = (binary_mask.astype(np.uint8) * 255)
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel > 0


def compute_component_tangents(
    skel_comp: np.ndarray,
    radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes both undirected (cos 2theta, sin 2theta) and directed top-to-bottom
    (cos theta, sin theta) tangents at every pixel of a single connected skeleton component.
    Supports vertical, sloped, and curved wires via local neighborhood PCA/covariance.
    """
    ys, xs = np.where(skel_comp)
    n_pts = len(ys)
    cos2t = np.zeros(n_pts, dtype=np.float32)
    sin2t = np.zeros(n_pts, dtype=np.float32)
    cost = np.zeros(n_pts, dtype=np.float32)
    sint = np.zeros(n_pts, dtype=np.float32)

    if n_pts < 2:
        return cos2t, sin2t, cost, sint

    pts = np.stack([xs, ys], axis=1).astype(np.float32)  # (N, 2) -> (x, y)
    r2 = float(radius * radius)

    for idx in range(n_pts):
        p = pts[idx]
        d2 = np.sum((pts - p) ** 2, axis=1)
        local = pts[d2 <= r2]
        if len(local) < 2:
            # Fallback to nearest neighbor
            order = np.argsort(d2)
            local = pts[order[: min(3, n_pts)]]

        centered = local - local.mean(axis=0, keepdims=True)
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Principal eigenvector (largest eigenvalue is index 1)
        vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])

        # Enforce consistent top-to-bottom directed tangent (vy >= 0; if horizontal, vx >= 0)
        if vy < -1e-6 or (abs(vy) <= 1e-6 and vx < 0):
            vx, vy = -vx, -vy

        theta = float(np.arctan2(vy, vx))
        cost[idx] = np.cos(theta)
        sint[idx] = np.sin(theta)
        cos2t[idx] = np.cos(2.0 * theta)
        sin2t[idx] = np.sin(2.0 * theta)

    return cos2t, sin2t, cost, sint


def render_gaussian_point(heatmap: np.ndarray, cx: float, cy: float, sigma: float) -> None:
    """In-place max-blend of a 2D Gaussian peak centered at (cx, cy)."""
    h, w = heatmap.shape
    radius = int(np.ceil(3.0 * sigma))
    x0, x1 = max(0, int(round(cx)) - radius), min(w, int(round(cx)) + radius + 1)
    y0, y1 = max(0, int(round(cy)) - radius), min(h, int(round(cy)) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)


def generate_split_targets(
    split_name: str,
    coco_path: Path,
    cfg: Dict[str, Any],
    out_dir: Path,
    vis_dir: Path,
    vis_samples_per_scenario: int = 2,
) -> Dict[str, Any]:
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    name_to_id: Dict[str, int] = cfg["classes"]["name_to_id"]
    wire_classes = set(cfg["classes"]["wire_classes"])
    ignore_idx = int(cfg["dataset"]["ignore_index"])
    h = int(cfg["dataset"]["image_height"])
    w = int(cfg["dataset"]["image_width"])
    stride = int(cfg["target_generation"]["affinity_stride"])
    gh, gw = h // stride, w // stride
    margin = int(cfg["target_generation"]["border_exit_margin_px"])
    ep_sigma = float(cfg["target_generation"]["endpoint_sigma_px"])
    cp_sigma = float(cfg["target_generation"]["contact_point_sigma_px"])
    tangent_r = int(cfg["target_generation"]["tangent_window_radius"])
    min_comp_area = int(cfg["target_generation"]["min_component_area_px"])

    split_out = out_dir / split_name
    split_out.mkdir(parents=True, exist_ok=True)

    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    dilate_kernel = np.ones((3, 3), dtype=np.uint8)

    vis_saved_per_scen = Counter()
    stats = {
        "split": split_name,
        "images_processed": 0,
        "pantograph_valid_images": 0,
        "contact_point_valid_images": 0,
        "missing_contact_point_images": 0,
        "wire_instances_processed": 0,
        "wire_components_processed": 0,
        "interior_endpoints": 0,
        "frame_exit_endpoints": 0,
        "contact_points_rendered": 0,
        "ignore_pixel_images": 0,
    }

    for im in coco["images"]:
        img_id = im["id"]
        scen = im.get("original_subset", "normal").lower()
        anns = anns_by_img.get(img_id, [])

        seg_mask = np.zeros((h, w), dtype=np.uint8)
        wire_skeleton = np.zeros((h, w), dtype=bool)
        orient_undir = np.zeros((2, h, w), dtype=np.float32)
        tangent_dir = np.zeros((2, h, w), dtype=np.float32)
        ep_int_hm = np.zeros((h, w), dtype=np.float32)
        ep_exit_mask = np.zeros((h, w), dtype=np.uint8)
        cp_hm = np.zeros((h, w), dtype=np.float32)
        affinity = np.zeros((8, gh, gw), dtype=np.float32)

        has_panto = False
        has_cp = False
        has_ignore = False
        cp_coords: List[Tuple[float, float]] = []

        # Paint background/large structural classes first, then fine OHE wires/points on top
        # so thin wires are never overwritten by bridge_structure!
        draw_order_last = {"contact_wire", "catenary_wire", "dropper", "jumper_wire", "cross_span_wire", "carbon_strip", "contact_point"}
        sorted_anns = sorted(anns, key=lambda a: 1 if cats[a["category_id"]] in draw_order_last else 0)

        for ann in sorted_anns:
            cname = cats[ann["category_id"]]
            m = polygon_to_binary_mask(ann.get("segmentation", []), height=h, width=w)
            if not np.any(m):
                continue

            if cname in name_to_id:
                seg_mask[m] = name_to_id[cname]
                if cname == "pantograph_body":
                    has_panto = True
            else:
                # Inactive / unmapped category -> mark as ignore (never background)
                seg_mask[m] = ignore_idx
                has_ignore = True

            # Contact-point localization target (DT interior peak)
            if cname == "contact_point":
                has_cp = True
                cx, cy = extract_interior_point_distance_transform(m)
                render_gaussian_point(cp_hm, cx, cy, sigma=cp_sigma)
                cp_coords.append((cx, cy))
                stats["contact_points_rendered"] += 1

            # Wire continuity targets: process each instance AND each disconnected component separately
            if cname in wire_classes:
                stats["wire_instances_processed"] += 1
                num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
                for cid in range(1, num_cc):
                    if int(cc_stats[cid, cv2.CC_STAT_AREA]) < min_comp_area:
                        continue
                    stats["wire_components_processed"] += 1
                    comp_mask = cc_labels == cid
                    skel = morphological_thinning(comp_mask)
                    if not np.any(skel):
                        continue
                    wire_skeleton |= skel

                    # Undirected & directed tangents
                    ys, xs = np.where(skel)
                    cos2t, sin2t, cost, sint = compute_component_tangents(skel, radius=tangent_r)
                    orient_undir[0, ys, xs] = cos2t
                    orient_undir[1, ys, xs] = sin2t
                    tangent_dir[0, ys, xs] = cost
                    tangent_dir[1, ys, xs] = sint

                    # Endpoints of this component's skeleton
                    nbrs = cv2.filter2D(skel.astype(np.uint8), -1, neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
                    ep_ys, ep_xs = np.where(skel & (nbrs <= 1))
                    for ey, ex in zip(ep_ys, ep_xs):
                        if ex <= margin or ex >= (w - 1 - margin) or ey <= margin or ey >= (h - 1 - margin):
                            ep_exit_mask[ey, ex] = 1
                            stats["frame_exit_endpoints"] += 1
                        else:
                            render_gaussian_point(ep_int_hm, float(ex), float(ey), sigma=ep_sigma)
                            stats["interior_endpoints"] += 1

                    # Same-component continuity affinity on stride /4 grid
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
            pantograph_valid=np.uint8(1 if has_panto else 0),
            contact_point_valid=np.uint8(1 if has_cp else 0),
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
        if has_panto:
            stats["pantograph_valid_images"] += 1
        if has_cp:
            stats["contact_point_valid_images"] += 1
        else:
            stats["missing_contact_point_images"] += 1
        if has_ignore:
            stats["ignore_pixel_images"] += 1

        # Save visual verification overlays for representative Normal, Bridge, Mast val frames
        if split_name == "val" and vis_saved_per_scen[scen] < vis_samples_per_scenario:
            vis_saved_per_scen[scen] += 1
            phys_path = resolve_image_path(im["file_name"], PROJECT_ROOT)
            rgb = np.array(Image.open(phys_path).convert("RGB"))
            render_target_verification(
                rgb=rgb,
                seg_mask=seg_mask,
                wire_skeleton=wire_skeleton,
                tangent_dir=tangent_dir,
                ep_int_hm=ep_int_hm,
                ep_exit_mask=ep_exit_mask,
                cp_hm=cp_hm,
                cp_coords=cp_coords,
                img_id=img_id,
                scen=scen,
                out_path=vis_dir / f"target_vis_{scen}_id_{img_id}.png",
            )

    return stats


def render_target_verification(
    rgb: np.ndarray,
    seg_mask: np.ndarray,
    wire_skeleton: np.ndarray,
    tangent_dir: np.ndarray,
    ep_int_hm: np.ndarray,
    ep_exit_mask: np.ndarray,
    cp_hm: np.ndarray,
    cp_coords: List[Tuple[float, float]],
    img_id: int,
    scen: str,
    out_path: Path,
) -> None:
    """Renders 4-panel verification of derived segmentation, skeletons/tangents, endpoints, and contact point."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=130)

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(f"1. Original ({scen.upper()} #{img_id})", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(seg_mask, cmap="tab20", vmin=0, vmax=19)
    axes[0, 1].set_title("2. Head A: 17-Class Seg Target (incl. pantograph_body=16)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    # Skeleton + directed tangent quiver
    axes[1, 0].imshow(rgb)
    ys, xs = np.where(wire_skeleton)
    axes[1, 0].scatter(xs, ys, s=1, c="#00ff88", alpha=0.8)
    if len(xs) > 0:
        step = max(1, len(xs) // 120)
        q_x, q_y = xs[::step], ys[::step]
        u, v = tangent_dir[0, q_y, q_x], tangent_dir[1, q_y, q_x]
        axes[1, 0].quiver(q_x, q_y, u, -v, color="yellow", scale=35, width=0.003)
    axes[1, 0].set_title("3. Head B: Wire Skeletons + Directed Tangents", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    # Endpoints + Contact point heatmap
    axes[1, 1].imshow(rgb)
    axes[1, 1].imshow(ep_int_hm, cmap="hot", alpha=0.45)
    axes[1, 1].imshow(cp_hm, cmap="cool", alpha=0.55)
    ey, ex = np.where(ep_exit_mask > 0)
    if len(ex) > 0:
        axes[1, 1].scatter(ex, ey, s=35, c="cyan", marker="x", label="Frame Exit")
    for cx, cy in cp_coords:
        axes[1, 1].scatter([cx], [cy], s=60, c="lime", marker="+", linewidths=2, label="Contact Point DT")
    axes[1, 1].set_title("4. Endpoints (Hot/Cyan) & Contact-Point Heatmap (Cool/Lime)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 1 OHE structural supervision targets.")
    parser.add_argument("--config", type=str, default="configs/ohe_structural_model.yaml")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = PROJECT_ROOT / cfg["dataset"]["targets_dir"]
    vis_dir = PROJECT_ROOT / cfg["outputs"]["target_vis_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    train_stats = generate_split_targets(
        split_name="train",
        coco_path=PROJECT_ROOT / cfg["dataset"]["train_coco"],
        cfg=cfg,
        out_dir=out_dir,
        vis_dir=vis_dir,
    )
    val_stats = generate_split_targets(
        split_name="val",
        coco_path=PROJECT_ROOT / cfg["dataset"]["val_coco"],
        cfg=cfg,
        out_dir=out_dir,
        vis_dir=vis_dir,
    )

    audit = {"train": train_stats, "val": val_stats, "test_split": "EXCLUDED"}
    audit_path = out_dir / "target_generation_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    logger.info(f"Target generation complete. Audit saved to: {audit_path}")


if __name__ == "__main__":
    main()
