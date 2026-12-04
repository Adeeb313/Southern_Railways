"""
dataset.py
----------
PyTorch Dataset for the independent OHE Structural Understanding Model.
Loads original RGB images and Phase 1 derived supervision targets (.npz) for
approved train and validation splits only (strictly excludes test split).
Reads class mappings directly from `model_class_mapping.json` + config.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
if str(MOBILESAM_SRC) not in sys.path:
    sys.path.insert(0, str(MOBILESAM_SRC))

from visualize_predictions import resolve_image_path

logger = logging.getLogger("ohe_structural_dataset")

# Standard ImageNet normalization for pretrained timm MobileNetV3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_project_class_mapping(
    mapping_json_path: Path = PROJECT_ROOT / "model_class_mapping.json",
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Reads the project's canonical 15-class mapping from `model_class_mapping.json`,
    preserves exact class names (including `section _insulator_assembly`), assigns
    0 = __background__, 1..15 = active classes, and appends 16 = pantograph_body.
    """
    with open(mapping_json_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    name_to_id: Dict[str, int] = {"__background__": 0}
    for cname, m_idx in mapping["name_to_model_index"].items():
        name_to_id[cname] = int(m_idx) + 1
    name_to_id["pantograph_body"] = 16

    id_to_name = {v: k for k, v in name_to_id.items()}
    return name_to_id, id_to_name


class OHEStructuralDataset(Dataset):
    """Multi-task dataset loading RGB frames and Phase 1 .npz targets."""

    def __init__(
        self,
        split: str,
        coco_json_path: Union[str, Path],
        targets_dir: Union[str, Path],
        project_root: Union[str, Path] = PROJECT_ROOT,
        expected_size: Tuple[int, int] = (480, 640),
    ) -> None:
        super().__init__()
        self.split = split.lower()
        if self.split not in ("train", "val"):
            raise ValueError(f"OHEStructuralDataset only supports 'train' or 'val', got '{split}'. Test split is excluded.")

        self.project_root = Path(project_root)
        self.coco_json_path = Path(coco_json_path)
        self.targets_split_dir = Path(targets_dir) / self.split
        self.expected_size = expected_size

        self.name_to_id, self.id_to_name = load_project_class_mapping(self.project_root / "model_class_mapping.json")

        with open(self.coco_json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images: List[Dict[str, Any]] = []
        for im in coco["images"]:
            img_id = im["id"]
            npz_path = self.targets_split_dir / f"{img_id}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing Phase 1 target file for image_id={img_id}: {npz_path}")
            self.images.append(im)

        logger.info(f"OHEStructuralDataset [{self.split.upper()}]: Verified {len(self.images)} images and .npz targets.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        im = self.images[idx]
        img_id = im["id"]
        phys_path = resolve_image_path(im["file_name"], self.project_root)

        rgb = np.array(Image.open(phys_path).convert("RGB"), dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]
        if (h, w) != self.expected_size:
            raise ValueError(f"Image {img_id} has shape {(h, w)}, expected {self.expected_size}")

        img_chw = rgb.transpose(2, 0, 1)
        img_norm = (img_chw - IMAGENET_MEAN) / IMAGENET_STD

        npz_path = self.targets_split_dir / f"{img_id}.npz"
        t = np.load(npz_path)

        return {
            "image_id": img_id,
            "scenario": im.get("original_subset", "normal").lower(),
            "image": torch.from_numpy(img_norm),                                       # [3, 480, 640]
            "seg_mask": torch.from_numpy(t["seg_mask"].astype(np.int64)),              # [480, 640]
            "pantograph_valid": torch.tensor(int(t["pantograph_valid"]), dtype=torch.bool),
            "contact_point_valid": torch.tensor(int(t["contact_point_valid"]), dtype=torch.bool),
            "wire_skeleton": torch.from_numpy(t["wire_skeleton"].astype(np.float32)),  # [480, 640]
            "wire_centerline": torch.from_numpy(t["wire_centerline"].astype(np.float32)),
            "orientation_undirected": torch.from_numpy(t["orientation_undirected"]),   # [2, 480, 640]
            "tangent_directed": torch.from_numpy(t["tangent_directed"]),               # [2, 480, 640]
            "endpoint_interior_heatmap": torch.from_numpy(t["endpoint_interior_heatmap"]),
            "endpoint_frame_exit_mask": torch.from_numpy(t["endpoint_frame_exit_mask"].astype(np.float32)),
            "continuity_affinity": torch.from_numpy(t["continuity_affinity"]),         # [8, 120, 160]
            "contact_point_heatmap": torch.from_numpy(t["contact_point_heatmap"]),     # [480, 640]
        }
