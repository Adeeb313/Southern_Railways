"""16-class Mix Dataset loader (no pantograph_body or pantograph_valid)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class OHEStructuralMixDataset(Dataset):
    """Loads 16-class RGB frames and .npz targets from 04_datasets/ohe_structural_mix/."""

    def __init__(
        self,
        split: str,
        dataset_root: Union[str, Path] = PROJECT_ROOT / "04_datasets" / "ohe_structural_mix",
        expected_size: Tuple[int, int] = (480, 640),
    ) -> None:
        super().__init__()
        self.split = split.lower()
        if self.split not in ("train", "val"):
            raise ValueError(f"Only 'train' or 'val' supported, got '{split}'. Test split is excluded.")
        self.dataset_root = Path(dataset_root)
        self.expected_size = expected_size

        mapping_path = self.dataset_root / "metadata" / "model_class_mapping_16ch.json"
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        self.name_to_id: Dict[str, int] = {k: int(v) for k, v in mapping["name_to_id"].items()}
        self.id_to_name: Dict[int, str] = {int(k): v for k, v in mapping["id_to_name"].items()}

        coco_path = self.dataset_root / "annotations" / f"{self.split}_coco_mix16.json"
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        self.targets_dir = self.dataset_root / "targets" / self.split

        self.images: List[Dict[str, Any]] = []
        for im in coco["images"]:
            img_id = int(im["id"])
            npz_path = self.targets_dir / f"{img_id}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing target .npz for image_id={img_id}: {npz_path}")
            self.images.append(im)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        im = self.images[idx]
        img_id = int(im["id"])
        img_path = self.dataset_root / im["file_name"]
        rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
        chw = rgb.transpose(2, 0, 1)
        img_tensor = torch.from_numpy((chw - IMAGENET_MEAN) / IMAGENET_STD)

        npz = np.load(self.targets_dir / f"{img_id}.npz")
        return {
            "image": img_tensor,
            "image_id": torch.tensor(img_id, dtype=torch.long),
            "seg_mask": torch.from_numpy(npz["seg_mask"].astype(np.int64)),
            "contact_point_valid": torch.tensor(int(npz["contact_point_valid"]), dtype=torch.bool),
            "carbon_strip_valid": torch.tensor(int(npz["carbon_strip_valid"]), dtype=torch.bool),
            "wire_centerline": torch.from_numpy(npz["wire_centerline"].astype(np.float32)).unsqueeze(0),
            "orientation_undirected": torch.from_numpy(npz["orientation_undirected"].astype(np.float32)),
            "tangent_directed": torch.from_numpy(npz["tangent_directed"].astype(np.float32)),
            "endpoint_interior_heatmap": torch.from_numpy(npz["endpoint_interior_heatmap"].astype(np.float32)).unsqueeze(0),
            "endpoint_frame_exit_mask": torch.from_numpy(npz["endpoint_frame_exit_mask"].astype(np.float32)).unsqueeze(0),
            "continuity_affinity": torch.from_numpy(npz["continuity_affinity"].astype(np.float32)),
            "contact_point_heatmap": torch.from_numpy(npz["contact_point_heatmap"].astype(np.float32)).unsqueeze(0),
        }
