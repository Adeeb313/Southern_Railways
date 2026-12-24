"""Phase 5: Comprehensive dataset, target, and 16-ch model initialization validation (NO training)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
if str(MIX_SRC) not in sys.path:
    sys.path.insert(0, str(MIX_SRC))

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from model_16ch import OHEStructuralModel16, initialize_from_17ch_checkpoint  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml").read_text(encoding="utf-8"))
    ds_root = PROJECT_ROOT / cfg["dataset"]["root_dir"]
    out_dir = PROJECT_ROOT / cfg["outputs"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1-11. Dataset, ID, SHA-256, dimension, target, and test-leakage checks
    tr_coco = json.loads((ds_root / "annotations" / "train_coco_mix16.json").read_text(encoding="utf-8"))
    va_coco = json.loads((ds_root / "annotations" / "val_coco_mix16.json").read_text(encoding="utf-8"))
    te_coco = json.loads((PROJECT_ROOT / cfg["dataset"]["test_coco_untouched"]).read_text(encoding="utf-8"))
    mapping = json.loads((ds_root / "metadata" / "model_class_mapping_16ch.json").read_text(encoding="utf-8"))

    assert len(tr_coco["images"]) == 509, len(tr_coco["images"])
    assert len(va_coco["images"]) == 126, len(va_coco["images"])
    assert len(te_coco["images"]) == 89, len(te_coco["images"])
    assert mapping["num_classes"] == 16
    assert "pantograph_body" not in mapping["name_to_id"]
    assert "section _insulator_assembly" in mapping["name_to_id"]

    tr_ids = [im["id"] for im in tr_coco["images"]]
    va_ids = [im["id"] for im in va_coco["images"]]
    assert len(set(tr_ids)) == 509 and len(set(va_ids)) == 126 and not (set(tr_ids) & set(va_ids))

    tr_ann_ids = [a["id"] for a in tr_coco["annotations"]]
    va_ann_ids = [a["id"] for a in va_coco["annotations"]]
    assert len(set(tr_ann_ids)) == len(tr_ann_ids)
    assert len(set(va_ann_ids)) == len(va_ann_ids)
    assert not (set(tr_ann_ids) & set(va_ann_ids))

    # No pantograph class (16) or invalid category IDs anywhere
    for a in tr_coco["annotations"] + va_coco["annotations"]:
        assert 1 <= int(a["category_id"]) <= 15

    # SHA-256 uniqueness across train+val and zero overlap with untouched test split
    tr_shas = {im["sha256"] for im in tr_coco["images"]}
    va_shas = {im["sha256"] for im in va_coco["images"]}
    assert len(tr_shas) == 509 and len(va_shas) == 126 and not (tr_shas & va_shas)

    # Check test images against train/val SHAs
    from audit_mix_and_16ch import resolve_image_path  # noqa: E402

    te_shas = {_sha256(resolve_image_path(im["file_name"], PROJECT_ROOT)) for im in te_coco["images"]}
    assert not (te_shas & tr_shas) and not (te_shas & va_shas)

    # Verify all target .npz files via Dataset
    tr_ds = OHEStructuralMixDataset("train", dataset_root=ds_root)
    va_ds = OHEStructuralMixDataset("val", dataset_root=ds_root)
    assert len(tr_ds) == 509 and len(va_ds) == 126

    max_seg_val = 0
    cp_invalid_cnt = 0
    cs_invalid_cnt = 0
    for ds in (tr_ds, va_ds):
        for i in range(len(ds)):
            s = ds[i]
            assert s["image"].shape == (3, 480, 640)
            seg_m = s["seg_mask"].numpy()
            valid_seg = seg_m[seg_m != 255]
            if valid_seg.size > 0:
                max_seg_val = max(max_seg_val, int(valid_seg.max()))
            assert int(valid_seg.max()) <= 15
            assert "pantograph_valid" not in s
            if not bool(s["contact_point_valid"].item()):
                cp_invalid_cnt += 1
            if not bool(s["carbon_strip_valid"].item()):
                cs_invalid_cnt += 1

    # 12. Model architecture, 17ch->16ch checkpoint initialization, and forward shape verification
    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=16,
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
    )
    init_report = initialize_from_17ch_checkpoint(model, PROJECT_ROOT / cfg["model"]["init_from_checkpoint"])
    model.eval()
    with torch.inference_mode():
        dummy_out = model(torch.randn(2, 3, 480, 640))
    out_shapes = {k: list(v.shape) for k, v in dummy_out.items()}
    assert out_shapes["seg_logits"] == [2, 16, 480, 640]
    assert out_shapes["contact_point_logits"] == [2, 1, 480, 640]

    integrity_report: Dict[str, Any] = {
        "train_images": len(tr_ds),
        "val_images": len(va_ds),
        "val_original_benchmark": sum(1 for im in va_coco["images"] if im.get("is_original_benchmark")),
        "val_mix": sum(1 for im in va_coco["images"] if not im.get("is_original_benchmark")),
        "test_untouched_images": len(te_coco["images"]),
        "test_leakage_sha256": 0,
        "max_seg_class_id_observed": max_seg_val,
        "pantograph_body_present": False,
        "missing_contact_point_masked_images": cp_invalid_cnt,
        "missing_carbon_strip_flagged_images": cs_invalid_cnt,
        "model_output_shapes": out_shapes,
        "checkpoint_init_summary": {
            "source_checkpoint": init_report["source_checkpoint"],
            "total_dst_tensors": init_report["total_dst_tensors"],
            "loaded_count": init_report["loaded_count"],
            "skipped_and_reinitialized_count": init_report["skipped_and_reinitialized_count"],
            "skipped_tensors": init_report["skipped_tensors"],
        },
    }
    (ds_root / "metadata" / "annotation_integrity_report.json").write_text(
        json.dumps(integrity_report, indent=2), encoding="utf-8"
    )
    (out_dir / "phase5_validation_and_init_report.json").write_text(
        json.dumps(integrity_report, indent=2), encoding="utf-8"
    )
    print("[DONE] Phase 5 validation passed:", json.dumps(integrity_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
