"""Export 16-Channel Mix PyTorch checkpoint to OpenVINO FP32 IR (.xml/.bin) and verify parity."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import openvino as ov
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIX_SRC = Path(__file__).resolve().parent
OHE_SRC = PROJECT_ROOT / "05_source_code" / "ohe_structural"
MOBILESAM_SRC = PROJECT_ROOT / "05_source_code" / "mobilesam"
for p in (str(MOBILESAM_SRC), str(OHE_SRC), str(MIX_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataset_16ch import OHEStructuralMixDataset  # noqa: E402
from model_16ch import OHEStructuralModel16  # noqa: E402
from openvino_inference import OpenVINOPredictor  # noqa: E402

HEAD_AC_OUTPUT_NAMES = ["seg_logits", "contact_point_logits"]
FULL_ALL_OUTPUT_NAMES = [
    "seg_logits",
    "contact_point_logits",
    "centerline_logits",
    "orientation_undirected",
    "tangent_directed",
    "endpoint_interior_logits",
    "endpoint_exit_logits",
    "continuity_affinity_logits",
]


class HeadACWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        target_size = (x.shape[2], x.shape[3])
        fpn_feat = self.model.encoder(x)
        seg_logits = self.model.head_a(fpn_feat, target_size=target_size)
        cp_logits = self.model.head_c(fpn_feat, seg_logits=seg_logits, target_size=target_size)
        return seg_logits, cp_logits


class FullAllHeadsWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out = self.model(x)
        return tuple(out[name] for name in FULL_ALL_OUTPUT_NAMES)


def _export_variant(
    wrapper: nn.Module,
    input_shape: Tuple[int, int, int, int],
    output_names: List[str],
    out_dir: Path,
    model_stem: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{model_stem}.xml"
    bin_path = out_dir / f"{model_stem}.bin"
    example_input = torch.randn(*input_shape, dtype=torch.float32)

    t0 = time.perf_counter()
    wrapper.eval()
    with torch.inference_mode():
        ov_model = ov.convert_model(wrapper, example_input=example_input, input=[input_shape])
    ov_model.inputs[0].set_names({"input"})
    for idx, name in enumerate(output_names):
        ov_model.outputs[idx].set_names({name})
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)
    elapsed = time.perf_counter() - t0
    return {
        "model_stem": model_stem,
        "xml_path": str(xml_path),
        "bin_path": str(bin_path),
        "input_shape": list(input_shape),
        "output_names": output_names,
        "export_sec": round(elapsed, 2),
    }


def verify_parity(
    pt_model: OHEStructuralModel16,
    ov_xml: Path,
    val_ds: OHEStructuralMixDataset,
    num_frames: int = 10,
) -> Dict[str, Any]:
    pred = OpenVINOPredictor(xml_path=ov_xml, device="CPU", num_threads=4, num_streams=1, performance_hint="LATENCY", force_fp32=True)
    seg_max_diffs, seg_mean_diffs, seg_matches = [], [], []
    cp_max_diffs, cp_mean_diffs, cp_coord_diffs = [], [], []

    pt_model.eval()
    for i in range(min(num_frames, len(val_ds))):
        x = val_ds[i]["image"].unsqueeze(0)
        with torch.inference_mode():
            fpn = pt_model.encoder(x)
            pt_seg = pt_model.head_a(fpn, target_size=(480, 640)).numpy()
            pt_cp = pt_model.head_c(fpn, seg_logits=torch.from_numpy(pt_seg), target_size=(480, 640)).numpy()

        ov_out = pred.infer_raw(x.numpy())
        ov_seg = ov_out["seg_logits"]
        ov_cp = ov_out["contact_point_logits"]

        seg_diff = np.abs(pt_seg - ov_seg)
        cp_diff = np.abs(pt_cp - ov_cp)
        seg_max_diffs.append(float(seg_diff.max()))
        seg_mean_diffs.append(float(seg_diff.mean()))
        seg_matches.append(float((pt_seg.argmax(axis=1) == ov_seg.argmax(axis=1)).mean()))
        cp_max_diffs.append(float(cp_diff.max()))
        cp_mean_diffs.append(float(cp_diff.mean()))

        py_pt, px_pt = np.unravel_index(np.argmax(pt_cp[0, 0]), pt_cp[0, 0].shape)
        py_ov, px_ov = np.unravel_index(np.argmax(ov_cp[0, 0]), ov_cp[0, 0].shape)
        cp_coord_diffs.append(float(np.hypot(px_pt - px_ov, py_pt - py_ov)))

    return {
        "frames_tested": min(num_frames, len(val_ds)),
        "seg_logits_max_abs_diff": round(float(max(seg_max_diffs)), 7),
        "seg_logits_mean_abs_diff": round(float(np.mean(seg_mean_diffs)), 7),
        "seg_argmax_agreement_pct": round(float(np.mean(seg_matches) * 100.0), 5),
        "cp_logits_max_abs_diff": round(float(max(cp_max_diffs)), 7),
        "cp_logits_mean_abs_diff": round(float(np.mean(cp_mean_diffs)), 7),
        "cp_coord_max_diff_px": round(float(max(cp_coord_diffs)), 4),
    }


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ohe_structural_mix.yaml").read_text(encoding="utf-8"))
    ckpt_path = PROJECT_ROOT / "06_models" / "ohe_structural" / "mix_16ch_v2" / "best_checkpoint.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = OHEStructuralModel16(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_channels=int(cfg["model"]["fpn_channels"]),
        num_classes=16,
        contact_wire_id=int(cfg["classes"]["contact_wire_id"]),
        carbon_strip_id=int(cfg["classes"]["carbon_strip_id"]),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    ov_root = PROJECT_ROOT / "06_models" / "ohe_structural" / "openvino_mix_16ch"
    shapes = [("480x640_bs1", (1, 3, 480, 640)), ("384x512_bs2", (2, 3, 384, 512))]
    exports: List[Dict[str, Any]] = []

    for shape_tag, shape in shapes:
        e1 = _export_variant(HeadACWrapper(model), shape, HEAD_AC_OUTPUT_NAMES, ov_root / "mix_16ch_head_ac", f"mix_16ch_head_ac_{shape_tag}")
        e1["variant"] = "mix_16ch_head_ac"
        e1["shape_tag"] = shape_tag
        exports.append(e1)

        e2 = _export_variant(FullAllHeadsWrapper(model), shape, FULL_ALL_OUTPUT_NAMES, ov_root / "mix_16ch_all_heads", f"mix_16ch_all_heads_{shape_tag}")
        e2["variant"] = "mix_16ch_all_heads"
        e2["shape_tag"] = shape_tag
        exports.append(e2)

    manifest = {
        "source_checkpoint": str(ckpt_path),
        "source_epoch": int(ckpt["epoch"]),
        "num_classes": 16,
        "precision": "FP32",
        "exports": exports,
    }
    ov_root.mkdir(parents=True, exist_ok=True)
    (ov_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    val_ds = OHEStructuralMixDataset("val", dataset_root=PROJECT_ROOT / cfg["dataset"]["root_dir"], aug_config={"enabled": False})
    parity = {
        "source_checkpoint": str(ckpt_path),
        "source_epoch": int(ckpt["epoch"]),
        "mix_16ch_head_ac_480x640_bs1": verify_parity(
            model, ov_root / "mix_16ch_head_ac" / "mix_16ch_head_ac_480x640_bs1.xml", val_ds, num_frames=10
        ),
        "mix_16ch_all_heads_480x640_bs1": verify_parity(
            model, ov_root / "mix_16ch_all_heads" / "mix_16ch_all_heads_480x640_bs1.xml", val_ds, num_frames=10
        ),
    }
    parity_path = PROJECT_ROOT / "08_outputs" / "ohe_structural" / "mix_iteration" / "openvino_parity_report.json"
    parity_path.write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print("[DONE] Exported 16-ch OpenVINO IR & verified parity:", json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
