"""Export existing OHE-MRI PyTorch checkpoints to OpenVINO FP32 IR (.xml/.bin).

Exports three inference paths without modifying existing PyTorch checkpoints:
1. baseline_head_ac       (Baseline Head A + Head C)
2. full_multitask_head_ac (Full Multi-Task Head A + Head C fast path)
3. full_multitask_all_heads (Full Multi-Task Head A + Head B + Head C)

Each path is exported for:
- (1, 3, 480, 640)
- (2, 3, 384, 512)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import openvino as ov
import torch
import torch.nn as nn
import yaml

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from visualize_comparisons import load_verified_model  # noqa: E402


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
    """Thin wrapper running only encoder + Head A + Head C."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        target_size = (x.shape[2], x.shape[3])
        fpn_feat = self.model.encoder(x)
        seg_logits = self.model.head_a(fpn_feat, target_size)
        cp_logits = self.model.head_c(fpn_feat, seg_logits=seg_logits, target_size=target_size)
        return seg_logits, cp_logits


class FullAllHeadsWrapper(nn.Module):
    """Thin wrapper returning all Full Multi-Task outputs in fixed tuple order."""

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
    with torch.no_grad():
        ov_model = ov.convert_model(
            wrapper,
            example_input=example_input,
            input=[ov.PartialShape(list(input_shape))],
        )
    ov_model.inputs[0].set_names({"input"})
    for idx, name in enumerate(output_names):
        ov_model.outputs[idx].set_names({name})

    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)
    elapsed_s = time.perf_counter() - t0

    return {
        "model_stem": model_stem,
        "xml_path": str(xml_path),
        "bin_path": str(bin_path),
        "input_shape": list(input_shape),
        "output_names": output_names,
        "output_shapes": [list(out.shape) for out in ov_model.outputs],
        "xml_size_bytes": xml_path.stat().st_size,
        "bin_size_mb": round(bin_path.stat().st_size / (1024 * 1024), 4),
        "export_time_s": round(elapsed_s, 3),
    }


def main() -> None:
    torch.set_num_threads(4)
    out_root = PROJECT_ROOT / "06_models" / "ohe_structural" / "openvino"
    out_root.mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "configs" / "ohe_structural_baseline.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(PROJECT_ROOT / "configs" / "ohe_structural_full.yaml", "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    base_ckpt = PROJECT_ROOT / "06_models" / "ohe_structural" / "baseline" / "best_checkpoint.pth"
    full_ckpt = PROJECT_ROOT / "06_models" / "ohe_structural" / "full_multitask" / "best_checkpoint.pth"

    base_model = load_verified_model(base_cfg, base_ckpt).eval()
    full_model = load_verified_model(full_cfg, full_ckpt).eval()

    specs = [
        ("baseline_head_ac", HeadACWrapper(base_model).eval(), HEAD_AC_OUTPUT_NAMES),
        ("full_multitask_head_ac", HeadACWrapper(full_model).eval(), HEAD_AC_OUTPUT_NAMES),
        ("full_multitask_all_heads", FullAllHeadsWrapper(full_model).eval(), FULL_ALL_OUTPUT_NAMES),
    ]
    shapes = [
        ("480x640_bs1", (1, 3, 480, 640)),
        ("384x512_bs2", (2, 3, 384, 512)),
    ]

    records: List[Dict[str, Any]] = []
    for variant_name, wrapper, out_names in specs:
        for shape_tag, input_shape in shapes:
            stem = f"{variant_name}_{shape_tag}_fp32"
            print(f"[EXPORT] {stem} shape={input_shape} ...", flush=True)
            rec = _export_variant(
                wrapper=wrapper,
                input_shape=input_shape,
                output_names=out_names,
                out_dir=out_root / variant_name,
                model_stem=stem,
            )
            rec["variant"] = variant_name
            rec["shape_tag"] = shape_tag
            records.append(rec)
            print(
                f"  -> saved {rec['xml_path']} (bin={rec['bin_size_mb']} MB, {rec['export_time_s']}s)",
                flush=True,
            )

    manifest = {
        "openvino_version": ov.get_version(),
        "torch_version": torch.__version__,
        "precision": "FP32",
        "exports": records,
    }
    manifest_path = out_root / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
