"""Thread-safe singleton model loader supporting OpenVINO FP32 (CPU) and PyTorch FP32."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import yaml

from config import settings
from utils.memory import get_process_rss_mb

OHE_SRC = settings.project_root / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from heads import OHEStructuralModel  # noqa: E402
from openvino_inference import OpenVINOPredictor  # noqa: E402
from visualize_comparisons import load_verified_model  # noqa: E402

RESOLUTION_SPECS: Dict[str, Tuple[Tuple[int, int], int, str]] = {
    "480x640": ((480, 640), 1, "480x640_bs1"),
    "384x512": ((384, 512), 2, "384x512_bs2"),
}

VALID_VARIANTS = (
    "baseline_head_ac",
    "full_multitask_head_ac",
    "full_multitask_all_heads",
)


class ModelRegistry:
    """Caches loaded OpenVINO FP32 and PyTorch FP32 models across frames and jobs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pt_models: Dict[str, Tuple[OHEStructuralModel, Dict[str, Any]]] = {}
        self._ov_models: Dict[Tuple[str, str], OpenVINOPredictor] = {}
        self._manifest: Optional[Dict[str, Any]] = None
        self._startup_rss = get_process_rss_mb()
        self._model_loaded_rss: Optional[Dict[str, float]] = None
        self._openvino_verified: bool = False
        self._openvino_error: Optional[str] = None
        self._default_runtime: str = "pytorch"

    @property
    def default_runtime(self) -> str:
        return self._default_runtime

    @property
    def openvino_verified(self) -> bool:
        return self._openvino_verified

    @property
    def openvino_error(self) -> Optional[str]:
        return self._openvino_error

    @property
    def startup_rss(self) -> Dict[str, float]:
        return dict(self._startup_rss)

    @property
    def model_loaded_rss(self) -> Dict[str, float]:
        return dict(self._model_loaded_rss or get_process_rss_mb())

    def _load_manifest(self) -> Dict[str, Any]:
        if self._manifest is not None:
            return self._manifest
        mpath = settings.openvino_manifest_path
        if not mpath.is_file():
            raise FileNotFoundError(f"OpenVINO manifest not found: {mpath}")
        self._manifest = json.loads(mpath.read_text(encoding="utf-8"))
        return self._manifest

    def resolve_openvino_xml(self, variant: str, shape_tag: str) -> Path:
        if variant not in VALID_VARIANTS:
            raise ValueError(f"Unsupported OpenVINO variant: {variant}")
        manifest = self._load_manifest()
        for entry in manifest.get("exports", []):
            if entry.get("variant") == variant and entry.get("shape_tag") == shape_tag:
                xml_path = Path(entry["xml_path"])
                if not xml_path.is_file():
                    raise FileNotFoundError(f"OpenVINO IR XML missing: {xml_path}")
                return xml_path
        raise FileNotFoundError(f"OpenVINO export entry not found for {variant} ({shape_tag}) in manifest.json")

    def get_openvino_model(self, variant: str, resolution: str = "480x640") -> OpenVINOPredictor:
        if resolution not in RESOLUTION_SPECS:
            raise ValueError(f"Unsupported resolution '{resolution}'. Allowed: {list(RESOLUTION_SPECS)}")
        _, _, shape_tag = RESOLUTION_SPECS[resolution]
        key = (variant, shape_tag)
        with self._lock:
            if key not in self._ov_models:
                xml_path = self.resolve_openvino_xml(variant, shape_tag)
                predictor = OpenVINOPredictor(
                    xml_path=xml_path,
                    device=settings.openvino_device,
                    num_threads=settings.cpu_threads,
                    num_streams=settings.openvino_num_streams,
                    performance_hint=settings.openvino_performance_hint,
                    force_fp32=True,
                )
                self._ov_models[key] = predictor
                self._model_loaded_rss = get_process_rss_mb()
            return self._ov_models[key]

    def verify_and_init_openvino(self) -> bool:
        """
        Loads and verifies default OpenVINO FP32 models once at application startup.
        Sets `default_runtime = 'openvino'` only on full verification success.
        """
        with self._lock:
            try:
                for variant in ("baseline_head_ac", "full_multitask_head_ac"):
                    pred = self.get_openvino_model(variant, settings.default_resolution)
                    dummy = np.zeros(pred.input_shape, dtype=np.float32)
                    out = pred.infer_raw(dummy)
                    if "seg_logits" not in out or "contact_point_logits" not in out:
                        raise RuntimeError(f"OpenVINO verification failed for {variant}: missing expected outputs")
                self._openvino_verified = True
                self._openvino_error = None
                self._default_runtime = "openvino"
                self._model_loaded_rss = get_process_rss_mb()
                return True
            except Exception as exc:
                self._openvino_verified = False
                self._openvino_error = str(exc)
                self._default_runtime = "pytorch"
                return False

    def get_model(self, model_name: str) -> Tuple[OHEStructuralModel, Dict[str, Any]]:
        """Loads and caches PyTorch FP32 model (used for `pytorch` runtime and fallback)."""
        if model_name not in ("baseline", "full_multitask"):
            raise ValueError(f"Unsupported model_name: {model_name}")
        with self._lock:
            if model_name not in self._pt_models:
                torch.set_num_threads(settings.cpu_threads)
                cfg_path = settings.baseline_config if model_name == "baseline" else settings.full_config
                ckpt_path = settings.baseline_checkpoint if model_name == "baseline" else settings.full_checkpoint
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                model = load_verified_model(cfg, ckpt_path)
                self._pt_models[model_name] = (model, cfg)
                self._model_loaded_rss = get_process_rss_mb()
            return self._pt_models[model_name]


model_registry = ModelRegistry()
