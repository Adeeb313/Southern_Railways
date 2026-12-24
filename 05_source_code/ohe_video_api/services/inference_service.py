"""Batched frame-level OHE structural inference supporting OpenVINO FP32 and PyTorch FP32."""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from config import settings
from models.model_loader import RESOLUTION_SPECS, model_registry
from services.model_detection_service import ModelDetectionService

OHE_SRC = settings.project_root / "05_source_code" / "ohe_structural"
if str(OHE_SRC) not in sys.path:
    sys.path.insert(0, str(OHE_SRC))

from video_reader import LetterboxTransform  # noqa: E402

_DETECTION_SERVICE = ModelDetectionService()


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def resolve_variant(model_name: str, model_variant: Optional[str] = None) -> str:
    if model_name == "baseline":
        if model_variant is not None and model_variant != "baseline_head_ac":
            raise ValueError(f"Invalid model_variant '{model_variant}' for baseline")
        return "baseline_head_ac"
    if model_name == "full_multitask":
        if model_variant is None:
            return "full_multitask_head_ac"
        if model_variant in ("full_multitask_head_ac", "full_multitask_all_heads"):
            return model_variant
        raise ValueError(f"Invalid model_variant '{model_variant}' for full_multitask")
    raise ValueError(f"Unsupported model_name: {model_name}")


def _postprocess_batch_outputs(
    model_name: str,
    runtime: str,
    variant: str,
    seg_np: np.ndarray,
    cp_np: np.ndarray,
    transforms: List[LetterboxTransform],
    per_frame_ms: float,
    seg_logits_np: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for i, tfm in enumerate(transforms):
        seg_logits_i = seg_logits_np[i] if seg_logits_np is not None else None
        results.append(
            _DETECTION_SERVICE.detect_frame(
                seg_i=seg_np[i],
                cp_prob_map=cp_np[i],
                tfm=tfm,
                model_name=model_name,
                runtime=runtime,
                model_variant=variant,
                seg_logits_i=seg_logits_i,
                inference_time_ms=per_frame_ms,
            )
        )
    return results


def run_batch_model_frames(
    model_name: str,
    batch_tensor: torch.Tensor,
    transforms: List[LetterboxTransform],
    runtime: str = "pytorch",
    model_variant: Optional[str] = None,
    resolution: str = "480x640",
) -> List[Dict[str, Any]]:
    """
    Runs batched inference for either `openvino` or `pytorch` runtime.
    Never silently switches runtime on failure.
    Never computes Head B unless `model_variant == "full_multitask_all_heads"`.
    """
    if runtime not in ("openvino", "pytorch"):
        raise ValueError(f"Unsupported runtime '{runtime}'. Must be 'openvino' or 'pytorch'.")
    if resolution not in RESOLUTION_SPECS:
        raise ValueError(f"Unsupported resolution '{resolution}'. Allowed: {list(RESOLUTION_SPECS)}")

    variant = resolve_variant(model_name, model_variant)
    bsz = batch_tensor.shape[0]
    target_size = (batch_tensor.shape[-2], batch_tensor.shape[-1])

    if runtime == "openvino":
        predictor = model_registry.get_openvino_model(variant, resolution)
        expected_bs = predictor.input_shape[0]
        arr = np.ascontiguousarray(batch_tensor.detach().cpu().numpy(), dtype=np.float32)
        if bsz < expected_bs:
            pad_count = expected_bs - bsz
            pad_arr = np.repeat(arr[-1:], pad_count, axis=0)
            arr_padded = np.concatenate([arr, pad_arr], axis=0)
        elif bsz > expected_bs:
            raise ValueError(
                f"Batch size {bsz} exceeds OpenVINO static batch size {expected_bs} for {resolution}"
            )
        else:
            arr_padded = arr

        t0 = time.perf_counter()
        ov_out = predictor.infer_raw(arr_padded)
        seg_logits = ov_out["seg_logits"][:bsz]
        cp_logits = ov_out["contact_point_logits"][:bsz]
        seg_np = np.argmax(seg_logits, axis=1).astype(np.uint8)
        if settings.suppress_pantograph_body:
            seg_np = np.where(seg_np == settings.pantograph_class_id, 0, seg_np).astype(np.uint8)
        cp_np = _sigmoid_np(cp_logits[:, 0])
        per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, bsz)
    else:
        model, _ = model_registry.get_model(model_name)
        t0 = time.perf_counter()
        with torch.inference_mode():
            if variant == "full_multitask_all_heads":
                out = model(batch_tensor)
                seg_logits = out["seg_logits"]
                cp_logits = out["contact_point_logits"]
            else:
                fpn_feat = model.encoder(batch_tensor)
                seg_logits = model.head_a(fpn_feat, target_size=target_size)
                cp_logits = model.head_c(fpn_feat, seg_logits=seg_logits, target_size=target_size)

            seg_preds = seg_logits.argmax(dim=1)
            if settings.suppress_pantograph_body:
                seg_preds = torch.where(seg_preds == settings.pantograph_class_id, 0, seg_preds)
            cp_probs = torch.sigmoid(cp_logits)

            seg_np = seg_preds.cpu().numpy().astype(np.uint8)
            cp_np = cp_probs[:, 0].cpu().numpy()
            seg_logits_np = seg_logits.detach().cpu().numpy()
        per_frame_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, bsz)

    return _postprocess_batch_outputs(
        model_name=model_name,
        runtime=runtime,
        variant=variant,
        seg_np=seg_np,
        cp_np=cp_np,
        transforms=transforms,
        per_frame_ms=per_frame_ms,
        seg_logits_np=seg_logits_np if runtime != "openvino" else seg_logits,
    )


def run_single_model_frame(
    model_name: str,
    tensor: torch.Tensor,
    tfm: LetterboxTransform,
    runtime: str = "pytorch",
    model_variant: Optional[str] = None,
    resolution: str = "480x640",
) -> Dict[str, Any]:
    """Single-frame wrapper delegating to `run_batch_model_frames`."""
    return run_batch_model_frames(
        model_name=model_name,
        batch_tensor=tensor,
        transforms=[tfm],
        runtime=runtime,
        model_variant=model_variant,
        resolution=resolution,
    )[0]
