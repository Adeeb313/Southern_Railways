"""OpenVINO FP32 inference wrapper for OHE-MRI structural and contact-point models."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import openvino as ov

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_cpu_inference import preprocess_rgb_resized  # noqa: E402
from evaluate_structural import extract_peaks  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class OpenVINOPredictor:
    """Reusable OpenVINO FP32 predictor for CPU and optional Intel Iris Xe GPU."""

    def __init__(
        self,
        xml_path: Path,
        device: str = "CPU",
        num_threads: int = 4,
        num_streams: int = 1,
        performance_hint: str = "LATENCY",
        force_fp32: bool = True,
    ) -> None:
        self.xml_path = Path(xml_path)
        self.device = device
        self.core = ov.Core()
        self.model = self.core.read_model(str(self.xml_path))

        config: Dict[str, Any] = {}
        if device.upper() == "CPU":
            config["INFERENCE_NUM_THREADS"] = int(num_threads)
            config["NUM_STREAMS"] = str(int(num_streams))
            config["PERFORMANCE_HINT"] = performance_hint
            if force_fp32:
                config["INFERENCE_PRECISION_HINT"] = "f32"
        elif device.upper().startswith("GPU"):
            config["PERFORMANCE_HINT"] = performance_hint
            if force_fp32:
                config["INFERENCE_PRECISION_HINT"] = "f32"

        self.compiled_model = self.core.compile_model(self.model, device_name=device, config=config)
        self.infer_request = self.compiled_model.create_infer_request()
        self.input_port = self.compiled_model.input(0)
        self.output_names: List[str] = [
            out.any_name for out in self.compiled_model.outputs
        ]
        self.input_shape = tuple(int(d) for d in self.input_port.shape)

    def infer_raw(self, batch_nchw: np.ndarray) -> Dict[str, np.ndarray]:
        """Run synchronous FP32 inference on an NCHW float32 numpy array."""
        arr = np.ascontiguousarray(batch_nchw, dtype=np.float32)
        self.infer_request.infer({0: arr})
        results: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.output_names):
            results[name] = self.infer_request.get_output_tensor(idx).data.copy()
        return results

    @staticmethod
    def preprocess_frames(
        rgb_frames: List[np.ndarray],
        target_hw: Tuple[int, int],
    ) -> np.ndarray:
        """Preprocess a list of uint8 RGB frames identically to the PyTorch benchmark."""
        tensors = [preprocess_rgb_resized(frame, target_hw)[0] for frame in rgb_frames]
        return np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)

    @staticmethod
    def postprocess_batch(
        seg_logits: np.ndarray,
        cp_logits: np.ndarray,
        orig_hw: Optional[Tuple[int, int]] = None,
        threshold: float = 0.30,
        min_dist: int = 10,
    ) -> List[Dict[str, Any]]:
        """Convert raw logits to segmentation masks and contact-point coordinates."""
        batch_size = seg_logits.shape[0]
        _, _, h_pred, w_pred = cp_logits.shape
        out_list: List[Dict[str, Any]] = []

        for b in range(batch_size):
            seg_mask = np.argmax(seg_logits[b], axis=0).astype(np.uint8)
            cp_prob = _sigmoid(cp_logits[b, 0])

            if orig_hw is not None and orig_hw != (h_pred, w_pred):
                orig_h, orig_w = orig_hw
                seg_mask = cv2.resize(seg_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                cp_prob_eval = cv2.resize(cp_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            else:
                cp_prob_eval = cp_prob

            peaks = extract_peaks(cp_prob_eval, threshold=threshold, min_dist=min_dist)
            if peaks:
                top_x, top_y, top_conf = peaks[0]
                detected = True
            else:
                top_x, top_y, top_conf = None, None, float(np.max(cp_prob_eval))
                detected = False

            out_list.append(
                {
                    "seg_mask": seg_mask,
                    "cp_prob": cp_prob_eval,
                    "detected": detected,
                    "cp_x": top_x,
                    "cp_y": top_y,
                    "cp_conf": float(top_conf),
                }
            )
        return out_list
