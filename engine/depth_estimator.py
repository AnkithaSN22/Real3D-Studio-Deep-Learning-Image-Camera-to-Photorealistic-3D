"""Monocular Deep Learning Depth Estimation with Edge-Guided Refinement."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_PRESETS: Dict[str, str] = {
    "fast": "depth-anything/Depth-Anything-V2-Small-hf",
    "balanced": "depth-anything/Depth-Anything-V2-Small-hf",
    "high": "depth-anything/Depth-Anything-V2-Base-hf",
}


def guided_depth_filter(
    guide_rgb: np.ndarray,
    depth: np.ndarray,
    radius: int = 8,
    eps: float = 1e-3,
) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter using OpenCV boxFilter.

    Snaps depth discontinuities to true RGB silhouette edges of the person
    and surrounding objects while keeping smooth surfaces noise-free.
    """
    if guide_rgb.ndim == 3:
        guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        guide = guide_rgb.astype(np.float32)
        if guide.max() > 1.0:
            guide = guide / 255.0

    p = depth.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    corr_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide * p, cv2.CV_32F, ksize)

    var_i = np.maximum(corr_ii - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    refined = mean_a * guide + mean_b
    return np.clip(refined, 0.0, 1.0)


def colorize_depth(depth_norm: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] depth (1=near, 0=far) to an RGB heatmap."""
    u8 = np.clip(depth_norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class DepthEstimator:
    """Deep monocular depth estimator backed by Depth Anything V2."""

    def __init__(self, device: str | None = None) -> None:
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self._cache: Dict[str, Tuple[object, object]] = {}

    def _load_model(self, preset: str) -> Tuple[object, object, str]:
        model_id = MODEL_PRESETS.get(preset, MODEL_PRESETS["fast"])
        if model_id in self._cache:
            processor, model = self._cache[model_id]
            return processor, model, model_id

        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        logger.info("Loading depth model %s on %s...", model_id, self.device)
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id)
        model.to(self.device)
        model.eval()
        self._cache[model_id] = (processor, model)
        return processor, model, model_id

    @torch.inference_mode()
    def estimate(
        self,
        rgb_image: np.ndarray,
        preset: str = "fast",
        refine_edges: bool = True,
        max_infer_dim: int | None = None,
    ) -> Tuple[np.ndarray, str]:
        """Estimate normalized relative closeness map in [0, 1] (1=closest, 0=farthest).

        Args:
            rgb_image: HxWx3 uint8 RGB numpy array.
            preset: 'fast', 'balanced', or 'high'.
            refine_edges: Apply fast RGB-guided filter to align depth jumps with photo edges.
            max_infer_dim: Optional downscale cap before inference (useful for real-time webcam).

        Returns:
            (depth_norm, model_id)
        """
        h, w = rgb_image.shape[:2]
        infer_img = rgb_image
        if max_infer_dim is not None and max(h, w) > max_infer_dim:
            scale = max_infer_dim / float(max(h, w))
            new_w, new_h = max(32, int(w * scale)), max(32, int(h * scale))
            infer_img = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        processor, model, model_id = self._load_model(preset)
        pil_img = Image.fromarray(infer_img)
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = model(**inputs)
        predicted = outputs.predicted_depth
        if predicted.ndim == 2:
            predicted = predicted.unsqueeze(0)

        interp = F.interpolate(
            predicted.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        depth = interp.float().cpu().numpy()

        # Robust percentile normalization to avoid single-pixel outlier compression
        lo = float(np.percentile(depth, 1.0))
        hi = float(np.percentile(depth, 99.5))
        if hi - lo < 1e-6:
            depth_norm = np.zeros_like(depth, dtype=np.float32)
        else:
            depth_norm = np.clip((depth - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

        if refine_edges:
            radius = max(4, min(12, min(h, w) // 80))
            guided = guided_depth_filter(rgb_image, depth_norm, radius=radius, eps=5e-4)
            # Blend slightly with raw prediction to preserve fine facial micro-relief
            depth_norm = np.clip(0.7 * guided + 0.3 * depth_norm, 0.0, 1.0).astype(np.float32)

        return depth_norm, model_id
