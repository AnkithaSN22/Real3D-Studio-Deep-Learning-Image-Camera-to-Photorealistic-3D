"""Deep Human Instance Segmentation & Occlusion-Aware Background Inpainting."""

from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class PersonSegmenter:
    """Segments people from their surroundings and inpaints occluded background regions."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._yolo = None
        self._yolo_failed = False

    def _get_model(self):
        if self._yolo is not None or self._yolo_failed:
            return self._yolo
        try:
            from ultralytics import YOLO

            for weights in ("yolo11n-seg.pt", "yolov8n-seg.pt"):
                try:
                    model = YOLO(weights)
                    self._yolo = model
                    logger.info("Loaded person segmentation model: %s", weights)
                    return self._yolo
                except Exception as exc:
                    logger.warning("Could not load %s: %s", weights, exc)
            self._yolo_failed = True
        except Exception as exc:
            logger.warning("Ultralytics YOLO unavailable, using depth fallback: %s", exc)
            self._yolo_failed = True
        return None

    def segment(
        self,
        rgb_image: np.ndarray,
        depth_norm: np.ndarray | None = None,
        conf: float = 0.35,
        imgsz: int = 512,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Segment people in the image.

        Returns:
            mask_soft: HxW float32 in [0, 1] (1 = person, 0 = surroundings).
            person_count: Number of detected person instances.
            overlay_rgb: HxWx3 uint8 visualization overlay.
        """
        h, w = rgb_image.shape[:2]
        mask_union = np.zeros((h, w), dtype=np.float32)
        person_count = 0

        model = self._get_model()
        if model is not None:
            try:
                bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                results = model.predict(
                    bgr,
                    classes=[0],  # COCO class 0 = person
                    conf=conf,
                    imgsz=imgsz,
                    device=self.device,
                    verbose=False,
                )
                if results and results[0].masks is not None:
                    masks_data = results[0].masks.data.cpu().numpy()
                    person_count = len(masks_data)
                    for m in masks_data:
                        resized = cv2.resize(
                            m.astype(np.float32),
                            (w, h),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        mask_union = np.maximum(mask_union, resized)
            except Exception as exc:
                logger.warning("YOLO segmentation failed on frame: %s", exc)

        # Fallback: foreground saliency from depth if YOLO found nothing or failed
        if person_count == 0 and depth_norm is not None and self._yolo_failed:
            thresh = float(np.percentile(depth_norm, 68.0))
            fg = (depth_norm > thresh).astype(np.float32)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            if fg.mean() > 0.02 and fg.mean() < 0.75:
                mask_union = fg
                person_count = 1

        # Smooth anti-aliased edge while keeping interior solid
        if mask_union.max() > 0.0:
            mask_soft = cv2.GaussianBlur(mask_union, (5, 5), 1.2)
            mask_soft = np.clip(mask_soft, 0.0, 1.0).astype(np.float32)
        else:
            mask_soft = mask_union

        overlay = self._build_overlay(rgb_image, mask_soft)
        return mask_soft, person_count, overlay

    @staticmethod
    def _build_overlay(rgb_image: np.ndarray, mask_soft: np.ndarray) -> np.ndarray:
        """Create a visual overlay highlighting the segmented person vs surroundings."""
        overlay = rgb_image.copy().astype(np.float32)
        tint = np.zeros_like(overlay)
        tint[..., 0] = 30.0
        tint[..., 1] = 210.0
        tint[..., 2] = 255.0

        alpha = (mask_soft[..., None] * 0.42).astype(np.float32)
        blended = overlay * (1.0 - alpha * 0.65) + tint * alpha

        # Draw crisp contour around person
        binary = (mask_soft > 0.45).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out_u8 = np.clip(blended, 0, 255).astype(np.uint8)
        cv2.drawContours(out_u8, contours, -1, (0, 240, 255), 2)
        return out_u8

    @staticmethod
    def inpaint_occluded_background(
        rgb_image: np.ndarray,
        depth_norm: np.ndarray,
        person_mask: np.ndarray,
        max_work_dim: int = 640,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inpaint surroundings RGB and smooth background depth behind the person.

        This allows rotating the 3D scene sideways without seeing black voids
        or stretched foreground-to-background triangles behind the person.
        """
        h, w = rgb_image.shape[:2]
        if person_mask.max() < 0.2:
            return rgb_image.copy(), depth_norm.copy()

        scale = min(1.0, max_work_dim / float(max(h, w)))
        ww, wh = max(64, int(w * scale)), max(64, int(h * scale))

        rgb_small = cv2.resize(rgb_image, (ww, wh), interpolation=cv2.INTER_AREA)
        depth_small = cv2.resize(depth_norm, (ww, wh), interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(person_mask, (ww, wh), interpolation=cv2.INTER_LINEAR)

        # Dilate person mask to cover silhouette halo
        hole_u8 = (mask_small > 0.25).astype(np.uint8) * 255
        k = max(5, int(round(min(ww, wh) * 0.025)) | 1)
        hole_dilated = cv2.dilate(hole_u8, np.ones((k, k), np.uint8), iterations=1)

        # RGB inpainting of occluded surroundings
        bgr_small = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR)
        inpainted_bgr = cv2.inpaint(bgr_small, hole_dilated, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        inpainted_rgb_small = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

        # Background-only harmonic depth diffusion (normalized convolution)
        bg_valid = (hole_dilated == 0).astype(np.float32)
        if bg_valid.mean() < 0.05:
            # Fallback if person covers almost entire frame
            bg_depth_small = np.full_like(depth_small, float(np.percentile(depth_small, 10.0)))
        else:
            val = depth_small * bg_valid
            wt = bg_valid.copy()
            for sigma_k in (31, 21, 15, 9, 5):
                num = cv2.GaussianBlur(val, (sigma_k, sigma_k), 0)
                den = cv2.GaussianBlur(wt, (sigma_k, sigma_k), 0)
                filled = np.where(den > 1e-5, num / np.maximum(den, 1e-5), val)
                # Keep original background depth strictly untouched; update only hole
                val = np.where(bg_valid > 0.5, depth_small, filled)
                wt = np.where((bg_valid > 0.5) | (den > 1e-5), 1.0, 0.0)
            # Push filled background slightly farther back to avoid z-fighting with person
            bg_depth_small = np.where(
                bg_valid > 0.5,
                depth_small,
                np.clip(val - 0.02, 0.0, 1.0),
            ).astype(np.float32)

        inpainted_rgb = cv2.resize(inpainted_rgb_small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_depth = cv2.resize(bg_depth_small, (w, h), interpolation=cv2.INTER_LINEAR)
        return inpainted_rgb, np.clip(bg_depth, 0.0, 1.0).astype(np.float32)
