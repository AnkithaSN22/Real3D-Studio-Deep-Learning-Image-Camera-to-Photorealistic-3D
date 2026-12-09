"""CLI & Local OpenCV Camera tool for Real3D Studio."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from engine import (
    DepthEstimator,
    PersonSegmenter,
    ReconstructionConfig,
    SceneReconstructor3D,
)
from engine.depth_estimator import colorize_depth


def process_rgb_image(
    rgb: np.ndarray,
    out_dir: Path,
    stem: str,
    quality: str = "fast",
    depth_strength: float = 1.0,
    inpaint_bg: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    estimator = DepthEstimator()
    segmenter = PersonSegmenter(device=estimator.device)
    reconstructor = SceneReconstructor3D()

    print(f"[Real3D] Running depth estimation ({quality}) on {estimator.device}...")
    depth_norm, model_id = estimator.estimate(rgb, preset=quality, refine_edges=True)

    print("[Real3D] Segmenting person and surroundings...")
    person_mask, count, mask_overlay = segmenter.segment(rgb, depth_norm=depth_norm)

    inpainted_rgb = None
    bg_depth = None
    if inpaint_bg and person_mask.max() > 0.25:
        print("[Real3D] Inpainting occluded surroundings behind person...")
        inpainted_rgb, bg_depth = segmenter.inpaint_occluded_background(
            rgb, depth_norm, person_mask
        )

    cfg = ReconstructionConfig(
        depth_strength=depth_strength,
        inpaint_background=inpaint_bg,
    )
    print("[Real3D] Building textured 3D mesh (.glb) and point cloud (.ply)...")
    result = reconstructor.reconstruct(
        rgb_image=rgb,
        depth_norm=depth_norm,
        person_mask=person_mask,
        inpainted_rgb=inpainted_rgb,
        bg_depth_norm=bg_depth,
        cfg=cfg,
    )

    glb_path = out_dir / f"{stem}.glb"
    ply_path = out_dir / f"{stem}.ply"
    depth_path = out_dir / f"{stem}_depth.png"
    mask_path = out_dir / f"{stem}_mask.png"

    glb_path.write_bytes(result.glb_bytes)
    ply_path.write_bytes(result.ply_bytes)
    Image.fromarray(colorize_depth(depth_norm)).save(depth_path)
    Image.fromarray(mask_overlay).save(mask_path)

    print(
        f"[Real3D] Done ({model_id}): {result.vertex_count} vertices, "
        f"{result.face_count} faces, {result.point_count} points, "
        f"persons={count}"
    )
    print(f"  -> GLB:   {glb_path}")
    print(f"  -> PLY:   {ply_path}")
    print(f"  -> Depth: {depth_path}")
    print(f"  -> Mask:  {mask_path}")


def capture_from_camera(camera_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    print("[Real3D] Camera preview open. Press SPACE to capture to 3D, or ESC to cancel.")
    captured = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            disp = frame.copy()
            cv2.putText(
                disp,
                "SPACE: Capture & Convert to 3D | ESC: Quit",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 240, 255),
                2,
            )
            cv2.imshow("Real3D Camera Capture", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                captured = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured is None:
        raise RuntimeError("Camera capture cancelled.")
    return captured


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real3D Studio CLI: Convert an image or camera frame into photorealistic 3D (.glb/.ply)"
    )
    parser.add_argument("--image", type=Path, help="Path to input image file")
    parser.add_argument("--camera", type=int, default=None, help="OpenCV camera index (e.g., 0)")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--quality", choices=["fast", "high"], default="fast")
    parser.add_argument("--depth-strength", type=float, default=1.0)
    parser.add_argument("--no-inpaint", action="store_true")
    args = parser.parse_args()

    if args.image is not None:
        pil = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
        if max(pil.size) > 1600:
            pil.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        rgb = np.array(pil, dtype=np.uint8)
        process_rgb_image(
            rgb,
            out_dir=args.out,
            stem=args.image.stem,
            quality=args.quality,
            depth_strength=args.depth_strength,
            inpaint_bg=not args.no_inpaint,
        )
    elif args.camera is not None:
        rgb = capture_from_camera(args.camera)
        process_rgb_image(
            rgb,
            out_dir=args.out,
            stem="camera_capture",
            quality=args.quality,
            depth_strength=args.depth_strength,
            inpaint_bg=not args.no_inpaint,
        )
    else:
        parser.error("Provide either --image <path> or --camera <index>")


if __name__ == "__main__":
    main()
