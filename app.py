"""Real3D Studio — Flask Web Server & Deep Learning 2D-to-3D API."""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image, ImageOps

from engine import (
    DepthEstimator,
    PersonSegmenter,
    ReconstructionConfig,
    SceneReconstructor3D,
)
from engine.depth_estimator import colorize_depth

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("real3d_studio")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB max upload

# Global pipeline singletons
depth_estimator = DepthEstimator()
person_segmenter = PersonSegmenter(device=depth_estimator.device)
reconstructor = SceneReconstructor3D()
infer_lock = threading.Lock()

# In-memory LRU store for generated 3D assets
MAX_CACHED_JOBS = 12
job_store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _store_job(job_id: str, payload: Dict[str, Any]) -> None:
    job_store[job_id] = payload
    job_store.move_to_end(job_id)
    while len(job_store) > MAX_CACHED_JOBS:
        job_store.popitem(last=False)


def _decode_image_from_request() -> np.ndarray:
    """Read RGB uint8 image from multipart file or JSON base64 payload."""
    if "image" in request.files:
        raw = request.files["image"].read()
        pil = Image.open(io.BytesIO(raw))
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get("image_base64", "")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        if not b64:
            raise ValueError("No image file or image_base64 provided.")
        raw = base64.b64decode(b64)
        pil = Image.open(io.BytesIO(raw))

    pil = ImageOps.exif_transpose(pil).convert("RGB")
    # Cap enormous 12MP+ photos to 1600px max edge for crisp quality & fast runtime
    max_edge = 1600
    if max(pil.size) > max_edge:
        pil.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return np.array(pil, dtype=np.uint8)


def _encode_png_data_url(rgb: np.ndarray, max_dim: int = 512) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _parse_params() -> Tuple[str, ReconstructionConfig]:
    src = request.form if request.form else (request.get_json(silent=True) or {})
    quality = str(src.get("quality", "fast")).lower()
    if quality not in ("fast", "balanced", "high"):
        quality = "fast"

    cfg = ReconstructionConfig(
        fov_deg=float(src.get("fov_deg", 55.0)),
        depth_strength=float(src.get("depth_strength", 1.0)),
        person_relief_boost=float(src.get("person_relief_boost", 0.28)),
        edge_tear_threshold=float(src.get("edge_tear_threshold", 0.14)),
        mesh_max_dim=int(src.get("mesh_max_dim", 360)),
        point_max_dim=int(src.get("point_max_dim", 400)),
        inpaint_background=_parse_bool(src.get("inpaint_background"), True),
    )
    return quality, cfg


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "device": depth_estimator.device,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    )


@app.route("/api/reconstruct", methods=["POST"])
def reconstruct():
    t0 = time.perf_counter()
    try:
        rgb = _decode_image_from_request()
        quality, cfg = _parse_params()
    except Exception as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    with infer_lock:
        depth_norm, model_id = depth_estimator.estimate(
            rgb,
            preset=quality,
            refine_edges=True,
        )
        person_mask, person_count, mask_overlay = person_segmenter.segment(
            rgb,
            depth_norm=depth_norm,
        )

        inpainted_rgb = None
        bg_depth_norm = None
        if cfg.inpaint_background and person_mask.max() > 0.25:
            inpainted_rgb, bg_depth_norm = person_segmenter.inpaint_occluded_background(
                rgb, depth_norm, person_mask
            )

        result = reconstructor.reconstruct(
            rgb_image=rgb,
            depth_norm=depth_norm,
            person_mask=person_mask,
            inpainted_rgb=inpainted_rgb,
            bg_depth_norm=bg_depth_norm,
            cfg=cfg,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    job_id = uuid.uuid4().hex[:12]
    _store_job(
        job_id,
        {
            "glb": result.glb_bytes,
            "ply": result.ply_bytes,
        },
    )

    depth_vis = colorize_depth(depth_norm)
    payload: Dict[str, Any] = {
        "job_id": job_id,
        "glb_url": f"/api/download/{job_id}/glb",
        "ply_url": f"/api/download/{job_id}/ply",
        "depth_preview": _encode_png_data_url(depth_vis),
        "mask_preview": _encode_png_data_url(mask_overlay),
        "inpaint_preview": (
            _encode_png_data_url(inpainted_rgb) if inpainted_rgb is not None else None
        ),
        "stats": {
            "vertex_count": result.vertex_count,
            "face_count": result.face_count,
            "point_count": result.point_count,
            "person_count": person_count,
            "person_detected": result.person_detected,
            "elapsed_ms": elapsed_ms,
            "device": depth_estimator.device,
            "model_id": model_id,
            "image_width": int(rgb.shape[1]),
            "image_height": int(rgb.shape[0]),
        },
    }
    return jsonify(payload)


@app.route("/api/reconstruct_live", methods=["POST"])
def reconstruct_live():
    """Ultra-fast binary 3D stream endpoint for live camera-to-3D mode."""
    try:
        if "frame" in request.files:
            raw = request.files["frame"].read()
        else:
            raw = request.get_data()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        if max(pil.size) > 512:
            pil.thumbnail((512, 512), Image.Resampling.BILINEAR)
        rgb = np.array(pil, dtype=np.uint8)

        cfg = ReconstructionConfig(
            fov_deg=float(request.args.get("fov_deg", 55.0)),
            depth_strength=float(request.args.get("depth_strength", 1.0)),
            person_relief_boost=float(request.args.get("person_relief_boost", 0.2)),
            edge_tear_threshold=float(request.args.get("edge_tear_threshold", 0.14)),
            mesh_max_dim=176,
            inpaint_background=False,
        )
    except Exception as exc:
        return jsonify({"error": f"Invalid live frame: {exc}"}), 400

    with infer_lock:
        depth_norm, _ = depth_estimator.estimate(
            rgb,
            preset="fast",
            refine_edges=True,
            max_infer_dim=360,
        )
        # Lightweight depth foreground mask for subtle live relief without slowing FPS
        fg_thresh = float(np.percentile(depth_norm, 65.0))
        fast_mask = np.clip((depth_norm - fg_thresh) * 3.0, 0.0, 1.0).astype(np.float32)

        packet = reconstructor.build_live_stream_packet(
            rgb_image=rgb,
            depth_norm=depth_norm,
            person_mask=fast_mask,
            cfg=cfg,
            grid_max_dim=176,
        )

    return Response(packet, mimetype="application/octet-stream")


@app.route("/api/opencv_snapshot", methods=["GET"])
def opencv_snapshot():
    """Capture a single frame from local hardware camera via OpenCV."""
    cam_index = int(request.args.get("camera_index", 0))
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        return jsonify({"error": f"Could not open local camera index {cam_index}."}), 503
    try:
        # Warm up auto-exposure for a few frames
        frame = None
        for _ in range(5):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            return jsonify({"error": "Failed to capture frame from OpenCV camera."}), 500
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return jsonify({"image_base64": f"data:image/jpeg;base64,{b64}"})
    finally:
        cap.release()


@app.route("/api/download/<job_id>/<fmt>", methods=["GET"])
def download_asset(job_id: str, fmt: str):
    item = job_store.get(job_id)
    if item is None:
        return jsonify({"error": "Reconstruction job expired or not found."}), 404

    fmt_l = fmt.lower()
    if fmt_l == "glb":
        return send_file(
            io.BytesIO(item["glb"]),
            mimetype="model/gltf-binary",
            as_attachment=True,
            download_name=f"real3d_{job_id}.glb",
        )
    if fmt_l == "ply":
        return send_file(
            io.BytesIO(item["ply"]),
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name=f"real3d_{job_id}.ply",
        )
    return jsonify({"error": "Unsupported format. Use 'glb' or 'ply'."}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
