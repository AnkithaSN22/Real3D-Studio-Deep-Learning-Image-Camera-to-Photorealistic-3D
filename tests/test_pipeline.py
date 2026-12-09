"""End-to-end tests for Real3D Studio deep learning 2D-to-3D pipeline & Flask API."""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from engine import (
    DepthEstimator,
    PersonSegmenter,
    ReconstructionConfig,
    SceneReconstructor3D,
)


def make_synthetic_person_room(w: int = 384, h: int = 288) -> np.ndarray:
    """Create a synthetic indoor scene with a shaded person-like figure and room lines."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Wall & floor perspective
    img[: int(h * 0.68), :] = (195, 205, 215)
    img[int(h * 0.68) :, :] = (120, 92, 70)
    cv2.line(img, (0, int(h * 0.68)), (w, int(h * 0.68)), (90, 80, 75), 2)
    # Window on left wall
    cv2.rectangle(img, (24, 34), (110, 145), (235, 245, 255), -1)
    cv2.rectangle(img, (24, 34), (110, 145), (110, 115, 125), 3)
    # Bookshelf on right wall
    cv2.rectangle(img, (280, 48), (360, 196), (110, 75, 50), -1)

    # Shaded foreground person silhouette
    cx = w // 2
    cv2.ellipse(img, (cx, int(h * 0.72)), (52, 76), 0, 0, 360, (48, 95, 165), -1)  # torso
    cv2.circle(img, (cx, int(h * 0.34)), 30, (220, 178, 150), -1)  # head
    cv2.circle(img, (cx - 10, int(h * 0.32)), 3, (35, 30, 30), -1)  # left eye
    cv2.circle(img, (cx + 10, int(h * 0.32)), 3, (35, 30, 30), -1)  # right eye
    cv2.ellipse(img, (cx, int(h * 0.38)), (8, 4), 0, 0, 180, (165, 80, 80), 2)  # smile
    return img


def test_reconstructor_discontinuity_culling() -> None:
    w, h = 160, 120
    rgb = make_synthetic_person_room(w, h)
    # Sharp step depth: foreground square at 1.0, background at 0.0
    depth = np.zeros((h, w), dtype=np.float32)
    depth[30:90, 50:110] = 1.0
    mask = (depth > 0.5).astype(np.float32)

    rec = SceneReconstructor3D()
    cfg = ReconstructionConfig(
        mesh_max_dim=80,
        point_max_dim=80,
        edge_tear_threshold=0.12,
        inpaint_background=False,
    )
    res = rec.reconstruct(rgb, depth, mask, cfg=cfg)

    # Grid 80x60 has 2 * 79 * 59 = 9322 max triangles; discontinuity culling must drop border faces
    max_possible_faces = 2 * 79 * 59
    assert 0 < res.face_count < max_possible_faces, (
        f"Expected discontinuity culling to drop jump triangles: {res.face_count} vs {max_possible_faces}"
    )

    loaded = trimesh.load(io.BytesIO(res.glb_bytes), file_type="glb")
    assert isinstance(loaded, trimesh.Scene)
    assert len(loaded.geometry) >= 1
    for geom in loaded.geometry.values():
        assert np.all(np.isfinite(geom.vertices))
    assert len(res.ply_bytes) > 100
    print(f"[PASS] test_reconstructor_discontinuity_culling (faces={res.face_count}/{max_possible_faces})")


def test_full_dl_pipeline_and_live_packet() -> None:
    rgb = make_synthetic_person_room(384, 288)
    estimator = DepthEstimator()
    depth_norm, model_id = estimator.estimate(rgb, preset="fast", refine_edges=True)
    assert depth_norm.shape == rgb.shape[:2]
    assert depth_norm.dtype == np.float32
    assert 0.0 <= float(depth_norm.min()) <= float(depth_norm.max()) <= 1.0

    segmenter = PersonSegmenter(device=estimator.device)
    person_mask, count, overlay = segmenter.segment(rgb, depth_norm=depth_norm)
    assert person_mask.shape == rgb.shape[:2]
    assert overlay.shape == rgb.shape

    inpainted_rgb, bg_depth = segmenter.inpaint_occluded_background(
        rgb, depth_norm, np.maximum(person_mask, (depth_norm > 0.6).astype(np.float32))
    )
    assert inpainted_rgb.shape == rgb.shape
    assert bg_depth.shape == depth_norm.shape

    rec = SceneReconstructor3D()
    packet = rec.build_live_stream_packet(rgb, depth_norm, person_mask)
    hdr_len = struct.unpack("<I", packet[:4])[0]
    hdr = json.loads(packet[4 : 4 + hdr_len].decode("utf-8"))
    expected_len = 4 + hdr_len + hdr["posBytes"] + hdr["uvBytes"] + hdr["idxBytes"] + hdr["texBytes"]
    assert len(packet) == expected_len
    assert hdr["vertexCount"] > 0 and hdr["faceCount"] > 0
    print(f"[PASS] test_full_dl_pipeline_and_live_packet (model={model_id}, persons={count}, verts={hdr['vertexCount']})")


def test_flask_api_endpoints() -> None:
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"Real3D Studio" in r_home.data

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    rgb = make_synthetic_person_room(320, 240)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    jpeg_bytes = buf.getvalue()

    # 1. Image upload multipart form
    r_upload = client.post(
        "/api/reconstruct",
        data={"image": (io.BytesIO(jpeg_bytes), "test.jpg"), "quality": "fast"},
        content_type="multipart/form-data",
    )
    assert r_upload.status_code == 200, r_upload.get_data(as_text=True)
    data = r_upload.get_json()
    assert "glb_url" in data and "ply_url" in data
    assert data["stats"]["vertex_count"] > 0

    r_glb = client.get(data["glb_url"])
    assert r_glb.status_code == 200 and len(r_glb.data) > 1000
    r_ply = client.get(data["ply_url"])
    assert r_ply.status_code == 200 and len(r_ply.data) > 500

    # 2. Camera base64 JSON payload
    b64 = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
    r_cam = client.post(
        "/api/reconstruct",
        json={"image_base64": b64, "quality": "fast"},
    )
    assert r_cam.status_code == 200
    assert r_cam.get_json()["stats"]["face_count"] > 0

    # 3. Live stream binary endpoint
    r_live = client.post(
        "/api/reconstruct_live",
        data=jpeg_bytes,
        content_type="application/octet-stream",
    )
    assert r_live.status_code == 200
    assert len(r_live.data) > 500
    print("[PASS] test_flask_api_endpoints")


if __name__ == "__main__":
    test_reconstructor_discontinuity_culling()
    test_full_dl_pipeline_and_live_packet()
    test_flask_api_endpoints()
    print("ALL TESTS PASSED!")
