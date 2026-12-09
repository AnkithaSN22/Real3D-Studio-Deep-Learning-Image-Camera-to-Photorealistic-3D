"""Occlusion-Aware 2D-to-3D Photorealistic Mesh & Point-Cloud Reconstructor."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


@dataclass
class ReconstructionConfig:
    fov_deg: float = 55.0
    depth_strength: float = 1.0       # Controls metric depth span (0.3 to 2.5)
    person_relief_boost: float = 0.25 # Enhances 3D volume on detected person
    edge_tear_threshold: float = 0.14 # Drops stretched triangles across depth jumps
    mesh_max_dim: int = 380           # Grid resolution along longer edge
    point_max_dim: int = 420          # Point cloud resolution along longer edge
    inpaint_background: bool = True   # Adds occluded surroundings patch behind person


@dataclass
class ReconstructionResult:
    glb_bytes: bytes
    ply_bytes: bytes
    vertex_count: int
    face_count: int
    point_count: int
    person_detected: bool
    z_pivot: float


class SceneReconstructor3D:
    """Converts an RGB photo + depth map + person mask into photorealistic 3D assets."""

    @staticmethod
    def _depth_to_metric_z(
        depth_norm: np.ndarray,
        person_mask: np.ndarray,
        cfg: ReconstructionConfig,
    ) -> Tuple[np.ndarray, float]:
        """Convert normalized disparity [0,1] (1=near, 0=far) to linear camera-space Z."""
        d = depth_norm.astype(np.float32).copy()

        # Subtle local 3D volume enhancement on the person without distorting background
        if cfg.person_relief_boost > 0.0 and person_mask.max() > 0.2:
            fg = person_mask > 0.45
            if np.any(fg):
                person_mean = float(np.mean(d[fg]))
                local_relief = (d - person_mean) * cfg.person_relief_boost * 0.65
                d = np.clip(
                    d + person_mask * (local_relief + 0.025 * cfg.person_relief_boost),
                    0.0,
                    1.0,
                )

        z_min = 1.15
        z_max = z_min + max(0.35, 2.85 * cfg.depth_strength)

        inv_z_far = 1.0 / z_max
        inv_z_near = 1.0 / z_min
        inv_z = inv_z_far + d * (inv_z_near - inv_z_far)
        z_map = 1.0 / np.maximum(inv_z, 1e-4)

        # Orbit pivot centered on the person if present, else scene foreground median
        if person_mask.max() > 0.35 and np.any(person_mask > 0.45):
            z_pivot = float(np.median(z_map[person_mask > 0.45]))
        else:
            z_pivot = float(np.percentile(z_map, 45.0))

        return z_map.astype(np.float32), z_pivot

    @staticmethod
    def _build_grid_geometry(
        z_grid: np.ndarray,
        img_w: int,
        img_h: int,
        fov_deg: float,
        z_pivot: float,
        edge_tear_threshold: float,
        keep_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unproject a depth grid into 3D vertices, UVs, and discontinuity-culled triangles."""
        gh, gw = z_grid.shape

        fov_rad = np.deg2rad(np.clip(fov_deg, 25.0, 100.0))
        fy = (img_h * 0.5) / np.tan(fov_rad * 0.5)
        fx = fy
        cx = (img_w - 1) * 0.5
        cy = (img_h - 1) * 0.5

        u_lin = np.linspace(0.0, img_w - 1.0, gw, dtype=np.float32)
        v_lin = np.linspace(0.0, img_h - 1.0, gh, dtype=np.float32)
        uu, vv = np.meshgrid(u_lin, v_lin)

        x = (uu - cx) * z_grid / fx
        y = -(vv - cy) * z_grid / fy
        z = -(z_grid - z_pivot)

        # Normalize overall scene scale to comfortable Three.js units (~2.2 units wide at pivot)
        world_scale = 2.0 / max(1e-4, (img_w * z_pivot / fx))
        vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3) * world_scale

        u_uv = (uu / max(1.0, img_w - 1.0)).reshape(-1)
        v_uv = (1.0 - (vv / max(1.0, img_h - 1.0))).reshape(-1)
        uvs = np.stack([u_uv, v_uv], axis=-1).astype(np.float32)

        # Vectorized quad-to-triangle indexing
        idx = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
        i00 = idx[:-1, :-1].ravel()
        i01 = idx[:-1, 1:].ravel()
        i10 = idx[1:, :-1].ravel()
        i11 = idx[1:, 1:].ravel()

        tri1 = np.stack([i00, i10, i01], axis=-1)
        tri2 = np.stack([i01, i10, i11], axis=-1)
        faces = np.concatenate([tri1, tri2], axis=0)

        # Discontinuity culling to prevent stretched triangles between person & surroundings
        z_flat = z_grid.ravel()
        fz = z_flat[faces]
        z_tri_max = np.max(fz, axis=1)
        z_tri_min = np.min(fz, axis=1)
        rel_jump = (z_tri_max - z_tri_min) / np.maximum(z_tri_min, 0.25)
        valid = rel_jump <= edge_tear_threshold

        if keep_mask is not None:
            km_flat = keep_mask.ravel() > 0.5
            valid &= np.any(km_flat[faces], axis=1)

        faces = faces[valid]

        # Compact unused vertices so exported mesh stays lean
        if len(faces) > 0:
            used_verts, inverse = np.unique(faces.ravel(), return_inverse=True)
            vertices = vertices[used_verts]
            uvs = uvs[used_verts]
            faces = inverse.reshape(-1, 3)
        else:
            vertices = np.zeros((0, 3), dtype=np.float32)
            uvs = np.zeros((0, 2), dtype=np.float32)

        return vertices.astype(np.float32), faces.astype(np.int32), uvs.astype(np.float32)

    @staticmethod
    def _build_textured_trimesh(
        vertices: np.ndarray,
        faces: np.ndarray,
        uvs: np.ndarray,
        texture_rgb: np.ndarray,
        name: str,
    ) -> trimesh.Trimesh:
        pil_tex = Image.fromarray(texture_rgb)
        material = PBRMaterial(
            name=f"{name}_mat",
            baseColorTexture=pil_tex,
            roughnessFactor=0.9,
            metallicFactor=0.0,
            doubleSided=True,
        )
        visual = TextureVisuals(uv=uvs, material=material)
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            visual=visual,
            process=False,
        )
        return mesh

    def reconstruct(
        self,
        rgb_image: np.ndarray,
        depth_norm: np.ndarray,
        person_mask: np.ndarray,
        inpainted_rgb: Optional[np.ndarray] = None,
        bg_depth_norm: Optional[np.ndarray] = None,
        cfg: Optional[ReconstructionConfig] = None,
    ) -> ReconstructionResult:
        """Build photorealistic textured GLB scene and colored PLY point cloud."""
        if cfg is None:
            cfg = ReconstructionConfig()

        h, w = rgb_image.shape[:2]
        z_map, z_pivot = self._depth_to_metric_z(depth_norm, person_mask, cfg)

        # Determine mesh grid dimensions preserving aspect ratio
        scale = min(1.0, cfg.mesh_max_dim / float(max(h, w)))
        gw = max(32, int(round(w * scale)))
        gh = max(32, int(round(h * scale)))

        z_grid = cv2.resize(z_map, (gw, gh), interpolation=cv2.INTER_LINEAR)
        verts, faces, uvs = self._build_grid_geometry(
            z_grid=z_grid,
            img_w=w,
            img_h=h,
            fov_deg=cfg.fov_deg,
            z_pivot=z_pivot,
            edge_tear_threshold=cfg.edge_tear_threshold,
        )

        # Resize texture slightly if extremely huge (>1536px) for smooth WebGL transfer
        tex_rgb = rgb_image
        if max(h, w) > 1536:
            ts = 1536.0 / float(max(h, w))
            tex_rgb = cv2.resize(
                rgb_image,
                (int(w * ts), int(h * ts)),
                interpolation=cv2.INTER_AREA,
            )

        scene = trimesh.Scene()
        fg_mesh = self._build_textured_trimesh(verts, faces, uvs, tex_rgb, "foreground_scene")
        scene.add_geometry(fg_mesh, node_name="foreground_scene", geom_name="foreground_scene")

        total_verts = len(verts)
        total_faces = len(faces)
        person_detected = bool(person_mask.max() > 0.3)

        # Layer 2: Inpainted occluded background patch behind the person
        if (
            cfg.inpaint_background
            and person_detected
            and inpainted_rgb is not None
            and bg_depth_norm is not None
        ):
            bg_z_map, _ = self._depth_to_metric_z(
                bg_depth_norm, np.zeros_like(person_mask), cfg
            )
            bg_z_grid = cv2.resize(bg_z_map, (gw, gh), interpolation=cv2.INTER_LINEAR)
            mask_grid = cv2.resize(person_mask, (gw, gh), interpolation=cv2.INTER_LINEAR)
            # Keep patch covering person + modest margin around edges
            patch_u8 = (mask_grid > 0.1).astype(np.uint8)
            patch_mask = cv2.dilate(patch_u8, np.ones((7, 7), np.uint8), iterations=1)

            bg_verts, bg_faces, bg_uvs = self._build_grid_geometry(
                z_grid=bg_z_grid,
                img_w=w,
                img_h=h,
                fov_deg=cfg.fov_deg,
                z_pivot=z_pivot,
                edge_tear_threshold=cfg.edge_tear_threshold * 1.4,
                keep_mask=patch_mask,
            )
            if len(bg_faces) > 0:
                bg_tex = inpainted_rgb
                if max(h, w) > 1536:
                    ts = 1536.0 / float(max(h, w))
                    bg_tex = cv2.resize(
                        inpainted_rgb,
                        (int(w * ts), int(h * ts)),
                        interpolation=cv2.INTER_AREA,
                    )
                bg_mesh = self._build_textured_trimesh(
                    bg_verts, bg_faces, bg_uvs, bg_tex, "inpainted_backdrop"
                )
                scene.add_geometry(
                    bg_mesh, node_name="inpainted_backdrop", geom_name="inpainted_backdrop"
                )
                total_verts += len(bg_verts)
                total_faces += len(bg_faces)

        glb_bytes = scene.export(file_type="glb")

        # Dense colored point cloud for PLY export
        pt_scale = min(1.0, cfg.point_max_dim / float(max(h, w)))
        pw = max(32, int(round(w * pt_scale)))
        ph = max(32, int(round(h * pt_scale)))
        z_pt = cv2.resize(z_map, (pw, ph), interpolation=cv2.INTER_LINEAR)
        rgb_pt = cv2.resize(rgb_image, (pw, ph), interpolation=cv2.INTER_AREA)

        fov_rad = np.deg2rad(np.clip(cfg.fov_deg, 25.0, 100.0))
        fy = (h * 0.5) / np.tan(fov_rad * 0.5)
        fx = fy
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5
        world_scale = 2.0 / max(1e-4, (w * z_pivot / fx))

        u_lin = np.linspace(0.0, w - 1.0, pw, dtype=np.float32)
        v_lin = np.linspace(0.0, h - 1.0, ph, dtype=np.float32)
        uu, vv = np.meshgrid(u_lin, v_lin)

        px = (uu - cx) * z_pt / fx
        py = -(vv - cy) * z_pt / fy
        pz = -(z_pt - z_pivot)
        pt_xyz = (np.stack([px, py, pz], axis=-1).reshape(-1, 3) * world_scale).astype(np.float32)
        pt_rgb = rgb_pt.reshape(-1, 3).astype(np.uint8)
        pt_rgba = np.concatenate(
            [pt_rgb, np.full((len(pt_rgb), 1), 255, dtype=np.uint8)], axis=-1
        )

        pc = trimesh.points.PointCloud(vertices=pt_xyz, colors=pt_rgba)
        ply_bytes = pc.export(file_type="ply")

        return ReconstructionResult(
            glb_bytes=glb_bytes,
            ply_bytes=ply_bytes,
            vertex_count=total_verts,
            face_count=total_faces,
            point_count=len(pt_xyz),
            person_detected=person_detected,
            z_pivot=z_pivot,
        )

    def build_live_stream_packet(
        self,
        rgb_image: np.ndarray,
        depth_norm: np.ndarray,
        person_mask: np.ndarray,
        cfg: Optional[ReconstructionConfig] = None,
        grid_max_dim: int = 180,
    ) -> bytes:
        """Build a lightweight binary 3D mesh packet for real-time camera-to-3D streaming.

        Binary layout:
          - 4 bytes uint32 LE: header_json_len
          - header_json_len bytes: UTF-8 JSON with counts & jpeg texture base64/offsets
          - float32 positions (N*3)
          - float32 uvs (N*2)
          - uint32 indices (M*3)
          - jpeg bytes
        """
        if cfg is None:
            cfg = ReconstructionConfig(mesh_max_dim=grid_max_dim, inpaint_background=False)

        h, w = rgb_image.shape[:2]
        z_map, z_pivot = self._depth_to_metric_z(depth_norm, person_mask, cfg)

        scale = min(1.0, grid_max_dim / float(max(h, w)))
        gw = max(24, int(round(w * scale)))
        gh = max(24, int(round(h * scale)))
        z_grid = cv2.resize(z_map, (gw, gh), interpolation=cv2.INTER_LINEAR)

        verts, faces, uvs = self._build_grid_geometry(
            z_grid=z_grid,
            img_w=w,
            img_h=h,
            fov_deg=cfg.fov_deg,
            z_pivot=z_pivot,
            edge_tear_threshold=cfg.edge_tear_threshold,
        )

        # Note: Three.js TextureLoader/ImageBitmap on canvas has flipY=true by default
        # whereas glTF expects flipY=false. Keep standard GLTF flip in trimesh and let
        # browser flipY=true map (u, 1-v_img) directly!
        pil_img = Image.fromarray(rgb_image)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=84)
        jpeg_bytes = buf.getvalue()

        pos_bytes = verts.astype(np.float32).tobytes()
        uv_bytes = uvs.astype(np.float32).tobytes()
        idx_bytes = faces.astype(np.uint32).tobytes()

        header = json.dumps(
            {
                "vertexCount": int(len(verts)),
                "faceCount": int(len(faces)),
                "posBytes": len(pos_bytes),
                "uvBytes": len(uv_bytes),
                "idxBytes": len(idx_bytes),
                "texBytes": len(jpeg_bytes),
            }
        ).encode("utf-8")

        return (
            struct.pack("<I", len(header))
            + header
            + pos_bytes
            + uv_bytes
            + idx_bytes
            + jpeg_bytes
        )
