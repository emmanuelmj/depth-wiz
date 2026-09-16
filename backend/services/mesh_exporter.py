"""Self-contained 3D mesh exporter (.glb and .obj) for DepthWizard."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import struct
from typing import Optional, Tuple
import numpy as np
from PIL import Image

from backend.services.scene_source import DATA_ROOT, open_source

logger = logging.getLogger("depthwizard.mesh_exporter")
EXPORTS_DIR = DATA_ROOT / "exports"


def compute_vertex_normals(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute smooth vertex normals for triangulated mesh."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[indices[:, 0]]
    v1 = vertices[indices[:, 1]]
    v2 = vertices[indices[:, 2]]

    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, indices[:, 0], face_normals)
    np.add.at(normals, indices[:, 1], face_normals)
    np.add.at(normals, indices[:, 2], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths < 1e-8] = 1.0
    return (normals / lengths).astype(np.float32)


def generate_terrain_mesh(
    elevation_map: np.ndarray,
    target_res: int = 256,
    width_extent: float = 200.0,
    depth_extent: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D vertices, normals, uvs, and triangle indices from elevation array."""
    img = Image.fromarray(elevation_map.astype(np.float32))
    img_resampled = img.resize((target_res, target_res), resample=Image.Resampling.BILINEAR)
    h_grid = np.asarray(img_resampled, dtype=np.float32)

    h_min, h_max = float(np.nanmin(h_grid)), float(np.nanmax(h_grid))
    h_span = max(h_max - h_min, 1e-5)
    
    # Scale elevation proportionally to horizontal extent (max 35% height ratio for natural appearance)
    height_scale = min(h_span, width_extent * 0.35)

    xs = np.linspace(-width_extent / 2.0, width_extent / 2.0, target_res, dtype=np.float32)
    zs = np.linspace(-depth_extent / 2.0, depth_extent / 2.0, target_res, dtype=np.float32)
    grid_x, grid_z = np.meshgrid(xs, zs)

    # Y is up in glTF standard
    norm_h = (h_grid - h_min) / h_span
    grid_y = norm_h * height_scale

    vertices = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1).astype(np.float32)

    # UV coordinates [0.0, 1.0] (flip V for image coordinate conventions)
    us = np.linspace(0.0, 1.0, target_res, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, target_res, dtype=np.float32)
    grid_u, grid_v = np.meshgrid(us, vs)
    uvs = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1).astype(np.float32)

    # Triangle indices for regular grid
    r, c = np.meshgrid(
        np.arange(target_res - 1, dtype=np.uint32),
        np.arange(target_res - 1, dtype=np.uint32),
        indexing="ij"
    )
    v0 = (r * target_res + c).ravel()
    v1 = ((r + 1) * target_res + c).ravel()
    v2 = ((r + 1) * target_res + (c + 1)).ravel()
    v3 = (r * target_res + (c + 1)).ravel()

    tri1 = np.stack([v0, v1, v2], axis=1)
    tri2 = np.stack([v0, v2, v3], axis=1)
    indices = np.concatenate([tri1, tri2], axis=0).astype(np.uint32)

    normals = compute_vertex_normals(vertices, indices)
    return vertices, normals, uvs, indices


def export_binary_glb(
    vertices: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    texture_image: Image.Image,
    output_path: Path
) -> Path:
    """Export self-contained, standalone glTF 2.0 Binary (.glb) mesh."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tex_rgb = texture_image.convert("RGB")
    tex_buf = io.BytesIO()
    tex_rgb.save(tex_buf, format="JPEG", quality=90)
    img_bytes = tex_buf.getvalue()

    def pad4(b: bytes) -> bytes:
        pad = (4 - (len(b) % 4)) % 4
        return b + b"\x00" * pad

    indices_bytes = pad4(indices.astype(np.uint32).tobytes())
    positions_bytes = pad4(vertices.astype(np.float32).tobytes())
    normals_bytes = pad4(normals.astype(np.float32).tobytes())
    uvs_bytes = pad4(uvs.astype(np.float32).tobytes())
    img_bytes_padded = pad4(img_bytes)

    offset_indices = 0
    len_indices = len(indices_bytes)

    offset_pos = offset_indices + len_indices
    len_pos = len(positions_bytes)

    offset_norm = offset_pos + len_pos
    len_norm = len(normals_bytes)

    offset_uv = offset_norm + len_norm
    len_uv = len(uvs_bytes)

    offset_img = offset_uv + len_uv
    len_img = len(img_bytes_padded)

    total_bin = indices_bytes + positions_bytes + normals_bytes + uvs_bytes + img_bytes_padded

    min_pos = vertices.min(axis=0).tolist()
    max_pos = vertices.max(axis=0).tolist()

    gltf_dict = {
        "asset": {"version": "2.0", "generator": "DepthWizard-GLB-Exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "ReconstructedTerrain"}],
        "meshes": [{
            "name": "ElevationMesh",
            "primitives": [{
                "attributes": {
                    "POSITION": 1,
                    "NORMAL": 2,
                    "TEXCOORD_0": 3,
                },
                "indices": 0,
                "material": 0,
                "mode": 4,  # TRIANGLES
            }]
        }],
        "materials": [{
            "name": "SatelliteTextureMaterial",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.05,
                "roughnessFactor": 0.85,
            },
            "doubleSided": True,
        }],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
        "samplers": [{
            "magFilter": 9729,  # LINEAR
            "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
            "wrapS": 33071,     # CLAMP_TO_EDGE
            "wrapT": 33071,
        }],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5125,  # UNSIGNED_INT
                "count": len(indices.ravel()),
                "type": "SCALAR",
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": len(vertices),
                "type": "VEC3",
                "max": max_pos,
                "min": min_pos,
            },
            {
                "bufferView": 2,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": len(normals),
                "type": "VEC3",
            },
            {
                "bufferView": 3,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": len(uvs),
                "type": "VEC2",
            },
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": offset_indices,
                "byteLength": len(indices.tobytes()),
                "target": 34963,  # ELEMENT_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": offset_pos,
                "byteLength": len(vertices.tobytes()),
                "target": 34962,  # ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": offset_norm,
                "byteLength": len(normals.tobytes()),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offset_uv,
                "byteLength": len(uvs.tobytes()),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": offset_img,
                "byteLength": len(img_bytes),
            },
        ],
        "buffers": [{"byteLength": len(total_bin)}],
    }

    json_str = json.dumps(gltf_dict, separators=(",", ":"))
    json_bytes = pad4(json_str.encode("utf-8"))

    total_glb_len = 12 + (8 + len(json_bytes)) + (8 + len(total_bin))
    header = struct.pack("<4sII", b"glTF", 2, total_glb_len)
    chunk0_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)  # JSON
    chunk1_hdr = struct.pack("<II", len(total_bin), 0x004E4942)   # BIN

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(chunk0_hdr)
        f.write(json_bytes)
        f.write(chunk1_hdr)
        f.write(total_bin)

    logger.info("Exported binary .glb (%d KB) -> %s", total_glb_len // 1024, output_path)
    return output_path


def export_scene_mesh(scene_id: str, target_format: str = "glb", resolution: int = 256) -> Path:
    """Export 3D mesh for a given scene_id into the requested format (glb or obj)."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = EXPORTS_DIR / f"{scene_id}_mesh.{target_format}"

    with open_source(scene_id) as src:
        elevation = src.surface
        texture = Image.fromarray(src.rgb)
        vertices, normals, uvs, indices = generate_terrain_mesh(elevation, target_res=resolution)

        if target_format.lower() == "glb":
            return export_binary_glb(vertices, normals, uvs, indices, texture, out_file)
        elif target_format.lower() == "obj":
            tex_file = EXPORTS_DIR / f"{scene_id}_texture.jpg"
            texture.convert("RGB").save(tex_file, "JPEG", quality=90)
            mtl_file = EXPORTS_DIR / f"{scene_id}_mesh.mtl"
            with open(mtl_file, "w") as mf:
                mf.write(f"newmtl SatelliteTexture\nmap_Kd {tex_file.name}\n")

            with open(out_file, "w") as f:
                f.write(f"mtllib {mtl_file.name}\nusemtl SatelliteTexture\n")
                for v in vertices:
                    f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
                for vt in uvs:
                    f.write(f"vt {vt[0]:.4f} {1.0 - vt[1]:.4f}\n")
                for vn in normals:
                    f.write(f"vn {vn[0]:.4f} {vn[1]:.4f} {vn[2]:.4f}\n")
                for tri in indices:
                    f.write(f"f {tri[0]+1}/{tri[0]+1}/{tri[0]+1} {tri[1]+1}/{tri[1]+1}/{tri[1]+1} {tri[2]+1}/{tri[2]+1}/{tri[2]+1}\n")
            return out_file
        else:
            raise ValueError(f"Unsupported mesh format: {target_format}")
