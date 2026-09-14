import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from backend.services.scene_source import open_view
from backend.services.scene_stream import manifest, tile_bytes

router = APIRouter(prefix="/api/scenes", tags=["Scene streaming"])


@router.get("/{scene_id}/stream")
def scene_manifest(scene_id: str, view: Literal["surface", "structured", "terrain", "canopy"] = "surface"):
    with open_view(scene_id, view) as source:
        return Response(json.dumps(manifest(source), separators=(",", ":"), allow_nan=False),
                        media_type="application/json",
                        headers={"Cache-Control": "no-cache", "ETag": f'"{source.revision}"'})


@router.get("/{scene_id}/stream/{revision}/{z}/{x}/{y}/{kind}")
def scene_tile(scene_id: str, revision: str, z: int, x: int, y: int, kind: str,
               view: Literal["surface", "structured", "terrain", "canopy"] = "surface"):
    if len(revision) != 24 or any(c not in "0123456789abcdef" for c in revision):
        raise HTTPException(400, "Invalid asset revision")
    if kind not in ("height.bin", "ground.bin", "agl.bin", "canopy-height.bin", "canopy-base.bin", "canopy-shell.json", "canopy-support.bin",
                    "color.jpg", "foliage.jpg", "objects.json", "meshes.json", "canopy.png", "crowns.json", "foliage.json"):
        raise HTTPException(404, "Unknown tile asset")
    with open_view(scene_id, view) as source:
        content = tile_bytes(source, revision, z, x, y, kind)
        return Response(content, media_type={"height.bin": "application/octet-stream",
                                             "agl.bin": "application/octet-stream",
                                             "canopy-height.bin": "application/octet-stream",
                                             "canopy-base.bin": "application/octet-stream",
                                             "canopy-shell.json": "application/json",
                                             "canopy-support.bin": "application/octet-stream",
                                             "ground.bin": "application/octet-stream", "color.jpg": "image/jpeg",
                                             "foliage.jpg": "image/jpeg",
                                             "objects.json": "application/json", "meshes.json": "application/json",
                                             "canopy.png": "image/png", "crowns.json": "application/json",
                                             "foliage.json": "application/json"}[kind],
                        headers={"Cache-Control": "public, max-age=31536000, immutable",
                                 "ETag": f'"{revision}-{z}-{x}-{y}-{kind}"'})
