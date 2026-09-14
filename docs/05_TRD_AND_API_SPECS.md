# API Specification

## Current streamed-renderer contract

The live frontend uses the following additive endpoints. Older scene examples
below are background API design; missing geographic or metric values are
returned as null, not inferred from those example coordinates.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/scenes/{id}/stream?view=terrain` | Ground-focused viewing with supported building meshes and no canopy relief |
| GET | `/api/scenes/{id}/stream?view=canopy` | The same ground/buildings, with separate source-bound foliage and estimated stems |
| GET | `/api/scenes/{id}/stream?view=structured` | Derived object-aware surface, with semantic provenance |
| GET | `/api/scenes/{id}/stream?view=surface` | Original numeric source, explicitly diagnostic |
| GET | `/api/scenes/{id}/stream/{revision}/{z}/{x}/{y}/{kind}?view=...` | Revisioned height, ground, color, mesh or annotation tile |
| POST | `/api/render-telemetry` | Anonymous rendering session/sample/event/profile record |
| GET | `/api/render-telemetry/{session_id}?limit=100` | Bounded rendering records for the UUID session |

The manifest declares `version`, source dimensions/units/provenance, a world
transform, `height_range`, the quadtree and its tile bounds/errors/URLs.
All views retain the original scene's world transform. Derived revisions
include model/mask and reconstruction algorithm identities.

`prediction` declares the original source revision, native height range,
product and units independently of reconstruction. AGL is used whenever
available; a terrain-fused DSM must not replace the model's AGL in this map.
Each tile includes a `prediction_url` pointing to the original revision's
float32 `agl.bin`, or `height.bin` when the source itself is AGL or has no
separate AGL product.
It remains identical across source, structured, ground and canopy manifests.
The 2D prediction map uses those values, not edited display heights.

`world.height_scale_mode` is `metric` with verified/declared GSD. For metre
values without GSD it is `pixel-relative`: equal visual spacing for a native
metre and a source pixel, explicitly not a physical calibration. A small
source range is no longer expanded to fixed-height scene relief.

`source_identity` and `gsd_source` identify reviewed, exact-RGB metadata matches
when available. They restore published GSD only, not coordinates or terrain
heights. Uploader-declared or genuine raster GSD takes precedence.

Height tiles contain 67 x 67 little-endian float32 samples: a 64-segment grid,
65 edge-inclusive samples and a one-sample gutter. Color tiles are small antialiased overviews with matching gutters.
`objects.json` contains optional outline annotations. Structured tiles also
declare `ground_url` and `meshes_url`: `ground.bin` contains terrain with supported
building relief removed; `meshes.json` contains actual building definitions.
These are loaded atomically so opaque roofs/walls replace their heightfield
counterpart rather than overlap it.

Mesh packets declare `version: 1`, `representation: building-meshes`, scene,
revision and tile IDs. Each supported building includes its source-pixel
polygon/holes, `roof_fit` and `foundation_fit`. Tiles return intersecting
buildings, not just centroid-owned ones; the frontend clips geometry to the
tile bounds and omits artificial walls at tile seams. Original source data and
its `height.bin` remain independent of the replacement ground geometry.

Complex records may use `footprint_parts: [{polygon, holes}]` instead of
top-level polygon/holes, retaining one parent building ID. `boundary_edges`
then identifies the actual outer/courtyard wall segments; partition seams
are not walls. Terrain cutouts union the parts while retaining every hole.
In addition to plane/hinge fits, `roof_fit.model: interior-supported-grid`
uses `grid: {x, y, heights}` with row-major native-height knots and TL-to-BR
diagonals. Grid roofs have no plane coefficients/hinge. All roof types retain
a native `height_range`; model complexity and source-interior support are bounded.

`mask.display_fit`, when present, records the vector outline's maximum source-pixel
shift and IoU against the predicted mask. Limits are one pixel and at least 0.98
IoU. Courtyard rings are retained. The published footprint is used consistently
for roofs, walls, bounds, picking and native-resolution terrain cutouts.

Grid fits can additionally declare `architectural_fit`: a supported display
alternative with its own coefficients, range and source-fit residuals.
`continuous-multi-plane` alternatives use `hinges: [[dx,dy,pivot], ...]`
(at most two) and `3 + hinges.length` coefficients. Evaluation is the base plane
plus each hinge coefficient multiplied by `max(0, dx*x + dy*y - pivot)`.
Normalized x/y use the fit's origin and scale. Shared tessellation splits at
all source and display hinges; source rasters are not modified.

The frontend defaults to `view=canopy` when
`source.ground_reference.available` is true. Ground is computed from the
original surface minus aligned metric AGL. For an AGL-only source this is a
clearly labelled local zero plane, not inferred mountain topography. A DSM
with an aligned AGL reference retains its ground slopes without global
smoothing. In ground-only mode, canopy and unsupported building relief are hidden; accepted
building footprints and roofs remain, with walls grounded on the local plane
for AGL-only inputs. Meshes and source-pixel cutouts still publish atomically.

Terrain-view revisions differ from canopy/structured revisions. No canopy
textures, crown packets or tree outlines are advertised in this mode.
Unavailable ground evidence returns 422 for an explicit terrain API request.
The frontend explains the missing reference and selects the original
surface rather than inventing bare earth. Original inspection,
transect and export values remain separate from rendered-ground picking.

The separate `canopy` view requires the same metric AGL ground reference plus
explicit tree evidence. It returns 422 if those requirements are unavailable;
the client explains unavailable ground separation rather than presenting an
invented ground reference.
Its ground/building assets match terrain view, with an additional `foliage_url`
and `canopy_sampling_side: 48` on every tile. Bounds include canopy tops even
when the ground itself is flat.

Version-2 `foliage.json` declares `representation: ground-separated-canopy`, scene,
revision, tile, source and semantic identities, `estimated: true` and
`instances_verified: false`. `sample_encoding` is
`[x_px,y_px,ground_native,top_native,r,g,b]`. There are at most 27,392 source
observations per tile, including up to 2,304 unresolved-cluster observations.
`crowns` supplies source-bound centres and indexed top triangles; `trunks`
adds estimated branch endpoints referencing those samples. Uncertain generic
vegetation cannot create geometry. `cluster_triangles` represent unresolved
canopy, not individual trees. `bounds` encloses each complete centre-owned crown;
manifests publish those extents as `canopy_bounds_px`, with corresponding native
height bounds. Crown thickness and anatomy are explicitly advertised display
assumptions. Legacy version-1 packets remain readable.
`canopy_color_url` provides `foliage.jpg` over the complete `canopy_bounds_px`
extent, so centre-owned crowns never stretch a tile-edge colour across their
neighbouring pixels. Canopy JSON is limited to 4 MiB; optical images remain
bounded to 258 pixels per side including gutters.

With `geometry_parameters.surface_fallback`, every canopy tile must also supply:

| Field / asset | Contract |
|---|---|
| `canopy_height_url` / `canopy-height.bin` | 67x67 little-endian float32 upper display heights with gutters; distinct from original predictions |
| `canopy_support_url` / `canopy-support.bin` | Native-pixel uint8 mask, bounded to 4,220,000 bytes |
| `canopy_support` | Pixel `origin`, `size`, and `encoding: uint8:0=none,128=crown,255=surface` |

The mask retains original evidence categories for diagnostics and ground-image
handling, not a verified tree-instance classification. Legacy upper-surface
packets remain readable. Current `geometry_parameters.shell` additionally
requires `canopy_base_url` (`canopy-base.bin`, matching float32 lower grid) and
`canopy_shell_url` (`canopy-shell.json`).

The shell JSON declares version 1, `representation: canopy-shell-footprints`,
scene/revision/tile identity and `patches: [{polygon, holes, bounds_px}]`.
These source-coordinate contours are topology-preserving display fits, bounded
to one pixel. The client creates actual clipped upper/lower shell triangles,
not a pixel-cutout curtain or overlapping crown volumes. `display_tops` and
`trunks[].display_top_height` in the anatomy packet bind estimated branches and
stems to this display surface; `display_bases` and `display_base_height` keep
attachments inside the fitted canopy body. Original observation heights remain separate.
Original rasters and the prediction-map asset URLs are unchanged.

Tree-capable structured manifests additionally declare `canopy_url` and
`crowns_url` together. `canopy.png` uses the optical tile's dimensions and
gutters: red is explicit tree evidence coverage, green is uncertain
height-supported vegetation coverage, blue is zero. Decode as linear data.
`crowns.json` has `representation: tree-crown-candidates`, scene/revision/tile
binding, original source and semantic revisions, `estimated: true` and
`instances_verified: false`. Candidates include native `[column,row]`,
original `native_height`, originating class probability and local prominence.
Unlike intersecting building meshes, a crown centre belongs to exactly one
tile at each level.

`source.reconstruction.trees` reports availability, pixel coverage, candidate
and unresolved-region counts, units, actual height evidence and limitations.
The canonical ontology appends `tree=6` without renumbering existing classes.
An older vegetation-only mask does not prove tree coverage. Metre-based
height filtering requires explicitly metric AGL; DSM elevation or unknown
relative scale is insufficient. No individual-tree accuracy is implied.

Structured mode requires a reviewed local semantic model or revision-bound
cached labels/confidence. Missing or disabled semantics returns 503; it does
not silently substitute the original surface. Low-confidence regions remain
unchanged and labelled uncertain. The `reconstruction` metadata describes
class coverage, fitted/skipped roofs, source-fit residuals and limitations.
Inspection, transects, validation and exports continue to use the original
source data, not the edited visualization.

The explicitly selected joint provider uses the trained height model's GAMUS
land-cover head. New optical uploads save `joint_labels.npy` and
`joint_confidence.npy` and a `semantic_prediction` record in `stats.json`.
That record binds the RGB, predicted AGL, mask bytes, checkpoint, configuration
and taxonomy. `source.reconstruction.semantic_provenance.inference` identifies
`provider: joint` and `shared_forward: true` when those masks are reused.
Existing scenes without matching products receive one semantic pass from the
selected head, without replacing their original height raster. Corrupted
saved products fail explicitly; they do not fall back to the U-Net.

`GET /api/engine/status` also declares `semantic_provider`, the loaded
checkpoint/configuration hashes, class count and whether segmentation was
trained. A separate semantic model is still supported when explicitly
configured. The remote height-only endpoint does not provide the joint
contract. Joint low-vegetation labels are not promoted to trees just because
predicted AGL is high; those disagreements remain counted and uncertain.

Upload accepts `file` (optical) and optional `height_file` (already aligned).
`gsd_m` may be declared for optical-only uploads as well as aligned height
uploads. It must be finite, positive and at most 100000; when a GeoTIFF supplies
georeferencing, the declaration must agree with its pixel spacing. GSD alone
does not locate an image geographically or provide terrain elevation.
With `height_file`, declare `height_encoding=png16-normalized|float32` and
`height_units=m|relative`. PNG also requires `height_scale` and `height_offset`:

```text
native_height = uint16_sample / 65535 * height_scale + height_offset
```

A zero scale is valid for a flat raster. Float32 TIFF is already in native
units and must omit scale/offset. GSD is optional but must be explicitly
declared or available from valid georeferencing; filenames and sample maxima
are not a basis for guessing encoding or units.

Rendering telemetry bodies are limited to 16 KiB and contain exactly
`session_id`, `type`, `timestamp`, and `payload`. The allowlisted payload
covers graphics backend, frame/GPU timings, draw counts and streaming
allocation estimates. It excludes IP addresses, full URLs, user agents and
account identifiers. Allocation estimates are not total VRAM utilization.

---

## Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service health check |
| GET | `/api/scenes` | List all scenes (presets + uploaded) |
| GET | `/api/scenes/{scene_id}` | Full metadata + asset URLs for one scene |
| POST | `/api/upload` | Upload a `.png`/`.jpg`/`.tif` file |
| POST | `/api/predict/{scene_id}` | Run depth estimation + calibration |
| GET | `/api/inspect/{scene_id}` | Elevation/height at pixel (x, y) |
| POST | `/api/transect/{scene_id}` | Elevation profile between two points |
| GET | `/api/benchmarks` | Accuracy metrics across all terrain types |
| GET | `/api/export/{scene_id}` | Download calibrated GeoTIFF |

## Contracts

### `GET /api/scenes` → `200 OK`
```json
[
  {
    "id": "urban-ahmedabad-01",
    "name": "Urban High-Rise (Ahmedabad)",
    "landscape_type": "urban",
    "is_georeferenced": true,
    "thumbnail_url": "/static/thumbnails/urban.jpg",
    "min_elevation_m": 42.5,
    "max_elevation_m": 184.2
  }
]
```

### `GET /api/scenes/{scene_id}` → `200 OK`
```json
{
  "id": "urban-ahmedabad-01",
  "name": "Urban High-Rise (Ahmedabad)",
  "landscape_type": "urban",
  "is_georeferenced": true,
  "crs": "EPSG:32643",
  "bounds": {
    "min_lon": 72.5012, "min_lat": 23.0114,
    "max_lon": 72.5428, "max_lat": 23.0456
  },
  "elevation_stats": {
    "min_m": 42.5, "max_m": 184.2, "mean_m": 68.3, "ground_base_m": 45.0
  },
  "assets": {
    "optical_texture_url": "/static/optical/urban-ahmedabad-01.png",
    "height_map_url": "/static/dsm/urban-ahmedabad-01_disp.png",
    "geotiff_download_url": "/static/dsm/urban-ahmedabad-01_metric.tif"
  }
}
```

### `POST /api/upload` (multipart/form-data, field `file`) → `201 Created`
```json
{
  "scene_id": "custom-scene-98f2",
  "filename": "my_satellite_tile.tif",
  "is_georeferenced": true,
  "detected_crs": "EPSG:4326",
  "message": "File uploaded successfully. Ready for depth estimation."
}
```

### `GET /api/inspect/{scene_id}?x=512&y=420` → `200 OK`
`x`/`y` are pixel coordinates on the 1024×1024 raster grid.
```json
{
  "pixel": {"x": 512, "y": 420},
  "coordinates": {"latitude": 23.022514, "longitude": 72.571408},
  "metrics": {
    "absolute_elevation_m": 418.2,
    "estimated_ground_level_m": 363.6,
    "height_above_ground_m": 54.6,
    "slope_degrees": 1.8,
    "unit": "meters"
  }
}
```

### `POST /api/transect/{scene_id}` → `200 OK`
Request:
```json
{
  "start_pixel": {"x": 100, "y": 150},
  "end_pixel": {"x": 900, "y": 850},
  "samples": 100
}
```
Response:
```json
{
  "distance_total_m": 1240.5,
  "min_elevation_m": 45.2,
  "max_elevation_m": 184.2,
  "profile": [
    {"dist_m": 0.0, "elevation_m": 45.2},
    {"dist_m": 12.4, "elevation_m": 45.8}
  ]
}
```

### `GET /api/benchmarks` → `200 OK`
```json
{
  "validation_dataset": "GAMUS + Copernicus DEM GLO-30 Ground Truth",
  "evaluated_at": "2026-09-04T12:00:00Z",
  "summary_metrics": {
    "overall_rmse_m": 3.58, "overall_mae_m": 2.60, "overall_pearson_r": 0.902
  },
  "stratified_results": [
    {
      "landscape_type": "Urban High-Rise",
      "rmse_m": 3.82, "mae_m": 2.61, "pearson_r": 0.89,
      "dynamic_range": "50m - 184m"
    }
  ]
}
```


### `POST /api/predict/{scene_id}` → `200 OK`
Runs inference + calibration. Idempotent: re-running overwrites derived assets.
```json
{
  "scene_id": "custom-scene-98f2",
  "mode": "metric",
  "calibration": {"scale_s": 142.7, "offset_t": 38.4, "reference": "SRTM-30m"},
  "elevation_stats": {"min_m": 42.5, "max_m": 184.2, "mean_m": 68.3},
  "assets": {
    "height_map_url": "/static/cache/custom-scene-98f2_disp.png",
    "geotiff_download_url": "/static/dsm/custom-scene-98f2_metric.tif"
  },
  "processing_time_s": 4.2
}
```
For non-georeferenced input, `mode` is `"relative"`, `calibration` is `null`,
and `elevation_stats` are reported as normalized `0.0–1.0` under
`relative_stats` instead of meters.

## Validation Rules
| Field | Rule |
|---|---|
| upload `file` | `.png`, `.jpg`, `.tif` only; ≤ 20MB |
| `x`, `y` | integers within `[0, 1023]` |
| `samples` (transect) | integer `2–1000`, default `100` |
| `scene_id` | must exist in `scenes`, else `404` |

## Error Contract
All errors return this shape with the appropriate status code:
```json
{
  "error": "unsupported_format",
  "message": "Only .png, .jpg and .tif files are accepted.",
  "detail": {"received": "image/webp"}
}
```

| Status | `error` | Cause |
|---|---|---|
| `400` | `unsupported_format` | Extension/MIME not in the allowed set |
| `400` | `invalid_pixel` | `x`/`y` outside the raster grid |
| `404` | `scene_not_found` | Unknown `scene_id` |
| `409` | `not_predicted` | Inspect/transect called before `/api/predict` |
| `413` | `file_too_large` | Upload exceeds 20MB |
| `422` | `calibration_failed` | Degenerate affine fit (flat scene, no DEM overlap) |
| `500` | `internal_error` | Unhandled server fault |

The client must render every one of these as an inline toast and keep the
current scene on screen — see the error handling notes in
`07_FRONTEND_IMPLEMENTATION.md`.

## Conventions
- Metric fields are suffixed `_m` and are **only** present for georeferenced
  scenes. Clients must branch on `is_georeferenced` rather than assuming meters.
- Pixel coordinates are always on the 1024×1024 raster grid, origin top-left.
- Timestamps are ISO 8601 UTC.
- Static assets are served under `/static/`; the API never returns file system
  paths.

## Client Reference
Three.js terrain, camera flight, raycast picking, and Chart.js transect
implementations live in `07_FRONTEND_IMPLEMENTATION.md`.
