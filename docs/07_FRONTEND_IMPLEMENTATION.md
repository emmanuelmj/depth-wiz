# Frontend implementation

The application in `frontend/` is Vite + vanilla JavaScript + Three.js r185 +
Chart.js. WebGPURenderer is the primary backend. Its actual initialized backend
must be shown in the UI; a WebGL2 fallback is not called WebGPU.

## Data path

```text
Scene metadata from FastAPI
  -> /api/scenes/{id}/stream
  -> coarse height/color overview
  -> camera-selected detail tiles and image-derived footprints
  -> shared grid + GPU displacement / batched procedural geometry
```

SQLite is the scene catalogue, not the geometry transport. Raster and texture
files are stored on disk. The browser never opens `depth.db`, and an upload
does not require generating a new shader.

The active application does not import the old random city-builder or mock
scene fallback. Unavailable data is surfaced as an error, not substituted with
a convincing but unrelated city. Model estimates, unknown scale, relative
heights and approximate footprints remain explicitly labelled.

## Module ownership

| Module | Responsibility |
|---|---|
| `src/3d/terrain.js` | Scene facade and one optional shadow light |
| `src/3d/streaming/StreamingTerrain.js` | Scene generation, progressive loading, visible cover, resource ownership |
| `src/3d/streaming/spatial.js` | Manifest validation, screen-space LOD, complete parent fallback |
| `src/3d/streaming/TileStore.js` | Bounded fetch concurrency, cancellation, LRU cache and allocation accounting |
| `src/3d/streaming/materials.js` | Reusable TSL variants, triangle-interpolated height colors and rendered-triangle normals |
| `src/3d/streaming/grid.js` | Shared sampled surface grid, without artificial edge walls |
| `src/3d/streaming/seams.js` | Coarse-to-fine boundary-height stitching, leaving native samples and interiors unchanged |
| `src/3d/streaming/objects.js` | Batched, surface-following object-boundary annotations |
| `src/3d/streaming/buildingGeometry.js` | Footprint/hole triangulation, roof ridge/clamp splits, tile clipping and true boundary walls |
| `src/3d/streaming/BuildingMeshes.js` | Batched actual roof/wall meshes, native-coordinate picking and material/resource ownership |
| `src/3d/streaming/buildingCoverage.js` | Native-pixel terrain cutouts matching replacement footprints and courtyard holes |
| `src/3d/streaming/TreeCrowns.js` | Source-bound estimated treetop markers, distinct from verified tree inventory |
| `src/3d/streaming/CanopyMeshes.js` | Indexed crown/cluster envelopes and estimated tree anatomy, with matching ray picking |
| `src/3d/streaming/CanopySurface.js` | Separate upper surface for canopy outside complete crown interiors |
| `src/3d/streaming/sourceMask.js` | Exact native-pixel support categories and matching picking |
| `src/3d/streaming/canopyGeometry.js` | Closed source-supported crown profiles, connected anatomy and manifold cluster boundaries |
| `src/3d/streaming/buildingBatches.js` | Material-bounded indexed batches within the combined tile allocation budget |
| `src/3d/streaming/picking.js` | DDA traversal of displaced triangles |
| `src/main.js` | WebGPU initialization, controls, render scheduling and UI lifecycle |
| `src/hud/workspacePanel.js` | Scene/View/Analysis tabs, responsive drawer, focus handling and disposal |
| `src/api.js` | Same-origin backend requests and explicit failures |

## Control panel

The flat control panel opens on View, with representation, layers, navigation
and explicitly visual-only scale controls. Scene contains import and source
metadata. Analysis contains measurements, recorded dataset validation and
expandable reconstruction/performance evidence. Unknown GSD and local-plane
geometry remain visibly labelled; detailed caveats are retained, not deleted.

The header's Import action opens Scene without discarding entered fields.
Successful imports return to View. Point measurements only appear in the
header after a point is selected; renderer/FPS information lives in the panel
footer. The viewport's renderer status no longer overlaps its camera controls.

Below 900px the panel defaults closed and overlays, rather than narrows, the
viewer. Escape, the close button and backdrop dismiss it. Focus is contained
in the open drawer and restored on dismissal; closed details and hidden tabs
are excluded. Desktop collapse preference survives responsive transitions.
The renderer's existing ResizeObserver handles desktop panel resizing without
changing source data.

`npm run test:panel` exercises the real markup, styles and panel controller
through the existing Playwright installation, without model inference or
catalogue writes. Use `ENGINE_URL` when the Vite server is not on port 5180.

## Coordinates and raster precision

All tile bounds use normalized full-image coordinates. A source pixel center
`(column, row)` maps to:

```text
u = column / (source.width - 1)
v = row / (source.height - 1)
x = (u - 0.5) * world.width
z = (v - 0.5) * world.depth
y = (nativeHeight - world.height_offset) * world.height_scale * visualRelief
```

Positive Z points toward increasing raster rows. Heights remain in their
declared native units until the rendering transform; visual exaggeration does
not change API inspection values. Georeferencing and metric accuracy are
separate from correct image registration.

Metric inputs with known GSD use metric aspect. Without GSD, one native metre
and one source pixel use equal display spacing, explicitly labelled
`pixel-relative`, not an assumed physical pixel size. The height range never
amplifies a small metric prediction into a fixed-height mountain. Unitless
inputs retain an explicitly relative display convention. Optical-only uploads
can declare the actual input image GSD; resized web imagery must not borrow the
sensor's original advertised resolution.

An exact RGB match in the reviewed source catalogue can restore a published
dataset resolution. No match is inferred from a filename, city name, resized
image or a similar-looking roof. Original height values and geographic
coordinates are not inferred or changed by this metadata lookup.

A height tile has 64 intervals, 65 edge-inclusive interior samples and one
gutter sample on each edge: 67 x 67 little-endian float32 values. Its texture
coordinate is `(1.5 + localUV * 64) / 67`. Neighboring tiles share edge samples.
Color tiles similarly have one-sample gutters and at most 256 interior samples
per axis. They are not decoded through a main-thread 8-bit height canvas.

The backend must explicitly decode centimetres, normalized uint16 and native
metres. A normalized PNG cannot be interpreted as centimetres just because it
is 16-bit.

## LOD and real streaming

The manifest contains revisioned tile URLs, height ranges, geometric errors and
quadtree children. Selection considers projected geometric error, texture density
and the coarser foliage sampling grid when present. Refinement has hysteresis and a maximum visible-tile count.
Off-screen nodes are culled against tile horizontal bounds and a conservative
scene-height envelope, since a stitched edge can follow a coarser neighbour.

Four child tiles replace a parent only when a complete visible cover is ready.
Fine boundary vertices follow the already stitched coarser neighbour's edge.
Processing coarse-to-fine also keeps multi-level junctions consistent. Equal
LOD edges and outer scene boundaries retain their native samples; no skirts
or artificial cliff walls are generated. The separate display-height array,
GPU texture, picking and crown-marker positions update together before the
new cover is drawn. Interior heights remain untouched, and refinement restores
the native boundary samples when the coarser neighbour is gone.

This is an LOD approximation, not a correction to the source data. Allocation
accounting includes both the immutable downloaded grid and its display copy.
LOD changes do not invalidate the source rasters used by inspection and chart
endpoints.

Only requested tiles are downloaded. The client prioritizes visible ancestors
and detail, with small direction-of-motion prefetches. Obsolete requests are
aborted. The default fetch concurrency is four raster tiles; fine-LOD object
requests are separately limited to two.

Temporary `503` preparation responses with numeric `Retry-After` are retried
within a three-minute budget, cancelled immediately when the scene changes.
Missing or incompatible model errors are not retried; their backend explanation
is shown instead of a generic failed-asset message.

| Quality | Maximum visible tiles | Tile allocation budget |
|---|---|---|
| Low | 16 | 32 MiB |
| Balanced | 32 | 64 MiB |
| High | 64 | 128 MiB |

The LRU cache disposes textures, image bitmaps and per-tile annotation geometry.
Render slots and shader graphs are reused, with at most 64 idle slots retained;
released slots never keep the old tile data in their callbacks. Annotation
geometry has a separate admission budget of 25% of the tile allocation budget.
Excess detail is visibly deferred rather than exhausting memory. Allocation
accounting covers retained CPU data and estimated GPU texture/buffer sizes, not
driver overhead or total GPU memory.

## Unique image contents

The normal view is **Ground + buildings + canopy**. Ground separation requires an
aligned metric AGL reference: displayed ground is the original surface minus
AGL, not a blurred or rescaled copy of the entire DSM. Real terrain grades
remain unchanged where a ground reference exists. An AGL-only image has no
mountain elevation information, so its local zero plane is explicitly
labelled rather than presented as recovered topography.

In ground-only view, only supported building meshes remain above that surface. Unsupported object
relief and canopy do not form false ground bumps, and AGL-scene walls meet
the local plane. In that explicitly labelled AGL ground view, zero is the
display foundation, so a supported roof does not require unrelated ground
pixels to infer an absolute foundation. Structured AGL-only diagnostics now use
the same local foundations, rather than rejecting supported meshes because
an absolute foundation is unavailable. Source rasters are untouched. Ground picking explicitly
distinguishes its displayed height from the original canopy/object height
returned by inspection. If ground evidence is unavailable, the UI states that
and selects the original source surface, without inventing ground.

**Ground + buildings + tree canopy** (`view=canopy`) is the normal tree
view. Ground heights and supported buildings are identical to ground-only view.
Tree pixels no longer deform that ground. The current canopy representation is
one closed shell per source-bounded canopy region, clipped to the visible tile
cover. It does not stack individual crown skins on another upper surface.
Topology-preserving outlines use a one-source-pixel simplification tolerance.
Interior-supported display heights avoid turning uncertain boundary pixels
into vertical drops to ground. Estimated underside thickness tapers with
distance from the boundary and uses real GSD when available. These are explicit
display fits; original height and mask arrays remain unchanged.

Only confident explicit tree pixels supply foliage. Stems are estimated cylinders
at supported crown candidates, using a 0.35-source-pixel radius and terminating
inside the fitted canopy body.
Estimated branches enter the fitted canopy body. Crown/underside shapes
are display priors, not recovered anatomy. Unseeded canopy never invents stems.
Peaks use aligned AGL when available, so a hillside is not mistaken for a treetop.
Candidate anatomy belongs to its centre's tile at each LOD, including cross-border
geometry. `canopy_bounds_px` and native height bounds cover the complete anatomy.
The source-pixel radius limit is 32; terrain's old half-pixel margin is insufficient.
Clusters touching at only one vertex use separate boundary fans, avoiding
non-manifold vertical seams without moving source observations.
Ground, building cutouts and foliage publish atomically and share the tile budget;
eviction disposes index/attribute buffers, custom colours, geometry and materials.
The backend canopy cache is bounded to two scenes and 128 MiB, accounting for
the original and derived upper/lower arrays plus bounded vector outlines.
In the image layer, ground beneath accepted canopy uses an explicitly neutral
fill by default, avoiding a second copy of the canopy photograph on the ground.
The rendering option can restore the original image. Hidden ground appearance
is not reconstructed.
Nadir imagery is projected onto upward-facing shell surfaces, not stretched
across estimated undersides. The client triangulates common upper/lower geometry
against the vector footprint, preserving holes and welding real outer edges.
Internal tile cuts remain open to the matching neighbour instead of creating
walls. Both upper and lower grids use edge stitching; their source arrays remain
separate from stitched display copies. Canopy picking uses the actual shell
triangles, including undersides. Ground, canopy and building assets publish
together, while the source map retains original predictions.

Building footprints are fitted as bounded vectors before roofs, walls and
cutouts are constructed. A fit must stay within one source pixel and retain
at least 0.98 IoU with the source mask; original courtyard rings remain.
Unsupported simplification uses the existing exact partition path. One footprint
drives all three surfaces, preventing unmatched roof/wall boundaries.
Architectural roof alternatives can be planes, ridges or continuous multi-plane
fits, accepted against held-out source-interior observations. Both source-fitted
and architectural ridges participate in tessellation, so eaves match the selected
roof shape. This is not calibration. Building display defaults to native 1x;
the reversible factor remains available and is retained in the scene URL.

Without a valid ground reference, the canopy API rejects the request and the UI
explicitly selects the original source surface. **Heightfield reconstruction (diagnostic)** is
the retained `structured` view. This rendering change is not a claim of improved
road/tree detection. The height transformer and selected semantic provider remain
separately identified.

With the explicit joint provider enabled, new uploads use the trained
transformer's shared height/land-cover pass instead of the older U-Net.
Roads, buildings, trees and low vegetation use the verified GAMUS channel map.
The UI names that provider and whether masks were reused from the same upload.
High predicted height does not turn an explicitly labelled low-vegetation
pixel into tree canopy; those disagreements remain excluded and counted.

The raw diagnostic view follows the supplied numeric height raster. Heatmaps
are display layers, not inputs to geometry generation. In structured mode,
actual building meshes replace their raised heightfield regions: the client
loads `ground_url`, `meshes_url` and imagery together. It does not display an
empty footprint before its roof/walls are ready, or overlay solids on the old
raised terrain.

The structured view requests `/api/scenes/{id}/stream?view=structured`. It must
receive `source.representation=structured` and the ground/mesh tile assets;
silently substituting a heightfield-only result is an error. Class-aware
reconstruction uses verified semantic masks and native height data to constrain
roof surfaces, road grades and natural terrain.
Unknown/low-confidence areas remain explicitly uncertain. Inspection and
accuracy metrics retain the original source samples, not edited display values.
Semantic categories alone cannot recover hidden facades or exact metric heights.

Building records carry source-pixel outer polygons, courtyard holes, fitted
roof equations and an estimated foundation equation. The frontend triangulates
the polygons, splits faces at roof ridges and height-clamp boundaries, then
clips them to each selected tile rectangle. Roof pieces retain exact source UV
registration. Walls are created only at actual outer/courtyard boundaries,
never along an internal tile cut. Intersecting building parts can therefore
appear in multiple tile packets without duplicating their rendered surface.
Roofs/walls are batched by material, not one draw call per building.
Their indexed buffers share vertices only when position, source UV, native
height and face normal agree, preserving sharp ridges and walls. Each material
batch has a bounded 80,000 unique vertices and 80,000 triangles. Dense tiles
can use multiple batches without dropping buildings; the combined buffers
must still fit the selected tile allocation budget. Indices count toward
allocation accounting. Per-face building IDs and picking remain intact.

Roofs require at least 16 genuine semantic-interior samples; boundary-only
fragments are not promoted to solids. Complex supported footprints can use
bounded `footprint_parts` under one parent ID, with explicit `boundary_edges`
for real outer/courtyard walls. Coverage is the union of those parts minus
their holes, not a filled bounding box. Internal partitions never add walls.
An `interior-supported-grid` roof uses bounded source-supported height knots
instead of forcing every curved or compound roof into a single plane. The
row-major grid uses its declared TL-to-BR triangle diagonal in rendering and
picking. These remain fitted display heights, separate from raw predictions.

Lowering the height samples alone is insufficient: a coarse interpolated grid
can still cross a roof near its boundary. A source-pixel coverage texture masks
terrain fragments inside supported building footprints. The DDA ground picker
uses the same coverage, while building picking intersects the actual roof/wall
triangles. Courtyard holes retain their ground. Coverage is prepared atomically
with the mesh and included in allocation accounting.

Ground sampling and point inspection consider the actual replacement meshes.
Click results distinguish a rendered building-mesh height from the original
source-raster measurement. Both remain estimates when the input is estimated.

The building-only display factor defaults to 1x above each building's fitted
foundation, not around world zero. Terrain, canopy and original AGL stay
unchanged. Bounds, picking, ground-following roof hits and the display-height
palette follow the transformed geometry. The source prediction map and exports
do not use that factor.

The optional architectural-roof display, enabled by default, uses supported
plane, ridge or continuous multi-plane alternatives fitted to source-interior
observations. Near-planar grid cleanup remains bounded when no such alternative
is supplied. Existing plane/ridge roofs retain their shape. A fit that would
cross the foundation is not substituted. This is explicitly a visual
approximation, reversible in the UI, not a new height prediction or calibration.

The configured local OpenEarthMap U-Net uses its reviewed nine-class map and
RGB/255 preprocessing, rather than HSV rules posing as semantic detections.
The default structured surface uses robust planes or supported continuous
two-plane roofs. Fits use semantic-interior samples to avoid blurred wall
transitions and are constrained to the footprint's observed height range.
Source-fit residuals are exposed as diagnostics, not ground-truth accuracy.
Road smoothing stays inside its semantic corridor; broad hills and organic
canopy are not replaced with template objects. Uncertain labels and unsupported
roof shapes are left unchanged.

`semantic_config.json` pins the model identity, safe tensor checksum, explicit
class mapping, preprocessing and confidence threshold. Model execution is
local and explicitly enabled by the backend operator; there are no per-upload
model downloads. Derived rasters, original rasters and their revisions stay
distinct. The runtime cache permits concurrent cached tile fetches while
serializing expensive new reconstruction work.

## Shader and frame lifecycle

**Source prediction map (2D)** is independent of the 3D reconstruction. Every
manifest declares the original prediction revision/range and each tile's
`prediction_url`, even when its displayed ground/roof geometry is derived.
The data source is original AGL when available, not the terrain-fused DSM.
Sources without AGL retain their explicitly labelled original surface product.
The map uses a separate immutable source-height texture on a flat sheet, hides
object geometry and ignores footprint cutouts. It never samples the flattened
ground texture. Its texture-density LOD is independent of object height error.
Map picking sends the original pixel to source inspection. Switching back
restores the 3D camera and geometry without changing predicted values.

The source map has its own unlit palette and no tone mapping. Lighting, visual
relief, fitted roof heights and ground filtering cannot contaminate it.
**Display height** remains a separate 3D diagnostic of the rendered geometry.
A local ground plane is not a zero-valued model prediction: missing mesh
support still leaves the original heights available in the source map,
inspection, transects and exports.

The **Tree canopy** layer separates explicit tree-class evidence (green) from
height-supported, otherwise generic vegetation (amber). Amber is a canopy
candidate, not a confirmed tree. `canopy.png` stores independent linear
coverage channels, red for explicit evidence and green for uncertain
vegetation; these are not sRGB colours or numeric class IDs to interpolate.
The backend uses area-filtered overviews with the same gutters and source
coordinates as the optical image.

`crowns.json` supplies estimated centres only where local source-height peaks
support them. In the structured diagnostic, cross markers follow displayed terrain.
In separate canopy view they stay at the original canopy-top height, not the ground.
No stems or foliage are stacked on the old canopy heightfield. Each centre has one owning tile
at each LOD, and markers are visible only in canopy mode. The focus control
targets a real source-bound candidate, not a randomly placed tree.
Connected canopy and candidate counts are not verified individual-tree counts.

Tree assets, when advertised, publish atomically with their tile. Bitmaps,
textures, marker/index/attribute buffers and payloads count toward the existing cache budget;
eviction resets shared shader bindings and releases every owned resource.
Sources without tree-specific labels explicitly disable this layer. Source
inspection and building replacement remain independent and unchanged.

Height and color textures are bound as per-object data to shared
material variants. Optical, height, slope and wireframe modes use separate
cached variants, avoiding an all-modes-per-fragment shader. The vertex-stage
height is passed to the fragment stage as a varying: heatmap color follows
the actual rendered triangle, not a separately bilinear-resampled texture.
Height and slope use unlit materials with tone mapping disabled for both
terrain, building meshes and separate foliage, so lighting/exposure cannot change numeric colors.
Foliage uses custom source-colour attributes rather than `instanceColor`, which
would otherwise multiply the numeric palette.
Geometry shading and slope derive normals from the displaced triangles,
including their stitched boundary vertices. No cached gradient texture is
needed or left stale after an LOD seam changes.

The UI distinguishes **Source height** from **Display height**, including the
active range and whether the view is ground, separate canopy, structured heightfield, or original
source. Slope describes the displayed geometry, including relief scaling; it
is explicitly non-metric when horizontal scale is unknown. Changing visual
relief is a transform, not a rewrite of source values.

The application redraws for camera movement/damping, navigation, profiles,
resizing, layer changes and completed tile loads. A static settled scene does
not keep submitting GPU renders. DPR and quality are bounded. Shadows use
one optional light and are refreshed when shadow-relevant geometry changes.

GPU timing is sampled through supported timestamp queries. CPU submission time
is not GPU execution time. Idle time, display refresh caps and software
adapters must not be mistaken for the hardware's maximum rendering throughput.

## Picking

Three.js's ordinary raycaster cannot hit positions that exist only after GPU
displacement. This implementation instead intersects tile height bounds and
uses 2D grid DDA to visit crossed cells, testing the same two displaced
triangles per cell as the renderer. It is bounded by crossed grid cells, not
an arbitrary number of small steps along the entire camera ray.

The visual hit carries its LOD and is approximate with respect to full source
detail. Its source pixel is sent to FastAPI for the authoritative raster
sample. Missing native measurements remain unavailable; chart labels follow
the supplied units.

Foliage, stems and branches use indexed mesh geometry and ordinary raycasting.
Their hits identify the nearest original support observation and the estimated
crown/cluster/anatomy kind. Ground-following navigation deliberately ignores
canopy geometry, allowing movement beneath trees instead of climbing a false hill.

## Local regressions

```bash
cd frontend
npm test
npm run dev
# In another terminal:
npm run test:browser
```

`ENGINE_URL` selects another development-server URL, and `BACKENDS=webgpu` or
`BACKENDS=webgl` selects a targeted browser run. Browser cases exercise the
same generated scene on both backends, validate progressive LOD and bounds,
check idle rendering, and write ignored reports under `frontend/reports/`.
SwiftShader is a software adapter and is never reported as a physical GPU.

For an isolated trained-checkpoint backend, `tests/trained-upload.js` drives
the actual optical-only upload form and requires the returned model run and
checkpoint hash to match the selected transformer. It then loads the new
scene in both source and structured modes; it does not substitute an existing
demo height raster. `TEST_IMAGE` selects the source and `ENGINE_URL` selects
the isolated Vite frontend.

`tests/canopy-live.js` exercises the saved trained scene in separate canopy view
on both graphics backends. It checks unchanged ground/model provenance, bounded
and uniquely owned geometry, visible open space beneath foliage, source-height
inspection, picking, mode switching and direct-canvas captures. It uses `SCENE_ID`,
`ENGINE_URL`, `EXPECTED_MODEL_RUN` and `REPORT_DIR` and does not rerun inference.

`tests/live.js` also accepts `SCENE_ID`, `EXPECTED_MODEL_RUN`, and `REPORT_DIR`
so the normal WebGPU/WebGL2, picking, canopy, memory and telemetry cases can
exercise that newly inferred scene without overwriting earlier demo reports.
This is an integration check, not an accuracy or deployment approval. A joint
semantic head in a height checkpoint is not automatically activated as the
scene's segmentation provider.

`tests/ground-live.js` accepts the same scene/model/URL parameters and checks
the ground-first default, absent canopy assets, real ground picking, retained
source measurements, and explicit canopy opt-in on both rendering backends.
It captures the rendered canvas directly, avoiding headless compositor
timeouts after a demand-rendered scene becomes idle.

Set `EXPECTED_SEMANTIC_PROVIDER=joint` in the trained-upload, ground-live or
live harness to assert that the new head, not a stale separate model, produced
the scene masks. `CANVAS_CAPTURE=1` selects direct canvas capture in the
general live harness; normal page captures remain the default.
