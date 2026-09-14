import { Group, Mesh, Matrix4, Frustum, Box3, Vector3, Ray } from 'three/webgpu';
import { validateManifest, selectTiles, availableCover, tileBounds } from './spatial.js';
import { createTileGrid } from './grid.js';
import { TileStore } from './TileStore.js';
import { TerrainMaterials, heightTexture, colorTexture, canopyTexture } from './materials.js';
import { intersectPrediction, intersectTile, rayBoxInterval, tileHeightAt } from './picking.js';
import { buildObjects, estimateObjectBytes } from './objects.js';
import { BuildingMaterials, BuildingMeshes } from './BuildingMeshes.js';
import { createBuildingCoverage, coverageAt } from './buildingCoverage.js';
import { buildCrowns } from './TreeCrowns.js';
import { stitchTileEdges } from './seams.js';
import { CanopyMaterials, CanopyMeshes } from './CanopyMeshes.js';
import { CanopySurface, CanopySurfaceMaterials } from './CanopySurface.js';
import { createSourceMask } from './sourceMask.js';
import { fetchSceneAssetResponse, responseError } from '../../api.js';

export const QUALITY = {
  low: { maxTiles: 16, pixelError: 6, cacheBytes: 32 * 1048576 },
  balanced: { maxTiles: 32, pixelError: 3, cacheBytes: 64 * 1048576 },
  high: { maxTiles: 64, pixelError: 1.5, cacheBytes: 128 * 1048576 },
};

function bindStreamTile() {
  const tile = this.userData.tile;
  if (!tile) throw new Error('A released terrain render slot was drawn');
  this.material.userData.bind(tile);
}

async function fetchBytes(url, signal, maxBytes) {
  const response = await fetchSceneAssetResponse(url, signal);
  if (!response.ok) throw await responseError(response);
  if (!response.body) throw new Error(`Empty scene asset: ${url}`);
  if (Number(response.headers.get('content-length')) > maxBytes) throw new Error('Scene asset exceeds its size limit');
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > maxBytes) {
      await reader.cancel();
      throw new Error('Scene asset exceeds its size limit');
    }
    chunks.push(value);
  }
  signal.throwIfAborted();
  const buffer = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { buffer.set(chunk, offset); offset += chunk.length; }
  return { buffer: buffer.buffer, type: response.headers.get('content-type') ?? '' };
}

export class StreamingTerrain {
  constructor(scene, renderer, { onInvalidate = () => {}, onError = () => {} } = {}) {
    this.scene = scene;
    this.renderer = renderer;
    this.onInvalidate = onInvalidate;
    this.onError = onError;
    this.group = new Group();
    this.group.name = 'StreamedInputSurface';
    scene.add(this.group);
    this.grid = createTileGrid(64);
    this.flatGrid = createTileGrid(1);
    this.materials = null;
    this.buildingMaterials = null;
    this.canopyMaterials = null;
    this.canopySurfaceMaterials = null;
    this.store = null;
    this.manifest = null;
    this.nodes = new Map();
    this.quality = 'balanced';
    this.mode = 'optical';
    this.footprintsVisible = true;
    this.relief = 1;
    this.buildingHeightFactor = 1;
    this.crispBuildings = false;
    this.muteCanopyGround = true;
    this.ready = false;
    this.loading = false;
    this.dirty = true;
    this.generation = 0;
    this.cover = [];
    this.splits = new Set();
    this.objectRequests = new Map();
    this.objectsDownloaded = 0;
    this.projection = new Matrix4();
    this.frustum = new Frustum();
    this.box = new Box3();
    this.lastCameraMatrix = new Matrix4();
    this.lastProjection = new Matrix4();
    this.lastCameraPosition = new Vector3();
    this.lastViewport = 0;
    this.lastRelief = 1;
    this.sceneAbort = null;
    this.prefetch = new Map();
    this.prefetchUntil = 0;
    this.renderSlots = new Set();
    this.idleSlots = [];
    this.objectAdmissionVersion = 0;
    this.disposed = false;
    this.lodBudgetScale = 1;
    this.groundRay = new Ray(new Vector3(), new Vector3(0, -1, 0));
  }

  invalidate() {
    this.dirty = true;
    this.onInvalidate();
  }

  async load(sceneData) {
    if (this.disposed) throw new Error('Terrain renderer has been disposed');
    if (!sceneData || typeof sceneData.id !== 'string' || !sceneData.id) {
      throw new Error('A registered scene ID is required');
    }
    this.cancel();
    const generation = this.generation;
    this.sceneAbort = new AbortController();
    this.loading = true;
    const { signal } = this.sceneAbort;
    try {
      const view = sceneData.view ?? 'surface';
      if (!['surface', 'structured', 'terrain', 'canopy'].includes(view)) throw new Error('Unknown reconstruction view');
      const suffix = view === 'surface' ? '' : `?view=${view}`;
      const response = await fetchBytes(`/api/scenes/${encodeURIComponent(sceneData.id)}/stream${suffix}`, signal, 16 * 1048576);
      const manifest = JSON.parse(new TextDecoder().decode(response.buffer));
      const nodes = validateManifest(manifest);
      if (manifest.scene_id !== sceneData.id) throw new Error('The scene response does not match the requested input');
      if (view !== 'surface' && manifest.source.representation !== view) {
        throw new Error('The requested reconstruction view is unavailable; no other surface was substituted');
      }
      if (view !== 'surface' && !manifest.tiles.every((tile) => tile.ground_url && tile.meshes_url)) {
        throw new Error('The backend still supplies only a height surface, not replacement building meshes. The original view remains available.');
      }
      signal.throwIfAborted();
      if (generation !== this.generation) throw new DOMException('Scene changed', 'AbortError');
      this.manifest = manifest;
      this.nodes = nodes;
      if (this.mode === 'canopy' && manifest.source.reconstruction?.trees?.status !== 'available') this.mode = 'optical';
      if (!this.materials) this.materials = new TerrainMaterials(this.renderer, manifest);
      else this.materials.configure(manifest);
      this.materials.setCanopyGroundMuted(this.muteCanopyGround);
      if (!this.buildingMaterials) this.buildingMaterials = new BuildingMaterials(this.materials.dummyColor, manifest);
      else this.buildingMaterials.configure(manifest);
      this.buildingMaterials.setHeightFactor(this.buildingHeightFactor);
      this.buildingMaterials.crisp = this.crispBuildings;
      if (!this.canopyMaterials) this.canopyMaterials = new CanopyMaterials(manifest);
      else this.canopyMaterials.configure(manifest);
      if (!this.canopySurfaceMaterials) {
        this.canopySurfaceMaterials = new CanopySurfaceMaterials(manifest,
          this.materials.dummyHeight, this.materials.dummyColor, this.materials.dummyCoverage);
      } else this.canopySurfaceMaterials.configure(manifest);
      const quality = QUALITY[this.quality];
      const store = new TileStore({
        load: (node, tileSignal) => this.loadTile(node, manifest, tileSignal),
        dispose: (tile) => this.disposeTile(tile),
        onChange: () => this.invalidate(),
        onError: (error) => this.onError(error),
        budgetBytes: quality.cacheBytes,
        concurrency: 4,
      });
      this.store = store;
      const root = await store.request(nodes.get('0/0/0'), Number.MAX_SAFE_INTEGER);
      this.updateDisplayRange(root);
      signal.throwIfAborted();
      if (generation !== this.generation) throw new DOMException('Scene changed', 'AbortError');
      root.mesh.visible = true;
      if (root.buildings) root.buildings.group.visible = this.mode !== 'prediction';
      if (root.crowns) root.crowns.group.visible = this.mode === 'canopy';
      if (root.canopies) root.canopies.group.visible = this.mode !== 'prediction';
      if (root.canopySurface) root.canopySurface.mesh.visible = this.mode !== 'prediction';
      this.cover = ['0/0/0'];
      this.ready = true;
      this.loading = false;
      this.invalidate();
      return manifest;
    } catch (error) {
      if (generation === this.generation) this.loading = false;
      throw error;
    }
  }

  async loadTile(node, manifest, signal) {
    const size = manifest.height_samples;
    let bitmap, height, color, buildings, coverage, canopyBitmap, canopy, crowns, canopies, prediction, foliageBitmap, foliageColor;
    let canopySupport, canopySurface;
    try {
      const architectural = Boolean(node.ground_url && node.meshes_url);
      const heightUrl = architectural ? node.ground_url : node.height_url;
      const [h, rgb, packet, treeImage, crownPacket, foliagePacket, predictionPacket, foliageImage, canopyHeights, supportPacket, canopyBase, canopyShell] = await Promise.all([
        fetchBytes(heightUrl, signal, size * size * 4),
        fetchBytes(node.color_url, signal, 2 * 1048576),
        architectural ? fetchBytes(node.meshes_url, signal, 2 * 1048576) : null,
        node.canopy_url ? fetchBytes(node.canopy_url, signal, 1048576) : null,
        node.crowns_url ? fetchBytes(node.crowns_url, signal, 2 * 1048576) : null,
        node.foliage_url ? fetchBytes(node.foliage_url, signal, 4 * 1048576) : null,
        node.prediction_url && node.prediction_url !== heightUrl ? fetchBytes(node.prediction_url, signal, size * size * 4) : null,
        node.canopy_color_url && !manifest.source.reconstruction?.trees?.geometry_parameters?.upper_surface
          ? fetchBytes(node.canopy_color_url, signal, 1048576) : null,
        node.canopy_height_url ? fetchBytes(node.canopy_height_url, signal, size * size * 4) : null,
        node.canopy_support_url ? fetchBytes(node.canopy_support_url, signal, 4220000) : null,
        node.canopy_base_url ? fetchBytes(node.canopy_base_url, signal, size * size * 4) : null,
        node.canopy_shell_url ? fetchBytes(node.canopy_shell_url, signal, 4 * 1048576) : null,
      ]);
      if (h.buffer.byteLength !== size * size * 4) throw new Error(`Truncated height tile: ${node.id}`);
      const heights = new Float32Array(h.buffer);
      if (!heights.every(Number.isFinite)) throw new Error(`Non-finite height samples in ${node.id}`);
      const renderHeights = heights.slice();
      let sourceHeights = null;
      if (manifest.prediction) {
        if (predictionPacket && predictionPacket.buffer.byteLength !== size * size * 4) {
          throw new Error(`Truncated original prediction tile: ${node.id}`);
        }
        sourceHeights = predictionPacket ? new Float32Array(predictionPacket.buffer) : heights;
        if (!sourceHeights.every(Number.isFinite)) throw new Error(`Non-finite original prediction in ${node.id}`);
        prediction = heightTexture(sourceHeights, size);
      }
      bitmap = await createImageBitmap(new Blob([rgb.buffer], { type: rgb.type || 'image/jpeg' }), { colorSpaceConversion: 'none' });
      signal.throwIfAborted();
      if (bitmap.width < 4 || bitmap.height < 4 || bitmap.width > 258 || bitmap.height > 258) {
        throw new Error(`Invalid color overview dimensions: ${node.id}`);
      }
      height = heightTexture(renderHeights, size);
      color = colorTexture(bitmap);
      if (foliageImage) {
        foliageBitmap = await createImageBitmap(new Blob([foliageImage.buffer], { type: 'image/jpeg' }),
          { colorSpaceConversion: 'none' });
        signal.throwIfAborted();
        if (foliageBitmap.width < 4 || foliageBitmap.height < 4 || foliageBitmap.width > 258 || foliageBitmap.height > 258) {
          throw new Error(`Invalid canopy optical dimensions: ${node.id}`);
        }
        foliageColor = colorTexture(foliageBitmap);
      }
      if (treeImage) {
        canopyBitmap = await createImageBitmap(new Blob([treeImage.buffer], { type: 'image/png' }),
          { colorSpaceConversion: 'none' });
        signal.throwIfAborted();
        if (canopyBitmap.width !== bitmap.width || canopyBitmap.height !== bitmap.height) {
          throw new Error(`Tree evidence does not align with its image tile: ${node.id}`);
        }
        canopy = canopyTexture(canopyBitmap);
      }
      signal.throwIfAborted();
      const [u0, v0, u1, v1] = node.bounds;
      const width = (u1 - u0) * manifest.world.width;
      const depth = (v1 - v0) * manifest.world.depth;
      const tile = {
        node, heights, renderHeights, bitmap, heightTexture: height, colorTexture: color,
        sourceHeights, predictionTexture: prediction,
        foliageBitmap, foliageColorTexture: foliageColor,
        canopySupport: null, canopySurface: null,
        renderMinHeight: node.min_height, renderMaxHeight: node.max_height, stitchedVertices: 0, maxStitchChange: 0,
        canopyBitmap, canopyTexture: canopy,
        width, depth, objects: null, objectFailed: false, deferredVersion: -1,
        downloadBytes: h.buffer.byteLength + rgb.buffer.byteLength + (packet?.buffer.byteLength ?? 0) +
          (treeImage?.buffer.byteLength ?? 0) + (crownPacket?.buffer.byteLength ?? 0) + (foliagePacket?.buffer.byteLength ?? 0) +
          (predictionPacket?.buffer.byteLength ?? 0) + (foliageImage?.buffer.byteLength ?? 0) +
          (canopyHeights?.buffer.byteLength ?? 0) + (supportPacket?.buffer.byteLength ?? 0) +
          (canopyBase?.buffer.byteLength ?? 0) + (canopyShell?.buffer.byteLength ?? 0),
        bytes: heights.byteLength * 3 + (sourceHeights ? sourceHeights.byteLength * (sourceHeights === heights ? 1 : 2) : 0) +
          Math.ceil(bitmap.width * bitmap.height * 4 * (1 + 4 / 3)) +
          (foliageBitmap ? Math.ceil(foliageBitmap.width * foliageBitmap.height * 4 * (1 + 4 / 3)) : 0) +
          (canopyBitmap ? canopyBitmap.width * canopyBitmap.height * 8 : 0),
      };
      if (supportPacket && canopyHeights) {
        canopySupport = createSourceMask(supportPacket.buffer, manifest.source, node);
        tile.canopySupport = canopySupport;
        const upper = new Float32Array(canopyHeights.buffer);
        const shell = canopyShell ? JSON.parse(new TextDecoder().decode(canopyShell.buffer)) : null;
        if (upper.length !== size * size || !upper.every(Number.isFinite)) throw new Error('Invalid canopy surface heights');
        if (shell || canopySupport.data.some((value) => value > 0)) {
          canopySurface = new CanopySurface(upper, tile, manifest,
            this.grid, this.canopySurfaceMaterials, this.mode === 'prediction' ? 'optical' : this.mode,
            canopyBase ? new Float32Array(canopyBase.buffer) : null,
            shell);
          tile.canopySurface = canopySurface;
        }
        tile.bytes += canopySupport.bytes + (canopySurface?.bytes ?? 0);
      }
      if (packet) {
        const payload = JSON.parse(new TextDecoder().decode(packet.buffer));
        if (payload.scene_id !== manifest.scene_id || payload.revision !== manifest.revision || payload.tile_id !== node.id) {
          throw new Error('Building geometry does not match its source tile');
        }
        buildings = new BuildingMeshes(payload, manifest, tile, this.buildingMaterials,
          this.mode === 'prediction' ? 'optical' : this.mode, QUALITY[this.quality].cacheBytes - tile.bytes);
        tile.buildings = buildings;
        coverage = payload.objects.length ? createBuildingCoverage(payload, manifest, node) : null;
        tile.coverage = coverage;
        tile.bytes += buildings.bytes + (coverage?.bytes ?? 0);
      }
      if (crownPacket) {
        crowns = buildCrowns(JSON.parse(new TextDecoder().decode(crownPacket.buffer)), manifest, tile);
        tile.crowns = crowns;
        tile.bytes += crowns.bytes + crownPacket.buffer.byteLength;
      }
      if (foliagePacket) {
        canopies = new CanopyMeshes(JSON.parse(new TextDecoder().decode(foliagePacket.buffer)),
          manifest, node, this.canopyMaterials, this.mode === 'prediction' ? 'optical' : this.mode, tile);
        tile.canopies = canopies;
        tile.bytes += canopies.bytes;
      }
      if (tile.bytes > QUALITY[this.quality].cacheBytes) throw new Error('Scene tile exceeds the selected memory budget');
      tile.baseBytes = tile.bytes;
      const slot = this.idleSlots.pop() ?? { mesh: new Mesh(this.grid, null), materials: new Map() };
      this.renderSlots.add(slot);
      tile.renderSlot = slot;
      const mesh = slot.mesh;
      mesh.geometry = this.tileGeometry(tile);
      mesh.material = this.slotMaterial(slot, this.mode);
      mesh.userData.tile = tile;
      mesh.name = `TerrainTile:${node.id}`;
      mesh.position.set(((u0 + u1) / 2 - 0.5) * manifest.world.width, 0,
        ((v0 + v1) / 2 - 0.5) * manifest.world.depth);
      mesh.scale.set(width, 1, depth);
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
      // Bounds are evaluated against displaced height ranges by the quadtree,
      // rather than Three.js's flat CPU grid bounding sphere.
      mesh.frustumCulled = false;
      mesh.receiveShadow = true;
      mesh.visible = false;
      mesh.onBeforeRender = bindStreamTile;
      tile.mesh = mesh;
      this.group.add(mesh);
      if (buildings) this.group.add(buildings.group);
      if (crowns) this.group.add(crowns.group);
      if (canopies) this.group.add(canopies.group);
      if (canopySurface) this.group.add(canopySurface.mesh);
      return tile;
    } catch (error) {
      height?.dispose();
      prediction?.dispose();
      color?.dispose();
      foliageColor?.dispose();
      foliageBitmap?.close();
      bitmap?.close();
      buildings?.dispose();
      coverage?.texture.dispose();
      canopy?.dispose();
      canopyBitmap?.close();
      crowns?.dispose();
      canopies?.dispose();
      canopySurface?.dispose();
      canopySupport?.texture.dispose();
      throw error;
    }
  }

  slotMaterial(slot, mode) {
    if (!slot.materials.has(mode)) slot.materials.set(mode, this.materials.lease(mode));
    return slot.materials.get(mode);
  }

  tileGeometry(tile) {
    return this.mode === 'prediction' || tile.renderHeights.every((value) => value === tile.renderHeights[0])
      ? this.flatGrid : this.grid;
  }

  disposeTile(tile) {
    this.objectRequests.get(tile.node.id)?.abort();
    tile.mesh.removeFromParent();
    tile.mesh.visible = false;
    tile.mesh.userData.tile = null;
    this.materials.release(tile);
    this.buildingMaterials?.release(tile);
    this.canopyMaterials?.release(tile);
    this.canopySurfaceMaterials?.release(tile);
    tile.objects?.dispose();
    tile.buildings?.dispose();
    tile.crowns?.dispose();
    tile.canopies?.dispose();
    tile.canopySurface?.dispose();
    tile.canopySupport?.texture.dispose();
    tile.coverage?.texture.dispose();
    tile.heightTexture.dispose();
    tile.predictionTexture?.dispose();
    tile.colorTexture.dispose();
    tile.foliageColorTexture?.dispose();
    tile.foliageBitmap?.close();
    tile.canopyTexture?.dispose();
    tile.canopyBitmap?.close();
    tile.bitmap.close();
    // Reuse bounded render slots so Three's material/geometry disposal
    // listeners cannot retain an ever-growing collection of evicted meshes.
    if (!this.disposed && this.idleSlots.length < 64) this.idleSlots.push(tile.renderSlot);
    else {
      for (const material of tile.renderSlot.materials.values()) material.dispose();
      this.renderSlots.delete(tile.renderSlot);
    }
    tile.mesh = null;
    tile.renderSlot = null;
    tile.objects = null;
    tile.buildings = null;
    tile.coverage = null;
    tile.crowns = null;
    tile.canopies = null;
    tile.canopySurface = null;
    tile.canopySupport = null;
    tile.canopyTexture = null;
    tile.canopyBitmap = null;
    tile.sourceHeights = null;
    tile.predictionTexture = null;
    tile.foliageColorTexture = null;
    tile.foliageBitmap = null;
  }

  stitchCover(cover) {
    const tiles = cover.map((id) => this.store.get(id));
    const prepared = stitchTileEdges(tiles, this.manifest);
    const canopyTiles = tiles.map((tile) => tile.canopySurface).filter(Boolean);
    const canopyEdges = stitchTileEdges(canopyTiles, this.manifest);
    const lowerEdges = stitchTileEdges(canopyTiles.map((surface) => ({ node: surface.node, heights: surface.lowerHeights })), this.manifest);
    for (const surface of canopyTiles) {
      const stitched = canopyEdges.get(surface.node.id);
      const lower = lowerEdges.get(surface.node.id);
      surface.renderMinHeight = stitched.min;
      surface.renderMaxHeight = stitched.max;
      if (stitched.heights.some((height, i) => height !== surface.renderHeights[i]) ||
          lower.heights.some((height, i) => height !== surface.renderLowerHeights[i])) {
        surface.renderHeights.set(stitched.heights);
        surface.renderLowerHeights.set(lower.heights);
        surface.heightTexture.needsUpdate = true;
        surface.updateNormals();
      }
    }
    for (const tile of tiles) {
      const stitched = prepared.get(tile.node.id);
      const changed = stitched.heights.some((value, index) => value !== tile.renderHeights[index]);
      tile.renderMinHeight = stitched.min;
      tile.renderMaxHeight = stitched.max;
      tile.stitchedVertices = stitched.modified;
      tile.maxStitchChange = stitched.maxChange;
      if (changed) {
        tile.renderHeights.set(stitched.heights);
        tile.heightTexture.needsUpdate = true;
        tile.mesh.geometry = this.tileGeometry(tile);
        tile.crowns?.updateHeights();
        this.releaseObjects(tile);
      }
    }
  }

  update(camera, viewportHeight) {
    if (!this.ready) return false;
    camera.updateMatrixWorld();
    const pixels = viewportHeight * this.renderer.getPixelRatio();
    if (!this.dirty && this.lastCameraMatrix.equals(camera.matrixWorld) &&
        this.lastProjection.equals(camera.projectionMatrix) && this.lastViewport === pixels) return false;
    this.dirty = false;
    this.projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projection, camera.coordinateSystem);
    const quality = QUALITY[this.quality];
    const maxTiles = Math.max(1, Math.min(Math.floor(quality.maxTiles * this.lodBudgetScale),
      Math.floor(quality.cacheBytes / (0.75 * 1048576)) - 4));
    const result = selectTiles(this.nodes, {
      world: this.manifest.world, source: this.manifest.source, position: camera.position,
      projectionScale: pixels / (2 * Math.tan(camera.fov * Math.PI / 360)),
      isVisible: (node) => {
        const bounds = tileBounds(node, this.manifest.world, this.relief,
          this.mode === 'prediction' ? null : this.manifest.source);
        // A seam can follow a coarser neighbour outside this tile's own height
        // range. The scene envelope makes frustum rejection conservative.
        const world = this.manifest.world, range = this.manifest.display_height_range ?? this.manifest.height_range;
        this.box.min.set(bounds.minX, this.mode === 'prediction' ? -0.05 :
          (range[0] - world.height_offset) * world.height_scale * this.relief - 0.05, bounds.minZ);
        this.box.max.set(bounds.maxX, this.mode === 'prediction' ? 0.05 :
          (range[1] - world.height_offset) * world.height_scale * this.relief + 0.05, bounds.maxZ);
        return this.frustum.intersectsBox(this.box);
      },
      maxTiles, pixelError: quality.pixelError, previousSplits: this.splits, relief: this.relief,
      prediction: this.mode === 'prediction',
    });
    this.splits = result.splits;
    const motionX = camera.position.x - this.lastCameraPosition.x;
    const motionZ = camera.position.z - this.lastCameraPosition.z;
    const movement = Math.hypot(motionX, motionZ);
    if (movement > 0.01 && movement < this.manifest.world.width * 0.25) {
      this.prefetch.clear();
      const dx = Math.abs(motionX) >= Math.abs(motionZ) ? Math.sign(motionX) : 0;
      const dy = dx ? 0 : Math.sign(motionZ);
      for (const node of result.selected.values()) {
        const id = `${node.z}/${node.x + dx}/${node.y + dy}`;
        if (this.nodes.has(id) && !result.priorities.has(id)) this.prefetch.set(id, 1);
        if (this.prefetch.size >= 4) break;
      }
      this.prefetchUntil = performance.now() + 500;
    }
    const cover = availableCover(this.nodes, result.selected, (id) => this.store.has(id));
    const pinned = new Set(['0/0/0', ...cover]);
    // Keep completed siblings while their parent is displayed and remaining
    // siblings are in flight; otherwise a tight cache could prevent refinement.
    for (const id of result.priorities.keys()) if (this.store.has(id)) pinned.add(id);
    const requests = new Map(result.priorities);
    if (performance.now() < this.prefetchUntil) {
      for (const [id, priority] of this.prefetch) requests.set(id, Math.max(priority, requests.get(id) ?? 0));
    }
    this.store.want(this.nodes, requests, pinned);
    const wanted = new Set(cover);
    const coverChanged = this.cover.join('|') !== cover.join('|');
    if (coverChanged) this.stitchCover(cover);
    let changed = coverChanged || this.lastRelief !== this.relief;
    if (changed) this.objectAdmissionVersion += 1;
    for (const [id, entry] of this.store.cache) {
      const tile = entry.resource;
      const visible = wanted.has(id);
      if (tile.mesh.visible !== visible) changed = true;
      tile.mesh.visible = visible;
      tile.mesh.geometry = this.tileGeometry(tile);
      tile.mesh.material = this.slotMaterial(tile.renderSlot, this.mode);
      if (tile.buildings) {
        tile.buildings.group.visible = visible && this.mode !== 'prediction';
        if (this.mode !== 'prediction') tile.buildings.setMode(this.mode);
      }
      if (tile.objects) tile.objects.group.visible = visible && this.footprintsVisible && this.mode !== 'prediction';
      if (tile.crowns) tile.crowns.group.visible = visible && this.mode === 'canopy';
      if (tile.canopies) {
        tile.canopies.group.visible = visible && this.mode !== 'prediction';
        if (this.mode !== 'prediction') tile.canopies.setMode(this.mode);
      }
      if (tile.canopySurface) {
        tile.canopySurface.mesh.visible = visible && this.mode !== 'prediction';
        if (this.mode !== 'prediction') tile.canopySurface.setMode(this.mode);
      }
    }
    this.cover = cover;
    if (changed && this.renderer.shadowMap.enabled) this.renderer.shadowMap.needsUpdate = true;
    this.group.scale.y = this.relief;
    this.lastRelief = this.relief;
    this.enforceObjectBudget(wanted);
    this.store.trim(pinned);
    if (this.store.budgetPressure && maxTiles > 1) {
      this.lodBudgetScale *= 0.5;
      this.invalidate();
    }
    this.updateObjects(wanted);
    this.lastCameraMatrix.copy(camera.matrixWorld);
    this.lastProjection.copy(camera.projectionMatrix);
    this.lastViewport = pixels;
    this.lastCameraPosition.copy(camera.position);
    return changed;
  }

  updateObjects(visible) {
    for (const [id, controller] of this.objectRequests) {
      if (!this.footprintsVisible || this.mode === 'prediction' || !visible.has(id)) controller.abort();
    }
    if (!this.footprintsVisible || this.mode === 'prediction') return;
    for (const id of visible) {
      if (this.objectRequests.size >= 2) break;
      const tile = this.store.get(id);
      if (tile.node.z < Math.max(0, this.manifest.max_level - 1) || tile.objects ||
          tile.objectFailed || tile.deferredVersion === this.objectAdmissionVersion || this.objectRequests.has(id)) continue;
      const controller = new AbortController();
      this.objectRequests.set(id, controller);
      this.loadObjects(tile, controller);
    }
  }

  objectBytes() {
    let bytes = 0;
    for (const entry of this.store.cache.values()) bytes += entry.resource.bytes - entry.resource.baseBytes;
    return bytes;
  }

  objectAllowance() {
    const budget = QUALITY[this.quality].cacheBytes;
    const inFlightReserve = this.store.pending.size * 0.75 * 1048576;
    return Math.max(0, Math.min(budget * 0.25 - this.objectBytes(), budget - this.store.bytes - inFlightReserve));
  }

  releaseObjects(tile) {
    if (!tile.objects) return;
    tile.objects.dispose();
    tile.objects = null;
    tile.deferredVersion = this.objectAdmissionVersion;
    this.store.updateSize(tile.node.id, tile.baseBytes);
    this.renderer.shadowMap.needsUpdate = true;
  }

  enforceObjectBudget(visible) {
    for (const [id, entry] of this.store.cache) {
      if (!this.footprintsVisible || !visible.has(id)) this.releaseObjects(entry.resource);
    }
    const candidates = [...this.store.cache.values()].filter((entry) => entry.resource.objects)
      .sort((a, b) => (b.resource.bytes - b.resource.baseBytes) - (a.resource.bytes - a.resource.baseBytes));
    while (candidates.length && (this.objectBytes() > QUALITY[this.quality].cacheBytes * 0.25 ||
        this.store.bytes > this.store.budgetBytes)) {
      this.releaseObjects(candidates.shift().resource);
    }
  }

  async loadObjects(tile, controller) {
    const generation = this.generation;
    const store = this.store;
    try {
      const { buffer } = await fetchBytes(tile.node.objects_url, controller.signal, 2 * 1048576);
      const payload = JSON.parse(new TextDecoder().decode(buffer));
      controller.signal.throwIfAborted();
      if (generation !== this.generation || !store.has(tile.node.id)) return;
      this.objectsDownloaded += buffer.byteLength;
      const allowance = this.objectAllowance();
      if (estimateObjectBytes(payload, this.manifest) + buffer.byteLength > allowance) {
        tile.deferredVersion = this.objectAdmissionVersion;
        return;
      }
      const objects = buildObjects(payload, this.manifest, this.materials.objectMaterial,
        (x, z) => {
          const height = this.heightAt(x, z);
          return height === null ? null : height / this.relief;
        });
      if (objects.bytes + buffer.byteLength > allowance) {
        objects.dispose();
        tile.deferredVersion = this.objectAdmissionVersion;
        return;
      }
      tile.objects = objects;
      objects.group.visible = this.footprintsVisible && this.cover.includes(tile.node.id);
      this.group.add(objects.group);
      store.updateSize(tile.node.id, tile.bytes + objects.bytes + buffer.byteLength);
      this.renderer.shadowMap.needsUpdate = true;
    } catch (error) {
      if (error.name !== 'AbortError' && generation === this.generation) {
        tile.objectFailed = true;
        this.onError(error);
      }
    } finally {
      if (this.objectRequests.get(tile.node.id) === controller) this.objectRequests.delete(tile.node.id);
      if (generation === this.generation) this.invalidate();
    }
  }

  setMode(mode) {
    if (!['optical', 'shaded', 'heatmap', 'slope', 'wireframe', 'canopy', 'prediction'].includes(mode)) throw new Error(`Unknown surface layer: ${mode}`);
    if (mode === 'prediction' && this.manifest && !this.manifest.prediction) {
      throw new Error('The backend does not provide an independent original prediction map');
    }
    if (mode === 'canopy' && this.manifest && this.manifest.source.reconstruction?.trees?.status !== 'available') {
      throw new Error('This source does not provide separate tree evidence. Generic vegetation is not a tree mask.');
    }
    this.mode = mode;
    if (this.store) {
      for (const entry of this.store.cache.values()) {
        entry.resource.mesh.material = this.slotMaterial(entry.resource.renderSlot, mode);
        entry.resource.mesh.geometry = this.tileGeometry(entry.resource);
        if (entry.resource.buildings) {
          entry.resource.buildings.group.visible = mode !== 'prediction' && this.cover.includes(entry.resource.node.id);
          if (mode !== 'prediction') entry.resource.buildings.setMode(mode);
        }
        if (entry.resource.canopies) {
          entry.resource.canopies.group.visible = mode !== 'prediction' && this.cover.includes(entry.resource.node.id);
          if (mode !== 'prediction') entry.resource.canopies.setMode(mode);
        }
        if (entry.resource.canopySurface) {
          entry.resource.canopySurface.mesh.visible = mode !== 'prediction' && this.cover.includes(entry.resource.node.id);
          if (mode !== 'prediction') entry.resource.canopySurface.setMode(mode);
        }
        if (entry.resource.crowns) entry.resource.crowns.group.visible = mode === 'canopy' && this.cover.includes(entry.resource.node.id);
      }
    }
    this.invalidate();
  }

  setQuality(name) {
    if (!QUALITY[name]) throw new Error(`Unknown terrain quality: ${name}`);
    this.quality = name;
    this.lodBudgetScale = 1;
    this.objectAdmissionVersion += 1;
    if (this.store) this.store.budgetBytes = QUALITY[name].cacheBytes;
    this.invalidate();
  }

  setRelief(value) {
    if (!Number.isFinite(value) || value < 0.1 || value > 10) throw new Error('Vertical relief must be between 0.1 and 10');
    this.relief = value;
    this.group.scale.y = value;
    this.renderer.shadowMap.needsUpdate = true;
    this.invalidate();
  }

  setCanopyGroundMuted(value) {
    this.muteCanopyGround = Boolean(value);
    this.materials?.setCanopyGroundMuted(this.muteCanopyGround);
    this.invalidate();
  }

  updateDisplayRange(root = this.store?.get('0/0/0')) {
    if (!this.manifest) return;
    const [low, high] = this.manifest.height_range;
    this.manifest.display_height_range = [
      Math.min(low, root?.buildings?.minHeight ?? Infinity),
      Math.max(high, root?.buildings?.maxHeight ?? -Infinity),
    ];
    this.materials?.configure(this.manifest);
    this.buildingMaterials?.configure(this.manifest);
    this.canopyMaterials?.configure(this.manifest);
    this.canopySurfaceMaterials?.configure(this.manifest);
  }

  setBuildingDisplay(heightFactor, crisp = this.crispBuildings) {
    if (!Number.isFinite(heightFactor) || heightFactor < .5 || heightFactor > 3) {
      throw new Error('Building height factor must be between 0.5 and 3');
    }
    this.buildingHeightFactor = heightFactor;
    this.crispBuildings = Boolean(crisp);
    if (this.buildingMaterials) {
      this.buildingMaterials.setHeightFactor(heightFactor);
      this.buildingMaterials.crisp = this.crispBuildings;
    }
    for (const entry of this.store?.cache.values() ?? []) {
      entry.resource.buildings?.setHeightFactor(heightFactor);
      entry.resource.buildings?.setMode(this.mode === 'prediction' ? 'optical' : this.mode);
      this.releaseObjects(entry.resource);
    }
    this.updateDisplayRange();
    this.renderer.shadowMap.needsUpdate = true;
    this.invalidate();
  }

  setFootprints(visible) {
    this.footprintsVisible = Boolean(visible);
    this.objectAdmissionVersion += 1;
    this.renderer.shadowMap.needsUpdate = true;
    this.invalidate();
  }

  bounds() {
    if (!this.manifest) return { width: 100, depth: 100, minY: 0, maxY: 0 };
    const { world } = this.manifest;
    const [min, max] = this.manifest.display_height_range ?? this.manifest.height_range;
    if (this.mode === 'prediction') return { width: world.width, depth: world.depth, minY: 0, maxY: 0 };
    return {
      width: world.width, depth: world.depth,
      minY: (min - world.height_offset) * world.height_scale * this.relief,
      maxY: (max - world.height_offset) * world.height_scale * this.relief,
    };
  }

  heightAt(x, z) {
    if (!this.ready) return null;
    const { world } = this.manifest;
    const u = x / world.width + 0.5, v = z / world.depth + 0.5;
    const tiles = this.cover.map((id) => this.store.get(id)).filter(Boolean).sort((a, b) => b.node.z - a.node.z);
    const root = this.store.get('0/0/0');
    if (root) tiles.push(root);
    let surface = null;
    for (const tile of tiles) {
      const value = tileHeightAt(tile, this.manifest, u, v);
      if (value !== null) {
        surface = (value - world.height_offset) * world.height_scale * this.relief;
        break;
      }
    }
    if (surface === null) return null;
    this.groundRay.origin.set(x, this.bounds().maxY + 1, z);
    for (const id of this.cover) {
      const tile = this.store.get(id);
      const [u0, v0, u1, v1] = tile.node.bounds;
      if (u < u0 || u > u1 || v < v0 || v > v1) continue;
      const hit = tile.buildings?.pick(this.groundRay, this.relief);
      if (hit) surface = Math.max(surface, hit.point.y);
    }
    return surface;
  }

  pick(ray) {
    if (!this.ready) return null;
    if (this.mode === 'prediction') {
      for (const id of this.cover) {
        const hit = intersectPrediction(ray, this.store.get(id), this.manifest);
        if (hit) return hit;
      }
      return null;
    }
    const candidates = this.cover.map((id) => this.store.get(id)).filter(Boolean).map((tile) => ({
      tile, interval: rayBoxInterval(ray, tileBounds({
        ...tile.node, min_height: Math.min(tile.renderMinHeight, tile.buildings?.minHeight ?? Infinity),
        max_height: Math.max(tile.renderMaxHeight, tile.buildings?.maxHeight ?? -Infinity),
      }, this.manifest.world, this.relief, this.manifest.source)),
    })).filter((item) => item.interval).sort((a, b) => a.interval[0] - b.interval[0]);
    let nearest = null;
    const nearer = (hit) => hit && (!nearest ||
      (nearest.transparent === true && hit.transparent !== true) ||
      (Boolean(nearest.transparent) === Boolean(hit.transparent) && hit.distance < nearest.distance));
    for (const { tile, interval } of candidates) {
      if (nearest && !nearest.transparent && interval[0] > nearest.distance) break;
      const building = tile.buildings?.pick(ray, this.relief);
      if (nearer(building)) nearest = building;
      const canopy = tile.canopies?.pick(ray, this.relief);
      if (nearer(canopy)) nearest = canopy;
      const canopySurface = tile.canopySurface?.pick(ray, this.relief);
      if (nearer(canopySurface)) nearest = canopySurface;
      const hit = intersectTile(ray, tile, this.manifest, this.relief,
        tile.coverage ? (point) => !coverageAt(tile.coverage, this.manifest, point.x, point.z) : null);
      if (hit && ['terrain', 'canopy'].includes(this.manifest.source.representation)) hit.representation = 'terrain-ground';
      if (nearer(hit)) nearest = hit;
    }
    return nearest;
  }

  buildingBounds() {
    if (!this.ready) return [];
    const bounds = new Map();
    for (const id of this.cover) {
      for (const [buildingId, box] of this.store.get(id)?.buildings?.boundsById ?? []) {
        if (!bounds.has(buildingId)) bounds.set(buildingId, box.clone());
        else bounds.get(buildingId).union(box);
      }
    }
    return [...bounds].map(([id, box]) => ({
      id, minX: box.min.x, maxX: box.max.x, minZ: box.min.z, maxZ: box.max.z,
      minY: box.min.y * this.relief, maxY: box.max.y * this.relief,
    }));
  }

  crownCandidates() {
    if (!this.ready) return [];
    return this.cover.flatMap((id) => (this.store.get(id)?.crowns?.candidates ?? [])
      .map((crown) => {
        const bounds = this.store.get(id)?.canopies?.boundsById.get(crown.id);
        return { ...crown, source_pixel: [...crown.source_pixel], y: crown.y * this.relief,
          ...(bounds ? { bounds: { minX: bounds.min.x, maxX: bounds.max.x, minZ: bounds.min.z, maxZ: bounds.max.z,
            minY: bounds.min.y * this.relief, maxY: bounds.max.y * this.relief } } : {}) };
      }));
  }

  stats() {
    const levels = this.cover.map((id) => this.nodes.get(id).z);
    let footprintObjects = 0;
    let surfaceTriangles = 0;
    let deferredObjectTiles = 0;
    let buildingTriangles = 0, buildingMeshParts = 0, crownCandidates = 0;
    let stitchedVertices = 0, maxStitchChange = 0;
    let foliageSamples = 0, estimatedStems = 0, foliageTriangles = 0;
    let crownMeshes = 0, estimatedBranches = 0, unresolvedCanopyPatches = 0;
    let canopySurfaceTriangles = 0;
    const buildingIds = new Set();
    for (const id of this.cover) {
      const tile = this.store?.get(id);
      surfaceTriangles += tile?.mesh.geometry.userData.surfaceTriangles ?? 0;
      if (this.footprintsVisible) footprintObjects += tile?.objects?.objects ?? 0;
      if (this.footprintsVisible && tile?.deferredVersion === this.objectAdmissionVersion) deferredObjectTiles += 1;
      if (tile?.buildings && this.mode !== 'prediction') {
        buildingTriangles += tile.buildings.triangles;
        buildingMeshParts += tile.buildings.meshes.length;
        for (const id of tile.buildings.ids) buildingIds.add(id);
      }
      crownCandidates += tile?.crowns?.candidates.length ?? 0;
      stitchedVertices += tile?.stitchedVertices ?? 0;
      maxStitchChange = Math.max(maxStitchChange, tile?.maxStitchChange ?? 0);
      if (this.mode !== 'prediction') {
        foliageSamples += tile?.canopies?.samples ?? 0;
        estimatedStems += tile?.canopies?.stems ?? 0;
        foliageTriangles += tile?.canopies?.visibleTriangles ?? 0;
        crownMeshes += tile?.canopies?.crowns ?? 0;
        estimatedBranches += tile?.canopies?.branches ?? 0;
        unresolvedCanopyPatches += tile?.canopies?.unresolvedPatches ?? 0;
        canopySurfaceTriangles += tile?.canopySurface?.triangles ?? 0;
      }
    }
    return {
      ...this.store?.stats(),
      visibleTiles: this.cover.length,
      minLevel: levels.length ? Math.min(...levels) : 0,
      maxLevel: levels.length ? Math.max(...levels) : 0,
      maxVisibleTiles: QUALITY[this.quality].maxTiles,
      surfaceTriangles,
      buildingTriangles, buildingMeshParts, meshedBuildings: buildingIds.size,
      crownCandidates, visibleCrownCandidates: this.mode === 'canopy' ? crownCandidates : 0,
      terrainRepresentation: this.manifest?.tiles[0]?.ground_url ? 'ground-with-building-meshes' : 'height-surface',
      canopyReliefVisible: this.manifest?.source.representation === 'structured',
      canopyGeometryVisible: this.manifest?.source.representation === 'canopy',
      foliageSamples, estimatedStems, foliageTriangles: foliageTriangles + canopySurfaceTriangles, canopySurfaceTriangles,
      crownMeshes, estimatedBranches, unresolvedCanopyPatches,
      sharedGeometryBytes: (this.grid.userData.bytes + this.flatGrid.userData.bytes) * 2,
      footprintObjects, objectRequests: this.objectRequests.size,
      deferredObjectTiles, objectBudgetBytes: QUALITY[this.quality].cacheBytes * 0.25,
      objectBytes: this.store ? this.objectBytes() : 0,
      renderSlotCount: this.renderSlots.size, idleRenderSlots: this.idleSlots.length,
      bytesDownloaded: (this.store?.bytesDownloaded ?? 0) + this.objectsDownloaded,
      pendingRequests: (this.store?.pending.size ?? 0) + this.objectRequests.size,
      cacheBudgetBytes: QUALITY[this.quality].cacheBytes,
      quality: this.quality, computeNormals: false, normalMode: 'rendered-triangle-derivatives',
      seamMode: 'coarse-edge-stitching', stitchedVertices, maxStitchChangeNative: maxStitchChange,
      ready: this.ready, loading: this.loading,
      predictionMap: this.mode === 'prediction',
      buildingHeightFactor: this.buildingHeightFactor, crispBuildings: this.crispBuildings,
    };
  }

  cancel() {
    this.generation += 1;
    this.sceneAbort?.abort();
    this.store?.dispose();
    for (const controller of this.objectRequests.values()) controller.abort();
    this.objectRequests.clear();
    this.group.clear();
    this.store = null;
    this.manifest = null;
    this.nodes.clear();
    this.cover = [];
    this.splits.clear();
    this.prefetch.clear();
    this.objectsDownloaded = 0;
    this.lodBudgetScale = 1;
    this.ready = false;
    this.loading = false;
    this.invalidate();
  }

  dispose() {
    this.disposed = true;
    this.cancel();
    for (const slot of this.renderSlots) {
      for (const material of slot.materials.values()) material.dispose();
    }
    this.renderSlots.clear();
    this.idleSlots = [];
    this.materials?.dispose();
    this.buildingMaterials?.dispose();
    this.canopyMaterials?.dispose();
    this.canopySurfaceMaterials?.dispose();
    this.grid.dispose();
    this.flatGrid.dispose();
    this.group.removeFromParent();
    this.ready = false;
  }
}
