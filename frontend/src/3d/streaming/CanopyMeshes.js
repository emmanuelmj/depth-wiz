import {
  Mesh, MeshBasicNodeMaterial, MeshStandardNodeMaterial, DoubleSide, Group, Vector2, Vector3, Box3, Raycaster,
  DataTexture, RGBAFormat, SRGBColorSpace,
} from 'three/webgpu';
import { attribute, normalWorld, normalWorldGeometry, texture, uniform, vec3, clamp, acos, mix, smoothstep } from 'three/tsl';
import { ramp } from './materials.js';
import { connectedGeometry, LEGACY_ENCODING, trianglePatchCount, validateConnected } from './canopyGeometry.js';

function bindCanopy() {
  this.material.userData.bind(this.userData.tile);
}

export function validateCanopy(payload, manifest, node) {
  const summary = manifest.source.reconstruction?.trees;
  if (!summary || !payload || ![1, 2].includes(payload.version) || payload.representation !== 'ground-separated-canopy' ||
      payload.scene_id !== manifest.scene_id || payload.revision !== manifest.revision || payload.tile_id !== node.id ||
      payload.source_revision !== summary?.source_revision || payload.semantic_revision !== summary?.semantic_revision ||
      (summary.geometry_parameters?.packet_version && payload.version !== summary.geometry_parameters.packet_version) ||
      payload.estimated !== true || payload.instances_verified !== false ||
      !Array.isArray(payload.samples) || !Array.isArray(payload.trunks) || payload.trunks.length > 512) {
    throw new Error('Canopy geometry does not match its source tile');
  }
  const { source } = manifest;
  const [u0, v0, u1, v1] = node.bounds;
  const owned = (x, y) => Number.isInteger(x) && Number.isInteger(y) &&
    x >= 0 && x < source.width && y >= 0 && y < source.height &&
    x / (source.width - 1) >= u0 && (x / (source.width - 1) < u1 || u1 === 1) &&
    y / (source.height - 1) >= v0 && (y / (source.height - 1) < v1 || v1 === 1);
  const validHeight = (ground, top) => Number.isFinite(ground) && Number.isFinite(top) &&
    ground >= manifest.height_range[0] - 1e-4 && top <= manifest.height_range[1] + 1e-4 && top - ground >= 2;
  if (payload.version === 2) {
    validateConnected(payload, manifest, node, owned, validHeight);
    return;
  }
  if (JSON.stringify(payload.sample_encoding) !== JSON.stringify(LEGACY_ENCODING) || payload.samples.length > 48 * 48) {
    throw new Error('Invalid legacy canopy sample encoding');
  }
  const centres = new Set();
  for (const item of payload.samples) {
    if (!Array.isArray(item) || item.length !== 8 || !item.every(Number.isFinite) ||
        !owned(item[0], item[1]) || !validHeight(item[2], item[3]) || item[4] <= 0 || item[4] > 64 ||
        item.slice(5).some((c) => !Number.isInteger(c) || c < 0 || c > 255)) {
      throw new Error('Invalid source-bound canopy sample');
    }
    const key = `${item[0]}/${item[1]}`;
    if (centres.has(key)) throw new Error('Duplicate source-bound canopy sample');
    centres.add(key);
  }
  const ids = new Set();
  for (const trunk of payload.trunks) {
    if (!trunk || !/^[a-f0-9]{20}$/.test(trunk.id) || ids.has(trunk.id) || trunk.estimated !== true ||
        !Array.isArray(trunk.source_pixel) || trunk.source_pixel.length !== 2 ||
        !owned(...trunk.source_pixel) || !validHeight(trunk.ground_height, trunk.top_height) ||
        !Number.isFinite(trunk.radius_px) || trunk.radius_px <= 0 || trunk.radius_px > 1) {
      throw new Error('Invalid estimated canopy stem');
    }
    ids.add(trunk.id);
  }
}

export class CanopyMaterials {
  constructor(manifest) {
    this.manifest = manifest;
    this.variants = new Map();
    this.placeholder = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1, RGBAFormat);
    this.placeholder.colorSpace = SRGBColorSpace;
    this.placeholder.needsUpdate = true;
  }

  lease(mode, kind) {
    const key = `${mode}:${kind}`;
    if (!this.variants.has(key)) {
      const dataLayer = mode === 'heatmap' || mode === 'slope';
      const material = mode === 'shaded' || (mode === 'optical' && kind !== 'cluster')
        ? new MeshStandardNodeMaterial({ roughness: 1 }) : new MeshBasicNodeMaterial();
      material.side = DoubleSide;
      material.flatShading = mode === 'slope' || mode === 'wireframe';
      material.toneMapped = !dataLayer;
      material.forceSinglePass = true;
      material.wireframe = mode === 'wireframe';
      material.name = `source-canopy-${key}`;
      const range = uniform(new Vector2(...(this.manifest.display_height_range ?? this.manifest.height_range)));
      const offset = uniform(new Vector2()), extent = uniform(new Vector2(1, 1));
      const size = uniform(new Vector2(258, 258)), hasOptical = uniform(0);
      const imageUV = attribute('sourceUV', 'vec2').sub(offset).div(extent).mul(size.sub(3)).add(1.5).div(size);
      const optical = texture(this.placeholder, imageUV);
      const nativeHeight = attribute('nativeHeight', 'float').toVarying('vCanopyNativeHeight');
      if (mode === 'heatmap') {
        material.colorNode = ramp(clamp(nativeHeight.sub(range.x).div(range.y.sub(range.x).max(1e-6)), 0, 1));
      } else if (mode === 'slope') {
        material.colorNode = ramp(acos(clamp(normalWorld.y.abs(), 0, 1)).div(Math.PI / 2));
      } else if (kind === 'trunk' || kind === 'branch') {
        material.colorNode = vec3(0.17, 0.105, 0.05);
      } else if (mode === 'canopy') {
        material.colorNode = kind === 'cluster' ? vec3(0.15, 0.43, 0.22) : vec3(0.08, 0.7, 0.24);
      } else if (mode === 'shaded') {
        material.colorNode = vec3(0.29, 0.38, 0.28);
      } else {
        const topProjection = mode === 'optical'
          ? hasOptical.mul(smoothstep(0.35, 0.75, clamp(normalWorldGeometry.y, 0, 1))) : 0;
        material.colorNode = mix(attribute('sampleColor', 'vec3'), optical.rgb, topProjection);
      }
      material.userData.bind = (tile) => {
        optical.value = tile?.foliageColorTexture ?? this.placeholder;
        hasOptical.value = tile?.foliageColorTexture ? 1 : 0;
        if (tile?.foliageColorTexture) {
          const bounds = tile.node.canopy_bounds_px;
          const source = this.manifest.source;
          offset.value.set(bounds[0] / (source.width - 1), bounds[1] / (source.height - 1));
          extent.value.set((bounds[2] - bounds[0]) / (source.width - 1), (bounds[3] - bounds[1]) / (source.height - 1));
          size.value.set(tile.foliageBitmap.width, tile.foliageBitmap.height);
        }
      };
      material.userData.release = (tile) => {
        if (optical.value === tile.foliageColorTexture) {
          optical.value = this.placeholder;
          hasOptical.value = 0;
        }
      };
      material.userData.configure = (next) => range.value.set(...(next.display_height_range ?? next.height_range));
      this.variants.set(key, material);
    }
    const material = this.variants.get(key).clone();
    material.userData.bind = this.variants.get(key).userData.bind;
    material.flatShading = mode === 'slope' || mode === 'wireframe';
    return material;
  }

  configure(manifest) {
    this.manifest = manifest;
    for (const material of this.variants.values()) material.userData.configure(manifest);
  }

  release(tile) {
    for (const material of this.variants.values()) material.userData.release(tile);
  }

  dispose() {
    for (const material of this.variants.values()) material.dispose();
    this.variants.clear();
    this.placeholder.dispose();
  }
}

export class CanopyMeshes {
  constructor(payload, manifest, node, materials, mode, tile = null) {
    validateCanopy(payload, manifest, node);
    this.manifest = manifest;
    this.materials = materials;
    this.group = new Group();
    this.group.name = `ConnectedSourceCanopy:${node.id}`;
    this.group.visible = false;
    this.meshes = [];
    this.leases = new Map();
    this.raycaster = new Raycaster();
    this.boundsById = new Map();
    this.samples = payload.samples.length;
    this.stems = payload.trunks.length;
    const unified = Boolean(tile?.canopySupport && manifest.source.reconstruction?.trees?.geometry_parameters?.upper_surface);
    this.crowns = unified ? 0 : payload.crowns?.length ?? 0;
    this.branches = payload.trunks.reduce((n, trunk) => n + (trunk.branch_samples?.length ?? 0), 0);
    this.unresolvedPixels = payload.unresolved_source_pixels ?? 0;
    this.unresolvedPatches = trianglePatchCount(payload.cluster_triangles ?? []);
    this.crownTriangles = 0;
    this.clusterTriangles = 0;
    this.anatomyTriangles = 0;
    this.bytes = 0;
    this.triangles = 0;
    const crownIds = new Set((payload.crowns ?? []).map((crown) => crown.id));
    const point = new Vector3();
    for (const { kind, geometry, parts } of connectedGeometry(payload, manifest, {
      includeClusters: !tile?.canopySupport, includeCrownEnvelopes: !unified,
    })) {
      const mesh = new Mesh(geometry, null);
      mesh.name = kind === 'foliage' ? 'SourceBoundCrownEnvelopes'
        : kind === 'cluster' ? 'UnresolvedCanopyEnvelope' : `EstimatedTree:${kind}`;
      mesh.userData.kind = kind;
      mesh.userData.parts = parts;
      mesh.userData.tile = tile;
      mesh.onBeforeRender = bindCanopy;
      mesh.castShadow = kind !== 'cluster';
      mesh.receiveShadow = true;
      this.bytes += Object.values(geometry.attributes).reduce((sum, attr) => sum + attr.array.byteLength * 2, 0)
        + geometry.index.array.byteLength * 2 + parts.length * 128;
      const triangles = geometry.index.count / 3;
      this.triangles += triangles;
      if (kind === 'foliage') this.crownTriangles += triangles;
      else if (kind === 'cluster') this.clusterTriangles += triangles;
      else this.anatomyTriangles += triangles;
      for (const part of parts) {
        if (!crownIds.has(part.id)) continue;
        if (!this.boundsById.has(part.id)) this.boundsById.set(part.id, new Box3());
        const box = this.boundsById.get(part.id);
        for (let face = part.start; face < part.start + part.count; face += 1) {
          for (let vertex = 0; vertex < 3; vertex += 1) {
            point.fromBufferAttribute(geometry.attributes.position, geometry.index.getX(face * 3 + vertex));
            box.expandByPoint(point);
          }
        }
      }
      this.meshes.push(mesh);
      this.group.add(mesh);
    }
    if (unified) {
      const { world, source } = manifest;
      for (const crown of payload.crowns) {
        if (!this.boundsById.has(crown.id)) this.boundsById.set(crown.id, new Box3());
        const box = this.boundsById.get(crown.id);
        for (const i of new Set(crown.triangles.flat())) {
          const [x, y, , height] = payload.samples[i];
          box.expandByPoint(point.set((x / (source.width - 1) - 0.5) * world.width,
            (height - world.height_offset) * world.height_scale,
            (y / (source.height - 1) - 0.5) * world.depth));
        }
      }
    }
    this.bytes += this.boundsById.size * 192;
    this.setMode(mode);
  }

  setMode(mode) {
    this.mode = mode;
    this.visibleTriangles = 0;
    for (const mesh of this.meshes) {
      const unresolved = mesh.userData.kind === 'cluster' ||
        mesh.userData.parts.every((part) => part.estimatedKind === 'legacy-unresolved-envelope');
      mesh.visible = !unresolved || ['heatmap', 'slope', 'wireframe'].includes(mode);
      if (mesh.visible) this.visibleTriangles += mesh.geometry.index.count / 3;
      const key = `${mode}:${mesh.userData.kind}`;
      if (!this.leases.has(key)) this.leases.set(key, this.materials.lease(mode, mesh.userData.kind));
      mesh.material = this.leases.get(key);
    }
  }

  pick(ray, relief = 1) {
    if (!this.group.visible) return null;
    this.group.updateWorldMatrix(true, true);
    this.raycaster.ray.copy(ray);
    const hit = this.raycaster.intersectObjects(this.meshes.filter((mesh) => mesh.visible), false)[0];
    if (!hit) return null;
    const { source, world } = this.manifest;
    const u = hit.point.x / world.width + 0.5, v = hit.point.z / world.depth + 0.5;
    const pixels = hit.object.geometry.getAttribute('sourcePixel');
    const predicted = hit.object.geometry.getAttribute('sourceHeight');
    const candidates = [hit.face.a, hit.face.b, hit.face.c];
    const x = u * (source.width - 1), y = v * (source.height - 1);
    candidates.sort((a, b) => Math.hypot(pixels.getX(a) - x, pixels.getY(a) - y)
      - Math.hypot(pixels.getX(b) - x, pixels.getY(b) - y));
    const pixel = { x: pixels.getX(candidates[0]), y: pixels.getY(candidates[0]) };
    const part = hit.object.userData.parts.find((entry) =>
      hit.faceIndex >= entry.start && hit.faceIndex < entry.start + entry.count);
    return {
      point: hit.point, distance: hit.distance, pixel, sourcePixel: { ...pixel },
      uv: { x: u, y: 1 - v }, height: hit.point.y / (world.height_scale * relief) + world.height_offset,
      sourceHeight: predicted.getX(candidates[0]), crownId: part?.id ?? null,
      representation: 'canopy-proxy', canopyKind: hit.object.userData.kind,
      estimatedKind: part?.estimatedKind, estimated: true, approximate: true,
    };
  }

  dispose() {
    this.group.visible = false;
    this.group.removeFromParent();
    for (const material of this.leases.values()) material.dispose();
    this.leases.clear();
    for (const mesh of this.meshes) {
      mesh.geometry.dispose();
      for (const key of Object.keys(mesh.geometry.attributes)) mesh.geometry.deleteAttribute(key);
      mesh.geometry.setIndex(null);
      mesh.userData.parts = [];
      mesh.userData.tile = null;
      mesh.material = null;
    }

    this.group.clear();
    this.meshes = [];
    this.boundsById.clear();
  }
}
