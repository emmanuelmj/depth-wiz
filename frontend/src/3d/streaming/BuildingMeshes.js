import {
  Group, Mesh, MeshBasicNodeMaterial, MeshStandardNodeMaterial, Vector2, Raycaster, Box3, Vector3,
} from 'three/webgpu';
import { attribute, texture, uniform, vec3, clamp, acos, normalWorld } from 'three/tsl';
import { ramp } from './materials.js';
import { createBuildingBatches } from './buildingBatches.js';

function bindBuilding() {
  const tile = this.userData.tile;
  if (!tile) throw new Error('A released building mesh was drawn');
  this.material.userData.bind(tile);
}

export class BuildingMaterials {
  constructor(placeholder, manifest) {
    this.placeholder = placeholder;
    this.manifest = manifest;
    this.variants = new Map();
    this.heightFactor = 1;
    this.crisp = false;
  }

  get(mode, kind) {
    const key = `${mode}:${kind}:${this.crisp}`;
    if (!this.variants.has(key)) {
      const opticalMode = mode === 'optical' || mode === 'canopy';
      const dataLayer = mode === 'heatmap' || mode === 'slope';
      const material = dataLayer || opticalMode && kind === 'roof' && !this.crisp ? new MeshBasicNodeMaterial() :
        new MeshStandardNodeMaterial({ roughness: 1, metalness: 0, flatShading: true });
      material.flatShading = kind !== 'wall' || dataLayer || mode === 'wireframe';
      material.toneMapped = !dataLayer;
      material.name = `architectural-${kind}-${mode}`;
      material.wireframe = mode === 'wireframe';
      const size = uniform(new Vector2(258, 258));
      const range = uniform(new Vector2(...(this.manifest.display_height_range ?? this.manifest.height_range)));
      const factor = uniform(this.heightFactor);
      const localUV = attribute('tileUV', 'vec2');
      const optical = texture(this.placeholder, localUV.mul(size.sub(3)).add(1.5).div(size));
      if (mode === 'heatmap') {
        const foundation = attribute('foundationHeight', 'float');
        const height = attribute(this.crisp ? 'architecturalHeight' : 'nativeHeight', 'float');
        const displayed = foundation.add(height.sub(foundation).mul(factor));
        const t = displayed.sub(range.x).div(range.y.sub(range.x).max(0.000001));
        material.colorNode = ramp(clamp(t, 0, 1));
      } else if (mode === 'slope') {
        material.colorNode = ramp(acos(clamp(normalWorld.y, 0, 1)).div(Math.PI / 2));
      } else if (opticalMode && kind === 'roof') {
        material.colorNode = optical.rgb;
      } else {
        material.colorNode = kind === 'roof' ? vec3(0.58, 0.67, 0.73) : vec3(0.42, 0.47, 0.49);
      }
      material.userData.bind = (tile) => {
        optical.value = tile.colorTexture;
        size.value.set(tile.bitmap.width, tile.bitmap.height);
      };
      material.userData.configure = (manifest) => range.value.set(...(manifest.display_height_range ?? manifest.height_range));
      material.userData.setHeightFactor = (value) => { factor.value = value; };
      material.userData.release = (tile) => {
        if (optical.value === tile.colorTexture) optical.value = this.placeholder;
      };
      this.variants.set(key, material);
    }
    return this.variants.get(key);
  }

  lease(mode, kind) {
    const source = this.get(mode, kind);
    const material = source.clone();
    material.userData.bind = source.userData.bind;
    material.flatShading = source.flatShading;
    return material;
  }

  configure(manifest) {
    this.manifest = manifest;
    for (const material of this.variants.values()) material.userData.configure(manifest);
  }

  setHeightFactor(value) {
    this.heightFactor = value;
    for (const material of this.variants.values()) material.userData.setHeightFactor(value);
  }

  release(tile) {
    for (const material of this.variants.values()) material.userData.release(tile);
  }

  dispose() {
    for (const material of this.variants.values()) material.dispose();
  }
}

export class BuildingMeshes {
  constructor(payload, manifest, tile, materials, mode, budgetBytes) {
    this.manifest = manifest;
    this.materials = materials;
    this.group = new Group();
    this.group.name = `ArchitecturalBuildings:${tile.node.id}`;
    this.group.visible = false;
    this.leases = new Map();
    this.meshes = [];
    this.bytes = 0;
    this.triangles = 0;
    this.raycaster = new Raycaster();
    this.boundsById = new Map();
    const ids = new Set();
    for (const { kind, geometry } of createBuildingBatches(payload, manifest, tile.node, budgetBytes)) {
      const mesh = new Mesh(geometry);
      mesh.name = kind === 'roof' ? 'FittedBuildingRoofs' : 'FootprintBuildingWalls';
      mesh.userData = { tile, kind };
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.onBeforeRender = bindBuilding;
      this.meshes.push(mesh);
      this.group.add(mesh);
      this.bytes += Object.values(geometry.attributes).reduce((sum, attr) => sum + attr.array.byteLength * 2, 0) +
        geometry.index.array.byteLength * 2 + geometry.userData.buildingIds.length * 16;
      this.triangles += geometry.index.count / 3;
      for (const [face, id] of geometry.userData.buildingIds.entries()) {
        ids.add(id);
      }
    }
    this.ids = ids;
    this.setHeightFactor(materials.heightFactor);
    this.setMode(mode);
  }

  setHeightFactor(value) {
    if (!Number.isFinite(value) || value < .5 || value > 3) throw new Error('Building height factor must be between 0.5 and 3');
    this.heightFactor = value;
    this.geometryCrisp = this.materials.crisp;
    this.minHeight = Infinity;
    this.maxHeight = -Infinity;
    this.boundsById.clear();
    const point = new Vector3(), { world } = this.manifest;
    for (const mesh of this.meshes) {
      const geometry = mesh.geometry;
      const { position, nativeHeight, foundationHeight, architecturalHeight } = geometry.attributes;
      const selected = this.materials.crisp ? architecturalHeight : nativeHeight;
      for (let i = 0; i < position.count; i += 1) {
        const base = foundationHeight.getX(i);
        const height = base + (selected.getX(i) - base) * value;
        position.setY(i, (height - world.height_offset) * world.height_scale);
        this.minHeight = Math.min(this.minHeight, height);
        this.maxHeight = Math.max(this.maxHeight, height);
      }
      position.needsUpdate = true;
      geometry.computeBoundingBox();
      geometry.computeBoundingSphere();
      for (const [face, id] of geometry.userData.buildingIds.entries()) {
        if (!this.boundsById.has(id)) this.boundsById.set(id, new Box3());
        for (let vertex = 0; vertex < 3; vertex += 1) {
          point.fromBufferAttribute(position, geometry.index.getX(face * 3 + vertex));
          this.boundsById.get(id).expandByPoint(point);
        }
      }
    }
  }

  setMode(mode) {
    if (this.geometryCrisp !== this.materials.crisp) this.setHeightFactor(this.heightFactor);
    for (const mesh of this.meshes) {
      const key = `${mode}:${mesh.userData.kind}:${this.materials.crisp}`;
      if (!this.leases.has(key)) this.leases.set(key, this.materials.lease(mode, mesh.userData.kind));
      mesh.material = this.leases.get(key);
    }
  }

  pick(ray, relief = 1) {
    if (!this.group.visible) return null;
    this.group.updateWorldMatrix(true, true);
    this.raycaster.ray.copy(ray);
    const [hit] = this.raycaster.intersectObjects(this.meshes, false);
    if (!hit) return null;
    const { source, world } = this.manifest;
    const u = hit.point.x / world.width + 0.5, v = hit.point.z / world.depth + 0.5;
    const foundation = hit.object.geometry.getAttribute('foundationHeight');
    const foundationHeight = foundation.getX(hit.face.a) * hit.barycoord.x +
      foundation.getX(hit.face.b) * hit.barycoord.y + foundation.getX(hit.face.c) * hit.barycoord.z;
    return {
      point: hit.point, distance: hit.distance,
      pixel: {
        x: Math.max(0, Math.min(source.width - 1, Math.round(u * (source.width - 1)))),
        y: Math.max(0, Math.min(source.height - 1, Math.round(v * (source.height - 1)))),
      },
      uv: { x: u, y: 1 - v },
      height: hit.point.y / (world.height_scale * relief) + world.height_offset,
      foundationHeight,
      buildingId: hit.object.geometry.userData.buildingIds[hit.faceIndex],
      buildingHeightFactor: this.heightFactor,
      buildingRoofStyle: this.materials.crisp ? 'shape-preserving architectural cleanup' : 'source-fitted shape',
      representation: 'building-mesh', estimated: true, approximate: false,
    };
  }

  dispose() {
    this.group.removeFromParent();
    for (const lease of this.leases.values()) lease.dispose();
    this.leases.clear();
    for (const mesh of this.meshes) {
      mesh.visible = false;
      mesh.userData = {};
      mesh.geometry.dispose();
      for (const name of Object.keys(mesh.geometry.attributes)) mesh.geometry.deleteAttribute(name);
      mesh.geometry.setIndex(null);
      mesh.geometry.userData = {};
    }
    this.group.clear();
    this.meshes = [];
    this.ids.clear();
    this.boundsById.clear();
  }
}
