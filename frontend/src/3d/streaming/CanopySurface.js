import { DoubleSide, Float32BufferAttribute, Mesh, MeshBasicNodeMaterial, MeshStandardNodeMaterial, Raycaster, Vector2 } from 'three/webgpu';
import { acos, attribute, clamp, mix, normalWorldGeometry, smoothstep, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import { heightTexture, ramp } from './materials.js';
import { intersectTile } from './picking.js';
import { sourceMaskAt } from './sourceMask.js';
import { createCanopyShell } from './canopyShell.js';

export class CanopySurfaceMaterials {
  constructor(manifest, height, color, support) {
    this.manifest = manifest;
    this.defaults = { height, color, support };
    this.variants = new Map();
  }

  lease(mode) {
    const shell = Boolean(this.manifest.source.reconstruction?.trees?.geometry_parameters?.shell);
    const key = `${mode}:${shell}`;
    if (!this.variants.has(key)) {
      const data = mode === 'heatmap' || mode === 'slope';
      const material = data || mode === 'canopy' || mode === 'wireframe'
        ? new MeshBasicNodeMaterial() : new MeshStandardNodeMaterial({ roughness: 1 });
      material.name = `source-canopy-surface-${mode}`;
      material.side = DoubleSide;
      material.flatShading = data || mode === 'wireframe';
      material.toneMapped = !data;
      material.wireframe = mode === 'wireframe';
      const localUV = vec2(uv().x, uv().y.oneMinus());
      const maskScale = uniform(new Vector2(1, 1)), maskOffset = uniform(new Vector2());
      const colorSize = uniform(new Vector2(258, 258));
      const support = texture(this.defaults.support, localUV.mul(maskScale).add(maskOffset));
      const optical = texture(this.defaults.color, localUV.mul(colorSize.sub(3)).add(1.5).div(colorSize));
      const range = uniform(new Vector2(...(this.manifest.display_height_range ?? this.manifest.height_range)));
      const threshold = uniform(this.manifest.source.reconstruction?.trees?.geometry_parameters?.upper_surface ? 0.1 : 0.75);
      const rendered = attribute('nativeHeight', 'float').toVarying('vCanopySurfaceHeight');
      if (!shell) material.maskNode = support.r.greaterThan(threshold);
      if (mode === 'heatmap') {
        material.colorNode = ramp(clamp(rendered.sub(range.x).div(range.y.sub(range.x).max(1e-6)), 0, 1));
      } else if (mode === 'slope') {
        material.colorNode = ramp(acos(clamp(normalWorldGeometry.y.abs(), 0, 1)).div(Math.PI / 2));
      } else if (mode === 'canopy') {
        material.colorNode = vec3(0.2, 0.43, 0.25);
      } else if (mode === 'shaded' || mode === 'wireframe') {
        material.colorNode = vec3(0.29, 0.38, 0.28);
      } else {
        material.colorNode = mix(vec3(0.17, 0.22, 0.14), optical.rgb,
          smoothstep(0, 0.55, clamp(normalWorldGeometry.y, 0, 1)));
      }
      material.userData.bind = (tile) => {
        support.value = tile.canopySupport.texture;
        optical.value = tile.colorTexture;
        maskScale.value.copy(tile.canopySupport.uvScale);
        maskOffset.value.copy(tile.canopySupport.uvOffset);
        colorSize.value.set(tile.bitmap.width, tile.bitmap.height);
      };
      material.userData.release = (tile) => {
        if (support.value === tile.canopySupport?.texture) support.value = this.defaults.support;
        if (optical.value === tile.colorTexture) optical.value = this.defaults.color;
      };
      material.userData.configure = (next) => {
        range.value.set(...(next.display_height_range ?? next.height_range));
        threshold.value = next.source.reconstruction?.trees?.geometry_parameters?.upper_surface ? 0.1 : 0.75;
      };
      this.variants.set(key, material);
    }
    const original = this.variants.get(key);
    const material = original.clone();
    material.userData.bind = original.userData.bind;
    material.flatShading = original.flatShading;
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
  }
}

export class CanopySurface {
  constructor(heights, tile, manifest, grid, materials, mode, lowerHeights = null, shell = null) {
    if (heights.length !== manifest.height_samples ** 2 || !heights.every(Number.isFinite) ||
        lowerHeights && (lowerHeights.length !== heights.length || !lowerHeights.every(Number.isFinite))) {
      throw new Error('Invalid canopy surface heights');
    }
    this.tile = tile;
    this.node = tile.node;
    this.manifest = manifest;
    this.materials = materials;
    this.heights = heights;
    this.renderHeights = heights.slice();
    this.lowerHeights = lowerHeights ?? heights;
    this.renderLowerHeights = this.lowerHeights.slice();
    this.heightTexture = heightTexture(this.renderHeights, manifest.height_samples);
    this.leases = new Map();
    this.geometry = shell ? createCanopyShell(shell, tile.node, manifest) : grid.clone();
    this.shell = Boolean(shell);
    if (!shell) {
      const count = this.geometry.getAttribute('position').count;
      this.geometry.setAttribute('nativeHeight', new Float32BufferAttribute(count, 1));
      this.geometry.setAttribute('canopySide', new Float32BufferAttribute(count, 1));
    }
    this.triangles = this.geometry.index.count / 3;
    this.mesh = new Mesh(this.geometry);
    this.mesh.name = `SourceCanopySurface:${tile.node.id}`;
    const [u0, v0, u1, v1] = tile.node.bounds;
    const { world } = manifest;
    this.mesh.position.set(((u0 + u1) / 2 - 0.5) * world.width, 0, ((v0 + v1) / 2 - 0.5) * world.depth);
    this.mesh.scale.set((u1 - u0) * world.width, 1, (v1 - v0) * world.depth);
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.userData.tile = tile;
    this.mesh.onBeforeRender = function () { this.material.userData.bind(this.userData.tile); };
    this.renderMinHeight = Math.min(...heights);
    this.renderMaxHeight = Math.max(...heights);
    this.updateNormals();
    this.bytes = heights.byteLength * 5 +
      Object.values(this.geometry.attributes).reduce((sum, attr) => sum + attr.array.byteLength * 2, 0) +
      this.geometry.index.array.byteLength * 2;
    this.raycaster = new Raycaster();
    this.setMode(mode);
  }

  updateNormals() {
    const { segments, height_samples: size, world } = this.manifest;
    const position = this.geometry.getAttribute('position'), uv = this.geometry.getAttribute('uv');
    const native = this.geometry.getAttribute('nativeHeight'), side = this.geometry.getAttribute('canopySide');
    for (let i = 0; i < position.count; i += 1) {
      const x = Math.max(0, Math.min(segments, uv.getX(i) * segments));
      const y = Math.max(0, Math.min(segments, (1 - uv.getY(i)) * segments));
      const col = Math.min(segments - 1, Math.floor(x)), row = Math.min(segments - 1, Math.floor(y));
      const tx = x - col, ty = y - row;
      const values = side.getX(i) ? this.renderLowerHeights : this.renderHeights;
      const index = (row + 1) * size + col + 1;
      const a = values[index], b = values[index + 1], c = values[index + size], d = values[index + size + 1];
      const height = tx >= ty ? a + (b - a) * tx + (d - b) * ty : a + (d - c) * tx + (c - a) * ty;
      native.setX(i, height);
      position.setY(i, (height - world.height_offset) * world.height_scale);
    }
    position.needsUpdate = native.needsUpdate = true;
    this.geometry.computeVertexNormals();
    this.geometry.computeBoundingBox();
    this.geometry.computeBoundingSphere();
  }

  setMode(mode) {
    if (!this.leases.has(mode)) this.leases.set(mode, this.materials.lease(mode));
    this.mesh.material = this.leases.get(mode);
  }

  pick(ray, relief) {
    if (!this.mesh.visible) return null;
    if (this.shell) {
      this.mesh.updateWorldMatrix(true, false);
      this.raycaster.ray.copy(ray);
      const [hit] = this.raycaster.intersectObject(this.mesh, false);
      if (!hit) return null;
      const { world, source } = this.manifest;
      const u = hit.point.x / world.width + 0.5, v = hit.point.z / world.depth + 0.5;
      return { point: hit.point, distance: hit.distance,
        pixel: { x: Math.max(0, Math.min(source.width - 1, Math.round(u * (source.width - 1)))),
          y: Math.max(0, Math.min(source.height - 1, Math.round(v * (source.height - 1)))) },
        uv: { x: u, y: 1 - v },
        height: hit.point.y / (world.height_scale * relief) + world.height_offset,
        representation: 'canopy-surface', canopyKind: 'shell', estimatedKind: 'source-supported-canopy-shell',
        estimated: true, approximate: true };
    }
    const tile = { node: this.tile.node, renderHeights: this.renderHeights,
      renderMinHeight: this.renderMinHeight, renderMaxHeight: this.renderMaxHeight };
    const hit = intersectTile(ray, tile, this.manifest, relief,
      (point) => {
        const value = sourceMaskAt(this.tile.canopySupport, this.manifest, point.x, point.z);
        return this.manifest.source.reconstruction?.trees?.geometry_parameters?.upper_surface ? value > 0 : value === 255;
      });
    return hit ? { ...hit, representation: 'canopy-surface', canopyKind: 'surface',
      estimatedKind: 'source-supported-canopy-surface',
      hasCrownCandidate: sourceMaskAt(this.tile.canopySupport, this.manifest, hit.point.x, hit.point.z) === 128,
      estimated: true } : null;
  }

  dispose() {
    this.mesh.visible = false;
    this.mesh.removeFromParent();
    this.heightTexture.dispose();
    this.geometry.dispose();
    for (const name of Object.keys(this.geometry.attributes)) this.geometry.deleteAttribute(name);
    this.geometry.setIndex(null);
    for (const material of this.leases.values()) material.dispose();
    this.leases.clear();
    this.mesh.userData.tile = null;
  }
}
