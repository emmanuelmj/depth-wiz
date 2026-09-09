import { Group, BufferGeometry, Float32BufferAttribute, LineSegments, LineBasicNodeMaterial } from 'three/webgpu';
import { tileHeightAt } from './picking.js';

export function validateCrowns(payload, manifest, node) {
  const summary = manifest.source.reconstruction?.trees;
  if (!payload || payload.version !== 1 || payload.representation !== 'tree-crown-candidates' ||
      payload.scene_id !== manifest.scene_id || payload.revision !== manifest.revision || payload.tile_id !== node.id ||
      payload.source_revision !== summary?.source_revision || payload.semantic_revision !== summary?.semantic_revision ||
      payload.estimated !== true || payload.instances_verified !== false ||
      !Array.isArray(payload.crowns) || payload.crowns.length > 512) {
    throw new Error('Crown candidates do not match their source tile');
  }
  const ids = new Set();
  const { source } = manifest;
  const heightRange = source.reconstruction?.original_height_range ?? manifest.height_range;
  for (const crown of payload.crowns) {
    const pixel = crown?.source_pixel;
    if (!crown || !/^[0-9a-f]{20}$/.test(crown.id) || ids.has(crown.id) ||
        !Array.isArray(pixel) || pixel.length !== 2 || !pixel.every(Number.isFinite) ||
        pixel[0] < 0 || pixel[0] > source.width - 1 || pixel[1] < 0 || pixel[1] > source.height - 1 ||
        !Number.isFinite(crown.native_height) || crown.native_height < heightRange[0] ||
        crown.native_height > heightRange[1] ||
        !Number.isFinite(crown.model_probability) || crown.model_probability < 0 || crown.model_probability > 1 ||
        !Number.isFinite(crown.prominence_native) || crown.prominence_native <= 0 || crown.estimated !== true ||
        !['tree-class-only', 'tree-class-and-agl', 'raised-vegetation'].includes(crown.evidence)) {
      throw new Error('Invalid estimated crown candidate');
    }
    const count = 2 ** node.z;
    if (Math.min(count - 1, Math.floor(pixel[0] / (source.width - 1) * count)) !== node.x ||
        Math.min(count - 1, Math.floor(pixel[1] / (source.height - 1) * count)) !== node.y) {
      throw new Error('Crown candidate belongs to a different tile');
    }
    ids.add(crown.id);
  }
}

export function buildCrowns(payload, manifest, tile) {
  validateCrowns(payload, manifest, tile.node);
  const { source, world } = manifest;
  const group = new Group();
  group.name = `EstimatedCrownCenters:${tile.node.id}`;
  group.visible = false;
  const positions = [], colors = [], candidates = [];
  const radius = world.width / (source.width - 1) * 1.5;
  for (const crown of payload.crowns) {
    const u = crown.source_pixel[0] / (source.width - 1), v = crown.source_pixel[1] / (source.height - 1);
    const sampled = source.representation === 'canopy' ? crown.native_height : tileHeightAt(tile, manifest, u, v);
    if (!Number.isFinite(sampled)) throw new Error('Crown candidate has no matching displayed surface');
    const x = (u - 0.5) * world.width, z = (v - 0.5) * world.depth;
    const y = (sampled - world.height_offset) * world.height_scale + 0.035;
    const color = crown.evidence === 'raised-vegetation' ? [1, 0.66, 0.12] : [0.85, 1, 0.88];
    // Surface-following markers, not trunks/crowns stacked on the heightfield.
    for (const [dx, dz] of [[-radius, 0], [radius, 0], [0, -radius], [0, radius]]) {
      positions.push(x + dx, y, z + dz);
      colors.push(...color);
    }
    candidates.push({ ...crown, x, y, z });
  }
  let geometry, material;
  if (positions.length) {
    geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    // Render after opaque terrain; a depth-write-disabled opaque line can be
    // overwritten by a later terrain draw even when the line is in front.
    material = new LineBasicNodeMaterial({ vertexColors: true, transparent: true, opacity: 0.95, depthWrite: false });
    group.add(new LineSegments(geometry, material));
  }
  return {
    group, candidates, bytes: positions.length * 4 * 4 + candidates.length * 512,
    updateHeights() {
      for (const [index, crown] of candidates.entries()) {
        const u = crown.source_pixel[0] / (source.width - 1), v = crown.source_pixel[1] / (source.height - 1);
        const sampled = source.representation === 'canopy' ? crown.native_height : tileHeightAt(tile, manifest, u, v);
        if (!Number.isFinite(sampled)) throw new Error('Stitched crown marker has no terrain sample');
        crown.y = (sampled - world.height_offset) * world.height_scale + 0.035;
        for (let vertex = 0; vertex < 4; vertex += 1) geometry.attributes.position.setY(index * 4 + vertex, crown.y);
      }
      if (geometry) {
        geometry.attributes.position.needsUpdate = true;
        geometry.computeBoundingSphere();
      }
    },
    dispose() {
      group.removeFromParent();
      material?.dispose();
      if (geometry) {
        geometry.dispose();
        for (const name of Object.keys(geometry.attributes)) geometry.deleteAttribute(name);
      }
      group.clear();
      candidates.length = 0;
    },
  };
}
