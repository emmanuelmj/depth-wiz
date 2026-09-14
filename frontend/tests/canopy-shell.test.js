import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { CanopySurface, CanopySurfaceMaterials } from '../src/3d/streaming/CanopySurface.js';
import { TerrainMaterials } from '../src/3d/streaming/materials.js';
import { createTileGrid } from '../src/3d/streaming/grid.js';
import { heightData, makeCanopyManifest } from './fixtures.js';

function fixture() {
  const manifest = makeCanopyManifest(0), node = manifest.tiles[0];
  manifest.source.reconstruction.trees.geometry_parameters = { upper_surface: 'unified', shell: 'source-outline' };
  const packet = { version: 1, representation: 'canopy-shell-footprints',
    scene_id: manifest.scene_id, revision: manifest.revision, tile_id: node.id,
    patches: [{ polygon: [[16, 16], [240, 16], [240, 240], [16, 240]],
      holes: [[[112, 112], [112, 144], [144, 144], [144, 112]]] }],
    estimated: true, instances_verified: false };
  const grid = createTileGrid(), terrain = new TerrainMaterials(null, manifest);
  const materials = new CanopySurfaceMaterials(manifest, terrain.dummyHeight, terrain.dummyColor, terrain.dummyCoverage);
  const heights = new Float32Array(67 * 67).fill(12), lower = new Float32Array(67 * 67).fill(7);
  const surface = new CanopySurface(heights, { node }, manifest, grid, materials, 'optical', lower, packet);
  surface.mesh.visible = true;
  return { surface, heights, lower, dispose() { surface.dispose(); materials.dispose(); terrain.dispose(); grid.dispose(); } };
}

test('canopy shell has a joined underside and an actual courtyard opening, not a masked curtain', () => {
  const f = fixture(), geometry = f.surface.geometry;
  assert.equal(f.surface.mesh.material.maskNode, null);
  assert.equal(f.surface.mesh.material.transparent, false);
  const edges = new Map();
  for (let i = 0; i < geometry.index.count; i += 3) {
    const face = [0, 1, 2].map((j) => geometry.index.getX(i + j));
    for (let j = 0; j < 3; j += 1) {
      const a = face[j], b = face[(j + 1) % 3], key = a < b ? `${a}/${b}` : `${b}/${a}`;
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  assert.ok([...edges.values()].every((count) => count === 2), 'Every root-shell edge must have two incident faces');
  const x = (40 / 256 - 0.5) * 100;
  const top = f.surface.pick(new Ray(new Vector3(x, 30, x), new Vector3(0, -1, 0)), 1);
  const bottom = f.surface.pick(new Ray(new Vector3(x, 0, x), new Vector3(0, 1, 0)), 1);
  assert.equal(top.height, 12);
  assert.equal(bottom.height, 7);
  assert.equal(f.surface.pick(new Ray(new Vector3(0, 30, 0), new Vector3(0, -1, 0)), 1), null);
  assert.ok(f.heights.every((value) => value === 12) && f.lower.every((value) => value === 7));
  f.dispose();
});

test('shell disposal releases its private geometry without changing source arrays', () => {
  const f = fixture();
  let disposed = 0;
  f.surface.geometry.addEventListener('dispose', () => { disposed += 1; });
  assert.ok(f.surface.bytes > f.heights.byteLength * 5);
  f.dispose();
  assert.equal(disposed, 1);
  assert.equal(f.heights[0], 12);
});

test('tile cuts retain matching upper and lower shell edges without closing internal walls', () => {
  const manifest = makeCanopyManifest(1);
  manifest.source.reconstruction.trees.geometry_parameters = { upper_surface: 'unified', shell: 'source-outline' };
  const grid = createTileGrid(), terrain = new TerrainMaterials(null, manifest);
  const materials = new CanopySurfaceMaterials(manifest, terrain.dummyHeight, terrain.dummyColor, terrain.dummyCoverage);
  const surfaces = ['1/0/0', '1/1/0'].map((id) => {
    const node = manifest.tiles.find((item) => item.id === id);
    const packet = { version: 1, representation: 'canopy-shell-footprints', scene_id: manifest.scene_id,
      revision: manifest.revision, tile_id: node.id, estimated: true, instances_verified: false,
      patches: [{ polygon: [[16, 16], [240, 16], [240, 240], [16, 240]], holes: [] }] };
    return new CanopySurface(heightData(node, manifest, (u, v) => 12 + u + v), { node }, manifest, grid, materials,
      'optical', heightData(node, manifest, (u, v) => 7 + u + v), packet);
  });
  const seams = surfaces.map((surface) => {
    const result = new Map(), { position, canopySide } = surface.geometry.attributes;
    for (let i = 0; i < position.count; i += 1) {
      const x = surface.mesh.position.x + position.getX(i) * surface.mesh.scale.x;
      if (Math.abs(x) > 1e-5) continue;
      const z = surface.mesh.position.z + position.getZ(i) * surface.mesh.scale.z;
      result.set(`${z.toFixed(5)}/${canopySide.getX(i)}`, position.getY(i));
    }
    return result;
  });
  assert.ok(seams[0].size > 20);
  assert.deepEqual([...seams[0].keys()].sort(), [...seams[1].keys()].sort());
  for (const [key, height] of seams[0]) assert.ok(Math.abs(seams[1].get(key) - height) < 1e-5);
  surfaces.forEach((surface) => surface.dispose());
  materials.dispose(); terrain.dispose(); grid.dispose();
});
