import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { CanopySurface, CanopySurfaceMaterials } from '../src/3d/streaming/CanopySurface.js';
import { createSourceMask, sourceMaskAt, sourceMaskLayout } from '../src/3d/streaming/sourceMask.js';
import { TerrainMaterials } from '../src/3d/streaming/materials.js';
import { createTileGrid } from '../src/3d/streaming/grid.js';
import { validateManifest } from '../src/3d/streaming/spatial.js';
import { makeCanopyManifest } from './fixtures.js';

function fixture() {
  const manifest = makeCanopyManifest(0), node = manifest.tiles[0];
  const layout = sourceMaskLayout(manifest.source, node.bounds);
  node.canopy_support = { origin: [layout.originX, layout.originY], size: [layout.cols, layout.rows],
    encoding: 'uint8:0=none,128=crown,255=surface' };
  node.canopy_height_url = '/fixture/canopy-height.bin';
  node.canopy_support_url = '/fixture/canopy-support.bin';
  manifest.source.reconstruction.trees.geometry_parameters = { surface_fallback: 'native-pixel-masked-upper-surface' };
  const bytes = new Uint8Array(layout.cols * layout.rows);
  bytes[(128 - layout.originY) * layout.cols + 128 - layout.originX] = 255;
  bytes[(128 - layout.originY) * layout.cols + 132 - layout.originX] = 128;
  const support = createSourceMask(bytes.buffer, manifest.source, node);
  const tile = { node, canopySupport: support };
  const terrainMaterials = new TerrainMaterials(null, manifest);
  const materials = new CanopySurfaceMaterials(manifest, terrainMaterials.dummyHeight,
    terrainMaterials.dummyColor, terrainMaterials.dummyCoverage);
  const grid = createTileGrid();
  const heights = new Float32Array(67 * 67).fill(12);
  const surface = new CanopySurface(heights, tile, manifest, grid, materials, 'optical');
  tile.canopySurface = surface;
  const dispose = () => {
    surface.dispose();
    support.texture.dispose();
    materials.dispose();
    terrainMaterials.dispose();
    grid.dispose();
  };
  return { manifest, node, support, heights, surface, grid, dispose };
}

test('unresolved canopy has a separate opaque upper surface, not hidden volumes or vertical skirts', () => {
  const f = fixture();
  assert.equal(f.surface.mesh.material.transparent, false);
  assert.ok(f.surface.mesh.material.isMeshStandardNodeMaterial);
  assert.ok(f.surface.mesh.material.maskNode);
  assert.notEqual(f.surface.mesh.geometry, f.grid);
  assert.deepEqual(f.surface.mesh.geometry.index.array, f.grid.index.array);
  assert.equal(f.surface.triangles, 8192);
  assert.ok(f.grid.attributes.normal.array.every((value, index) => value === (index % 3 === 1 ? 1 : 0)));
  f.dispose();
});

test('native-pixel support fills unseeded canopy while retaining separate crown picking', () => {
  const f = fixture(), ray = new Ray(new Vector3(0, 30, 0), new Vector3(0, -1, 0));
  f.surface.mesh.visible = true;
  const hit = f.surface.pick(ray, 1);
  assert.equal(hit.representation, 'canopy-surface');
  assert.equal(hit.estimatedKind, 'source-supported-canopy-surface');
  assert.equal(hit.hasCrownCandidate, false);
  assert.deepEqual(hit.pixel, { x: 128, y: 128 });
  assert.equal(hit.height, 12);
  ray.origin.x = (132 / 256 - 0.5) * 100;
  assert.equal(sourceMaskAt(f.support, f.manifest, ray.origin.x, 0), 128);
  assert.equal(f.surface.pick(ray, 1), null);
  ray.origin.x = (120 / 256 - 0.5) * 100;
  assert.equal(f.surface.pick(ray, 1), null);
  f.surface.mesh.visible = false;
  ray.origin.x = 0;
  assert.equal(f.surface.pick(ray, 1), null);
  f.dispose();
});

test('canopy source heights remain immutable under seam adjustments and data modes remain unlit', () => {
  const f = fixture();
  f.surface.renderHeights[100] = 14;
  assert.equal(f.heights[100], 12);
  for (const mode of ['heatmap', 'slope']) {
    f.surface.setMode(mode);
    assert.ok(f.surface.mesh.material.isMeshBasicNodeMaterial);
    assert.equal(f.surface.mesh.material.toneMapped, false);
  }
  let disposed = false;
  f.surface.heightTexture.addEventListener('dispose', () => { disposed = true; });
  f.dispose();
  assert.equal(disposed, true);
  assert.equal(f.surface.mesh.userData.tile, null);
  assert.equal(f.surface.leases.size, 0);
});

test('canopy surface assets must be complete, bounded and aligned before publication', () => {
  const f = fixture();
  validateManifest(f.manifest);
  const missing = structuredClone(f.manifest);
  delete missing.tiles[0].canopy_height_url;
  assert.throws(() => validateManifest(missing), /canopy_height_url/);
  assert.throws(() => createSourceMask(new ArrayBuffer(1), f.manifest.source, f.node), /source-pixel grid/);
  const invalid = f.support.data.slice();
  invalid[0] = 100;
  assert.throws(() => createSourceMask(invalid.buffer, f.manifest.source, f.node), /category/);
  f.node.canopy_support.origin[0] += 1;
  assert.throws(() => validateManifest(f.manifest), /misaligned/);
  f.dispose();
});

test('unified canopy owns crown pixels too and uses source-derived smooth optical normals', () => {
  const f = fixture();
  f.manifest.source.reconstruction.trees.geometry_parameters.upper_surface = 'unified-across-crown-candidates';
  f.surface.materials.configure(f.manifest);
  f.surface.mesh.visible = true;
  const ray = new Ray(new Vector3((132 / 256 - 0.5) * 100, 30, 0), new Vector3(0, -1, 0));
  assert.equal(f.surface.pick(ray, 1).hasCrownCandidate, true);
  assert.equal(f.surface.mesh.material.flatShading, false);
  for (let row = 0; row < 67; row += 1) for (let col = 0; col < 67; col += 1) {
    f.surface.renderHeights[row * 67 + col] = 8 + col * 0.1;
  }
  f.surface.updateNormals();
  const normal = f.surface.geometry.getAttribute('normal');
  assert.ok(normal.getX(100) < 0);
  assert.ok(Math.abs(normal.getZ(100)) < 1e-6);
  assert.ok(f.heights.every((height) => height === 12));
  f.dispose();
});
