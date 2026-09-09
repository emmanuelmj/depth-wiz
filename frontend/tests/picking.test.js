import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { intersectTile, tileHeightAt } from '../src/3d/streaming/picking.js';
import { createTileGrid } from '../src/3d/streaming/grid.js';
import { makeManifest, heightData } from './fixtures.js';

test('displaced-grid picking returns the source pixel and unclamped height', () => {
  const manifest = makeManifest(0);
  const node = manifest.tiles[0];
  const tile = { node, heights: heightData(node, manifest) };
  const ray = new Ray(new Vector3(0, 50, 0), new Vector3(0, -1, 0));
  const hit = intersectTile(ray, tile, manifest);
  assert.deepEqual(hit.pixel, { x: 128, y: 128 });
  assert.ok(Math.abs(hit.height - 7.5) < 1e-5);
  assert.equal(hit.visitedCells, 1);
  assert.ok(Math.abs(intersectTile(ray, tile, manifest, 2).point.y - 15) < 1e-5);
});

test('oblique DDA picking is bounded, respects boundaries, and agrees with the height plane', () => {
  const manifest = makeManifest(0);
  const node = manifest.tiles[0];
  const tile = { node, heights: heightData(node, manifest) };
  for (const direction of [new Vector3(0.4, -1, 0.2), new Vector3(-0.2, -1, -0.3)]) {
    const ray = new Ray(new Vector3(0, 40, 0), direction.normalize());
    const hit = intersectTile(ray, tile, manifest);
    assert.ok(hit);
    assert.ok(hit.visitedCells <= 130);
    const expected = 5 + 3 * (hit.point.x / 100 + 0.5) + 2 * (hit.point.z / 100 + 0.5);
    assert.ok(Math.abs(hit.height - expected) < 1e-4);
  }
  assert.equal(intersectTile(new Ray(new Vector3(60, 30, 0), new Vector3(0, -1, 0)), tile, manifest), null);
  assert.equal(intersectTile(new Ray(new Vector3(0, 30, 0), new Vector3(1, 0, 0)), tile, manifest), null);
  assert.equal(tileHeightAt(tile, manifest, -0.1, 0.5), null);
});

test('neighboring guttered tiles yield identical shared-edge heights', () => {
  const manifest = makeManifest(1);
  const left = manifest.tiles.find((n) => n.id === '1/0/0');
  const right = manifest.tiles.find((n) => n.id === '1/1/0');
  const a = heightData(left, manifest), b = heightData(right, manifest);
  for (let row = 1; row <= 65; row += 1) assert.equal(a[row * 67 + 65], b[row * 67 + 1]);
});

test('ground following matches rendered triangles, not a bilinear saddle', () => {
  const manifest = makeManifest(0);
  const node = manifest.tiles[0];
  const heights = new Float32Array(67 * 67);
  heights[2 * 67 + 2] = 20;
  const tile = { node, heights };
  for (const [fraction, expected] of [[0.5, 0], [0.75, 10]]) {
    const u = fraction / 64, v = fraction / 64;
    assert.equal(tileHeightAt(tile, manifest, u, v), expected);
    const ray = new Ray(new Vector3((u - 0.5) * 100, 50, (v - 0.5) * 100), new Vector3(0, -1, 0));
    assert.ok(Math.abs(intersectTile(ray, tile, manifest).height - expected) < 1e-6);
  }
});

test('shared tile grid contains only the sampled surface, not artificial skirt walls', () => {
  const grid = createTileGrid();
  assert.equal(grid.userData.surfaceTriangles, 8192);
  assert.equal(grid.userData.triangles, 8192);
  assert.equal(grid.getAttribute('position').count, 65 * 65);
  assert.equal(grid.getAttribute('skirt'), undefined);
  assert.ok(grid.getAttribute('position').array.every(Number.isFinite));
  grid.dispose();
});
