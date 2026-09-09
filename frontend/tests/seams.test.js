import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { stitchTileEdges } from '../src/3d/streaming/seams.js';
import { intersectTile, tileHeightAt } from '../src/3d/streaming/picking.js';
import { makeManifest, heightData } from './fixtures.js';

const sample = (u, v) => 9 + Math.sin(u * 113) * 6 + Math.cos(v * 137) * 3;
function tile(manifest, id) {
  const node = manifest.tiles.find((node) => node.id === id);
  return { node, heights: heightData(node, manifest, sample) };
}
function apply(tiles, prepared) {
  for (const item of tiles) {
    const result = prepared.get(item.node.id);
    item.renderHeights = result.heights;
    item.renderMinHeight = result.min;
    item.renderMaxHeight = result.max;
  }
}

test('fine terrain edges follow coarse triangles without editing native samples or interiors', () => {
  const manifest = makeManifest(3);
  const tiles = ['1/0/0', '3/4/0', '3/4/1', '3/4/2', '3/4/3'].map((id) => tile(manifest, id));
  const original = tiles.map((item) => item.heights.slice());
  const prepared = stitchTileEdges(tiles, manifest);
  apply(tiles, prepared);
  let changes = 0;
  for (const [index, item] of tiles.entries()) {
    assert.deepEqual(item.heights, original[index]);
    for (let row = 2; row < 65; row += 1) for (let col = 2; col < 65; col += 1) {
      assert.equal(item.renderHeights[row * 67 + col], item.heights[row * 67 + col]);
    }
    changes += prepared.get(item.node.id).modified;
    if (index === 0) continue;
    const [, v0, , v1] = item.node.bounds;
    for (let i = 0; i <= 128; i += 1) {
      const v = v0 + i / 128 * (v1 - v0);
      assert.ok(Math.abs(tileHeightAt(item, manifest, 0.5, v) - tileHeightAt(tiles[0], manifest, 0.5, v)) < 2e-5);
    }
  }
  assert.ok(changes > 0);
});

test('mixed-level corners and T junctions agree independent of input tile order', () => {
  const manifest = makeManifest(3);
  const tiles = ['1/0/0', '1/1/0', '2/0/2', '2/1/2', '2/0/3', '2/1/3',
    '3/4/4', '3/5/4', '3/4/5', '3/5/5', '2/3/2', '2/2/3', '2/3/3'].map((id) => tile(manifest, id));
  const forward = stitchTileEdges(tiles, manifest);
  const reverse = stitchTileEdges([...tiles].reverse(), manifest);
  for (const [id, result] of forward) assert.deepEqual(result.heights, reverse.get(id).heights);
  apply(tiles, forward);
  let comparisons = 0;
  for (let i = 0; i <= 256; i += 1) {
    for (const [u, v] of [[0.5, i / 256], [i / 256, 0.5], [0.625, i / 256], [i / 256, 0.625]]) {
      const touching = tiles.filter((item) => {
        const [u0, v0, u1, v1] = item.node.bounds;
        return u >= u0 && u <= u1 && v >= v0 && v <= v1;
      });
      if (touching.length < 2) continue;
      const values = touching.map((item) => tileHeightAt(item, manifest, u, v));
      assert.ok(Math.max(...values) - Math.min(...values) < 2e-5, `${u},${v}: ${values}`);
      comparisons += 1;
    }
  }
  assert.ok(comparisons > 300);
});

test('equal-level and scene-boundary vertices remain native, with no edge walls', () => {
  const manifest = makeManifest(1);
  const tiles = manifest.tiles.filter((node) => node.z === 1).map((node) => tile(manifest, node.id));
  for (const [id, result] of stitchTileEdges(tiles, manifest)) {
    assert.equal(result.modified, 0);
    assert.deepEqual(result.heights, tiles.find((item) => item.node.id === id).heights);
  }
  const overview = tile(manifest, '0/0/0');
  assert.equal(stitchTileEdges([overview], manifest).get('0/0/0').modified, 0);
});

test('refinement restores native edges and picking uses the displayed seam heights', () => {
  const manifest = makeManifest(2);
  const coarse = tile(manifest, '1/0/0'), fine = tile(manifest, '2/2/0');
  apply([coarse, fine], stitchTileEdges([coarse, fine], manifest));
  const u = 0.5, v = 1 / 256;
  const height = tileHeightAt(fine, manifest, u, v);
  const ray = new Ray(new Vector3((u - 0.5) * 100, 100, (v - 0.5) * 100), new Vector3(0, -1, 0));
  const hit = intersectTile(ray, fine, manifest);
  assert.ok(hit && Math.abs(hit.height - height) < 1e-5);
  const peer = tile(manifest, '2/1/0');
  apply([peer, fine], stitchTileEdges([peer, fine], manifest));
  assert.deepEqual(fine.renderHeights, fine.heights);
});
