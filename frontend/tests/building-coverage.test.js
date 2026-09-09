import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { createBuildingCoverage, coverageAt } from '../src/3d/streaming/buildingCoverage.js';
import { intersectTile } from '../src/3d/streaming/picking.js';
import { makeManifest } from './fixtures.js';

const payload = { objects: [{
  polygon: [[63.5, 47.5], [179.5, 47.5], [179.5, 179.5], [63.5, 179.5]],
  holes: [[[79.5, 79.5], [79.5, 99.5], [99.5, 99.5], [99.5, 79.5]]],
}] };

test('terrain cutouts follow native building footprints and preserve courtyard pixels', () => {
  const manifest = makeManifest(1);
  const world = (pixel) => (pixel / 256 - 0.5) * 100;
  for (const node of manifest.tiles) {
    const mask = createBuildingCoverage(payload, manifest, node);
    for (let y = Math.ceil(node.bounds[1] * 256); y < node.bounds[3] * 256; y += 1) {
      for (let x = Math.ceil(node.bounds[0] * 256); x < node.bounds[2] * 256; x += 1) {
        const building = x >= 64 && x <= 179 && y >= 48 && y <= 179;
        const hole = x >= 80 && x <= 99 && y >= 80 && y <= 99;
        assert.equal(coverageAt(mask, manifest, world(x), world(y)), building && !hole);
      }
    }
    mask.texture.dispose();
  }
});

test('a coarse terrain triangle cannot win picking through a replacement building cutout', () => {
  const manifest = makeManifest(0), node = manifest.tiles[0];
  const coverage = createBuildingCoverage(payload, manifest, node);
  const tile = { node, heights: new Float32Array(67 * 67).fill(15) };
  const ray = new Ray(new Vector3(0, 30, 0), new Vector3(0, -1, 0));
  assert.equal(intersectTile(ray, tile, manifest).height, 15);
  assert.equal(intersectTile(ray, tile, manifest, 1,
    (point) => !coverageAt(coverage, manifest, point.x, point.z)), null);
  coverage.texture.dispose();
});

test('partitioned parent footprints produce the same native cutout with all holes retained', () => {
  const manifest = makeManifest(1);
  const partitioned = { objects: [{
    footprint_parts: [
      { polygon: [[63.5, 47.5], [127.5, 47.5], [127.5, 179.5], [63.5, 179.5]], holes: payload.objects[0].holes },
      { polygon: [[127.5, 47.5], [179.5, 47.5], [179.5, 179.5], [127.5, 179.5]], holes: [] },
    ],
  }] };
  for (const node of manifest.tiles) {
    const original = createBuildingCoverage(payload, manifest, node);
    const parts = createBuildingCoverage(partitioned, manifest, node);
    assert.deepEqual(parts.data, original.data);
    original.texture.dispose();
    parts.texture.dispose();
  }
});
