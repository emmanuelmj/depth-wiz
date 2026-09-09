import test from 'node:test';
import assert from 'node:assert/strict';
import { createBuildingBatches } from '../src/3d/streaming/buildingBatches.js';
import { makeManifest } from './fixtures.js';

function payload() {
  return { version: 1, representation: 'building-meshes',
    objects: Array.from({ length: 128 }, (_, index) => {
      const x = index % 16 * 16 + 1, y = Math.floor(index / 16) * 30 + 1;
      const corners = [[x, y], [x + 14, y], [x + 14, y + 22], [x, y + 22]];
      const inward = [[0, .1], [-.1, 0], [0, -.1], [.1, 0]];
      const polygon = corners.flatMap((a, edge) => {
        const b = corners[(edge + 1) % 4];
        return Array.from({ length: 60 }, (_, step) => [
          a[0] + (b[0] - a[0]) * step / 60 + (step % 2 ? inward[edge][0] : 0),
          a[1] + (b[1] - a[1]) * step / 60 + (step % 2 ? inward[edge][1] : 0),
        ]);
      });
      return { id: `bounded-${index}`, kind: 'building', polygon, holes: [],
        roof_fit: { model: 'robust-plane', coefficients: [12, 0, 0], origin_px: [0, 0], scale_px: [256, 256],
          height_range: [12, 12], hinge: null },
        foundation_fit: { coefficients: [0, 0, 0], origin_px: [0, 0], scale_px: [256, 256], height_range: [0, 0] } };
    }),
  };
}

test('dense tiles retain every building through bounded material batches', () => {
  const manifest = makeManifest(0);
  const batches = createBuildingBatches(payload(), manifest, manifest.tiles[0], 32 * 1048576);
  let vertices = 0;
  const ids = new Set();
  for (const { geometry } of batches) {
    vertices += geometry.attributes.position.count;
    assert.ok(geometry.attributes.position.count <= 80000);
    assert.ok(geometry.index.count / 3 <= 80000);
    for (const id of geometry.userData.buildingIds) ids.add(id);
    geometry.dispose();
  }
  assert.ok(vertices > 80000, 'This tile must exceed the old combined roof/wall limit');
  assert.equal(ids.size, 128);
});

test('batching cannot bypass a tile allocation budget', () => {
  const manifest = makeManifest(0);
  assert.throws(() => createBuildingBatches(payload(), manifest, manifest.tiles[0], 1024), /allocation budget/);
});
