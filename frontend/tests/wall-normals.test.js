import test from 'node:test';
import assert from 'node:assert/strict';
import { boundaryNormals } from '../src/3d/streaming/wallNormals.js';
import { makeManifest } from './fixtures.js';

test('pixel staircases shade as one diagonal facade instead of alternating bright and dark strips', () => {
  const edges = [];
  for (let i = 0; i < 20; i += 1) edges.push([[i, i], [i + 1, i]], [[i + 1, i], [i + 1, i + 1]]);
  const manifest = makeManifest();
  const normal = boundaryNormals(edges, manifest.source, manifest.world);
  for (let i = 6; i < edges.length - 6; i += 1) {
    const n = normal(i, 0);
    assert.ok(Math.abs(n[0] - Math.SQRT1_2) < 1e-6);
    assert.ok(Math.abs(n[2] + Math.SQRT1_2) < 1e-6);
  }
});

test('large true building corners remain sharp and tile clipping cannot change their normals', () => {
  const edges = [[[0, 0], [20, 0]], [[20, 0], [20, 20]], [[20, 20], [0, 20]], [[0, 20], [0, 0]]];
  const manifest = makeManifest(), normal = boundaryNormals(edges, manifest.source, manifest.world);
  assert.deepEqual(normal(0, 1), [0, 0, -1]);
  assert.deepEqual(normal(1, 0), [1, 0, -0]);
  assert.deepEqual(normal(0, .37), [0, 0, -1]);
});
