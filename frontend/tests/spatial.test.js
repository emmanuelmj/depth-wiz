import test from 'node:test';
import assert from 'node:assert/strict';
import { validateManifest, selectTiles, availableCover, ancestorIds } from '../src/3d/streaming/spatial.js';
import { makeManifest } from './fixtures.js';

test('manifest rejects invalid encodings, incomplete pyramids and external tile URLs', () => {
  assert.equal(validateManifest(makeManifest()).size, 21);
  for (const mutate of [
    (m) => { m.source.units = 'unknown'; },
    (m) => { m.height_samples = 65; },
    (m) => { m.tiles.pop(); },
    (m) => { m.tiles[0].color_url = '//example.com/color.jpg'; },
    (m) => { m.tiles[1].bounds[0] = 0.123; },
    (m) => { m.tiles[1].max_height = NaN; },
  ]) {
    const manifest = makeManifest();
    mutate(manifest);
    assert.throws(() => validateManifest(manifest));
  }
});

test('LOD cover stays non-overlapping and within the visible tile budget', () => {
  const manifest = makeManifest(4);
  const nodes = validateManifest(manifest);
  for (const maxTiles of [1, 4, 10, 16, 32]) {
    const { selected } = selectTiles(nodes, {
      ...manifest, position: { x: 0, y: 25, z: 0 }, projectionScale: 500, maxTiles,
    });
    assert.ok(selected.size <= maxTiles);
    let area = 0;
    for (const node of selected.values()) {
      area += 1 / 4 ** node.z;
      for (const ancestor of ancestorIds(node).slice(0, -1)) assert.ok(!selected.has(ancestor));
    }
    assert.ok(Math.abs(area - 1) < 1e-9);
  }
});

test('distant flat terrain stays coarse, close terrain refines, off-screen terrain is not drawn', () => {
  const manifest = makeManifest(3, { error: 0 });
  const nodes = validateManifest(manifest);
  const common = { ...manifest, projectionScale: 500, maxTiles: 32 };
  assert.equal(selectTiles(nodes, { ...common, position: { x: 0, y: 1000, z: 0 } }).selected.size, 1);
  assert.ok(selectTiles(nodes, { ...common, position: { x: 0, y: 21, z: 0 } }).selected.size > 1);
  assert.equal(selectTiles(nodes, { ...common, position: { x: 0, y: 25, z: 0 }, isVisible: () => false }).selected.size, 0);
});

test('unready children retain a complete parent cover without overlaps', () => {
  const manifest = makeManifest(2);
  const nodes = validateManifest(manifest);
  const desired = new Map(manifest.tiles.filter((n) => n.z === 2).map((n) => [n.id, n]));
  const ready = new Set(['0/0/0', '2/0/0']);
  assert.deepEqual(availableCover(nodes, desired, (id) => ready.has(id)), ['0/0/0']);
  manifest.tiles.filter((n) => n.z === 1).forEach((n) => ready.add(n.id));
  assert.equal(availableCover(nodes, desired, (id) => ready.has(id)).length, 4);
  nodes.get('1/0/0').children.forEach((id) => ready.add(id));
  const cover = availableCover(nodes, desired, (id) => ready.has(id));
  assert.equal(cover.length, 7);
  assert.ok(!cover.includes('1/0/0'));
  assert.ok(!cover.includes('0/0/0'));
});
