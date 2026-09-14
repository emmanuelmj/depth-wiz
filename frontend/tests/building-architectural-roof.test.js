import test from 'node:test';
import assert from 'node:assert/strict';
import { architecturalRoof } from '../src/3d/streaming/architecturalRoof.js';
import { createBuildingGeometry, evaluatePlane } from '../src/3d/streaming/buildingGeometry.js';
import { makeManifest } from './fixtures.js';

function grid(heights, extra = {}) {
  return { model: 'interior-supported-grid', origin_px: [128, 128], scale_px: [96, 96],
    height_range: [Math.min(...heights), Math.max(...heights)],
    grid: { x: [32, 128, 224], y: [32, 128, 224], heights }, ...extra };
}

test('architectural planarity cannot erase supported ridges, valleys or small lower wings', () => {
  for (const heights of [
    [10, 16, 10, 10, 16, 10, 10, 16, 10],
    [16, 10, 16, 16, 10, 16, 16, 10, 16],
    [16, 16, 16, 16, 16, 16, 16, 16, 10],
    [10, 13, 10, 13, 16, 13, 10, 13, 10],
  ]) {
    const fit = grid(heights), original = structuredClone(fit);
    assert.equal(architecturalRoof(fit), fit);
    assert.deepEqual(fit, original);
  }
});

test('small deviations can be regularized within the source roughness, not by an absolute height fraction', () => {
  const heights = [12, 12.02, 12, 12.02, 12.04, 12.02, 12, 12.02, 12];
  const unsupported = grid(heights);
  assert.equal(architecturalRoof(unsupported), unsupported, 'Without a noise estimate the variation is retained');
  const supported = grid(heights, { source_fit: { local_roughness_estimate_native: .02 } });
  const plane = architecturalRoof(supported);
  assert.equal(plane.model, 'robust-plane');
  assert.ok(plane.coefficients.slice(1).every((value) => Math.abs(value) < 1e-12));
  const shifted = grid(heights.map((height) => height + 1000));
  assert.equal(architecturalRoof(shifted), shifted, 'A terrain datum does not make nonplanarity safe to discard');
});

test('the planar deviation bound holds between nonuniform grid controls, not just at samples', () => {
  const x = [32, 80, 224], y = [32, 200, 224];
  const heights = y.flatMap((py, row) => x.map((px, column) => 10 + px * .02 + py * .01 +
    (row === 1 && column === 1 ? .04 : 0)));
  const fit = grid(heights, { grid: { x, y, heights } }), original = structuredClone(fit);
  const plane = architecturalRoof(fit);
  assert.equal(plane.model, 'robust-plane');
  const tolerance = (Math.max(...heights) - Math.min(...heights)) * .03;
  for (let py = 32; py <= 224; py += 3) {
    for (let px = 32; px <= 224; px += 3) {
      assert.ok(Math.abs(evaluatePlane(fit, [px, py]) - evaluatePlane(plane, [px, py])) <= tolerance + 1e-8);
    }
  }
  assert.deepEqual(fit, original);
});

test('source-shape retention is identical across footprint partitions, courtyards and tile clips', () => {
  const fit = grid([10, 13, 10, 13, 16, 13, 10, 13, 10]);
  const polygon = [[32, 32], [224, 32], [224, 224], [32, 224]];
  const holes = [[[64, 64], [64, 96], [96, 96], [96, 64]]];
  const base = { id: 'complex-roof', kind: 'building', roof_fit: fit,
    foundation_fit: { coefficients: [2, .1, .2], origin_px: [0, 0], scale_px: [256, 256], height_range: [2, 3] } };
  const shapes = [
    { ...base, polygon, holes },
    { ...base, footprint_parts: [
      { polygon: [[32, 32], [128, 32], [128, 224], [32, 224]], holes },
      { polygon: [[128, 32], [224, 32], [224, 224], [128, 224]], holes: [] },
    ], boundary_edges: [polygon, ...holes].flatMap((ring) => ring.map((a, i) => [a, ring[(i + 1) % ring.length]])) },
  ];
  const manifest = makeManifest(1);
  for (const building of shapes) {
    for (const tile of manifest.tiles) {
      const result = createBuildingGeometry({ version: 1, representation: 'building-meshes', objects: [building] }, manifest, tile);
      for (const geometry of Object.values(result)) {
        assert.deepEqual(geometry.attributes.architecturalHeight.array, geometry.attributes.nativeHeight.array);
        assert.equal(geometry.userData.buildingIds.length, geometry.index.count / 3);
        geometry.dispose();
      }
    }
  }
});

test('already supported planes and hinges are unchanged by the architectural control', () => {
  for (const fit of [
    { model: 'robust-plane', coefficients: [12, 1, 2] },
    { model: 'continuous-two-plane', coefficients: [12, 1, 2, -4], hinge: [1, 0, 0] },
  ]) assert.equal(architecturalRoof(fit), fit);
});
