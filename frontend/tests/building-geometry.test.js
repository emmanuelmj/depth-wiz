import test from 'node:test';
import assert from 'node:assert/strict';
import { createBuildingGeometry, evaluatePlane, validateBuildingPayload } from '../src/3d/streaming/buildingGeometry.js';
import { triangulateCoplanarPieces } from '../src/3d/streaming/buildingRoofTessellation.js';
import { makeManifest } from './fixtures.js';

function fixture(roof = {}) {
  return {
    version: 1, representation: 'building-meshes',
    objects: [{
      id: 'input-building', kind: 'building',
      polygon: [[32, 32], [160, 32], [160, 160], [32, 160]],
      holes: [[[64, 64], [64, 96], [96, 96], [96, 64]]],
      roof_fit: { model: 'robust-plane', coefficients: [12, 0, 0], origin_px: [0, 0],
        scale_px: [256, 256], hinge: null, height_range: [0, 30], ...roof },
      foundation_fit: { coefficients: [1, 0.2, 0.1], origin_px: [0, 0],
        scale_px: [256, 256], height_range: [0, 2] },
    }],
  };
}

function gridFixture() {
  const payload = fixture({
    model: 'interior-supported-grid', origin_px: [96, 96], scale_px: [64, 64], height_range: [10, 22],
    grid: { x: [32, 96, 160], y: [32, 96, 160], heights: [10, 14, 10, 14, 22, 14, 10, 14, 10] },
  });
  delete payload.objects[0].roof_fit.coefficients;
  delete payload.objects[0].roof_fit.hinge;
  return payload;
}

function partitionFixture(payload = fixture()) {
  const building = payload.objects[0];
  building.boundary_edges = [building.polygon, ...building.holes].flatMap((ring) =>
    ring.map((point, index) => [point, ring[(index + 1) % ring.length]]));
  building.footprint_parts = [
    { polygon: [[32, 32], [128, 32], [128, 160], [32, 160]], holes: building.holes },
    { polygon: [[128, 32], [160, 32], [160, 160], [128, 160]], holes: [] },
  ];
  delete building.polygon;
  delete building.holes;
  return payload;
}

function inspectRoof(geometry, manifest, expectedFit) {
  const expanded = geometry.toNonIndexed();
  const p = expanded.attributes.position.array;
  const h = expanded.attributes.nativeHeight.array;
  const normals = expanded.attributes.normal.array;
  let area = 0;
  for (let i = 0; i < p.length; i += 9) {
    const a = [p[i], p[i + 2]], b = [p[i + 3], p[i + 5]], c = [p[i + 6], p[i + 8]];
    area += Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
    const x = ((a[0] + b[0] + c[0]) / 3 / manifest.world.width + 0.5) * 256;
    const y = ((a[1] + b[1] + c[1]) / 3 / manifest.world.depth + 0.5) * 256;
    assert.ok(!(x > 64 + 1e-5 && x < 96 - 1e-5 && y > 64 + 1e-5 && y < 96 - 1e-5), 'Courtyard must remain open');
    const actual = (h[i / 3] + h[i / 3 + 1] + h[i / 3 + 2]) / 3;
    assert.ok(Math.abs(actual - evaluatePlane(expectedFit, [x, y])) < 1e-4, 'Roof triangles must obey plane/ridge/clamp equations');
    assert.ok(normals[i + 1] > 0, 'Roof triangles face up');
  }
  expanded.dispose();
  return area;
}

test('actual roof and vertical wall buffers follow irregular source geometry and preserve courtyard holes', () => {
  const manifest = makeManifest(0), payload = fixture();
  const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  assert.ok(geometry.roof && geometry.wall);
  assert.ok(geometry.wall.attributes.normal.array.some((value, i) => i % 3 !== 1 && Math.abs(value) > 0.9));
  const area = inspectRoof(geometry.roof, manifest, payload.objects[0].roof_fit);
  assert.ok(Math.abs(area - (128 * 128 - 32 * 32) * (100 / 256) ** 2) < 1e-5);
  assert.ok(geometry.roof.userData.buildingIds.every((id) => id === 'input-building'));
  Object.values(geometry).forEach((g) => g.dispose());
});

test('clipped neighboring mesh parts cover exactly one building, without internal tile-cut walls', () => {
  const manifest = makeManifest(1), payload = fixture();
  let area = 0;
  for (const node of manifest.tiles.filter((n) => n.z === 1)) {
    const geometry = createBuildingGeometry(payload, manifest, node);
    if (geometry.roof) {
      area += inspectRoof(geometry.roof, manifest, payload.objects[0].roof_fit);
      for (const value of geometry.roof.attributes.tileUV.array) assert.ok(value >= -1e-6 && value <= 1 + 1e-6);
    }
    if (geometry.wall) {
      const expanded = geometry.wall.toNonIndexed();
      const p = expanded.attributes.position.array;
      for (let i = 0; i < p.length; i += 9) {
        assert.ok(![p[i], p[i + 3], p[i + 6]].every((x) => Math.abs(x) < 1e-7), 'No manufactured wall along the X tile cut');
        assert.ok(![p[i + 2], p[i + 5], p[i + 8]].every((z) => Math.abs(z) < 1e-7), 'No manufactured wall along the Z tile cut');
      }
      expanded.dispose();
    }
    Object.values(geometry).forEach((g) => g.dispose());
  }
  assert.ok(Math.abs(area - (128 * 128 - 32 * 32) * (100 / 256) ** 2) < 1e-5);
});

test('different source footprints produce different roof geometry, including concave L-shaped buildings', () => {
  const manifest = makeManifest(0);
  const payload = fixture();
  payload.objects[0].polygon = [[32, 32], [80, 32], [80, 64], [64, 64], [64, 120], [32, 120]];
  payload.objects[0].holes = [];
  const first = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  const expanded = first.roof.toNonIndexed();
  const positions = expanded.attributes.position.array;
  for (let i = 0; i < positions.length; i += 9) {
    const x = ((positions[i] + positions[i + 3] + positions[i + 6]) / 3 / 100 + 0.5) * 256;
    const y = ((positions[i + 2] + positions[i + 5] + positions[i + 8]) / 3 / 100 + 0.5) * 256;
    assert.ok(!(x > 64 && y > 64), 'A concave footprint must not become its bounding box');
  }
  expanded.dispose();
  payload.objects[0].polygon = payload.objects[0].polygon.map(([x, y]) => [x + 60, y + 40]);
  const second = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  assert.notDeepEqual(first.roof.attributes.position.array, second.roof.attributes.position.array);
  assert.ok(Math.abs(second.roof.boundingBox.min.x - first.roof.boundingBox.min.x - 60 / 256 * 100) < 1e-6);
  for (const geometry of [...Object.values(first), ...Object.values(second)]) geometry.dispose();
});

test('roof tessellation respects pitched ridges and clamped height sections instead of stretching a heightmap', () => {
  const manifest = makeManifest(1);
  const payload = fixture({
    model: 'continuous-two-plane', coefficients: [10, 20, 0, -40],
    hinge: [1, 0, 0.375], height_range: [14, 16],
  });
  for (const node of manifest.tiles) {
    const geometry = createBuildingGeometry(payload, manifest, node);
    if (geometry.roof) inspectRoof(geometry.roof, manifest, payload.objects[0].roof_fit);
    Object.values(geometry).forEach((g) => g.dispose());
  }
});

test('interior-supported local grids preserve curved roofs, exact holes and neighboring tile coverage', () => {
  const manifest = makeManifest(1), payload = gridFixture();
  let area = 0;
  for (const node of manifest.tiles) {
    const geometry = createBuildingGeometry(payload, manifest, node);
    if (geometry.roof) {
      const covered = inspectRoof(geometry.roof, manifest, payload.objects[0].roof_fit);
      if (node.z === 1) area += covered;
      assert.ok(Math.max(...geometry.roof.attributes.nativeHeight.array) > 14);
      assert.equal(geometry.roof.userData.buildingIds.length, geometry.roof.index.count / 3);
    }
    Object.values(geometry).forEach((g) => g.dispose());
  }
  assert.ok(Math.abs(area - (128 * 128 - 32 * 32) * (100 / 256) ** 2) < 1e-5);
});

test('exact footprint partitions retain one parent id and emit no internal partition walls', () => {
  const manifest = makeManifest(0);
  for (const payload of [partitionFixture(), partitionFixture(gridFixture())]) {
    const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
    const area = inspectRoof(geometry.roof, manifest, payload.objects[0].roof_fit);
    assert.ok(Math.abs(area - (128 * 128 - 32 * 32) * (100 / 256) ** 2) < 1e-5);
    assert.deepEqual([...new Set(geometry.roof.userData.buildingIds)], ['input-building']);
    assert.deepEqual([...new Set(geometry.wall.userData.buildingIds)], ['input-building']);
    const expanded = geometry.wall.toNonIndexed(), positions = expanded.attributes.position.array;
    for (let i = 0; i < positions.length; i += 9) {
      assert.ok(![positions[i], positions[i + 3], positions[i + 6]].every((x) => Math.abs(x) < 1e-7),
        'The X=128 footprint partition must not manufacture a vertical wall');
    }
    expanded.dispose();
    for (const value of Object.values(geometry)) {
      assert.ok(value.index.count > value.attributes.position.count);
      assert.equal(value.userData.buildingIds.length, value.index.count / 3);
      value.dispose();
    }
  }
});

test('coplanar union removes T-junction seams without filling holes or joining point-touch components', () => {
  const rectangle = (x0, y0, x1, y1) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const triangleArea = (points) => {
    const [a, b, c] = points;
    return Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
  };
  const tiled = [rectangle(0, 0, 2, 4), ...Array.from({ length: 4 }, (_, y) => rectangle(2, y, 4, y + 1))];
  const merged = triangulateCoplanarPieces(tiled);
  assert.equal(merged.length, 2, 'A long edge cancels all shorter matching partition edges');
  assert.equal(merged.reduce((sum, triangle) => sum + triangleArea(triangle), 0), 16);
  const donut = triangulateCoplanarPieces([
    rectangle(0, 0, 4, 1), rectangle(0, 1, 1, 3), rectangle(3, 1, 4, 3), rectangle(0, 3, 4, 4),
  ]);
  assert.equal(donut.reduce((sum, triangle) => sum + triangleArea(triangle), 0), 12);
  for (const triangle of donut) {
    const x = triangle.reduce((sum, p) => sum + p[0] / 3, 0), y = triangle.reduce((sum, p) => sum + p[1] / 3, 0);
    assert.ok(!(x > 1 && x < 3 && y > 1 && y < 3), 'The hole is never replaced by a hull');
  }
  const touching = triangulateCoplanarPieces([rectangle(0, 0, 1, 1), rectangle(1, 1, 2, 2)]);
  assert.equal(touching.reduce((sum, triangle) => sum + triangleArea(triangle), 0), 2);
});

test('many exact roof partitions collapse to the same two roof triangles, retaining the real outer walls', () => {
  const manifest = makeManifest(0), payload = gridFixture(), building = payload.objects[0];
  building.roof_fit.grid = { x: [32, 160], y: [32, 160], heights: [12, 12, 12, 12] };
  building.roof_fit.height_range = [12, 12];
  building.boundary_edges = building.polygon.map((point, index) => [point, building.polygon[(index + 1) % 4]]);
  building.footprint_parts = Array.from({ length: 256 }, (_, index) => {
    const x = 32 + index % 16 * 8, y = 32 + Math.floor(index / 16) * 8;
    return { polygon: [[x, y], [x + 8, y], [x + 8, y + 8], [x, y + 8]], holes: [] };
  });
  delete building.polygon;
  delete building.holes;
  const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  assert.equal(geometry.roof.index.count, 6);
  assert.equal(geometry.roof.attributes.position.count, 4);
  assert.equal(geometry.wall.index.count, 24);
  assert.deepEqual([...new Set(geometry.roof.userData.buildingIds)], ['input-building']);
  Object.values(geometry).forEach((value) => value.dispose());
});

test('a wavy eave is one exact vertical wall polygon, without redundant foundation subdivisions', () => {
  const manifest = makeManifest(0), payload = gridFixture(), building = payload.objects[0];
  building.polygon = [[32, 32], [224, 32], [224, 160], [32, 160]];
  building.holes = [];
  building.roof_fit.grid = { x: [32, 96, 160, 224], y: [32, 160], heights: [10, 18, 12, 20, 10, 18, 12, 20] };
  building.roof_fit.height_range = [10, 20];
  building.foundation_fit = { ...building.foundation_fit, coefficients: [0, 0, 0], height_range: [0, 0] };
  const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  assert.equal(geometry.wall.index.count / 3, 12, 'Retain every eave kink, not two triangles for every roof interval');
  const positions = geometry.wall.attributes.position;
  let area = 0;
  for (let face = 0; face < geometry.wall.index.count; face += 3) {
    const [a, b, c] = [0, 1, 2].map((vertex) => {
      const index = geometry.wall.index.getX(face + vertex);
      return [positions.getX(index), positions.getY(index), positions.getZ(index)];
    });
    const u = b.map((value, axis) => value - a[axis]), v = c.map((value, axis) => value - a[axis]);
    area += Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
  }
  const expected = (5760 * manifest.world.width / 256 + 3840 * manifest.world.depth / 256) * manifest.world.height_scale;
  assert.ok(Math.abs(area - expected) < 1e-5, 'Concave eave sections must not be filled by a hull');
  Object.values(geometry).forEach((value) => value.dispose());
});

test('malformed grids, ambiguous partition footprints and inverted interior roofs are rejected', () => {
  const manifest = makeManifest(0);
  const invalidGrid = gridFixture();
  invalidGrid.objects[0].roof_fit.grid.x[1] = 32;
  assert.throws(() => validateBuildingPayload(invalidGrid, manifest), /Invalid building/);
  const invalidHeights = gridFixture();
  invalidHeights.objects[0].roof_fit.grid.heights.pop();
  assert.throws(() => validateBuildingPayload(invalidHeights, manifest), /Invalid building/);
  const ambiguous = partitionFixture();
  ambiguous.objects[0].polygon = [[32, 32], [160, 32], [160, 160], [32, 160]];
  assert.throws(() => validateBuildingPayload(ambiguous, manifest), /Invalid building boundary/);
  const missingBoundary = partitionFixture();
  missingBoundary.objects[0].boundary_edges = [];
  assert.throws(() => validateBuildingPayload(missingBoundary, manifest), /Invalid building boundary/);
  const inverted = gridFixture();
  inverted.objects[0].holes = [];
  inverted.objects[0].roof_fit.grid.heights[4] = -2;
  inverted.objects[0].roof_fit.height_range[0] = -2;
  assert.throws(() => createBuildingGeometry(inverted, manifest, manifest.tiles[0]), /Inverted building roof/);
});

test('malformed or inverted building data is an explicit error, not generic replacement houses', () => {
  const manifest = makeManifest(0);
  const invalid = fixture();
  invalid.objects[0].foundation_fit.coefficients[0] = 30;
  invalid.objects[0].foundation_fit.height_range = [30, 30];
  assert.throws(() => createBuildingGeometry(invalid, manifest, manifest.tiles[0]), /Inverted/);
  invalid.objects[0].roof_fit.coefficients[0] = NaN;
  assert.throws(() => validateBuildingPayload(invalid, manifest), /Invalid building/);
  assert.throws(() => validateBuildingPayload({ version: 1, representation: 'outline-only', objects: [] }, manifest), /Invalid building/);
});

test('building buffers share vertices without merging sharp roof and wall faces', () => {
  const manifest = makeManifest(0), payload = fixture();
  const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  for (const [kind, mesh] of Object.entries(geometry)) {
    assert.ok(mesh.index.count > mesh.attributes.position.count);
    assert.equal(mesh.userData.buildingIds.length, mesh.index.count / 3);
    assert.equal(mesh.userData.requiresFlatShading, kind === 'roof');
    mesh.dispose();
  }
});

test('dense valid footprints fit through vertex reuse rather than dropping buildings', () => {
  const manifest = makeManifest(0), payload = fixture();
  const original = payload.objects[0];
  payload.objects = Array.from({ length: 64 }, (_, index) => {
    const x = index % 8 * 32 + 1, y = Math.floor(index / 8) * 32 + 1;
    const corners = [[x, y], [x + 30, y], [x + 30, y + 30], [x, y + 30]];
    const inward = [[0, 0.25], [-0.25, 0], [0, -0.25], [0.25, 0]];
    const polygon = corners.flatMap((a, edge) => {
      const b = corners[(edge + 1) % 4];
      return Array.from({ length: 60 }, (_, step) => [
        a[0] + (b[0] - a[0]) * step / 60 + (step % 2 ? inward[edge][0] : 0),
        a[1] + (b[1] - a[1]) * step / 60 + (step % 2 ? inward[edge][1] : 0),
      ]);
    });
    return { ...original, id: `dense-${index}`, polygon, holes: [],
      roof_fit: { ...original.roof_fit, height_range: [12, 12] } };
  });
  const geometry = createBuildingGeometry(payload, manifest, manifest.tiles[0]);
  const vertices = Object.values(geometry).reduce((sum, value) => sum + value.attributes.position.count, 0);
  const indices = Object.values(geometry).reduce((sum, value) => sum + value.index.count, 0);
  assert.ok(indices > 80000, 'The old duplicated-vertex layout must exceed its limit for this fixture');
  assert.ok(vertices <= 80000);
  assert.ok(vertices < 50000, 'Flat-shaded pixel-step wall corners share positions, rather than exhausting the root mesh budget');
  assert.equal(new Set(geometry.roof.userData.buildingIds).size, 64);
  Object.values(geometry).forEach((value) => value.dispose());
});
