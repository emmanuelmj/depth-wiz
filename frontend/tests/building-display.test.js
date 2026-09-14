import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { BuildingMaterials, BuildingMeshes } from '../src/3d/streaming/BuildingMeshes.js';
import { TerrainMaterials } from '../src/3d/streaming/materials.js';
import { evaluatePlane } from '../src/3d/streaming/buildingGeometry.js';
import { makeManifest } from './fixtures.js';

function fixture() {
  const manifest = makeManifest(0);
  manifest.world.height_offset = 100;
  manifest.height_range = [100, 120];
  const payload = { version: 1, representation: 'building-meshes', objects: [{
    id: 'roof', kind: 'building', polygon: [[32, 32], [224, 32], [224, 224], [32, 224]], holes: [],
    roof_fit: { coefficients: [112, 0, 0], origin_px: [0, 0], scale_px: [256, 256],
      height_range: [112, 112], hinge: null },
    foundation_fit: { coefficients: [102, 2, 1], origin_px: [0, 0], scale_px: [256, 256], height_range: [102, 105] },
  }] };
  const terrain = new TerrainMaterials({}, manifest);
  const materials = new BuildingMaterials(terrain.dummyColor, manifest);
  const tile = { node: manifest.tiles[0], bitmap: { width: 258, height: 258 }, colorTexture: terrain.dummyColor };
  return { manifest, payload, terrain, materials, tile };
}

test('2x buildings scale above each foundation, not world zero, and keep unscaled heights', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  materials.setHeightFactor(2);
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  buildings.group.visible = true;
  for (const mesh of buildings.meshes) {
    const { position, nativeHeight, foundationHeight } = mesh.geometry.attributes;
    for (let i = 0; i < position.count; i += 1) {
      const original = nativeHeight.getX(i), base = foundationHeight.getX(i);
      const displayed = position.getY(i) + manifest.world.height_offset;
      assert.ok(Math.abs(displayed - (base + 2 * (original - base))) < 1e-5);
      if (Math.abs(original - base) < 1e-5) assert.ok(Math.abs(displayed - base) < 1e-5);
    }
  }
  const hit = buildings.pick(new Ray(new Vector3(0, 100, 0), new Vector3(0, -1, 0)));
  assert.ok(Math.abs(hit.height - 120.5) < 1e-5);
  assert.ok(Math.abs(hit.foundationHeight - 103.5) < 1e-5);
  assert.ok(Math.abs(hit.height - hit.foundationHeight - 17) < 1e-5);
  assert.equal(hit.buildingHeightFactor, 2);
  assert.ok(buildings.boundsById.get('roof').max.y > 20);
  buildings.setHeightFactor(1);
  assert.ok(Math.abs(buildings.pick(new Ray(new Vector3(0, 100, 0), new Vector3(0, -1, 0))).height - 112) < 1e-5);
  assert.ok(Math.abs(buildings.pick(new Ray(new Vector3(0, 100, 0), new Vector3(0, -1, 0))).foundationHeight - 103.5) < 1e-5);
  assert.equal(payload.objects[0].roof_fit.coefficients[0], 112);
  buildings.dispose();
  materials.dispose();
  terrain.dispose();
});

test('crisp building presentation is reversible without changing roof fits', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  const original = buildings.meshes.map((mesh) => mesh.geometry.attributes.nativeHeight.array.slice());
  materials.crisp = true;
  buildings.setMode('optical');
  assert.equal(buildings.meshes.find((mesh) => mesh.userData.kind === 'roof').material.flatShading, true);
  assert.ok(buildings.meshes.every((mesh) => mesh.material.isMeshStandardNodeMaterial));
  materials.crisp = false;
  buildings.setMode('optical');
  assert.equal(buildings.meshes.find((mesh) => mesh.userData.kind === 'wall').material.flatShading, false);
  buildings.meshes.forEach((mesh, i) => assert.deepEqual(mesh.geometry.attributes.nativeHeight.array, original[i]));
  buildings.dispose();
  materials.dispose();
  terrain.dispose();
});

test('architectural display retains substantial grid-roof structure instead of flattening it', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  payload.objects[0].roof_fit = { model: 'interior-supported-grid', origin_px: [128, 128], scale_px: [96, 96],
    height_range: [110, 116], grid: { x: [32, 128, 224], y: [32, 128, 224],
      heights: [110, 113, 110, 113, 116, 113, 110, 113, 110] } };
  const original = structuredClone(payload);
  materials.crisp = true;
  materials.setHeightFactor(2);
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  buildings.group.visible = true;
  for (const mesh of buildings.meshes) {
    const { position, nativeHeight, architecturalHeight, foundationHeight } = mesh.geometry.attributes;
    assert.deepEqual(architecturalHeight.array, nativeHeight.array, 'Both roof and eaves keep the supported shape');
    for (let i = 0; i < position.count; i += 1) {
      const base = foundationHeight.getX(i);
      assert.ok(Math.abs(position.getY(i) + manifest.world.height_offset - (base + 2 * (nativeHeight.getX(i) - base))) < 1e-5);
    }
  }
  const hit = buildings.pick(new Ray(new Vector3(0, 100, 0), new Vector3(0, -1, 0)));
  assert.ok(Math.abs(hit.height - 128.5) < 1e-5, 'Picking follows the retained peak at 2x');
  assert.ok(Math.abs(buildings.boundsById.get('roof').max.y - 28.5) < 1e-5);
  assert.deepEqual(payload, original);
  buildings.dispose(); materials.dispose(); terrain.dispose();
});

test('architectural display still cleans near-planar grid noise and is reversible at 2x', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  payload.objects[0].roof_fit = { model: 'interior-supported-grid', origin_px: [128, 128], scale_px: [96, 96],
    height_range: [110, 116], grid: { x: [32, 128, 224], y: [32, 128, 224],
      heights: [110, 112, 114, 111, 113.02, 115, 112, 114, 116] } };
  const original = structuredClone(payload);
  materials.crisp = true;
  materials.setHeightFactor(2);
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  const roof = buildings.meshes.find((mesh) => mesh.userData.kind === 'roof').geometry;
  assert.notDeepEqual(roof.attributes.architecturalHeight.array, roof.attributes.nativeHeight.array);
  for (const mesh of buildings.meshes) {
    const { position, nativeHeight, architecturalHeight, foundationHeight } = mesh.geometry.attributes;
    for (let i = 0; i < position.count; i += 1) {
      const base = foundationHeight.getX(i);
      assert.ok(Math.abs(architecturalHeight.getX(i) - nativeHeight.getX(i)) <= 6 * .03 + 1e-5);
      assert.ok(Math.abs(position.getY(i) + manifest.world.height_offset - (base + 2 * (architecturalHeight.getX(i) - base))) < 1e-5);
    }
  }
  const displayed = roof.attributes.position.array.slice();
  materials.crisp = false;
  buildings.setMode('optical');
  assert.notDeepEqual(roof.attributes.position.array, displayed);
  materials.crisp = true;
  buildings.setMode('optical');
  assert.deepEqual(roof.attributes.position.array, displayed);
  assert.deepEqual(payload, original);
  buildings.dispose(); materials.dispose(); terrain.dispose();
});

test('source-supported multi-plane display roofs split both roof faces and eaves at shared ridges', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  const alternate = { model: 'continuous-multi-plane', origin_px: [128, 128], scale_px: [96, 96],
    coefficients: [114, 1, 1, -2, -2], hinges: [[1, 0, 0.17], [0, 1, -0.13]],
    height_range: [110, 116] };
  payload.objects[0].roof_fit = {
    model: 'interior-supported-grid', origin_px: [128, 128], scale_px: [96, 96],
    height_range: [110, 116], grid: { x: [32, 128, 224], y: [32, 128, 224],
      heights: [110, 113, 110, 113, 116, 113, 110, 113, 110] },
    architectural_fit: alternate,
  };
  const before = structuredClone(payload);
  materials.crisp = true;
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  const roof = buildings.meshes.find((mesh) => mesh.userData.kind === 'roof').geometry;
  const { position, architecturalHeight } = roof.attributes;
  const pixel = (index) => [(position.getX(index) / 100 + 0.5) * 256, (position.getZ(index) / 100 + 0.5) * 256];
  for (let i = 0; i < position.count; i += 1) {
    assert.ok(Math.abs(architecturalHeight.getX(i) - evaluatePlane(alternate, pixel(i))) < 2e-5);
  }
  for (let i = 0; i < roof.index.count; i += 3) {
    const points = [0, 1, 2].map((j) => pixel(roof.index.getX(i + j)));
    for (const [dx, dy, pivot] of alternate.hinges) {
      const signed = points.map(([x, y]) => dx * (x - 128) / 96 + dy * (y - 128) / 96 - pivot);
      assert.ok(!(Math.min(...signed) < -1e-6 && Math.max(...signed) > 1e-6), 'A display triangle must not cross a ridge');
    }
  }
  assert.deepEqual(payload, before);
  buildings.dispose(); materials.dispose(); terrain.dispose();
});
