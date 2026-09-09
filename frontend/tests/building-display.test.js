import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { BuildingMaterials, BuildingMeshes } from '../src/3d/streaming/BuildingMeshes.js';
import { TerrainMaterials } from '../src/3d/streaming/materials.js';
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
  assert.equal(hit.buildingHeightFactor, 2);
  assert.ok(buildings.boundsById.get('roof').max.y > 20);
  buildings.setHeightFactor(1);
  assert.ok(Math.abs(buildings.pick(new Ray(new Vector3(0, 100, 0), new Vector3(0, -1, 0))).height - 112) < 1e-5);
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

test('architectural display removes grid-roof pillows without changing fitted source heights', () => {
  const { manifest, payload, terrain, materials, tile } = fixture();
  payload.objects[0].roof_fit = { model: 'interior-supported-grid', origin_px: [128, 128], scale_px: [96, 96],
    height_range: [110, 116], grid: { x: [32, 128, 224], y: [32, 128, 224],
      heights: [110, 113, 110, 113, 116, 113, 110, 113, 110] } };
  materials.crisp = true;
  const buildings = new BuildingMeshes(payload, manifest, tile, materials, 'optical');
  const roof = buildings.meshes.find((mesh) => mesh.userData.kind === 'roof').geometry;
  const display = [...roof.attributes.position.array].filter((_, i) => i % 3 === 1);
  assert.ok(Math.max(...display) - Math.min(...display) < 1e-5);
  assert.ok(Math.max(...roof.attributes.nativeHeight.array) > Math.min(...roof.attributes.nativeHeight.array));
  buildings.dispose(); materials.dispose(); terrain.dispose();
});
