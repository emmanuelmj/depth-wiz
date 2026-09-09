import test from 'node:test';
import assert from 'node:assert/strict';
import { TerrainMaterials } from '../src/3d/streaming/materials.js';
import { BuildingMaterials } from '../src/3d/streaming/BuildingMeshes.js';
import { makeManifest } from './fixtures.js';

test('data material leases retain unlit colors, disabled tone mapping and triangle normals', () => {
  const manifest = makeManifest(0);
  const terrain = new TerrainMaterials({}, manifest);
  const buildings = new BuildingMaterials(terrain.dummyColor, manifest);
  for (const mode of ['heatmap', 'slope']) {
    const leases = [terrain.lease(mode), buildings.lease(mode, 'roof'), buildings.lease(mode, 'wall')];
    for (const material of leases) {
      assert.equal(material.isMeshBasicNodeMaterial, true);
      assert.equal(material.toneMapped, false);
      assert.equal(material.flatShading, true);
      material.dispose();
    }
  }
  const geometry = terrain.lease('shaded');
  assert.equal(geometry.isMeshStandardNodeMaterial, true);
  assert.equal(geometry.flatShading, true);
  geometry.dispose();
  const wall = buildings.lease('optical', 'wall');
  assert.equal(wall.flatShading, false, 'Optical walls use source-bound smoothed boundary normals');
  wall.dispose();
  buildings.dispose();
  terrain.dispose();
});
