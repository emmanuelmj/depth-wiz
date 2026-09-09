import test from 'node:test';
import assert from 'node:assert/strict';
import { Scene } from 'three/webgpu';
import {
  initTerrain, disposeTerrain, updateTerrainScene, cancelTerrainLoad, getTerrainState,
} from '../src/3d/terrain.js';
import { estimateObjectBytes, buildObjects } from '../src/3d/streaming/objects.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { makeManifest } from './fixtures.js';

const renderer = () => ({ backend: { isWebGPUBackend: false }, shadowMap: {} });

test('facade teardown removes every owned light and group', () => {
  const scene = new Scene();
  for (let i = 0; i < 5; i += 1) {
    initTerrain(scene, renderer());
    assert.equal(scene.children.filter((child) => child.isLight).length, 2);
    disposeTerrain();
    assert.equal(scene.children.length, 0);
  }
});

test('cancelled facade continuations reject with AbortError rather than touching replacement lights', async () => {
  const scene = new Scene();
  const controller = initTerrain(scene, renderer());
  controller.load = async () => {
    queueMicrotask(disposeTerrain);
    return makeManifest(0);
  };
  await assert.rejects(updateTerrainScene({ id: 'fixture' }), { name: 'AbortError' });
  assert.equal(scene.children.length, 0);
});

test('a second load supersedes the first facade continuation on the same controller', async () => {
  const scene = new Scene();
  const controller = initTerrain(scene, renderer());
  let replacement;
  controller.load = async (data) => {
    if (data.id === 'first') queueMicrotask(() => { replacement = updateTerrainScene({ id: 'second' }); });
    return makeManifest(0);
  };
  await assert.rejects(updateTerrainScene({ id: 'first' }), { name: 'AbortError' });
  await replacement;
  disposeTerrain();
});

test('cancelling scene IO preserves the controller and allows a subsequent load', () => {
  const scene = new Scene();
  const controller = initTerrain(scene, renderer());
  const grid = controller.grid;
  cancelTerrainLoad();
  assert.equal(controller.grid, grid);
  assert.equal(controller.disposed, false);
  assert.equal(getTerrainState().ready, false);
  assert.equal(scene.children.filter((child) => child.isLight).length, 2);
  disposeTerrain();
});

test('object annotations do not stack solid meshes on the height surface and remain bounded', () => {
  const payload = { objects: [
    { id: 'building', kind: 'building', polygon: [[20, 20], [40, 20], [40, 40], [20, 40]], base_height: 0, top_height: 10 },
    { id: 'canopy', kind: 'vegetation', polygon: [[60, 60], [80, 60], [80, 80], [60, 80]], base_height: 0, top_height: 5 },
  ] };
  const manifest = makeManifest(0);
  const material = new MeshStandardNodeMaterial();
  const estimate = estimateObjectBytes(payload, manifest);
  const built = buildObjects(payload, manifest, material);
  assert.ok(built.bytes <= estimate);
  assert.equal(built.objects, 2);
  assert.ok(built.group.children.every((object) => object.isLineSegments));
  assert.ok(built.group.children.every((object) => !object.isMesh));
  let disposedMaterials = 0;
  let disposedGeometries = 0;
  built.group.traverse((object) => {
    if (object.geometry && object.material) {
      assert.notEqual(object.material, material);
      object.material.addEventListener('dispose', () => { disposedMaterials += 1; });
      object.geometry.addEventListener('dispose', () => { disposedGeometries += 1; });
    }
  });
  built.dispose();
  assert.equal(disposedMaterials, 1);
  assert.equal(disposedGeometries, 1);
  assert.equal(built.group.children.length, 0);
  material.dispose();
});

test('semantic boundaries preserve courtyard holes and explicit vertex heights without solid volumes', () => {
  const manifest = makeManifest(0);
  const payload = { objects: [{
    id: 'semantic-roof', kind: 'building',
    polygon: [[20, 20], [60, 20], [60, 60], [20, 60]],
    vertex_heights: [8, 9, 9, 8],
    holes: [[[30, 30], [40, 30], [40, 40], [30, 40]]],
    hole_vertex_heights: [[8.2, 8.4, 8.4, 8.2]],
  }] };
  const material = new MeshStandardNodeMaterial();
  const built = buildObjects(payload, manifest, material);
  assert.equal(built.objects, 1);
  assert.ok(built.group.children.every((child) => child.isLineSegments && !child.isMesh));
  assert.ok(built.group.children[0].geometry.attributes.position.array.every(Number.isFinite));
  assert.ok(built.bytes <= estimateObjectBytes(payload, manifest));
  built.dispose();
  material.dispose();
});
