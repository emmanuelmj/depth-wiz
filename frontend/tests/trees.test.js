import test from 'node:test';
import assert from 'node:assert/strict';
import { validateManifest } from '../src/3d/streaming/spatial.js';
import { validateCrowns, buildCrowns } from '../src/3d/streaming/TreeCrowns.js';
import { canopyTexture } from '../src/3d/streaming/materials.js';
import { NoColorSpace } from 'three/webgpu';
import { makeManifest, makeTreeManifest, treePacket, heightData } from './fixtures.js';

test('tree manifests require both local evidence assets; old manifests stay compatible', () => {
  validateManifest(makeManifest());
  const manifest = makeTreeManifest();
  validateManifest(manifest);
  for (const key of ['canopy_url', 'crowns_url']) {
    const missing = structuredClone(manifest);
    delete missing.tiles[0][key];
    assert.throws(() => validateManifest(missing), /tree evidence/);
    const external = structuredClone(manifest);
    external.tiles[0][key] = '//example.com/asset';
    assert.throws(() => validateManifest(external), /Invalid/);
  }
});

test('crown packets bind source/model/tile and cannot claim verified tree instances', () => {
  const manifest = makeTreeManifest();
  const node = manifest.tiles[0];
  const packet = treePacket(manifest, node);
  validateCrowns(packet, manifest, node);
  for (const change of [
    (p) => { p.source_revision = 'stale'; },
    (p) => { p.semantic_revision = 'different-model'; },
    (p) => { p.tile_id = '1/0/0'; },
    (p) => { p.instances_verified = true; },
    (p) => { p.crowns[0].source_pixel = [NaN, 2]; },
    (p) => { p.crowns[0].source_pixel = [-1, 2]; },
    (p) => { p.crowns[0].native_height = Infinity; },
    (p) => { p.crowns[0].prominence_native = 0; },
    (p) => { p.crowns[0].model_probability = 1.01; },
    (p) => { p.crowns[0].evidence = 'height-only-tree'; },
    (p) => { p.crowns.push(p.crowns[0]); },
  ]) {
    const invalid = structuredClone(packet);
    change(invalid);
    assert.throws(() => validateCrowns(invalid, manifest, node));
  }
});

test('child tiles own each crown once and reject a neighbour crown', () => {
  const manifest = makeTreeManifest();
  const children = manifest.tiles.filter((node) => node.z === 1);
  const ids = children.flatMap((node) => {
    const packet = treePacket(manifest, node);
    validateCrowns(packet, manifest, node);
    return packet.crowns.map((crown) => crown.id);
  });
  assert.equal(ids.length, 2);
  assert.equal(new Set(ids).size, ids.length);
  const empty = children.find((node) => !treePacket(manifest, node).crowns.length);
  const invalid = treePacket(manifest, empty);
  invalid.crowns = treePacket(manifest, manifest.tiles[0]).crowns;
  assert.throws(() => validateCrowns(invalid, manifest, empty), /different tile/);
});

test('crown markers follow displayed native-coordinate terrain, never create tree solids', () => {
  const manifest = makeTreeManifest(0), node = manifest.tiles[0];
  manifest.world.height_offset = 3;
  manifest.world.height_scale = 2;
  const tile = { node, heights: heightData(node, manifest, () => 5) };
  const objects = buildCrowns(treePacket(manifest, node), manifest, tile);
  assert.equal(objects.group.children.length, 1);
  assert.equal(objects.group.children[0].isLineSegments, true);
  assert.equal(objects.group.children[0].material.transparent, true);
  assert.equal(objects.group.children[0].material.depthWrite, false);
  assert.equal(objects.candidates.length, 2);
  assert.equal(objects.candidates[0].x, (48 / 256 - 0.5) * 100);
  assert.equal(objects.candidates[0].z, (80 / 256 - 0.5) * 100);
  assert.ok(Math.abs(objects.candidates[0].y - 4.035) < 1e-6);
  assert.equal(objects.candidates[0].native_height, 6, 'original height metadata must not be overwritten by display interpolation');
  const geometry = objects.group.children[0].geometry;
  tile.renderHeights = heightData(node, manifest, () => 7);
  objects.updateHeights();
  assert.ok(Math.abs(objects.candidates[0].y - 8.035) < 1e-6);
  assert.ok(Math.abs(geometry.attributes.position.getY(0) - 8.035) < 1e-5);
  assert.equal(objects.candidates[0].native_height, 6, 'edge updates change only marker display height');
  objects.dispose();
  assert.equal(objects.group.children.length, 0);
  assert.equal(objects.candidates.length, 0);
  assert.deepEqual(Object.keys(geometry.attributes), []);
});

test('canopy coverage channels are linear data, not sRGB colours or mipmapped class IDs', () => {
  const texture = canopyTexture({ width: 66, height: 66 });
  assert.equal(texture.colorSpace, NoColorSpace);
  assert.equal(texture.flipY, false);
  assert.equal(texture.generateMipmaps, false);
  texture.dispose();
});
