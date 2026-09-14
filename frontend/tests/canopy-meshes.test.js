import test from 'node:test';
import assert from 'node:assert/strict';
import { Box3, Ray, Raycaster, Vector3 } from 'three/webgpu';
import { CanopyMaterials, CanopyMeshes, validateCanopy } from '../src/3d/streaming/CanopyMeshes.js';
import { fittedCrownProfile, profileHeight, trianglePatchCount, MAX_SOURCE_SAMPLES, SAMPLE_ENCODING } from '../src/3d/streaming/canopyGeometry.js';
import { foliagePacket, makeCanopyManifest } from './fixtures.js';
import { validateManifest } from '../src/3d/streaming/spatial.js';

function fixture({ edge = false, clusters = true } = {}) {
  const manifest = makeCanopyManifest(1);
  manifest.source.reconstruction.trees.geometry_parameters = { packet_version: 2 };
  const node = manifest.tiles.find((tile) => tile.id === (edge ? '1/0/0' : '0/0/0'));
  const x = 126, y = 80;
  const samples = [[x, y, 0, 12, 70, 100, 40]];
  for (const [dx, dy] of [[4, 0], [0, 4], [-4, 0], [0, -4]]) samples.push([x + dx, y + dy, 0, 11, 60, 120, 50]);
  for (const [dx, dy] of [[10, 0], [0, 10], [-10, 0], [0, -10]]) samples.push([x + dx, y + dy, 0, 8, 70, 115, 45]);
  const triangles = [];
  for (let i = 0; i < 4; i += 1) {
    const j = (i + 1) % 4;
    triangles.push([0, 1 + i, 1 + j], [1 + i, 5 + i, 5 + j], [1 + i, 5 + j, 1 + j]);
  }
  const payload = {
    version: 2, representation: 'ground-separated-canopy', geometry: 'connected-source-envelopes',
    scene_id: manifest.scene_id, revision: manifest.revision, tile_id: node.id,
    source_revision: 'tree-input-v1', semantic_revision: 'tree-model-v1',
    sample_encoding: SAMPLE_ENCODING, samples,
    crowns: [{ id: 'a'.repeat(20), source_pixel: [x, y], center: 0, triangles,
      bounds_px: [116, 70, 136, 90], estimated: true }],
    trunks: [{ id: 'a'.repeat(20), source_pixel: [x, y], ground_height: 0, top_height: 12,
      radius_px: 0.35, branch_samples: [1, 2, 3], estimated: true }],
    cluster_triangles: [], unresolved_source_pixels: 0, ownership: 'source-centre-owned-complete-envelope',
    bounds: { bounds_px: edge ? [0, 0, 136, 128] : [0, 0, 256, 256], min_height: 0, max_height: 12, padding_px: 32 },
    estimated: true, instances_verified: false,
  };
  if (clusters && !edge) {
    payload.samples.push([205, 205, 0, 8, 90, 120, 60], [213, 205, 0, 9, 90, 120, 60], [205, 213, 0, 8, 90, 120, 60]);
    payload.cluster_triangles.push([9, 10, 11]);
    payload.unresolved_source_pixels = 64;
  }
  return { manifest, node, payload };
}

function build(options = {}) {
  const context = fixture(options);
  const materials = new CanopyMaterials(context.manifest);
  const canopy = new CanopyMeshes(context.payload, context.manifest, context.node, materials, 'optical');
  return { ...context, materials, canopy };
}

function edgeCounts(geometry) {
  const edges = new Map();
  for (let i = 0; i < geometry.index.count; i += 3) {
    const face = [0, 1, 2].map((j) => geometry.index.array[i + j]);
    for (let j = 0; j < 3; j += 1) {
      const edge = [face[j], face[(j + 1) % 3]].sort((a, b) => a - b).join('/');
      edges.set(edge, (edges.get(edge) ?? 0) + 1);
    }
  }
  return edges;
}

test('connected canopy packets validate native observations, ownership, topology and anatomy', () => {
  const { manifest, node, payload } = fixture();
  validateManifest(manifest);
  validateCanopy(payload, manifest, node);
  const noGround = structuredClone(manifest);
  noGround.source.ground_reference.available = false;
  assert.throws(() => validateManifest(noGround), /metric ground reference/);
  for (const mutate of [
    (p) => { p.revision = 'stale'; },
    (p) => { p.version = 1; },
    (p) => { p.samples[0][0] = -1; },
    (p) => { p.samples[0][3] = Infinity; },
    (p) => { p.samples[0][5] = 300; },
    (p) => { p.samples[1][0] += 40; },
    (p) => { p.trunks[0].radius_px = 4; },
    (p) => { p.trunks[0].branch_samples[0] = 9; },
    (p) => { p.trunks[0].ground_height = 1; },
    (p) => { p.trunks[0].id = 'b'.repeat(20); },
    (p) => { p.trunks = []; },
    (p) => { p.crowns[0].triangles.push(p.crowns[0].triangles[0]); },
    (p) => { p.crowns[0].triangles[0] = [0, 0, 1]; },
    (p) => { p.crowns[0].triangles[0] = [0, 999, 1]; },
    (p) => { p.crowns[0].triangles[0].reverse(); },
    (p) => { p.cluster_triangles.push([0, 1, 2]); },
    (p) => { p.samples.push([23, 27, 0, 9, 80, 130, 40]); },
    (p) => { p.bounds.bounds_px[2] = 130; },
    (p) => { p.bounds.max_height = 10; },
    (p) => { p.instances_verified = true; },
  ]) {
    const invalid = structuredClone(payload);
    mutate(invalid);
    assert.throws(() => validateCanopy(invalid, manifest, node));
  }
  delete manifest.tiles[0].foliage_url;
  assert.throws(() => validateManifest(manifest), /foliage_url/);
});

test('crowns are closed indexed foliage volumes, not cutout cards or instanced particles', () => {
  const { canopy, materials, payload } = build();
  assert.equal(canopy.crowns, 1);
  assert.equal(canopy.stems, 1);
  assert.equal(canopy.branches, 3);
  assert.equal(canopy.samples, payload.samples.length);
  assert.equal(canopy.unresolvedPatches, 1);
  assert.equal(canopy.clusterTriangles, 8);
  assert.equal(canopy.triangles, canopy.crownTriangles + canopy.clusterTriangles + canopy.anatomyTriangles);
  assert.ok(canopy.triangles > payload.crowns[0].triangles.length * 2);
  for (const mesh of canopy.meshes) {
    assert.equal(mesh.isInstancedMesh, undefined);
    assert.ok(mesh.geometry.index);
    assert.ok([...edgeCounts(mesh.geometry).values()].every((count) => count === 2), mesh.name);
    assert.equal(mesh.geometry.getAttribute('uv'), undefined);
    assert.equal(mesh.material.maskNode, null);
    assert.ok(mesh.geometry.boundingBox.min.y >= 0);
    assert.ok(mesh.geometry.boundingBox.max.y <= 12 + 1e-5);
  }
  const leaf = canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  assert.ok(leaf.geometry.boundingBox.min.y > 4);
  const crownXs = [...leaf.geometry.getAttribute('position').array].filter((_, i) => i % 3 === 0);
  assert.ok(Math.min(...crownXs) >= (116 / 256 - 0.5) * 100 - 1e-5);
  assert.ok(Math.max(...crownXs) <= (136 / 256 - 0.5) * 100 + 1e-5);
  canopy.dispose();
  materials.dispose();
});

test('display counts distinguish deterministic mesh patches from estimated trees', () => {
  const { manifest, node, payload } = fixture();
  payload.display_counts = { source_observations: payload.samples.length, crown_envelopes: 1,
    estimated_stems: 1, estimated_branches: 3, unresolved_patches: 1, unresolved_top_triangles: 1 };
  validateCanopy(payload, manifest, node);
  payload.display_counts.unresolved_patches = 2;
  assert.throws(() => validateCanopy(payload, manifest, node), /display counts/);
  delete payload.display_counts;
  const materials = new CanopyMaterials(manifest);
  const first = new CanopyMeshes(payload, manifest, node, materials, 'optical');
  const again = new CanopyMeshes(structuredClone(payload), manifest, node, materials, 'optical');
  assert.equal(trianglePatchCount([[0, 1, 2], [2, 1, 3], [3, 4, 5]]), 2);
  for (let i = 0; i < first.meshes.length; i += 1) {
    assert.deepEqual(first.meshes[i].geometry.index.array, again.meshes[i].geometry.index.array);
    assert.deepEqual(first.meshes[i].geometry.getAttribute('position').array,
      again.meshes[i].geometry.getAttribute('position').array);
  }
  first.dispose();
  again.dispose();
  materials.dispose();
});

test('supported stems and branches physically enter their own crown envelope', () => {
  const { canopy, materials, payload } = build();
  canopy.group.visible = true;
  canopy.group.updateWorldMatrix(true, true);
  const foliage = canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  const trunk = payload.trunks[0];
  const crown = payload.crowns[0];
  const profile = fittedCrownProfile(payload.samples, crown.triangles, crown.center, trunk.branch_samples);
  const endpoints = [[126, 80, trunk.top_height * 0.8], ...trunk.branch_samples.map((i) => {
    const [x, y, , top] = payload.samples[i];
    return [x, y, (profileHeight(profile.bottom, crown.triangles, x, y) + top) * 0.5];
  })];
  for (const [x, y, height] of endpoints) {
    const point = new Vector3((x / 256 - 0.5) * 100, height, (y / 256 - 0.5) * 100);
    for (const direction of [new Vector3(0, 1, 0), new Vector3(0, -1, 0)]) {
      const caster = new Raycaster(point, direction);
      assert.ok(caster.intersectObject(foliage, false).length, `anatomy endpoint ${x}/${y} must be inside foliage`);
    }
  }
  canopy.dispose();
  materials.dispose();
});

test('native height dips cannot invert the crown underside or leave branches hanging below it', () => {
  const { manifest, node, payload } = fixture();
  payload.samples[1][3] = 2;
  const crown = payload.crowns[0], trunk = payload.trunks[0];
  const profile = fittedCrownProfile(payload.samples, crown.triangles, crown.center, trunk.branch_samples);
  assert.ok(profile.contraction > 0.78);
  for (const lower of profile.bottom.values()) {
    assert.ok(lower[2] < profileHeight(profile.top, crown.triangles, lower[0], lower[1]));
  }
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'heatmap');
  canopy.group.updateWorldMatrix(true, true);
  const foliage = canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  for (const i of trunk.branch_samples) {
    const [x, y, , top] = payload.samples[i];
    const height = (profileHeight(profile.bottom, crown.triangles, x, y) + top) * 0.5;
    const point = new Vector3((x / 256 - 0.5) * 100, height, (y / 256 - 0.5) * 100);
    for (const direction of [new Vector3(0, 1, 0), new Vector3(0, -1, 0)]) {
      assert.ok(new Raycaster(point, direction).intersectObject(foliage, false).length);
    }
  }
  canopy.dispose();
  materials.dispose();
});

test('data modes use unlit native-height/slope colors without source RGB or cutout masks', () => {
  const { canopy, materials } = build();
  for (const mode of ['heatmap', 'slope']) {
    canopy.setMode(mode);
    for (const mesh of canopy.meshes) {
      assert.ok(mesh.material.isMeshBasicNodeMaterial);
      assert.equal(mesh.material.toneMapped, false);
      assert.equal(mesh.material.flatShading, mode === 'slope');
      assert.equal(mesh.material.vertexColors, false);
      assert.equal(mesh.material.maskNode, null);
      assert.equal(mesh.material.opacity, 1);
      assert.ok(mesh.geometry.getAttribute('nativeHeight').array.every(Number.isFinite));
    }
  }
  canopy.dispose();
  materials.dispose();
});

test('canopy optical surfaces have source-projected coordinates and smooth diffuse materials', () => {
  const { canopy, materials, manifest } = build();
  for (const mesh of canopy.meshes) {
    assert.ok(mesh.userData.kind === 'cluster' ? mesh.material.isMeshBasicNodeMaterial : mesh.material.isMeshStandardNodeMaterial);
    assert.equal(mesh.material.flatShading, false);
    const position = mesh.geometry.getAttribute('position'), uv = mesh.geometry.getAttribute('sourceUV');
    for (let i = 0; i < position.count; i += 1) {
      assert.ok(Math.abs(uv.getX(i) - (position.getX(i) / manifest.world.width + .5)) < 1e-6);
      assert.ok(Math.abs(uv.getY(i) - (position.getZ(i) / manifest.world.depth + .5)) < 1e-6);
    }
  }
  canopy.dispose();
  materials.dispose();
});

test('complete crowns retain identical geometry across a tile boundary and LOD', () => {
  const root = build({ clusters: false });
  const edge = build({ edge: true });
  const rootFoliage = root.canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  const edgeFoliage = edge.canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  assert.deepEqual(edgeFoliage.geometry.getAttribute('position').array, rootFoliage.geometry.getAttribute('position').array);
  assert.ok(edgeFoliage.geometry.boundingBox.max.x > 0, 'the centre-owned crown includes its far side');
  assert.equal(edge.payload.bounds.bounds_px[2], 136);
  edge.node.canopy_bounds_px = [0, 0, 128, 128];
  assert.throws(() => validateCanopy(edge.payload, edge.manifest, edge.node), /culling bounds/);
  const wrongOwner = structuredClone(edge.payload);
  wrongOwner.tile_id = '1/1/0';
  assert.throws(() => validateCanopy(wrongOwner, edge.manifest, edge.manifest.tiles.find((tile) => tile.id === '1/1/0')));
  root.canopy.dispose();
  root.materials.dispose();
  edge.canopy.dispose();
  edge.materials.dispose();
});

test('native geometry dimensions do not depend on amplitude, display scale or GSD', () => {
  const { manifest, node, payload } = fixture({ clusters: false });
  const nativeVertices = [];
  for (const scale of [1, 0.039, 2.7]) {
    const changed = structuredClone(manifest);
    changed.world.height_scale = scale;
    changed.world.depth = 70;
    changed.source.gsd_m = scale === 1 ? null : 0.2;
    const materials = new CanopyMaterials(changed);
    const canopy = new CanopyMeshes(payload, changed, node, materials, 'heatmap');
    const vertices = canopy.meshes.map((mesh) => {
      const position = mesh.geometry.getAttribute('position');
      return Array.from({ length: position.count }, (_, i) => [
        (position.getX(i) / changed.world.width + 0.5) * 256,
        position.getY(i) / scale,
        (position.getZ(i) / changed.world.depth + 0.5) * 256,
      ]);
    }).flat();
    if (nativeVertices.length) {
      for (let i = 0; i < vertices.length; i += 1) {
        for (let axis = 0; axis < 3; axis += 1) assert.ok(Math.abs(vertices[i][axis] - nativeVertices[i][axis]) < 2e-5);
      }
    } else nativeVertices.push(...vertices);
    canopy.dispose();
    materials.dispose();
  }
});

test('ordinary raycasts match visible crown/anatomy geometry and identify source evidence', () => {
  const { canopy, materials } = build();
  canopy.group.visible = true;
  const x = (126 / 256 - 0.5) * 100, z = (80 / 256 - 0.5) * 100;
  const ray = new Ray(new Vector3(x, 30, z), new Vector3(0, -1, 0));
  const leaf = canopy.pick(ray);
  assert.equal(leaf.representation, 'canopy-proxy');
  assert.equal(leaf.canopyKind, 'foliage');
  assert.equal(leaf.estimatedKind, 'source-supported-crown-envelope');
  assert.equal(leaf.crownId, 'a'.repeat(20));
  assert.deepEqual(leaf.sourcePixel, { x: 126, y: 80 });
  assert.equal(leaf.sourceHeight, 12);
  assert.equal(leaf.height, 12);
  const caster = new Raycaster();
  caster.ray.copy(ray);
  const ordinary = caster.intersectObjects(canopy.meshes, false)[0];
  assert.equal(ordinary.distance, leaf.distance);
  const stem = canopy.pick(new Ray(new Vector3(x + 2, 1, z), new Vector3(-1, 0, 0)));
  assert.equal(stem.canopyKind, 'trunk');
  assert.equal(stem.estimatedKind, 'estimated-trunk');
  assert.equal(canopy.pick(new Ray(new Vector3(x + 5, 1, z), new Vector3(0, -1, 0))), null);
  canopy.group.scale.y = 2;
  assert.equal(canopy.pick(ray, 2).height, 12);
  canopy.dispose();
  materials.dispose();
});

test('unresolved canopy is diagnostic data, not an optical sheet or invented tree', () => {
  const { manifest, node, payload } = fixture();
  payload.samples = payload.samples.slice(9);
  payload.crowns = [];
  payload.trunks = [];
  payload.cluster_triangles = [[0, 1, 2]];
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'canopy');
  assert.equal(canopy.crowns, 0);
  assert.equal(canopy.stems, 0);
  assert.equal(canopy.meshes.length, 1);
  assert.equal(canopy.meshes[0].userData.kind, 'cluster');
  assert.equal(canopy.meshes[0].visible, false);
  assert.equal(canopy.visibleTriangles, 0);
  canopy.group.visible = true;
  const ray = new Ray(new Vector3((207 / 256 - 0.5) * 100, 30, (207 / 256 - 0.5) * 100), new Vector3(0, -1, 0));
  assert.equal(canopy.pick(ray), null);
  canopy.setMode('heatmap');
  assert.equal(canopy.meshes[0].visible, true);
  const hit = canopy.pick(ray);
  assert.equal(hit.estimatedKind, 'unresolved-canopy-cluster');
  assert.equal(hit.crownId, null);
  canopy.dispose();
  materials.dispose();
});

test('continuous canopy coverage keeps complete closed crowns but omits redundant cluster volumes', () => {
  const { manifest, node, payload } = fixture();
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'optical', { canopySupport: {} });
  assert.ok(canopy.meshes.every((mesh) => mesh.userData.kind !== 'cluster'));
  const crown = canopy.meshes.find((mesh) => mesh.userData.kind === 'foliage');
  assert.ok(crown);
  assert.ok([...edgeCounts(crown.geometry).values()].every((count) => count === 2));
  assert.equal(canopy.stems, payload.trunks.length);
  canopy.dispose();
  materials.dispose();
});

test('unified canopy has no competing crown skins while retaining source-supported anatomy and bounds', () => {
  const { manifest, node, payload } = fixture();
  manifest.source.reconstruction.trees.geometry_parameters = { upper_surface: 'unified-across-crown-candidates' };
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'optical', { canopySupport: {} });
  assert.ok(canopy.meshes.every((mesh) => ['trunk', 'branch'].includes(mesh.userData.kind)));
  assert.equal(canopy.crowns, 0);
  assert.equal(canopy.stems, payload.trunks.length);
  assert.ok(canopy.boundsById.get(payload.crowns[0].id).max.y >= 12);
  canopy.dispose();
  materials.dispose();
});

test('estimated stems and branch ends attach inside the fitted thin canopy body', () => {
  const { manifest, node, payload } = fixture();
  manifest.source.reconstruction.trees.geometry_parameters = { upper_surface: 'unified-across-crown-candidates' };
  payload.display_tops = payload.samples.map((sample) => sample[3]);
  payload.display_bases = payload.samples.map((sample) => sample[3] - 0.5);
  for (const trunk of payload.trunks) {
    trunk.display_top_height = trunk.top_height;
    trunk.display_base_height = trunk.top_height - 0.5;
  }
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'optical', { canopySupport: {} });
  const stem = canopy.meshes.find((mesh) => mesh.userData.kind === 'trunk');
  assert.ok(Math.abs(stem.geometry.boundingBox.max.y - (payload.trunks[0].top_height - 0.25)) < 1e-5);
  const branches = canopy.meshes.find((mesh) => mesh.userData.kind === 'branch');
  const { sourcePixel, nativeHeight } = branches.geometry.attributes;
  for (const sampleId of payload.trunks[0].branch_samples) {
    const sample = payload.samples[sampleId];
    for (let i = 0; i < sourcePixel.count; i += 1) {
      if (sourcePixel.getX(i) === sample[0] && sourcePixel.getY(i) === sample[1]) {
        assert.ok(nativeHeight.getX(i) > payload.display_bases[sampleId]);
        assert.ok(nativeHeight.getX(i) < payload.display_tops[sampleId]);
      }
    }
  }
  canopy.dispose();
  materials.dispose();
});

test('unresolved patches touching at a source vertex retain separate closed boundary fans', () => {
  const { manifest, node } = fixture();
  const payload = {
    version: 2, representation: 'ground-separated-canopy', geometry: 'connected-source-envelopes',
    scene_id: manifest.scene_id, revision: manifest.revision, tile_id: node.id,
    source_revision: 'tree-input-v1', semantic_revision: 'tree-model-v1',
    sample_encoding: SAMPLE_ENCODING,
    samples: [[100, 100, 0, 8, 50, 100, 40], [110, 100, 0, 8, 50, 100, 40], [100, 110, 0, 8, 50, 100, 40],
      [90, 100, 0, 8, 50, 100, 40], [100, 90, 0, 8, 50, 100, 40]],
    crowns: [], trunks: [], cluster_triangles: [[0, 1, 2], [0, 3, 4]], unresolved_source_pixels: 100,
    ownership: 'source-centre-owned-complete-envelope',
    bounds: { bounds_px: [0, 0, 256, 256], min_height: 0, max_height: 8, padding_px: 32 },
    estimated: true, instances_verified: false,
  };
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'optical');
  assert.equal(canopy.unresolvedPatches, 2);
  assert.ok([...edgeCounts(canopy.meshes[0].geometry).values()].every((count) => count === 2));
  canopy.dispose();
  materials.dispose();
});

test('v1 revisioned fixtures remain readable but render closed explicit legacy envelopes', () => {
  const manifest = makeCanopyManifest(0), node = manifest.tiles[0];
  const payload = foliagePacket(manifest, node);
  validateCanopy(payload, manifest, node);
  const materials = new CanopyMaterials(manifest);
  const canopy = new CanopyMeshes(payload, manifest, node, materials, 'optical');
  assert.equal(canopy.crowns, 0);
  assert.equal(canopy.samples, payload.samples.length);
  assert.ok(canopy.meshes.every((mesh) => !mesh.isInstancedMesh && mesh.material.maskNode === null));
  canopy.dispose();
  materials.dispose();
});

test('empty packets and disposal release indexed buffers and all leased materials', () => {
  const { canopy, materials, manifest, node, payload } = build();
  const geometries = canopy.meshes.map((mesh) => mesh.geometry);
  let disposed = 0;
  for (const geometry of geometries) geometry.addEventListener('dispose', () => { disposed += 1; });
  canopy.dispose();
  assert.equal(disposed, geometries.length);
  assert.equal(canopy.group.children.length, 0);
  assert.equal(canopy.leases.size, 0);
  for (const geometry of geometries) {
    assert.deepEqual(Object.keys(geometry.attributes), []);
    assert.equal(geometry.index, null);
  }
  payload.samples = [];
  payload.crowns = [];
  payload.trunks = [];
  payload.cluster_triangles = [];
  payload.bounds.min_height = payload.bounds.max_height = null;
  const empty = new CanopyMeshes(payload, manifest, node, materials, 'optical');
  assert.equal(empty.meshes.length, 0);
  assert.equal(empty.bytes, 0);
  assert.equal(empty.triangles, 0);
  assert.equal(MAX_SOURCE_SAMPLES, 512 * 49 + 48 * 48);
  assert.ok(new Box3().setFromObject(empty.group).isEmpty());
  empty.dispose();
  materials.dispose();
});
