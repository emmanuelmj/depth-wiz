import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { deflateSync } from 'node:zlib';
import { freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';
import { makeManifest, heightData, makeTreeManifest, treePacket, makeCanopyManifest, connectedFoliagePacket } from './fixtures.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5180';
const crcTable = Uint32Array.from({ length: 256 }, (_, index) => {
  let n = index;
  for (let i = 0; i < 8; i += 1) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
const chunk = (name, data) => {
  const type = Buffer.from(name);
  const body = Buffer.concat([type, data]);
  let crc = 0xffffffff;
  for (const byte of body) crc = crcTable[(crc ^ byte) & 255] ^ (crc >>> 8);
  const length = Buffer.alloc(4), checksum = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  checksum.writeUInt32BE((crc ^ 0xffffffff) >>> 0);
  return Buffer.concat([length, body, checksum]);
};

function colorTile(node, sample = (u, v) => [Math.round(30 + u * 210), Math.round(30 + v * 210), 70]) {
  const size = node.test_color_size ?? 66;
  const header = Buffer.alloc(13);
  header.writeUInt32BE(size, 0); header.writeUInt32BE(size, 4);
  header[8] = 8; header[9] = 2;
  const pixels = Buffer.alloc(size * (1 + size * 3));
  const [u0, v0, u1, v1] = node.bounds;
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const offset = y * (1 + size * 3) + 1 + x * 3;
      const u = Math.min(1, Math.max(0, u0 + (x - 1) / (size - 3) * (u1 - u0)));
      const v = Math.min(1, Math.max(0, v0 + (y - 1) / (size - 3) * (v1 - v0)));
      const rgb = sample(u, v);
      for (let channel = 0; channel < 3; channel += 1) pixels[offset + channel] = rgb[channel];
    }
  }
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', header), chunk('IDAT', deflateSync(pixels)), chunk('IEND', Buffer.alloc(0))]);
}

function objectsFor(node) {
  const [u0, v0, u1, v1] = node.bounds;
  const candidates = [
    { id: 'roof', kind: 'building', polygon: [[112, 110], [145, 110], [145, 135], [112, 135]], base_height: 7, top_height: 15, estimated: true },
    { id: 'canopy', kind: 'vegetation', polygon: [[145, 90], [160, 90], [160, 105], [145, 105]], base_height: 6, top_height: 12, estimated: true },
  ];
  return { objects: candidates.filter((object) => {
    const u = object.polygon.reduce((sum, p) => sum + p[0], 0) / object.polygon.length / 256;
    const v = object.polygon.reduce((sum, p) => sum + p[1], 0) / object.polygon.length / 256;
    return u >= u0 && u < u1 && v >= v0 && v < v1;
  }) };
}

function buildingPacket(manifest, node) {
  return {
    version: 1, representation: 'building-meshes', scene_id: manifest.scene_id,
    revision: manifest.revision, tile_id: node.id,
    objects: [{
      id: 'fitted-building', kind: 'building',
      polygon: [[64, 48], [180, 48], [180, 180], [64, 180]],
      holes: [[[80, 80], [80, 100], [100, 100], [100, 80]]],
      roof_fit: { model: 'robust-plane', coefficients: [10, 0, 0], origin_px: [0, 0], scale_px: [256, 256],
        height_range: [10, 10], hinge: null },
      foundation_fit: { coefficients: [1, 0, 0], origin_px: [0, 0], scale_px: [256, 256], height_range: [1, 1] },
    }],
  };
}

async function settled(page) {
  await page.waitForFunction(() => window.__fixture.error ||
    (window.__fixture.ready && !window.__fixture.drawing && !window.__fixture.controller.dirty &&
      window.__fixture.getStats().pendingRequests === 0), null, { timeout: 120000 });
  const error = await page.evaluate(() => window.__fixture.error);
  assert.equal(error, null);
  await page.waitForTimeout(300);
}

await mkdir('reports', { recursive: true });
const browser = await launchSoftwareBrowser();
const report = {
  generatedAt: new Date().toISOString(),
  adapter: 'SwiftShader software rendering, not a physical GPU',
  browser: browser.version(), viewport: { width: 640, height: 480 }, backends: [],
};
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 640, height: 480 } });
    await freezeDevelopmentModules(page);
    const errors = [], requests = [];
    page.on('pageerror', (error) => { errors.push(error.message); console.error(error.message); });
    page.on('console', (message) => {
      if (message.type() === 'error') { errors.push(message.text()); console.error(message.text().slice(0, 600)); }
    });
    await page.addInitScript(() => {
      window.addEventListener('error', (event) => { window.__fixtureEarlyError = event.message; });
      window.addEventListener('unhandledrejection', (event) => { window.__fixtureEarlyError = String(event.reason); });
    });
    const manifest = makeManifest(3);
    const offsetManifest = makeManifest(3);
    Object.assign(offsetManifest, { scene_id: 'fixture-offset', revision: 'offset-v2', height_range: [100, 120] });
    offsetManifest.world.height_offset = 100;
    const flatManifest = makeManifest(3, { error: 0 });
    Object.assign(flatManifest, { scene_id: 'fixture-flat', revision: 'flat-v1', height_range: [0, 0] });
    const stressManifest = makeManifest(4);
    Object.assign(stressManifest, { scene_id: 'fixture-stress', revision: 'stress-v1' });
    stressManifest.source.width = stressManifest.source.height = 1025;
    for (const tile of stressManifest.tiles) tile.test_color_size = 258;
    const denseManifest = makeManifest(1);
    Object.assign(denseManifest, { scene_id: 'fixture-objects', revision: 'dense-v1' });
    const buildingsManifest = makeManifest(2);
    Object.assign(buildingsManifest, { scene_id: 'fixture-buildings', revision: 'buildings-v1' });
    buildingsManifest.source.representation = 'structured';
    const treesManifest = makeTreeManifest(2);
    const foliageManifest = makeCanopyManifest(2);
    foliageManifest.source.reconstruction.trees.geometry_parameters = { packet_version: 2 };
    for (const node of foliageManifest.tiles) node.canopy_bounds_px = node.bounds.map((value) => value * 256);
    const saddleManifest = makeManifest(0, { error: 20 });
    Object.assign(saddleManifest, { scene_id: 'fixture-saddle', revision: 'saddle-v1' });
    const slopeManifest = makeManifest(0, { error: 0 });
    Object.assign(slopeManifest, { scene_id: 'fixture-slope', revision: 'slope-v1', height_range: [0, 100] });
    for (const m of [offsetManifest, flatManifest, stressManifest, denseManifest, buildingsManifest, saddleManifest, slopeManifest]) {
      for (const tile of m.tiles) {
        tile.min_height = m.height_range[0];
        tile.max_height = m.height_range[1];
        for (const key of ['height_url', 'color_url', 'objects_url']) tile[key] = tile[key].replace('/fixture/', `/${m.scene_id}/`);
        if (m === buildingsManifest) {
          tile.ground_url = tile.height_url.replace('height.f32', 'ground.f32');
          tile.meshes_url = tile.objects_url.replace('objects.json', 'meshes.json');
          tile.prediction_url = tile.height_url;
        }
        buildingsManifest.prediction = { source_revision: 'original-buildings', height_range: [0, 20], units: 'm', product: 'AGL' };
      }
    }
    const manifests = new Map([manifest, offsetManifest, flatManifest, stressManifest, denseManifest, buildingsManifest,
      treesManifest, foliageManifest, saddleManifest, slopeManifest].map((m) => [m.scene_id, m]));
    let pauseMeshes = false;
    let releaseMeshes;
    let meshRequested;
    const meshGate = new Promise((resolve) => { releaseMeshes = resolve; });
    const meshStarted = new Promise((resolve) => { meshRequested = resolve; });
    let pauseCanopy = false, releaseCanopy, canopyRequested;
    const canopyGate = new Promise((resolve) => { releaseCanopy = resolve; });
    const canopyStarted = new Promise((resolve) => { canopyRequested = resolve; });
    let pauseFoliage = false, releaseFoliage, foliageRequested;
    const foliageGate = new Promise((resolve) => { releaseFoliage = resolve; });
    const foliageStarted = new Promise((resolve) => { foliageRequested = resolve; });
    await page.route(/\/api\/scenes\/[^/]+\/stream(?:\?.*)?$/, (route) => {
      const id = new URL(route.request().url()).pathname.split('/').at(-2);
      return route.fulfill({ json: manifests.get(id) });
    });
    await page.route(/\/fixture(?:-[a-z]+)?\/\d+\/\d+\/\d+\//, async (route) => {
      const pathname = new URL(route.request().url()).pathname;
      requests.push(pathname);
      const match = pathname.match(/^\/(fixture(?:-[a-z]+)?)\/(\d+\/\d+\/\d+)\/(.+)$/);
      const m = manifests.get(match?.[1]);
      const node = m?.tiles.find((tile) => tile.id === match?.[2]);
      if (!node) return route.fulfill({ status: 404, body: 'no fixture' });
      if (match[3] === 'height.f32') {
        if (m === saddleManifest) {
          const heights = new Float32Array(67 * 67);
          heights[33 * 67 + 33] = 20;
          return route.fulfill({ body: Buffer.from(heights.buffer), contentType: 'application/octet-stream' });
        }
        const sample = m === flatManifest ? () => 0 : m === slopeManifest ? (u) => 100 * u :
          (u, v) => (m === offsetManifest ? 105 : 5) + 3 * u + 2 * v;
        return route.fulfill({ body: Buffer.from(heightData(node, m, sample).buffer), contentType: 'application/octet-stream' });
      }
      if (match[3] === 'ground.f32') {
        return route.fulfill({ body: Buffer.from(heightData(node, m, () => 1).buffer), contentType: 'application/octet-stream' });
      }
      if (match[3] === 'meshes.json') {
        if (pauseMeshes) {
          meshRequested();
          await meshGate;
        }
        return route.fulfill({ json: buildingPacket(m, node) });
      }
      if (match[3] === 'canopy.png') {
        if (pauseCanopy) { canopyRequested(); await canopyGate; }
        return route.fulfill({ contentType: 'image/png', body: colorTile(node, (u, v) => [
          u > 0.12 && u < 0.24 && v > 0.25 && v < 0.4 ? 255 : 0,
          u > 0.73 && u < 0.91 && v > 0.72 && v < 0.9 ? 255 : 0, 0,
        ]) });
      }
      if (match[3] === 'crowns.json') {
        const packet = treePacket(m, node);
        if (m === foliageManifest) packet.crowns = packet.crowns.filter((crown) => crown.evidence !== 'raised-vegetation')
          .map((crown) => ({ ...crown, native_height: 12 }));
        return route.fulfill({ json: packet });
      }
      if (match[3] === 'foliage.json') {
        if (pauseFoliage) { foliageRequested(); await foliageGate; }
        return route.fulfill({ json: connectedFoliagePacket(m, node) });
      }
      if (match[3] === 'color.jpg') return route.fulfill({ body: colorTile(node), contentType: 'image/png' });
      if (m === denseManifest) {
        const cx = (node.bounds[0] + node.bounds[2]) * 128, cy = (node.bounds[1] + node.bounds[3]) * 128;
        const polygon = Array.from({ length: 8 }, (_, i) => [
          cx + Math.cos(i * Math.PI / 4) * 3, cy + Math.sin(i * Math.PI / 4) * 3,
        ]);
        return route.fulfill({ json: { objects: Array.from({ length: 2048 }, (_, i) => ({
          id: `dense-${i}`, kind: 'building', polygon, base_height: 0, top_height: 10, estimated: true,
        })) } });
      }
      const payload = m === flatManifest ? { objects: [] } : objectsFor(node);
      if (m === offsetManifest) {
        for (const object of payload.objects) {
          object.base_height += 100;
          object.top_height += 100;
        }
      }
      return route.fulfill({ json: payload });
    });
    await page.goto(`${base}/tests/renderer.html?backend=${backend}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__fixture?.ready || window.__fixture?.error || window.__fixtureEarlyError, null, { timeout: 45000 });
    assert.equal(await page.evaluate(() => window.__fixtureEarlyError ?? null), null);
    await settled(page);
    assert.equal(await page.evaluate(() => window.__fixture.backend), backend === 'webgl' ? 'webgl2' : 'webgpu');
    const initial = await page.evaluate(() => window.__fixture.getStats());
    assert.ok(initial.visibleTiles > 0 && initial.visibleTiles <= 16);
    const idleFrames = await page.evaluate(() => window.__fixture.frames);
    await page.waitForTimeout(600);
    assert.equal(await page.evaluate(() => window.__fixture.frames), idleFrames, 'Static scenes must stop submitting frames');
    await page.evaluate(() => window.__fixture.move(0, 1800, 0));
    await settled(page);
    assert.equal(await page.evaluate(() => window.__fixture.getStats().visibleTiles), 1, 'Far view should use the overview');
    await page.evaluate(() => window.__fixture.move(0, 30, 35));
    await settled(page);
    const close = await page.evaluate(() => window.__fixture.getStats());
    assert.ok(close.visibleTiles > 1 && close.visibleTiles <= 16, 'Near view should refine within its tile budget');
    assert.ok(close.residentBytes <= close.cacheBudgetBytes);
    const screenshot = await page.evaluate(() => window.__fixture.snapshot());
    await writeFile(`reports/fixture-${backend}.png`, Buffer.from(screenshot.split(',')[1], 'base64'));
    for (const layer of ['shaded', 'heatmap', 'slope', 'wireframe', 'optical']) {
      await page.evaluate((mode) => window.__fixture.setLayer(mode), layer);
      await settled(page);
    }
    await page.evaluate(() => {
      window.__fixture.setFootprints(true);
      window.__fixture.move(0, 18, 15, 0, 7, 0);
    });
    await settled(page);
    const objectStats = await page.evaluate(() => window.__fixture.getStats());
    assert.ok(objectStats.footprintObjects > 0, JSON.stringify(objectStats));
    await page.evaluate(() => window.__fixture.setRelief(2));
    await settled(page);
    assert.ok(Math.abs(await page.evaluate(() => window.__fixture.getHeight(0, 0)) - 15) < 0.01);
    await page.evaluate(() => window.__fixture.setShadows(true));
    await settled(page);
    await page.evaluate(() => window.__fixture.setShadows(false));
    await settled(page);
    await page.evaluate(() => window.__fixture.setContinuous(true));
    const first = await page.evaluate(() => window.__fixture.frames);
    await page.waitForFunction((start) => window.__fixture.frames >= start + 20 || window.__fixture.error, first, { timeout: 120000 });
    await page.evaluate(() => window.__fixture.setContinuous(false));
    await settled(page);
    const stats = await page.evaluate(() => ({
      backend: window.__fixture.backend, ...window.__fixture.getStats(), draw: window.__fixture.info,
      frameMs: window.__fixture.frameMs.slice(-20), gpuMs: window.__fixture.gpuMs.slice(-20),
      cpuMs: window.__fixture.cpuMs.slice(-20),
      materials: window.__fixture.controller.materials.variants.size,
    }));
    assert.equal(errors.length, 0, errors.slice(0, 5).join('\n'));
    assert.ok(stats.materials <= 5, 'Shaders must be reused, not generated per tile');
    await page.evaluate(() => {
      const fixture = window.__fixture;
      window.__originalMaterials = fixture.controller.materials;
      window.__oldTileWeak = new WeakRef(fixture.controller.store.get('0/0/0'));
      const objectTile = [...fixture.controller.store.cache.values()]
        .map((entry) => entry.resource).find((tile) => tile.objects?.objects > 0);
      if (objectTile) {
        window.__oldFootprintWeak = new WeakRef(objectTile.objects.group);
        window.__oldPositionsWeak = new WeakRef(objectTile.objects.group.children[0].geometry.attributes.position.array);
      }
      window.__oldHeightDisposed = false;
      fixture.controller.store.get('0/0/0').heightTexture.addEventListener('dispose', () => { window.__oldHeightDisposed = true; });
      fixture.setRelief(1);
    });
    assert.ok(await page.evaluate(() => Boolean(window.__oldFootprintWeak && window.__oldPositionsWeak)));
    await page.evaluate(() => window.__fixture.load('fixture-offset'));
    await settled(page);
    assert.equal(await page.evaluate(() => window.__oldHeightDisposed), true, 'Old scene textures must be disposed');
    for (let i = 0; i < 3; i += 1) {
      await page.evaluate(() => window.gc());
      await page.waitForTimeout(50);
    }
    assert.equal(await page.evaluate(() => window.__oldTileWeak.deref() === undefined), true, 'Evicted input must not be retained by renderer callbacks');
    assert.equal(await page.evaluate(() => window.__oldFootprintWeak?.deref() === undefined), true, 'Retired footprint groups must be collectible');
    assert.equal(await page.evaluate(() => window.__oldPositionsWeak?.deref() === undefined), true, 'Retired footprint position arrays must be collectible');
    assert.equal(await page.evaluate(() => window.__fixture.controller.materials === window.__originalMaterials), true);
    assert.ok(Math.abs(await page.evaluate(() => window.__fixture.getHeight(0, 0)) - 7.5) < 0.01, 'New input height offset must be applied without recompiling shaders');
    await page.evaluate(async () => {
      window.__fixture.move(0, 1800, 0);
      await window.__fixture.load('fixture-flat');
    });
    await settled(page);
    assert.equal(await page.evaluate(() => window.__fixture.getStats().surfaceTriangles), 2, 'A flat overview needs only two surface triangles');
    await page.evaluate(async () => {
      window.__fixture.setFootprints(false);
      await window.__fixture.load('fixture-stress');
    });
    for (const [x, z] of [[-35, -35], [35, -35], [35, 35], [-35, 35], [0, 0]]) {
      await page.evaluate(([x, z]) => window.__fixture.move(x, 18, z + 8, x, 7, z), [x, z]);
      await settled(page);
      const memory = await page.evaluate(() => window.__fixture.getStats());
      assert.ok(memory.visibleTiles <= memory.maxVisibleTiles);
      assert.ok(memory.residentBytes <= memory.cacheBudgetBytes, JSON.stringify(memory));
    }
    const memory = await page.evaluate(() => window.__fixture.getStats());
    assert.ok(memory.evictions > 0, 'Panning through a large source must evict old GPU resources');
    await page.evaluate(async () => {
      window.__fixture.setFootprints(true);
      window.__fixture.move(0, 90, 80, 0, 5, 0);
      await window.__fixture.load('fixture-objects');
    });
    await settled(page);
    const dense = await page.evaluate(() => window.__fixture.getStats());
    assert.ok(dense.deferredObjectTiles > 0, 'Excessive object meshes must be deferred before allocation');
    assert.ok(dense.objectBytes <= dense.objectBudgetBytes);
    assert.ok(dense.residentBytes <= dense.cacheBudgetBytes);
    assert.ok(dense.idleRenderSlots <= 64);
    pauseMeshes = true;
    await page.evaluate(() => {
      window.__fixture.setFootprints(false);
      window.__fixture.move(0, 35, 45, 0, 5, 0);
      window.__architecturalLoad = window.__fixture.load('fixture-buildings', 'structured');
    });
    await meshStarted;
    assert.equal(await page.evaluate(() => window.__fixture.getState().ready), false, 'Ground must not display before replacement meshes are available');
    assert.equal(await page.evaluate(() => window.__fixture.getStats().visibleTiles), 0);
    pauseMeshes = false;
    releaseMeshes();
    await page.evaluate(() => window.__architecturalLoad);
    await settled(page);
    const architecture = await page.evaluate(() => {
      const fixture = window.__fixture;
      const ray = fixture.controller.groundRay.clone();
      ray.origin.set(0, 30, 0);
      const hit = fixture.pick(ray);
      return { stats: fixture.getStats(), hit: { height: hit?.height, kind: hit?.representation, buildingId: hit?.buildingId },
        height: fixture.getHeight(0, 0), base: fixture.controller.store.get('0/0/0').heights[33 * 67 + 33] };
    });
    assert.ok(architecture.stats.buildingMeshParts > 0 && architecture.stats.buildingTriangles > 0);
    assert.equal(architecture.stats.meshedBuildings, 1);
    assert.equal(architecture.stats.terrainRepresentation, 'ground-with-building-meshes');
    assert.equal(architecture.base, 1, 'Old building height relief must not remain under its replacement');
    assert.ok(Math.abs(architecture.hit.height - 10) < 1e-5);
    assert.equal(architecture.hit.kind, 'building-mesh');
    assert.equal(architecture.hit.buildingId, 'fitted-building');
    assert.ok(Math.abs(architecture.height - 10) < 1e-5);
    const cutoutPixel = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const position = fixture.camera.position.clone(), rotation = fixture.camera.quaternion.clone();
      const groups = fixture.controller.cover.map((id) => fixture.controller.store.get(id).buildings.group);
      groups.forEach((group) => { group.visible = false; });
      fixture.camera.position.set(0, 40, 0);
      fixture.camera.lookAt(0, 0, 0);
      const image = fixture.snapshot();
      fixture.camera.position.copy(position);
      fixture.camera.quaternion.copy(rotation);
      groups.forEach((group) => { group.visible = true; });
      const bitmap = await createImageBitmap(await (await fetch(image)).blob());
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
      const context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const pixel = [...context.getImageData(Math.floor(bitmap.width / 2), Math.floor(bitmap.height / 2), 1, 1).data];
      bitmap.close();
      return pixel;
    });
    assert.ok(cutoutPixel.slice(0, 3).every((value, i) => Math.abs(value - [18, 28, 43][i]) <= 2),
      `Terrain still renders beneath a replacement footprint: ${cutoutPixel}`);
    for (const mode of ['shaded', 'heatmap', 'slope', 'wireframe', 'optical']) {
      await page.evaluate((mode) => window.__fixture.setLayer(mode), mode);
      await settled(page);
    }
    await page.evaluate(() => window.__fixture.setShadows(true));
    await settled(page);
    await page.evaluate(() => window.__fixture.setShadows(false));
    await settled(page);
    const meshImage = await page.evaluate(() => window.__fixture.snapshot());
    await writeFile(`reports/architectural-${backend}.png`, Buffer.from(meshImage.split(',')[1], 'base64'));
    await page.evaluate(() => {
      const geometry = window.__fixture.controller.store.get('0/0/0').buildings.meshes[0].geometry;
      window.__buildingPositionsWeak = new WeakRef(geometry.attributes.position.array);
      window.__buildingIndicesWeak = new WeakRef(geometry.index.array);
    });
    await page.evaluate(() => window.__fixture.load('fixture-flat'));
    await settled(page);
    for (let i = 0; i < 3; i += 1) {
      await page.evaluate(() => window.gc());
      await page.waitForTimeout(50);
    }
    assert.equal(await page.evaluate(() => window.__buildingPositionsWeak.deref() === undefined), true, 'Retired replacement mesh arrays must be released');
    assert.equal(await page.evaluate(() => window.__buildingIndicesWeak.deref() === undefined), true, 'Retired replacement indices must be released');
    pauseCanopy = true;
    await page.evaluate(() => {
      window.__fixture.move(0, 90, 0, 0, 0, 0);
      window.__treeLoad = window.__fixture.load('fixture-trees', 'structured');
    });
    await canopyStarted;
    assert.equal(await page.evaluate(() => window.__fixture.getState().ready), false, 'Source-bound canopy assets must publish atomically');
    pauseCanopy = false;
    releaseCanopy();
    await page.evaluate(() => window.__treeLoad);
    await settled(page);
    await page.evaluate(() => window.__fixture.setLayer('canopy'));
    await settled(page);
    const trees = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const image = fixture.snapshot();
      const bitmap = await createImageBitmap(await (await fetch(image)).blob());
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const project = (x, y, height = 1) => {
        const point = fixture.camera.position.clone().set((x / 256 - 0.5) * 100, height, (y / 256 - 0.5) * 100);
        point.project(fixture.camera);
        return [Math.round((point.x + 1) * bitmap.width / 2), Math.round((1 - point.y) * bitmap.height / 2)];
      };
      const pixel = (x, y) => [...context.getImageData(...project(x, y), 1, 1).data];
      const pixels = [pixel(54, 86), pixel(216, 216)];
      const [markerX, markerY] = project(48, 80, 1.035);
      const patch = context.getImageData(markerX - 5, markerY - 5, 11, 11).data;
      let markerPixels = 0;
      for (let i = 0; i < patch.length; i += 4) {
        if (patch[i] > 210 && patch[i + 1] > 230 && patch[i + 2] > 210) markerPixels += 1;
      }
      bitmap.close();
      window.__oldCanopyDisposed = false;
      const root = fixture.controller.store.get('0/0/0');
      root.canopyTexture.addEventListener('dispose', () => { window.__oldCanopyDisposed = true; });
      window.__oldCanopyWeak = new WeakRef(root.canopyTexture);
      window.__oldCrownsWeak = new WeakRef(root.crowns.group);
      window.__oldCrownPositionsWeak = new WeakRef(root.crowns.group.children[0].geometry.attributes.position.array);
      return { stats: fixture.getStats(), pixels, markerPixels, candidates: fixture.controller.crownCandidates(),
        variants: fixture.controller.materials.variants.size };
    });
    assert.equal(trees.candidates.length, 2, 'LOD ownership must not duplicate or omit candidate centres');
    assert.equal(trees.stats.visibleCrownCandidates, 2);
    assert.ok(trees.markerPixels >= 2, 'Crown markers must actually appear above opaque terrain, not just exist in the scene graph');
    assert.ok(trees.stats.residentBytes <= trees.stats.cacheBudgetBytes);
    assert.ok(trees.variants <= 6, 'Input-specific masks must reuse the canopy shader');
    const [green, amber] = trees.pixels;
    assert.ok(green[1] > green[0] + 50 && green[1] > green[2] + 35, `Explicit canopy is not visible/aligned: ${green}`);
    assert.ok(amber[0] > amber[1] + 35 && amber[1] > amber[2] + 35, `Uncertain canopy is not separately coloured: ${amber}`);
    const treeImage = await page.evaluate(() => window.__fixture.snapshot());
    await writeFile(`reports/tree-fixture-${backend}.png`, Buffer.from(treeImage.split(',')[1], 'base64'));
    await page.evaluate(() => window.__fixture.setLayer('optical'));
    await settled(page);
    assert.equal(await page.evaluate(() => window.__fixture.getStats().visibleCrownCandidates), 0);
    await page.evaluate(() => window.__fixture.load('fixture-flat'));
    await settled(page);
    for (let i = 0; i < 3; i += 1) {
      await page.evaluate(() => window.gc());
      await page.waitForTimeout(50);
    }
    assert.equal(await page.evaluate(() => window.__oldCanopyDisposed), true);
    assert.equal(await page.evaluate(() => window.__oldCanopyWeak.deref() === undefined), true);
    assert.equal(await page.evaluate(() => window.__oldCrownsWeak.deref() === undefined), true);
    assert.equal(await page.evaluate(() => window.__oldCrownPositionsWeak.deref() === undefined), true);
    await page.evaluate(async () => {
      await window.__fixture.load('fixture-saddle');
      const coordinate = (31.25 / 64 - 0.5) * 100;
      window.__fixture.move(coordinate, 12, coordinate, coordinate, 0, coordinate);
      window.__fixture.setLayer('heatmap');
    });
    await settled(page);
    const dataColours = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const readPixel = async () => {
        const image = fixture.snapshot();
        const bitmap = await createImageBitmap(await (await fetch(image)).blob());
        const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
        context.drawImage(bitmap, 0, 0);
        const pixel = [...context.getImageData(320, 240, 1, 1).data];
        bitmap.close();
        return pixel;
      };
      const root = fixture.controller.store.get('0/0/0');
      const ray = fixture.controller.groundRay.clone();
      ray.origin.copy(fixture.camera.position);
      const hit = fixture.pick(ray);
      const standard = await readPixel();
      const sun = fixture.scene.getObjectByName('TerrainSun'), ambient = fixture.scene.getObjectByName('TerrainAmbient');
      const old = [sun.intensity, ambient.intensity, fixture.renderer.toneMappingExposure];
      sun.intensity = ambient.intensity = 0;
      const dark = await readPixel();
      sun.intensity = 8;
      fixture.renderer.toneMappingExposure = 4;
      const bright = await readPixel();
      [sun.intensity, ambient.intensity, fixture.renderer.toneMappingExposure] = old;
      return { standard, dark, bright, nativeHeight: hit.height,
        gridVertices: root.mesh.geometry.attributes.position.count,
        hasSkirts: root.mesh.geometry.hasAttribute('skirt'), material: root.mesh.material.type,
        geometryTriangles: root.mesh.geometry.index.count / 3 };
    });
    const linearToByte = (value) => Math.round((value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055) * 255);
    const expectedZero = [0.12, 0.2, 0.42].map(linearToByte);
    assert.ok(Math.abs(dataColours.nativeHeight) < 1e-5);
    assert.ok(dataColours.standard.slice(0, 3).every((value, i) => Math.abs(value - expectedZero[i]) <= 2),
      `Height colour must use the 0 m triangle, not the 1.25 m bilinear saddle: ${dataColours.standard}`);
    assert.deepEqual(dataColours.dark, dataColours.standard, 'Removing lights must not change numeric height colours');
    assert.deepEqual(dataColours.bright, dataColours.standard, 'Exposure and stronger lights must not change numeric height colours');
    assert.equal(dataColours.hasSkirts, false);
    assert.equal(dataColours.gridVertices, 65 * 65);
    assert.equal(dataColours.geometryTriangles, 64 * 64 * 2);
    await page.evaluate(async () => {
      await window.__fixture.load('fixture-buildings', 'structured');
      window.__fixture.move(0, 40, 0, 0, 0, 0);
      window.__fixture.setLayer('heatmap');
    });
    await settled(page);
    const roofColours = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const snapshot = async () => {
        const bitmap = await createImageBitmap(await (await fetch(fixture.snapshot())).blob());
        const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
        context.drawImage(bitmap, 0, 0);
        const pixel = [...context.getImageData(320, 240, 1, 1).data];
        bitmap.close();
        return pixel;
      };
      const standard = await snapshot();
      const lights = [];
      fixture.scene.traverse((object) => { if (object.isLight) { lights.push([object, object.intensity]); object.intensity = 0; } });
      const dark = await snapshot();
      for (const [light, intensity] of lights) light.intensity = intensity;
      return { standard, dark };
    });
    assert.deepEqual(roofColours.standard, roofColours.dark, 'Building and terrain data layers must both be unlit');
    await page.evaluate(() => window.__fixture.setLayer('prediction'));
    await settled(page);
    const predictionMap = await page.evaluate(() => {
      const fixture = window.__fixture;
      const root = fixture.controller.store.get('0/0/0');
      const sourceBefore = root.sourceHeights.slice();
      const ray = fixture.controller.groundRay.clone();
      ray.origin.set(0, 40, 0);
      const hit = fixture.pick(ray);
      const before = fixture.snapshot();
      fixture.setRelief(3);
      const exposure = fixture.renderer.toneMappingExposure;
      const lights = [];
      fixture.scene.traverse((object) => { if (object.isLight) { lights.push([object, object.intensity]); object.intensity = 0; } });
      fixture.renderer.toneMappingExposure = 4;
      const after = fixture.snapshot();
      for (const [light, intensity] of lights) light.intensity = intensity;
      fixture.renderer.toneMappingExposure = exposure;
      fixture.setRelief(1);
      const unchanged = sourceBefore.every((value, i) => value === root.sourceHeights[i]);
      window.__predictionTextureWeak = new WeakRef(root.predictionTexture);
      window.__predictionArrayWeak = new WeakRef(root.sourceHeights);
      return { height: hit.height, pointY: hit.point.y, representation: hit.representation, unchanged,
        sameColors: before === after, hiddenBuildings: !root.buildings.group.visible, stats: fixture.getStats() };
    });
    assert.equal(predictionMap.height, 7.5, 'Original prediction must remain 7.5 m even above a 10 m fitted roof and 1 m ground');
    assert.equal(predictionMap.pointY, 0);
    assert.equal(predictionMap.representation, 'source-prediction-map');
    assert.equal(predictionMap.sameColors, true, 'Relief, lighting and exposure must not alter the original prediction map');
    assert.equal(predictionMap.hiddenBuildings, true);
    assert.equal(predictionMap.unchanged, true);
    assert.equal(predictionMap.stats.buildingTriangles, 0);
    await page.evaluate(() => window.__fixture.setLayer('heatmap'));
    await settled(page);
    assert.ok(await page.evaluate(() => window.__fixture.controller.cover.every((id) =>
      window.__fixture.controller.store.get(id).buildings.group.visible)));
    await page.evaluate(async () => {
      await window.__fixture.load('fixture-slope');
      window.__fixture.move(0, 180, 80, 0, 50, 0);
      window.__fixture.setLayer('slope');
    });
    await settled(page);
    for (let i = 0; i < 3; i += 1) {
      await page.evaluate(() => window.gc());
      await page.waitForTimeout(50);
    }
    assert.equal(await page.evaluate(() => window.__predictionTextureWeak.deref() === undefined), true);
    assert.equal(await page.evaluate(() => window.__predictionArrayWeak.deref() === undefined), true);
    const slopeColour = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const bitmap = await createImageBitmap(await (await fetch(fixture.snapshot())).blob());
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      const pixel = [...context.getImageData(320, 240, 1, 1).data];
      bitmap.close();
      return pixel;
    });
    assert.ok(slopeColour.slice(0, 3).every((value, i) => Math.abs(value - roofColours.standard[i]) <= 2),
      `A 45-degree rendered plane must use the palette midpoint: ${slopeColour}`);
    pauseFoliage = true;
    await page.evaluate(() => {
      window.__fixture.move(-31.25 + 12, 6, -18.75 + 14, -31.25, 6, -18.75);
      window.__foliageLoad = window.__fixture.load('fixture-canopy', 'canopy');
    });
    await foliageStarted;
    assert.equal(await page.evaluate(() => window.__fixture.getState().ready), false,
      'Ground, buildings and separate foliage must publish together');
    pauseFoliage = false;
    releaseFoliage();
    await page.evaluate(() => window.__foliageLoad);
    await settled(page);
    await page.evaluate(() => window.__fixture.setLayer('optical'));
    await settled(page);
    const foliage = await page.evaluate(() => {
      const fixture = window.__fixture, ray = fixture.controller.groundRay.clone();
      ray.origin.set(-30.25, 4, -3.75); ray.direction.set(0, 0, -1);
      const openAir = fixture.pick(ray);
      ray.origin.y = 10;
      const leaf = fixture.pick(ray);
      return { stats: fixture.getStats(), ground: fixture.getHeight(-31.25, -18.75),
        openAir: openAir?.representation ?? null, leaf: leaf?.representation,
        markers: fixture.controller.crownCandidates() };
    });
    assert.equal(foliage.ground, 1, 'Canopy must not displace the ground sampler');
    assert.equal(foliage.openAir, null, 'Space beneath the crown must not contain a terrain mound');
    assert.equal(foliage.leaf, 'canopy-proxy', 'Visible foliage must be pickable as separate estimated geometry');
    assert.equal(foliage.stats.estimatedStems, 1);
    assert.equal(foliage.stats.foliageSamples, 5);
    assert.equal(foliage.stats.crownMeshes, 1);
    assert.equal(foliage.stats.estimatedBranches, 3);
    assert.equal(foliage.stats.canopyReliefVisible, false);
    assert.equal(foliage.stats.canopyGeometryVisible, true);
    assert.ok(Math.abs(foliage.markers[0].y - 12.035) < 1e-6, 'Crown markers must stay at canopy top, not ground height');
    await writeFile(`reports/separate-canopy-${backend}.png`,
      Buffer.from((await page.evaluate(() => window.__fixture.snapshot())).split(',')[1], 'base64'));
    for (const mode of ['shaded', 'slope', 'wireframe', 'canopy', 'heatmap']) {
      await page.evaluate((mode) => window.__fixture.setLayer(mode), mode);
      await settled(page);
    }
    await page.evaluate(() => window.__fixture.move(-31.25, 30, -18.75, -31.25, 1, -18.75));
    await settled(page);
    foliage.colors = await page.evaluate(async () => {
      const fixture = window.__fixture;
      const pixel = async () => {
        const bitmap = await createImageBitmap(await (await fetch(fixture.snapshot())).blob());
        const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
        context.drawImage(bitmap, 0, 0);
        const result = [...context.getImageData(320, 240, 1, 1).data];
        bitmap.close();
        return result;
      };
      const standard = await pixel(), lights = [];
      fixture.scene.traverse((object) => { if (object.isLight) { lights.push([object, object.intensity]); object.intensity = 0; } });
      const exposure = fixture.renderer.toneMappingExposure;
      fixture.renderer.toneMappingExposure = 4;
      const dark = await pixel();
      for (const [light, intensity] of lights) light.intensity = intensity;
      fixture.renderer.toneMappingExposure = exposure;
      const ray = fixture.controller.groundRay.clone();
      ray.origin.copy(fixture.camera.position);
      return { standard, dark, height: fixture.pick(ray)?.height };
    });
    assert.deepEqual(foliage.colors.standard, foliage.colors.dark, 'Foliage data colors must also ignore lighting and exposure');
    assert.ok(Math.abs(foliage.colors.height - 12) < 1e-4);
    assert.ok(foliage.colors.standard[0] > 150 && foliage.colors.standard[1] > 180,
      'Source-green instance colors must not multiply the numeric palette');
    await page.evaluate(() => window.__fixture.setShadows(true));
    await settled(page);
    await page.evaluate(() => {
      window.__fixture.setShadows(false);
      const canopy = [...window.__fixture.controller.store.cache.values()].map((entry) => entry.resource.canopies)
        .find((item) => item?.meshes.length);
      window.__foliageGroupWeak = new WeakRef(canopy.group);
      window.__foliageIndicesWeak = new WeakRef(canopy.meshes[0].geometry.index.array);
      window.__foliageColorsWeak = new WeakRef(canopy.meshes[0].geometry.attributes.sampleColor.array);
    });
    await page.evaluate(() => window.__fixture.load('fixture-flat'));
    await settled(page);
    for (let i = 0; i < 3; i += 1) {
      await page.evaluate(() => window.gc());
      await page.waitForTimeout(50);
    }
    assert.equal(await page.evaluate(() => window.__foliageGroupWeak.deref() === undefined), true,
      'Evicted connected foliage groups must be collectible');
    assert.equal(await page.evaluate(() => window.__foliageIndicesWeak.deref() === undefined), true,
      'Evicted canopy index arrays must be collectible');
    assert.equal(await page.evaluate(() => window.__foliageColorsWeak.deref() === undefined), true,
      'Evicted canopy color buffers must be collectible');
    assert.equal(errors.length, 0, errors.slice(0, 5).join('\n'));
    report.backends.push({ ...stats, tileRequests: requests.length, memoryStress: memory, denseObjects: dense,
      architecture, trees, foliage, dataColours, roofColours, predictionMap, slopeColour });
    console.log(`${stats.backend}: ${stats.visibleTiles} visible tiles, ${stats.draw.drawCalls} draws, ${stats.surfaceTriangles} surface triangles, ${(stats.residentBytes / 1048576).toFixed(1)} MiB tracked allocations`);
    await page.close();
  }
  await writeFile('reports/renderer-regression.json', JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
