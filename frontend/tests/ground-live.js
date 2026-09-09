import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { captureScene, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const sceneId = process.env.SCENE_ID;
if (!sceneId) throw new Error('SCENE_ID must identify an existing model-inferred test scene');
const output = process.env.REPORT_DIR || 'reports/ground';
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
const report = { scene_id: sceneId, adapter: 'SwiftShader software rendering, not physical GPU performance', runs: [] };

async function json(path) {
  const response = await fetch(base + path);
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

async function settled(page, view, after = -1) {
  await page.waitForFunction(({ view, after }) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getState().source.representation === view &&
      window.__depthwizard.getStats().renderedFrames > after && window.__depthwizard.getStats().pendingRequests === 0 &&
      window.__depthwizard.getStats().activity === 'idle'), { view, after }, { timeout: 180000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}

async function capture(page, filename) {
  await captureScene(page, `${output}/${filename}`, { canvasOnly: true });
}

try {
  const details = await json(`/api/scenes/${sceneId}`);
  const canopyManifest = await json(`/api/scenes/${sceneId}/stream?view=structured`);
  const crownPacket = await json(canopyManifest.tiles[0].crowns_url);
  const crown = crownPacket.crowns.find((item) => item.evidence !== 'raised-vegetation');
  assert.ok(crown, 'The fixture scene needs genuine tree-class evidence to check canopy removal');
  const original = await json(`/api/inspect/${sceneId}?x=${crown.source_pixel[0]}&y=${crown.source_pixel[1]}`);
  assert.ok(original.metrics.native_height > 2);
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [], failed = [], requested = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('response', (response) => { if (response.status() >= 400) failed.push([response.status(), new URL(response.url()).pathname]); });
    page.on('request', (request) => requested.push(new URL(request.url()).pathname));
    await page.goto(`${base}/?scene=${sceneId}&backend=${backend}&quality=low&dpr=1`, { waitUntil: 'domcontentloaded' });
    await settled(page, 'terrain');
    assert.equal(await page.locator('#representation-select').inputValue(), 'terrain');
    assert.equal(await page.locator('#layer-canopy').isDisabled(), true);
    assert.equal(await page.locator('#btn-focus-tree').isDisabled(), true);
    assert.ok(await page.locator('#representation-status').textContent().then((text) => text.includes('flat local ground')));
    const state = await page.evaluate(() => ({
      source: window.__depthwizard.getState().source, manifest: window.__depthwizard.getState().manifest,
      stats: window.__depthwizard.getStats(),
    }));
    assert.equal(state.source.provenance.model.run, process.env.EXPECTED_MODEL_RUN || 'chmv2-in3');
    if (process.env.EXPECTED_SEMANTIC_PROVIDER) {
      assert.equal(state.source.reconstruction.semantic_provenance.inference?.provider, process.env.EXPECTED_SEMANTIC_PROVIDER);
      assert.ok((await page.locator('#segmentation-status').textContent()).includes('shared inference pass'));
    }
    assert.equal(state.source.reconstruction.trees.status, 'hidden');
    assert.equal(state.stats.crownCandidates, 0);
    assert.equal(state.stats.visibleCrownCandidates, 0);
    assert.equal(state.stats.canopyReliefVisible, false);
    assert.ok(state.stats.meshedBuildings > 0);
    assert.equal(await page.evaluate(() => {
      const surfaces = [];
      window.__depthwizard.scene.traverse((object) => {
        if (object.visible && object.name.startsWith('TerrainTile:')) surfaces.push(object.geometry);
      });
      return surfaces.every((geometry) => !geometry.hasAttribute('skirt') &&
        geometry.userData.triangles === geometry.userData.surfaceTriangles);
    }), true, 'Terrain must not contain artificial vertical skirt walls');
    assert.ok(!requested.some((path) => path.endsWith('canopy.png') || path.endsWith('crowns.json')));
    const root = state.manifest.tiles[0];
    const heightsResponse = await fetch(base + root.ground_url);
    assert.ok(heightsResponse.ok);
    const heights = new Float32Array(await heightsResponse.arrayBuffer());
    assert.ok(heights.every((height) => height === 0), 'AGL-only ground must be the labelled local plane, not residual canopy bumps');
    const groundHit = await page.evaluate((pixel) => {
      const app = window.__depthwizard;
      const { world, source } = app.getState().manifest;
      const x = (pixel[0] / (source.width - 1) - 0.5) * world.width;
      const z = (pixel[1] / (source.height - 1) - 0.5) * world.depth;
      let tile;
      app.scene.traverse((object) => { if (!tile && object.visible && object.userData.tile?.buildings) tile = object.userData.tile; });
      const ray = tile.buildings.raycaster.ray.clone();
      ray.origin.set(x, 100, z); ray.direction.set(0, -1, 0);
      const hit = app.pickTerrainRay(ray);
      return { displayedWorldHeight: app.getTerrainHeight(x, z), height: hit?.height, representation: hit?.representation };
    }, crown.source_pixel);
    assert.equal(groundHit.representation, 'terrain-ground');
    assert.ok(Math.abs(groundHit.height) < 1e-4);
    const renderedWorldHeight = (0 - state.manifest.world.height_offset) * state.manifest.world.height_scale;
    assert.ok(Math.abs(groundHit.displayedWorldHeight - renderedWorldHeight) < 1e-4);
    await capture(page, `ground-optical-${backend}.png`);
    const beforeShaded = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.click('[data-mode="shaded"]');
    await settled(page, 'terrain', beforeShaded);
    await capture(page, `ground-geometry-${backend}.png`);
    await page.selectOption('#representation-select', 'structured');
    await settled(page, 'structured');
    assert.equal(await page.locator('#layer-canopy').isDisabled(), false);
    const beforeCanopy = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.click('#layer-canopy');
    await settled(page, 'structured', beforeCanopy);
    assert.ok(await page.evaluate(() => window.__depthwizard.getStats().visibleCrownCandidates > 0));
    await capture(page, `canopy-opt-in-${backend}.png`);
    await page.selectOption('#representation-select', 'terrain');
    await settled(page, 'terrain');
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().layer), 'optical');
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().crownCandidates), 0);
    assert.deepEqual((await json(`/api/inspect/${sceneId}?x=${crown.source_pixel[0]}&y=${crown.source_pixel[1]}`)).metrics, original.metrics);
    const profile = await page.evaluate(() => window.__depthwizard.profile({ frames: 24, warmupFrames: 8 }));
    await settled(page, 'terrain');
    const stats = await page.evaluate(() => window.__depthwizard.getStats());
    assert.ok(stats.residentBytes <= stats.cacheBudgetBytes);
    assert.ok(stats.visibleTiles <= stats.maxVisibleTiles);
    assert.equal(errors.length, 0, errors.join('\n'));
    assert.deepEqual(failed, []);
    report.runs.push({ backend, source: state.source, groundHit, original_height: original.metrics.native_height,
      model: details.model, inference_seconds: details.timing_s.model, profile, stats });
    await writeFile(`${output}/ground-integration.json`, JSON.stringify(report, null, 2));
    console.log(`${backend}: flat labelled ground, ${stats.meshedBuildings} visible mesh buildings, no canopy, original heights preserved`);
    await page.close();
  }
} finally {
  await browser.close();
}
