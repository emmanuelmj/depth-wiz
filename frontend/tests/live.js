import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { captureScene, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5180';
const view = process.env.VIEW || 'structured';
const sceneId = process.env.SCENE_ID || 'dc-03-26';
const expectedRun = process.env.EXPECTED_MODEL_RUN;
const reportDir = process.env.REPORT_DIR || 'reports';
const canvasOnly = process.env.CANVAS_CAPTURE === '1';
const browser = await launchSoftwareBrowser();
await mkdir(reportDir, { recursive: true });
const report = { generatedAt: new Date().toISOString(), adapter: 'SwiftShader (software, not an RTX GPU)', canvasOnly, runs: [] };
async function settled(page, representation, afterFrame = -1) {
  await page.waitForFunction(({ view, afterFrame }) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getState().source?.representation === view &&
      window.__depthwizard.getStats().renderedFrames > afterFrame &&
      window.__depthwizard.getStats().pendingRequests === 0 &&
      window.__depthwizard.getStats().activity === 'idle'), { view: representation, afterFrame }, { timeout: 120000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [], failures = [], foreign = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => {
      if (message.type() === 'error') errors.push(message.text().slice(0, 1000));
    });
    page.on('response', async (response) => {
      if (response.status() >= 400) {
        failures.push({ path: new URL(response.url()).pathname, status: response.status(),
          detail: (await response.text()).slice(0, 1000) });
      }
    });
    page.on('request', (request) => {
      const url = new URL(request.url());
      if (['http:', 'https:'].includes(url.protocol) && url.origin !== new URL(base).origin) foreign.push(url.origin);
    });
    const sceneQuery = process.env.SCENE_ID ? `&scene=${encodeURIComponent(sceneId)}` : '';
    await page.goto(`${base}/?backend=${backend}&quality=low&dpr=1&view=${view}${sceneQuery}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__depthwizard?.ready || window.__depthwizard?.error, null, { timeout: 120000 });
    assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
    assert.equal(await page.evaluate(() => window.__depthwizard.backend), backend);
    assert.equal(await page.evaluate(() => window.__depthwizard.getState().manifest.scene_id), sceneId);
    assert.equal(await page.evaluate(() => window.__depthwizard.getState().source.representation), view);
    if (expectedRun) {
      assert.equal(await page.evaluate(() => window.__depthwizard.getState().source.provenance.model.run), expectedRun);
    }
    if (process.env.EXPECTED_SEMANTIC_PROVIDER && view !== 'surface') {
      assert.equal(await page.evaluate(() => window.__depthwizard.getState().source.reconstruction.semantic_provenance.inference?.provider),
        process.env.EXPECTED_SEMANTIC_PROVIDER);
    }
    await settled(page, view);
    assert.equal(await page.locator('#three-canvas').evaluate((canvas) => canvas.closest('.sidebar-panel') === null), true);
    if (view === 'structured') {
      const originalWorld = await page.evaluate(() => window.__depthwizard.getState().manifest.world);
      const counts = await page.evaluate(() => window.__depthwizard.getState().source.reconstruction.counts);
      assert.ok(counts.fitted_roofs > 0 && counts.class_pixels.road > 0);
      const meshStats = await page.evaluate(() => window.__depthwizard.getStats());
      assert.equal(meshStats.terrainRepresentation, 'ground-with-building-meshes');
      assert.ok(meshStats.meshedBuildings > 0 && meshStats.buildingMeshParts > 0 && meshStats.buildingTriangles > 0);
      const root = await page.evaluate(() => window.__depthwizard.getState().manifest.tiles[0]);
      const [surfaceBytes, groundBytes, meshPacket] = await Promise.all(
        [root.height_url, root.ground_url, root.meshes_url].map(async (url, index) => {
          const response = await fetch(base + url);
          if (!response.ok) throw new Error(await response.text());
          return index === 2 ? response.json() : response.arrayBuffer();
        }),
      );
      const surface = new Float32Array(surfaceBytes);
      const ground = new Float32Array(groundBytes);
      assert.ok(surface.some((height, i) => height - ground[i] > 0.01), 'Supported buildings must be removed from the rendered terrain heights');
      assert.ok(meshPacket.objects.length > 0);
      await page.selectOption('#representation-select', 'surface');
      await settled(page, 'surface');
      assert.deepEqual(await page.evaluate(() => window.__depthwizard.getState().manifest.world), originalWorld);
      await page.selectOption('#representation-select', 'structured');
      await settled(page, 'structured');
      assert.deepEqual(await page.evaluate(() => window.__depthwizard.getState().manifest.world), originalWorld);
    }
    const beforeLayer = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.click('[data-mode="shaded"]');
    await page.waitForFunction((before) => window.__depthwizard.getStats().renderedFrames > before, beforeLayer);
    await settled(page, view);
    await captureScene(page, `${reportDir}/live-geometry-${backend}.png`, { canvasOnly });
    if (view === 'structured') {
      const treeSummary = await page.evaluate(() => window.__depthwizard.getState().source.reconstruction.trees);
      assert.equal(treeSummary.status, 'available');
      assert.ok(treeSummary.counts.tree_pixels > 0);
      assert.equal(treeSummary.instances_verified, false);
      const beforeCanopy = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      await page.click('#layer-canopy');
      await settled(page, view, beforeCanopy);
      assert.equal(await page.locator('#tree-legend').isVisible(), true);
      assert.equal(await page.evaluate(() => window.__depthwizard.getStats().layer), 'canopy');
      await captureScene(page, `${reportDir}/live-canopy-${backend}.png`, { canvasOnly });
      if (treeSummary.counts.crown_candidates > 0) {
        const beforeCrown = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
        await page.click('#btn-focus-tree');
        await settled(page, view, beforeCrown);
        assert.ok(await page.evaluate(() => window.__depthwizard.getStats().visibleCrownCandidates > 0));
        const markerPixels = await page.evaluate(async () => {
          const app = window.__depthwizard;
          const crown = app.getCrownCandidates().find((candidate) =>
            Math.abs(candidate.x - app.controls.target.x) < 1e-6 && Math.abs(candidate.z - app.controls.target.z) < 1e-6);
          if (!crown) throw new Error('Focused crown disappeared from the displayed tile cover');
          app.renderer.render(app.scene, app.camera);
          const image = app.renderer.domElement.toDataURL('image/png');
          const bitmap = await createImageBitmap(await (await fetch(image)).blob());
          const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext('2d');
          context.drawImage(bitmap, 0, 0);
          const point = app.camera.position.clone().set(crown.x, crown.y, crown.z).project(app.camera);
          const x = Math.round((point.x + 1) * bitmap.width / 2), y = Math.round((1 - point.y) * bitmap.height / 2);
          const patch = context.getImageData(x - 8, y - 8, 17, 17).data;
          bitmap.close();
          let count = 0;
          for (let i = 0; i < patch.length; i += 4) {
            if (patch[i] > 210 && patch[i + 1] > 230 && patch[i + 2] > 210) count += 1;
          }
          return count;
        });
        assert.ok(markerPixels >= 2, 'The focused treetop must have a visible marker at its actual source coordinate');
        await captureScene(page, `${reportDir}/live-crown-${backend}.png`, { canvasOnly });
      }
      const beforeReset = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      await page.click('#btn-reset-cam');
      await settled(page, view, beforeReset);
      await page.click('[data-mode="shaded"]');
      await settled(page, view);
      const beforeFocus = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      await page.click('#btn-focus-building');
      await page.waitForFunction((before) => window.__depthwizard.getStats().renderedFrames > before, beforeFocus);
      await settled(page, view);
      await captureScene(page, `${reportDir}/live-building-${backend}.png`, { canvasOnly });
      await page.click('#btn-reset-cam');
      await settled(page, view);
    }
    await page.click('[data-mode="optical"]');
    await settled(page, view);
    await page.waitForTimeout(2300);
    const initial = await page.evaluate(() => window.__depthwizard.getStats());
    assert.ok(initial.visibleTiles > 0 && initial.visibleTiles <= initial.maxVisibleTiles);
    const idleFrames = initial.renderedFrames;
    await page.waitForTimeout(700);
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().renderedFrames), idleFrames);
    const profile = await page.evaluate(() => window.__depthwizard.profile({ frames: 24, warmupFrames: 8 }));
    assert.equal(profile.measuredFrames, 24);
    await page.evaluate(() => window.__depthwizard.telemetry.flush());
    await page.waitForFunction(() => window.__depthwizard.telemetry.getStatus().queued === 0, null, { timeout: 15000 });
    const session = await page.evaluate(() => window.__depthwizard.telemetry.sessionId);
    const response = await fetch(`${base}/api/render-telemetry/${session}?limit=100`);
    assert.ok(response.ok);
    const persisted = await response.json();
    for (const type of ['session', 'sample', 'benchmark']) {
      assert.ok(persisted.records.some((record) => record.type === type), `Missing persisted ${type} telemetry`);
    }
    assert.equal(failures.length, 0, JSON.stringify(failures, null, 2));
    assert.equal(errors.length, 0, errors.join('\n'));
    assert.deepEqual(foreign, []);
    await page.waitForFunction(() => window.__depthwizard.getStats().pendingRequests === 0 &&
      window.__depthwizard.getStats().activity === 'idle', null, { timeout: 120000 });
    await captureScene(page, `${reportDir}/live-${backend}.png`, { canvasOnly });
    const end = await page.evaluate(() => ({
      stats: window.__depthwizard.getStats(),
      source: window.__depthwizard.getState().source,
      transport: window.__depthwizard.telemetry.getStatus(),
    }));
    report.runs.push({ backend, initial, profile, end, persistedRecords: persisted.records.length });
    console.log(`${backend}: ready, ${end.stats.visibleTiles} visible tiles, telemetry ${end.transport.state}, ${profile.measuredFrames}-frame profile persisted`);
    await page.close();
  }
  await writeFile(`${reportDir}/live-integration.json`, JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}
