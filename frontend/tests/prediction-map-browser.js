import assert from 'node:assert/strict';
import { launchSoftwareBrowser } from './browser-support.js';
import { heightData, makeManifest } from './fixtures.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const response = await fetch(`${base}/api/scenes/dc-03-26/stream?view=surface`);
assert.ok(response.ok);
const original = await response.json();
const browser = await launchSoftwareBrowser();
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 640, height: 480 } });
    const manifest = makeManifest(0, { error: 0 });
    manifest.prediction = { source_revision: 'unchanged-source', height_range: [0, 20], units: 'm', product: 'AGL' };
    const root = manifest.tiles[0];
    root.color_url = original.tiles[0].color_url;
    root.prediction_url = '/fixture/0/0/0/prediction.f32';
    await page.route('**/api/scenes/fixture/stream', (route) => route.fulfill({ json: manifest }));
    await page.route('**/fixture/0/0/0/*.f32', (route) => {
      const prediction = route.request().url().includes('prediction.f32');
      return route.fulfill({ contentType: 'application/octet-stream',
        body: Buffer.from(heightData(root, manifest, () => prediction ? 12 : 0).buffer) });
    });
    await page.goto(`${base}/tests/renderer.html?backend=${backend}`, { waitUntil: 'domcontentloaded' });
    const settled = async () => {
      await page.waitForFunction(() => window.__fixture?.error ||
        (window.__fixture?.ready && !window.__fixture.drawing && !window.__fixture.controller.dirty &&
          window.__fixture.getStats().pendingRequests === 0), null, { timeout: 60000 });
      assert.equal(await page.evaluate(() => window.__fixture.error), null);
    };
    await settled();
    await page.evaluate(() => {
      window.__fixture.move(0, 80, 0, 0, 0, 0);
      window.__fixture.setLayer('heatmap');
    });
    await settled();
    const ground = await page.evaluate(() => window.__fixture.snapshot());
    await page.evaluate(() => window.__fixture.setLayer('prediction'));
    await settled();
    const prediction = await page.evaluate(() => {
      const fixture = window.__fixture, ray = fixture.controller.groundRay.clone();
      ray.origin.copy(fixture.camera.position);
      const hit = fixture.pick(ray);
      const image = fixture.snapshot();
      fixture.renderer.toneMappingExposure = 4;
      fixture.setRelief(3);
      const changed = fixture.snapshot();
      return { image, unchanged: image === changed, height: hit.height, pointY: hit.point.y,
        bytes: fixture.getStats().residentBytes, budget: fixture.getStats().cacheBudgetBytes };
    });
    assert.notEqual(prediction.image, ground, 'Nonzero original predictions must not inherit the zero-ground palette');
    assert.equal(prediction.unchanged, true);
    assert.equal(prediction.height, 12);
    assert.equal(prediction.pointY, 0);
    assert.ok(prediction.bytes <= prediction.budget);
    await page.evaluate(() => window.__fixture.setLayer('heatmap'));
    await settled();
    assert.equal(await page.evaluate(() => window.__fixture.snapshot()), ground);
    await page.close();
    console.log(`${backend}: native 12 m prediction remains separate from zero ground, relief and exposure`);
  }
} finally {
  await browser.close();
}
