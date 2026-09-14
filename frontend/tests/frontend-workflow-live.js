import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5180';
const sceneId = process.env.SCENE_ID || 'dc-03-26';
const output = process.env.REPORT_DIR || 'reports/frontend-workflow';
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1366, height: 900 }, acceptDownloads: true });
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await freezeDevelopmentModules(page);
    await page.goto(`${base}/?scene=${sceneId}&view=canopy&backend=${backend}&quality=balanced&dpr=1`,
      { waitUntil: 'domcontentloaded' });
    const settled = async (after = -1) => {
      await page.waitForFunction((after) => window.__depthwizard?.error ||
        (window.__depthwizard?.ready && window.__depthwizard.getStats().pendingRequests === 0 &&
          window.__depthwizard.getStats().activity === 'idle' && window.__depthwizard.getStats().renderedFrames > after),
      after, { timeout: 120000 });
      assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
    };
    await settled();
    assert.equal(await page.evaluate(() => window.__depthwizard.backend), backend);
    assert.equal(await page.evaluate(() => window.__depthwizard.renderer.samples), 4);
    const reference = await page.evaluate(() => window.__depthwizard.getState().manifest.tiles[0].prediction_url);
    const digest = async () => createHash('sha256').update(Buffer.from(
      await (await page.request.get(base + reference)).body())).digest('hex');
    const before = await digest();
    assert.ok(await page.evaluate(() => window.__depthwizard.getStats().canopySurfaceTriangles > 0));
    await page.waitForFunction(() => document.getElementById('saved-scene-select').options.length > 1);

    const selectLayer = async (mode) => {
      const frame = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      const activity = await page.evaluate((mode) => {
        window.__depthwizard.setLayer(mode);
        return window.__depthwizard.getStats().activity;
      }, mode);
      assert.equal(activity, 'active', 'Invalidation must not expose stale idle state before the next frame');
      await settled(frame);
    };
    await selectLayer('prediction');
    assert.equal(await page.locator('#building-height-slider').isDisabled(), true);
    const point = async (u, v) => page.evaluate(([u, v]) => {
      const app = window.__depthwizard, world = app.getState().manifest.world;
      const position = app.camera.position.clone().set((u - 0.5) * world.width, 0, (v - 0.5) * world.depth).project(app.camera);
      const box = app.renderer.domElement.getBoundingClientRect();
      return { x: box.x + (position.x + 1) * box.width / 2, y: box.y + (1 - position.y) * box.height / 2 };
    }, [u, v]);
    const selected = await point(0.45, 0.45);
    await page.mouse.click(selected.x, selected.y);
    await page.waitForFunction(() => document.getElementById('inspector-badge').textContent.includes('Original AGL'));
    await page.click('#inspector-close-btn');
    assert.equal(await page.locator('#header-inspection').isVisible(), false);

    await page.click('#panel-tab-analysis');
    await page.click('#btn-sample-transect');
    const start = await point(0.23, 0.38), end = await point(0.66, 0.7);
    await page.mouse.click(start.x, start.y);
    assert.equal(await page.locator('#transect-overlay').isVisible(), true);
    const response = page.waitForResponse((result) => new URL(result.url()).pathname === `/api/transect/${sceneId}`);
    await page.mouse.click(end.x, end.y);
    assert.equal((await response).status(), 200);
    await page.waitForFunction(() => document.getElementById('transectDrawer').classList.contains('open'));
    assert.equal(await page.locator('#transect-end-marker').isVisible(), true);
    await page.click('#btn-close-drawer');
    assert.equal(await page.locator('#transect-overlay').isVisible(), false);

    const downloadEvent = page.waitForEvent('download');
    await page.click('#btn-export-source');
    const download = await downloadEvent;
    assert.equal(await download.failure(), null);
    assert.ok(download.suggestedFilename().includes(sceneId));
    await page.click('#btn-open-benchmarks');
    assert.equal(await page.locator('#benchmarkModal').evaluate((node) => node.open), true);
    await page.waitForFunction(() => [...document.getElementById('benchmark-run').options]
      .some((option) => option.text.includes('CHMv2-in3') && option.text.includes('30')));
    const currentReport = await page.locator('#benchmark-run option').evaluateAll((options) =>
      options.find((option) => option.textContent.includes('CHMv2-in3')).value);
    await page.selectOption('#benchmark-run', currentReport);
    assert.match(await page.locator('#benchmark-note').innerText(), /24db1faca8c3/);
    assert.match(await page.locator('#benchmark-tbody').innerText(), /5\.190 m/);
    assert.match(await page.locator('#benchmark-tbody').innerText(), /9\.114 m/);
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#benchmarkModal').evaluate((node) => node.open), false);

    await page.click('#panel-tab-view');
    await selectLayer('optical');
    const frame = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.focusTree());
    await settled(frame);
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().layer), 'optical');
    await captureScene(page, `${output}/crown-${backend}.png`, { canvasOnly: true });
    await page.click('#btn-reset-cam');
    await settled();
    await page.click('#btn-mode-street');
    assert.equal(await page.locator('#btn-mode-street').getAttribute('aria-pressed'), 'true');
    await page.click('#btn-mode-orbit');
    assert.equal(await page.locator('#btn-mode-orbit').getAttribute('aria-pressed'), 'true');
    await page.click('#btn-drone-flight');
    assert.equal(await page.locator('#btn-drone-flight').getAttribute('aria-pressed'), 'true');
    await page.click('#btn-mode-orbit');
    await settled();

    await page.click('#btn-import-image');
    await page.setInputFiles('#file-input', resolve('../backend/static/demo_data/dc-03-26/optical.png'));
    await page.route('**/api/upload', (route) => route.fulfill({
      status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'Fixture model unavailable' }),
    }));
    await page.click('#btn-upload');
    await page.waitForFunction(() => document.getElementById('upload-status-msg').textContent.includes('Fixture model unavailable'));
    assert.equal(await page.evaluate(() => window.__depthwizard.getState().id), sceneId);
    assert.equal(await digest(), before);
    await page.unroute('**/api/upload');
    await page.click('#panel-tab-view');

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(() => document.getElementById('workspace-panel').hidden);
    assert.equal(await page.locator('.viewport-center').evaluate((node) => node.clientWidth), 390);
    assert.equal(await page.locator('.top-bar').evaluate((node) => node.scrollWidth), 390);
    await page.click('#btn-toggle-panel');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#workspace-panel').isVisible(), false);
    await page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
    assert.equal(await page.evaluate(() => window.__depthwizard.ready), false);
    await page.click('#btn-toggle-panel');
    assert.equal(await page.locator('#workspace-panel').isVisible(), false, 'Disposed UI must not retain active listeners');
    assert.deepEqual(errors, []);
    console.log(`${backend}: source map, inspection, chosen transect, download, modal, navigation, upload failure and mobile layout passed`);
    await page.close();
  }
} finally {
  await browser.close();
}
