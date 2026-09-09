import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const uploaded = JSON.parse(await readFile('../reports/prediction-render-separation/georeferenced-upload.json', 'utf8'));
const id = uploaded.id;
const output = 'reports/prediction-render-separation/georeferenced-boulder';
await mkdir(output, { recursive: true });
const response = await fetch(`${base}/api/scenes/${id}/stream?view=canopy`);
assert.equal(response.status, 200);
const manifest = await response.json();
assert.equal(manifest.source.ground_reference.kind, 'source-minus-agl');
assert.equal(manifest.world.height_scale_mode, 'metric');
assert.equal(manifest.world.height_scale, 100 / ((manifest.source.width - 1) * 0.6));
const groundResponse = await fetch(base + manifest.tiles[0].ground_url);
assert.ok(groundResponse.ok);
const ground = new Float32Array(await groundResponse.arrayBuffer());
const min = Math.min(...ground), max = Math.max(...ground);
assert.ok(max - min > 100, 'Broad terrain must not be lost by object-height removal');
const report = { id, source: manifest.source, ground_range_m: [min, max], world: manifest.world, backends: [] };
const browser = await launchSoftwareBrowser();
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
    await freezeDevelopmentModules(page);
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const settled = async (view, after = -1) => {
      await page.waitForFunction(({ view, after }) => window.__depthwizard?.error ||
        (window.__depthwizard?.ready && window.__depthwizard.getState().source.representation === view &&
          window.__depthwizard.getStats().renderedFrames > after &&
          window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
      { view, after }, { timeout: 300000 });
      assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
    };
    await page.goto(`${base}/?scene=${id}&view=canopy&quality=balanced&dpr=1&backend=${backend}`,
      { waitUntil: 'domcontentloaded' });
    await settled('canopy');
    await captureScene(page, `${output}/${backend}-optical.png`, { canvasOnly: true });
    await page.selectOption('#representation-select', 'terrain');
    await settled('terrain');
    let after = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.setLayer('shaded'));
    await settled('terrain', after);
    await captureScene(page, `${output}/${backend}-terrain-geometry.png`, { canvasOnly: true });
    after = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.setLayer('prediction'));
    await settled('terrain', after);
    await captureScene(page, `${output}/${backend}-source-prediction.png`, { canvasOnly: true });
    assert.equal(await page.evaluate(() => window.__depthwizard.getState().manifest.prediction.product), 'AGL');
    assert.ok(await page.evaluate(() => window.__depthwizard.getState().manifest.prediction.height_range[1] < 100),
      'The prediction map must not inherit absolute terrain elevations');
    assert.deepEqual(errors, []);
    report.backends.push({ backend, stats: await page.evaluate(() => window.__depthwizard.getStats()) });
    await page.close();
  }
  await writeFile(`${output}/report.json`, JSON.stringify(report, null, 2));
  console.log(`Georeferenced Boulder: ${min.toFixed(2)}-${max.toFixed(2)} m ground relief retained on both backends`);
} finally {
  await browser.close();
}
