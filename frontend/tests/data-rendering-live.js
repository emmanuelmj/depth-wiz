import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { captureScene, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const sceneId = process.env.SCENE_ID;
if (!sceneId) throw new Error('SCENE_ID must identify a saved, source-bound scene');
const output = process.env.REPORT_DIR || 'reports/data-rendering';
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
const report = { sceneId, graphics: 'SwiftShader software rendering', backends: [] };

async function settled(page, after = -1) {
  await page.waitForFunction((after) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getStats().renderedFrames > after &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  after, { timeout: 180000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}

try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 850 } });
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto(`${base}/?scene=${sceneId}&view=structured&layer=heatmap&quality=low&dpr=1&backend=${backend}`,
      { waitUntil: 'domcontentloaded' });
    await settled(page);
    assert.equal(await page.locator('#layer-height').textContent(), 'Display height');
    assert.match(await page.locator('#surface-data-legend').textContent(), /derived structures and canopy/);
    const result = await page.evaluate(async () => {
      const app = window.__depthwizard, manifest = app.getState().manifest;
      const { tileHeightAt } = await import('/src/3d/streaming/picking.js');
      const tiles = [];
      app.scene.traverse((object) => {
        if (object.visible && object.name.startsWith('TerrainTile:')) {
          if (object.geometry.hasAttribute('skirt')) throw new Error('Artificial terrain wall remains');
          tiles.push(object.userData.tile);
        }
      });
      let maxEdgeGap = 0, edgeComparisons = 0;
      for (let i = 0; i < tiles.length; i += 1) for (let j = i + 1; j < tiles.length; j += 1) {
        const a = tiles[i], b = tiles[j], aa = a.node.bounds, bb = b.node.bounds;
        let axis, fixed, low, high;
        if (aa[0] === bb[2] || aa[2] === bb[0]) {
          axis = 0; fixed = aa[0] === bb[2] ? aa[0] : aa[2];
          low = Math.max(aa[1], bb[1]); high = Math.min(aa[3], bb[3]);
        } else if (aa[1] === bb[3] || aa[3] === bb[1]) {
          axis = 1; fixed = aa[1] === bb[3] ? aa[1] : aa[3];
          low = Math.max(aa[0], bb[0]); high = Math.min(aa[2], bb[2]);
        } else continue;
        if (high <= low) continue;
        for (let step = 0; step <= 128; step += 1) {
          const along = low + (high - low) * step / 128;
          const u = axis === 0 ? fixed : along, v = axis === 1 ? fixed : along;
          maxEdgeGap = Math.max(maxEdgeGap, Math.abs(tileHeightAt(a, manifest, u, v) - tileHeightAt(b, manifest, u, v)));
          edgeComparisons += 1;
        }
      }
      const image = () => {
        app.renderer.render(app.scene, app.camera);
        return app.renderer.domElement.toDataURL('image/png');
      };
      const standard = image();
      const lights = [];
      app.scene.traverse((object) => {
        if (object.isLight) { lights.push([object, object.intensity]); object.intensity = 0; }
      });
      const dark = image();
      for (const [light, intensity] of lights) light.intensity = intensity;
      if (standard !== dark) throw new Error('Scene height colors changed when illumination was removed');
      const bitmap = await createImageBitmap(await (await fetch(standard)).blob());
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), ctx = canvas.getContext('2d');
      ctx.drawImage(bitmap, 0, 0);
      const pixels = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
      bitmap.close();
      const mix = (a, b, t) => a.map((value, i) => value * (1 - t) + b[i] * t);
      const smooth = (a, b, value) => { const t = Math.max(0, Math.min(1, (value - a) / (b - a))); return t * t * (3 - 2 * t); };
      const palette = (height) => {
        const [low, high] = manifest.height_range;
        const t = Math.max(0, Math.min(1, (height - low) / Math.max(high - low, 1e-6)));
        let c = mix([0.12, 0.2, 0.42], [0.08, 0.58, 0.56], smooth(0, 0.4, t));
        c = mix(c, [0.6, 0.79, 0.26], smooth(0.35, 0.75, t));
        return mix(c, [0.99, 0.9, 0.62], smooth(0.7, 1, t)).map((value) =>
          Math.round((value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055) * 255));
      };
      const raycaster = tiles.find((tile) => tile.buildings)?.buildings.raycaster;
      if (!raycaster) throw new Error('This live scene must contain building assets');
      const pick = (x, y) => {
        raycaster.setFromCamera({ x: (x + 0.5) / canvas.width * 2 - 1, y: 1 - (y + 0.5) / canvas.height * 2 }, app.camera);
        return app.pickTerrainRay(raycaster.ray.clone());
      };
      const comparisons = [];
      for (let y = 24; y < canvas.height - 24; y += 24) for (let x = 24; x < canvas.width - 24; x += 24) {
        const hit = pick(x, y);
        if (!hit) continue;
        const neighbours = [[-1, 0], [1, 0], [0, -1], [0, 1]].map(([dx, dy]) => pick(x + dx, y + dy));
        if (neighbours.some((other) => !other || other.buildingId !== hit.buildingId ||
            other.representation !== hit.representation || Math.abs(other.height - hit.height) > 0.15)) continue;
        const expected = palette(hit.height);
        const offset = (y * canvas.width + x) * 4;
        const actual = [...pixels.slice(offset, offset + 3)];
        comparisons.push({ screen: [x, y], height_m: hit.height,
          expected, actual, error: Math.max(...expected.map((value, i) => Math.abs(value - actual[i]))) });
      }
      return { maxEdgeGap, edgeComparisons, stableColourSamples: comparisons.length,
        maxChannelError: Math.max(0, ...comparisons.map((item) => item.error)),
        mismatches: comparisons.filter((item) => item.error > 3),
        stats: app.getStats().stream, nativeSourceUntouched: tiles.every((tile) => {
          for (let y = 2; y < 65; y += 1) for (let x = 2; x < 65; x += 1) {
            const i = y * 67 + x;
            if (tile.heights[i] !== tile.renderHeights[i]) return false;
          }
          return true;
        }) };
    });
    assert.ok(result.edgeComparisons > 0);
    assert.ok(result.maxEdgeGap < 3e-5, JSON.stringify(result));
    assert.ok(result.stableColourSamples >= 20, JSON.stringify(result));
    assert.deepEqual(result.mismatches, [], 'Rendered pixel colors must agree with ray-intersected triangle heights');
    assert.equal(result.nativeSourceUntouched, true);
    await captureScene(page, `${output}/${backend}-height.png`, { canvasOnly: true });
    const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.setLayer('optical'));
    await settled(page, before);
    await captureScene(page, `${output}/${backend}-optical.png`, { canvasOnly: true });
    await page.selectOption('#representation-select', 'terrain');
    await settled(page);
    const groundBefore = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.setLayer('heatmap'));
    await settled(page, groundBefore);
    assert.match(await page.locator('#surface-data-legend').textContent(), /ground reference and fitted building meshes/);
    await captureScene(page, `${output}/${backend}-ground-height.png`, { canvasOnly: true });
    assert.deepEqual(errors, []);
    report.backends.push({ backend, ...result });
    await writeFile(`${output}/report.json`, JSON.stringify(report, null, 2));
    console.log(`${backend}: ${result.stableColourSamples} data-color samples, max channel error ${result.maxChannelError}, max LOD edge gap ${result.maxEdgeGap}`);
    await page.close();
  }
} finally {
  await browser.close();
}
