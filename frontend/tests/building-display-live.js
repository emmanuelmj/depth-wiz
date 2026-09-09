import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const id = process.env.SCENE_ID || 'upload-7e78a27248db435c81fb3733273705cf';
const output = 'reports/building-height';
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await freezeDevelopmentModules(page);
  await page.goto(`${base}/?scene=${id}&view=canopy&quality=balanced&dpr=1&backend=${process.env.BACKEND || 'webgpu'}`,
    { waitUntil: 'domcontentloaded' });
  const settle = async (after = -1) => {
    await page.waitForFunction((after) => window.__depthwizard?.error ||
      (window.__depthwizard?.ready && window.__depthwizard.getStats().activity === 'idle' &&
        window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().renderedFrames > after),
    after, { timeout: 120000 });
    assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
  };
  await settle();
  assert.equal(await page.locator('#building-height-slider').inputValue(), '2');
  assert.equal(await page.locator('#building-crisp-toggle').isChecked(), true);
  let before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
  await page.evaluate(() => window.__depthwizard.focusBuilding());
  await settle(before);
  await page.evaluate(() => {
    const app = window.__depthwizard, source = [], ground = [];
    app.scene.traverseVisible((object) => {
      if (object.name.startsWith('TerrainTile:')) {
        source.push([object.userData.tile.sourceHeights, object.userData.tile.sourceHeights.slice()]);
        ground.push([object.userData.tile.heights, object.userData.tile.heights.slice()]);
      }
    });
    window.__unchangedBuildingData = [...source, ...ground];
  });
  const records = [];
  for (const [factor, crisp, filename] of [[1, false, '1x-soft.png'], [2, true, '2x-crisp.png']]) {
    before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.locator('#building-height-slider').evaluate((input, value) => {
      input.value = value;
      input.dispatchEvent(new Event('input', { bubbles: true }));
    }, String(factor));
    await page.locator('#building-crisp-toggle').setChecked(crisp);
    await settle(before);
    const data = await page.evaluate(() => {
      const app = window.__depthwizard, { world, height_range, prediction, display_height_range } = app.getState().manifest;
      let maxError = 0, vertices = 0;
      app.scene.traverseVisible((mesh) => {
        if (!['FittedBuildingRoofs', 'FootprintBuildingWalls'].includes(mesh.name)) return;
        const { position, nativeHeight, foundationHeight, architecturalHeight } = mesh.geometry.attributes;
        const selected = app.getStats().crispBuildings ? architecturalHeight : nativeHeight;
        for (let i = 0; i < position.count; i += 1) {
          const base = foundationHeight.getX(i);
          const expected = base + (selected.getX(i) - base) * app.getStats().buildingHeightFactor;
          maxError = Math.max(maxError, Math.abs(position.getY(i) / world.height_scale + world.height_offset - expected));
          vertices += 1;
        }
      });
      return { factor: app.getStats().buildingHeightFactor, vertices, maxError, height_range, prediction,
        display_height_range, originalDataUnchanged: window.__unchangedBuildingData.every(([a, b]) =>
          a.every((value, index) => value === b[index])) };
    });
    assert.equal(data.factor, factor);
    assert.ok(data.vertices > 0 && data.maxError < 1e-4);
    assert.equal(data.originalDataUnchanged, true);
    records.push(data);
    await captureScene(page, `${output}/${filename}`, { canvasOnly: true });
  }
  assert.deepEqual(records[0].prediction, records[1].prediction);
  assert.deepEqual(records[0].height_range, records[1].height_range);
  before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
  await page.evaluate(() => window.__depthwizard.setLayer('heatmap'));
  await settle(before);
  await writeFile(`${output}/display.json`, JSON.stringify({ scene_id: id, records }, null, 2));
  await page.close();
  console.log('Building-only height is exactly 2x above its foundation; original predictions and terrain unchanged');
} finally {
  await browser.close();
}
