import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const output = process.env.REPORT_DIR || 'reports/prediction-render-separation';
const prior = JSON.parse(await readFile('reports/height-cutting-comparison/inputs.json', 'utf8'));
const filter = process.env.SAMPLE_IDS?.split(',');
const samples = prior.filter((item) => !filter || filter.includes(item.input));
const report = { renderer: 'SwiftShader, not physical-GPU performance', scenes: [] };
await mkdir(output, { recursive: true });

async function settled(page, id, view, after = -1) {
  await page.waitForFunction(({ id, view, after }) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getState().manifest.scene_id === id &&
      window.__depthwizard.getState().source.representation === view &&
      window.__depthwizard.getStats().renderedFrames > after &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  { id, view, after }, { timeout: 300000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}

async function layer(page, sample, view, mode) {
  const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
  await page.evaluate((mode) => window.__depthwizard.setLayer(mode), mode);
  await settled(page, sample.scene_id, view, before);
}

const browser = await launchSoftwareBrowser();
try {
  for (const sample of samples) {
    const id = sample.scene_id;
    const directory = resolve(output, sample.input);
    await mkdir(directory, { recursive: true });
    for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
      const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
      await freezeDevelopmentModules(page);
      const errors = [];
      page.on('pageerror', (error) => errors.push(error.message));
      await page.goto(`${base}/?scene=${id}&view=canopy&quality=balanced&dpr=1&backend=${backend}`,
        { waitUntil: 'domcontentloaded' });
      await settled(page, id, 'canopy');
      const state = await page.evaluate(() => {
        const app = window.__depthwizard, manifest = app.getState().manifest;
        return { world: manifest.world, source: manifest.source, prediction: manifest.prediction,
          stats: app.getStats(), camera: app.camera.position.toArray(), target: app.controls.target.toArray() };
      });
      assert.equal(state.world.height_scale_mode, 'pixel-relative');
      assert.equal(state.world.height_scale, 100 / (sample.dimensions[0] - 1));
      assert.deepEqual(state.prediction.height_range, sample.source_range);
      await captureScene(page, `${directory}/${backend}-optical.png`, { canvasOnly: true });
      const crown = await page.evaluate(() => window.__depthwizard.getCrownCandidates()[0] ?? null);
      if (crown) {
        const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
        await page.evaluate(() => window.__depthwizard.focusTree());
        await settled(page, id, 'canopy', before);
        await layer(page, sample, 'canopy', 'optical');
        await captureScene(page, `${directory}/${backend}-tree.png`, { canvasOnly: true });
      }
      const beforeReset = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      await page.click('#btn-reset-cam');
      await settled(page, id, 'canopy', beforeReset);
      const geometryCamera = await page.evaluate(() => ({
        position: window.__depthwizard.camera.position.toArray(), target: window.__depthwizard.controls.target.toArray(),
      }));
      await layer(page, sample, 'canopy', 'prediction');
      assert.equal(await page.evaluate(() => window.__depthwizard.controls.enableRotate), false);
      assert.equal(await page.locator('#relief-slider').isDisabled(), true);
      await captureScene(page, `${directory}/${backend}-prediction.png`, { canvasOnly: true });
      const prediction = await page.evaluate((pixel) => {
        const app = window.__depthwizard, manifest = app.getState().manifest, tiles = [];
        app.scene.traverse((object) => {
          if (object.visible && object.name.startsWith('TerrainTile:')) tiles.push(object.userData.tile);
        });
        if (tiles.some((tile) => tile.buildings?.group.visible || tile.canopies?.group.visible)) {
          throw new Error('Object meshes leak into the original prediction map');
        }
        const caster = tiles.find((tile) => tile.buildings)?.buildings.raycaster;
        if (!caster) throw new Error('The fixture needs the existing raycaster');
        const { world, source } = manifest;
        const ray = caster.ray.clone();
        ray.origin.set((pixel[0] / (source.width - 1) - .5) * world.width, 100,
          (pixel[1] / (source.height - 1) - .5) * world.depth);
        ray.direction.set(0, -1, 0);
        const hit = app.pickTerrainRay(ray);
        const originals = tiles.map((tile) => tile.sourceHeights.slice());
        const image = () => { app.renderer.render(app.scene, app.camera); return app.renderer.domElement.toDataURL(); };
        const normal = image(), exposure = app.renderer.toneMappingExposure;
        app.renderer.toneMappingExposure = 4;
        const lights = [];
        app.scene.traverse((object) => { if (object.isLight) { lights.push([object, object.intensity]); object.intensity = 0; } });
        const changed = image();
        app.renderer.toneMappingExposure = exposure;
        for (const [light, intensity] of lights) light.intensity = intensity;
        return { hit: { height: hit.height, pointY: hit.point.y, representation: hit.representation },
          sameColors: normal === changed,
          sourceArraysUnchanged: tiles.every((tile, i) => originals[i].every((value, n) => value === tile.sourceHeights[n])),
          stats: app.getStats(), urls: tiles.map((tile) => tile.node.prediction_url) };
      }, sample.focus.pixel);
      assert.equal(prediction.hit.pointY, 0);
      assert.equal(prediction.hit.representation, 'source-prediction-map');
      assert.ok(prediction.hit.height > 1, 'Nonzero original structure predictions must not become ground zeros');
      assert.equal(prediction.sameColors, true);
      assert.equal(prediction.sourceArraysUnchanged, true);
      assert.equal(prediction.stats.buildingTriangles, 0);
      assert.equal(prediction.stats.foliageTriangles, 0);
      await layer(page, sample, 'canopy', 'optical');
      const restored = await page.evaluate(() => ({
        position: window.__depthwizard.camera.position.toArray(), target: window.__depthwizard.controls.target.toArray(),
      }));
      for (const key of ['position', 'target']) {
        assert.ok(restored[key].every((value, i) => Math.abs(value - geometryCamera[key][i]) < 1e-6));
      }
      await page.selectOption('#representation-select', 'terrain');
      await settled(page, id, 'terrain');
      await layer(page, sample, 'terrain', 'shaded');
      await captureScene(page, `${directory}/${backend}-ground.png`, { canvasOnly: true });
      await layer(page, sample, 'terrain', 'prediction');
      assert.deepEqual(await page.evaluate(() => window.__depthwizard.getState().manifest.prediction), state.prediction);
      await page.selectOption('#representation-select', 'surface');
      await settled(page, id, 'surface');
      assert.deepEqual(await page.evaluate(() => window.__depthwizard.getState().manifest.prediction), state.prediction);
      const inspected = await page.request.get(`${base}/api/inspect/${id}?x=${sample.focus.pixel[0]}&y=${sample.focus.pixel[1]}`);
      assert.equal((await inspected.json()).metrics.native_height, sample.focus.native_height_m);
      assert.deepEqual(errors, []);
      report.scenes.push({ input: sample.input, scene_id: id, backend, state, prediction });
      await writeFile(`${output}/integration.json`, JSON.stringify(report, null, 2));
      await page.close();
      console.log(`${sample.input}/${backend}: independent predictions, bounded native scale, restored 3D camera`);
    }
  }
} finally {
  await browser.close();
}
