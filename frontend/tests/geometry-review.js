import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5180';
const sceneId = process.env.SCENE_ID;
if (!sceneId) throw new Error('SCENE_ID must identify an existing source scene');
const output = process.env.REPORT_DIR || 'reports/geometry-review';
const width = Number(process.env.REVIEW_WIDTH || 1440), height = Number(process.env.REVIEW_HEIGHT || 960);
if (![width, height].every((value) => Number.isInteger(value) && value >= 480 && value <= 4096)) {
  throw new Error('Review viewport dimensions must be integers between 480 and 4096');
}
const baseline = process.env.BASELINE_REPORT ? JSON.parse(await readFile(process.env.BASELINE_REPORT, 'utf8')) : null;
if (baseline && baseline.scene_id !== sceneId) throw new Error('Matched cameras require the same source scene');
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
try {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await freezeDevelopmentModules(page);
  const factor = baseline?.records?.[0]?.stats?.buildingHeightFactor ?? 1;
  await page.goto(`${base}/?scene=${sceneId}&view=canopy&layer=optical&quality=balanced&dpr=1&buildings=${factor}&backend=${process.env.BACKEND || 'webgpu'}`,
    { waitUntil: 'domcontentloaded' });
  const settled = async (after = -1) => {
    await page.waitForFunction((after) => window.__depthwizard?.error ||
      (window.__depthwizard?.ready && window.__depthwizard.getStats().pendingRequests === 0 &&
        window.__depthwizard.getStats().activity === 'idle' && window.__depthwizard.getStats().renderedFrames > after),
    after, { timeout: 120000 });
    const error = await page.evaluate(() => window.__depthwizard.error);
    if (error) {
      await page.screenshot({ path: `${output}/failure.png`, timeout: 30000 });
      await writeFile(`${output}/failure.json`, JSON.stringify({ scene_id: sceneId, error, width, height }, null, 2));
    }
    assert.equal(error, null);
  };
  await settled();
  await page.click('#btn-close-panel');
  await settled();
  const poses = baseline?.records || [
    { name: '01-overhead', label: 'Overhead', direction: [0, 1, 0.001] },
    { name: '02-south-oblique', label: 'South-east oblique', direction: [1, 0.8, 1] },
    { name: '03-north-oblique', label: 'Opposite oblique', direction: [-1, 0.8, -1] },
    { name: '04-low-angle', label: 'Low angle', direction: [0.65, 0.22, 1] },
    { name: '05-building-close', label: 'Building close-up', method: 'focusBuilding' },
    { name: '06-canopy-close', label: 'Canopy close-up', method: 'focusTree' },
  ];
  const records = [];
  for (const pose of poses) {
    const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate((pose) => {
      const app = window.__depthwizard, manifest = app.getState().manifest, world = manifest.world;
      app.controls.enableDamping = false;
      if (pose.camera && pose.target) {
        app.camera.position.fromArray(pose.camera);
        app.controls.target.fromArray(pose.target);
      } else if (pose.method) {
        app[pose.method]();
      } else {
        const range = manifest.display_height_range ?? manifest.height_range;
        const low = (range[0] - world.height_offset) * world.height_scale;
        const high = (range[1] - world.height_offset) * world.height_scale;
        const center = app.camera.position.clone().set(0, (low + high) / 2, 0);
        const forward = center.clone().set(...pose.direction).normalize();
        app.controls.target.copy(center);
        app.camera.position.copy(center).add(forward);
        app.camera.lookAt(center);
        app.camera.updateMatrixWorld();
        const right = center.clone().setFromMatrixColumn(app.camera.matrixWorld, 0);
        const up = center.clone().setFromMatrixColumn(app.camera.matrixWorld, 1);
        const tanV = Math.tan(app.camera.fov * Math.PI / 360), tanH = tanV * app.camera.aspect;
        let distance = 1;
        for (const x of [-world.width / 2, world.width / 2]) for (const z of [-world.depth / 2, world.depth / 2])
          for (const y of [low, high]) {
            const point = center.clone().set(x, y, z).sub(center);
            distance = Math.max(distance, point.dot(forward) +
              Math.max(Math.abs(point.dot(right)) / tanH, Math.abs(point.dot(up)) / tanV));
          }
        app.camera.position.copy(center).addScaledVector(forward, distance * 1.08);
      }
      app.controls.update();
      app.invalidate();
    }, pose);
    await settled(before);
    await captureScene(page, `${output}/${pose.name}.png`, { canvasOnly: true });
    records.push(await page.evaluate(({ name, label }) => ({
      name, label, camera: window.__depthwizard.camera.position.toArray(),
      target: window.__depthwizard.controls.target.toArray(), stats: window.__depthwizard.getStats(),
    }), pose));
  }
  const source = await page.evaluate(() => window.__depthwizard.getState().source);
  assert.deepEqual(errors, []);
  await writeFile(`${output}/captures.json`, JSON.stringify({
    scene_id: sceneId, captured_at: new Date().toISOString(), source, records, errors,
    scope: 'Settled real viewer, fixed camera set, balanced quality, source predictions unchanged; not surveyed reconstruction.',
  }, null, 2));
  console.log(JSON.stringify({ output, scene: sceneId, captures: records.length,
    buildings: source.reconstruction.counts.meshed_buildings, errors }, null, 2));
} finally {
  await browser.close();
}
