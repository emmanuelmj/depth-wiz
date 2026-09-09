import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { captureScene, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const manifestPath = resolve(process.env.INPUT_MANIFEST || '../reports/render-quality-sweep-20260909/inputs.json');
const output = resolve(process.env.REPORT_DIR || 'reports/render-quality-sweep-20260909');
const selected = process.env.SAMPLE_IDS?.split(',');
const inputs = JSON.parse(await readFile(manifestPath, 'utf8')).sources.filter((source) => !selected || selected.includes(source.id));
const checkpoint = '24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d';
const backends = (process.env.BACKENDS || 'webgpu,webgl').split(',');
const poses = [
  ['overhead', [0, 1, 0.0001]],
  ['oblique-east', [0.8, 0.75, 1]],
  ['oblique-west', [-0.8, 0.75, -1]],
  ['low-east', [1, 0.12, 0.8]],
  ['low-west', [-1, 0.12, -0.8]],
];
if (!inputs.length) throw new Error('No optical evaluation inputs were selected');
await mkdir(output, { recursive: true });

async function settled(page, id, view, after = -1) {
  await page.waitForFunction(({ id, view, after }) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getState().manifest?.scene_id === id &&
      window.__depthwizard.getState().source.representation === view &&
      window.__depthwizard.getStats().renderedFrames > after &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  { id, view, after }, { timeout: 300000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}

async function cameraPose(page, direction) {
  return page.evaluate((direction) => {
    const app = window.__depthwizard, { world, height_range: range } = app.getState().manifest;
    const low = (range[0] - world.height_offset) * world.height_scale;
    const high = (range[1] - world.height_offset) * world.height_scale;
    const centerY = (low + high) / 2;
    const halfFov = Math.min(app.camera.fov * Math.PI / 360,
      Math.atan(Math.tan(app.camera.fov * Math.PI / 360) * app.camera.aspect));
    const radius = Math.hypot(world.width, world.depth, high - low) / 2;
    const distance = radius / Math.sin(halfFov) * 1.04;
    const normal = Math.hypot(...direction);
    const before = app.getStats().renderedFrames;
    app.controls.enableDamping = false;
    app.controls.target.set(0, centerY, 0);
    app.camera.position.set(direction[0] / normal * distance,
      centerY + direction[1] / normal * distance, direction[2] / normal * distance);
    app.camera.near = 0.01;
    app.camera.far = Math.max(2000, distance * 5);
    app.camera.updateProjectionMatrix();
    app.controls.update();
    app.invalidate();
    return before;
  }, direction);
}

async function layer(page, id, view, value) {
  const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
  await page.evaluate((value) => window.__depthwizard.setLayer(value), value);
  await settled(page, id, view, before);
}

async function saveFrame(page, directory, role, view) {
  const filename = `${role}.png`;
  await captureScene(page, resolve(directory, filename), { canvasOnly: true });
  return page.evaluate(({ filename, role, view }) => {
    const app = window.__depthwizard;
    return { filename, role, view, layer: app.getStats().layer,
      camera: app.camera.position.toArray(), target: app.controls.target.toArray(), stats: app.getStats() };
  }, { filename, role, view });
}

function modelMatches(uploaded) {
  assert.equal(uploaded.model.run, 'chmv2-in3');
  assert.equal(uploaded.model.checkpoint_sha256, checkpoint);
  assert.equal(uploaded.model.seg_classes, 7);
  assert.equal(uploaded.units, 'm');
}

const browser = await launchSoftwareBrowser();
try {
  for (const input of inputs) {
    assert.match(input.id, /^[a-z0-9-]+$/);
    const directory = resolve(output, input.id);
    await mkdir(directory, { recursive: true });
    const resultPath = resolve(directory, 'result.json');
    const image = resolve(dirname(manifestPath), input.path);
    assert.equal(createHash('sha256').update(await readFile(image)).digest('hex'), input.sha256);
    let result = { input, captured_at: new Date().toISOString(), captures: {}, status: 'started',
      scope: 'Actual optical-only frontend upload; visual structural quality, not surveyed accuracy.',
      adapter: 'SwiftShader software rendering. Timings are not physical GPU performance.' };
    if (process.env.RESUME === '1' && existsSync(resultPath)) {
      result = JSON.parse(await readFile(resultPath, 'utf8'));
      assert.equal(result.input.sha256, input.sha256, 'Resuming must use the same optical input');
    }
    result.capture_started_at = new Date().toISOString();
    result.renderer_geometry = 'indexed-building-buffers';
    result.status = result.uploaded ? 'capturing' : 'started';
    const save = async () => {
      await writeFile(resultPath + '.part', JSON.stringify(result, null, 2));
      await rename(resultPath + '.part', resultPath);
    };
    await save();
    if (!result.uploaded) {
      const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
      await page.goto(`${base}/?view=surface&quality=balanced&dpr=1`, { waitUntil: 'domcontentloaded' });
      await settled(page, 'dc-03-26', 'surface');
      await page.locator('#upload-form').evaluate((form) => { form.closest('details').open = true; });
      await page.setInputFiles('#file-input', image);
      assert.equal(await page.locator('#height-file-input').evaluate((field) => field.files.length), 0);
      const responsePromise = page.waitForResponse((response) =>
        new URL(response.url()).pathname === '/api/upload' && response.request().method() === 'POST', { timeout: 900000 });
      const started = performance.now();
      console.log(`Uploading ${input.id}: ${input.width}x${input.height}`);
      await page.click('#btn-upload');
      const response = await responsePromise;
      const body = await response.json();
      result.upload_http_status = response.status();
      result.upload_elapsed_seconds = (performance.now() - started) / 1000;
      if (response.status() !== 201) {
        result.status = 'upload-failed';
        result.upload_error = body;
        await save();
      }
      assert.equal(response.status(), 201, JSON.stringify(body));
      result.uploaded = body;
      modelMatches(body);
      result.status = 'inferred';
      await save();
      console.log(`Inferred ${input.id}: scene=${body.id}, model_seconds=${body.timing_s.model}`);
      await page.close();
    }
    modelMatches(result.uploaded);
    const id = result.uploaded.id;
    for (const backend of backends) {
      const frames = [], errors = [], httpFailures = [];
      const destination = resolve(directory, backend);
      await mkdir(destination, { recursive: true });
      result.captures[backend] = { frames, errors, http_failures: httpFailures };
      const capture = async (role, view) => {
        frames.push(await saveFrame(page, destination, role, view));
        await save();
      };
      const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('response', (response) => {
        if (response.status() >= 400) httpFailures.push({ status: response.status(), path: new URL(response.url()).pathname });
      });
      await page.goto(`${base}/?scene=${id}&view=canopy&backend=${backend}&quality=balanced&dpr=1`,
        { waitUntil: 'domcontentloaded' });
      await settled(page, id, 'canopy');
      assert.equal(await page.evaluate(() => window.__depthwizard.backend), backend);
      const state = await page.evaluate(() => {
        const app = window.__depthwizard, manifest = app.getState().manifest;
        return { source: manifest.source, world: manifest.world, height_range: manifest.height_range,
          root: manifest.tiles[0], stats: app.getStats() };
      });
      assert.equal(state.source.width, input.width);
      assert.equal(state.source.height, input.height);
      assert.equal(state.source.reconstruction.semantic_provenance.inference.provider, 'joint');
      assert.equal(state.source.reconstruction.semantic_provenance.inference.shared_forward, true);
      result.source = state.source;
      result.world = state.world;
      result.height_range = state.height_range;
      if (input.export_grid_spacing_m) {
        const expectedScale = 100 / ((input.width - 1) * input.export_grid_spacing_m);
        result.scale_diagnosis = {
          source_export_grid_spacing_m: input.export_grid_spacing_m,
          supplied_gsd_m: state.source.gsd_m, display_mode: state.world.height_scale_mode,
          metric_aspect_scale_from_export_grid: expectedScale,
          displayed_vertical_to_metric_aspect_ratio: state.world.height_scale / expectedScale,
          note: 'Comparison uses the known export grid spacing. The normal PNG upload does not carry that georeference.',
        };
      }
      const meshResponse = await page.request.get(base + state.root.meshes_url);
      assert.equal(meshResponse.status(), 200);
      const meshes = await meshResponse.json();
      await writeFile(resolve(directory, 'building-packet.json'), JSON.stringify(meshes, null, 2));
      result.building_shapes = meshes.objects.map((object) => ({
        id: object.id, bounds_px: object.bounds_px, pixels: object.mask.source_pixels,
        roof: object.roof_fit.model, height_range: object.roof_fit.height_range,
        mean_probability: object.mask.mean_probability, roof_samples: object.roof_fit.samples,
      }));
      for (const [role, direction] of poses) {
        const before = await cameraPose(page, direction);
        await settled(page, id, 'canopy', before);
        await capture(role, 'canopy');
      }
      const features = await page.evaluate(() => ({
        trees: window.__depthwizard.getCrownCandidates().length,
        buildings: window.__depthwizard.getBuildingBounds().length,
      }));
      if (features.trees) {
        const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
        await page.evaluate(() => window.__depthwizard.focusTree());
        await settled(page, id, 'canopy', before);
        await layer(page, id, 'canopy', 'optical');
        await capture('tree-detail', 'canopy');
      }
      if (features.buildings) {
        const overview = await cameraPose(page, [0.8, 0.75, 1]);
        await settled(page, id, 'canopy', overview);
        assert.ok(await page.evaluate(() => window.__depthwizard.getBuildingBounds().length > 0),
          'Reframe the whole scene before focusing buildings after a tree close-up');
        const before = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
        await page.evaluate(() => window.__depthwizard.focusBuilding());
        await settled(page, id, 'canopy', before);
        await layer(page, id, 'canopy', 'optical');
        await capture('building-detail', 'canopy');
      }
      await page.selectOption('#representation-select', 'terrain');
      await settled(page, id, 'terrain');
      await layer(page, id, 'terrain', 'shaded');
      let before = await cameraPose(page, [0.8, 0.65, 1]);
      await settled(page, id, 'terrain', before);
      await capture('ground-geometry', 'terrain');
      await page.selectOption('#representation-select', 'surface');
      await settled(page, id, 'surface');
      await layer(page, id, 'surface', 'heatmap');
      before = await cameraPose(page, [0, 1, 0.0001]);
      await settled(page, id, 'surface', before);
      await capture('source-height', 'surface');
      result.captures[backend] = { frames, errors, http_failures: httpFailures,
        absent_detail_targets: { trees: features.trees === 0, buildings: features.buildings === 0 } };
      await save();
      assert.deepEqual(errors, []);
      console.log(`Captured ${input.id}/${backend}: ${frames.length} views`);
      await page.close();
    }
    result.status = 'captured-awaiting-visual-review';
    await save();
  }
} finally {
  await browser.close();
}
