import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { captureScene, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const run = process.env.EXPECTED_MODEL_RUN || 'chmv2-in3';
const checkpoint = process.env.EXPECTED_MODEL_SHA256 || '24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d';
const image = resolve(process.env.TEST_IMAGE || '../backend/static/demo_data/dc-03-26/optical.png');
const output = process.env.REPORT_DIR || 'reports/transformer';
const resumeScene = process.env.RESUME_SCENE_ID;
const expectedGsd = process.env.EXPECTED_GSD_M ? Number(process.env.EXPECTED_GSD_M) : null;
await mkdir(output, { recursive: true });
const browser = await launchSoftwareBrowser();
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto(`${base}/?view=surface&quality=low&dpr=1${resumeScene ? `&scene=${encodeURIComponent(resumeScene)}` : ''}`,
    { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => window.__depthwizard?.ready || window.__depthwizard?.error, null, { timeout: 120000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
  let uploaded;
  const start = performance.now();
  if (resumeScene) {
    const response = await page.request.get(`${base}/api/scenes/${encodeURIComponent(resumeScene)}`);
    assert.equal(response.status(), 200);
    uploaded = await response.json();
  } else {
    await page.click('#btn-import-image');
    await page.setInputFiles('#file-input', image);
    assert.equal(await page.locator('#height-file-input').evaluate((input) => input.files.length), 0);
    const responsePromise = page.waitForResponse((response) =>
      new URL(response.url()).pathname === '/api/upload' && response.request().method() === 'POST', { timeout: 600000 });
    await page.click('#btn-upload');
    const response = await responsePromise;
    uploaded = await response.json();
    assert.equal(response.status(), 201, JSON.stringify(uploaded));
  }
  assert.equal(uploaded.model.run, run);
  assert.equal(uploaded.model.checkpoint_sha256, checkpoint);
  assert.equal(uploaded.model.model, 'chmv2');
  assert.equal(uploaded.units, 'm');
  assert.equal(uploaded.calibrated, false);
  assert.equal(uploaded.gsd_m, expectedGsd);
  assert.ok(uploaded.native_stats.max > uploaded.native_stats.min);
  assert.ok(!uploaded.engine_used.includes('heuristic'));
  await page.waitForFunction((sceneId) => window.__depthwizard.error ||
    (window.__depthwizard.ready && window.__depthwizard.getState().id === sceneId &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  uploaded.id, { timeout: 120000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
  const elapsedSeconds = resumeScene ? null : (performance.now() - start) / 1000;
  const provenance = await page.evaluate(() => window.__depthwizard.getState().source.provenance.model);
  assert.equal(provenance.checkpoint_sha256, checkpoint);
  await page.selectOption('#representation-select', 'structured');
  await page.waitForFunction((sceneId) => window.__depthwizard.error ||
    (window.__depthwizard.ready && window.__depthwizard.getState().id === sceneId &&
      window.__depthwizard.getState().source.representation === 'structured' &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  uploaded.id, { timeout: 180000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
  const state = await page.evaluate(() => ({
    source: window.__depthwizard.getState().source, stats: window.__depthwizard.getStats(),
  }));
  assert.equal(state.source.reconstruction.trees.status, 'available');
  const provider = state.source.reconstruction.semantic_provenance?.inference?.provider || 'separate';
  if (process.env.EXPECTED_SEMANTIC_PROVIDER) {
    assert.equal(provider, process.env.EXPECTED_SEMANTIC_PROVIDER);
    if (provider === 'joint') {
      assert.equal(state.source.reconstruction.model.revision, checkpoint);
      assert.equal(state.source.reconstruction.semantic_provenance.inference.shared_forward, true);
    }
  }
  assert.ok(state.stats.meshedBuildings > 0, 'Trained output must reach the actual mesh renderer');
  assert.equal(errors.length, 0, errors.join('\n'));
  const report = {
    scene_id: uploaded.id, upload_and_surface_seconds: elapsedSeconds, uploaded,
    ...state, url: `${base}/?scene=${uploaded.id}&layer=canopy`,
    scope: `Actual optical-only frontend upload. Trained transformer supplies height; semantic provider: ${provider}.`,
    resumed_capture: Boolean(resumeScene),
    adapter: 'SwiftShader software rendering, not physical GPU performance',
  };
  await writeFile(`${output}/upload.json`, JSON.stringify(report, null, 2));
  await captureScene(page, `${output}/trained-upload.png`, { canvasOnly: true });
  console.log(JSON.stringify({
    scene_id: uploaded.id, model: uploaded.model, inference_seconds: uploaded.timing_s.model,
    upload_and_surface_seconds: elapsedSeconds, meshed_buildings: state.stats.meshedBuildings,
    tree_candidates: state.source.reconstruction.trees.counts.crown_candidates,
  }, null, 2));
} finally {
  await browser.close();
}
