import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { captureScene, freezeDevelopmentModules, launchSoftwareBrowser } from './browser-support.js';

const base = process.env.ENGINE_URL || 'http://127.0.0.1:5174';
const sceneId = process.env.SCENE_ID;
if (!sceneId) throw new Error('SCENE_ID must identify an existing inferred scene with metric AGL and tree labels');
const output = process.env.REPORT_DIR || 'reports/separate-canopy';
await mkdir(output, { recursive: true });
const report = { scene_id: sceneId, adapter: 'SwiftShader software rendering, not physical GPU performance', runs: [] };

async function response(path) {
  const result = await fetch(base + path);
  if (!result.ok) throw new Error(await result.text());
  return result;
}
async function json(path) { return (await response(path)).json(); }
async function settled(page, view = 'canopy', after = -1) {
  await page.waitForFunction(({ view, after }) => window.__depthwizard?.error ||
    (window.__depthwizard?.ready && window.__depthwizard.getState().source.representation === view &&
      window.__depthwizard.getStats().renderedFrames > after &&
      window.__depthwizard.getStats().pendingRequests === 0 && window.__depthwizard.getStats().activity === 'idle'),
  { view, after }, { timeout: 180000 });
  assert.equal(await page.evaluate(() => window.__depthwizard.error), null);
}
const groundManifest = await json(`/api/scenes/${sceneId}/stream?view=terrain`);
const manifest = await json(`/api/scenes/${sceneId}/stream?view=canopy`);
const groundBytes = await (await response(groundManifest.tiles[0].ground_url)).arrayBuffer();
const canopyGroundBytes = await (await response(manifest.tiles[0].ground_url)).arrayBuffer();
assert.deepEqual(Buffer.from(canopyGroundBytes), Buffer.from(groundBytes), 'Canopy must not change ground heights');
report.ground_sha256 = createHash('sha256').update(Buffer.from(groundBytes)).digest('hex');
const packet = await json(manifest.tiles[0].foliage_url);
assert.equal(packet.version, 2);
assert.ok(packet.samples.length > 0 &&
  packet.samples.length <= manifest.source.reconstruction.trees.geometry_parameters.max_source_samples_per_tile);
assert.equal(packet.instances_verified, false);
const crowns = await json(manifest.tiles[0].crowns_url);
const crown = crowns.crowns.find((item) => item.evidence !== 'raised-vegetation');
assert.ok(crown);
const inspectionPath = `/api/inspect/${sceneId}?x=${crown.source_pixel[0]}&y=${crown.source_pixel[1]}`;
const original = await json(inspectionPath);
assert.equal(crown.native_height, original.metrics.native_height);
const browser = await launchSoftwareBrowser();
try {
  for (const backend of (process.env.BACKENDS || 'webgpu,webgl').split(',')) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    await freezeDevelopmentModules(page);
    const errors = [], failed = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()); });
    page.on('response', (result) => {
      if (result.status() >= 400) failed.push([result.status(), new URL(result.url()).pathname]);
    });
    await page.goto(`${base}/?scene=${sceneId}&view=canopy&backend=${backend}&quality=low&dpr=1`,
      { waitUntil: 'domcontentloaded' });
    await settled(page);
    assert.equal(await page.locator('#representation-select').inputValue(), 'canopy');
    assert.ok((await page.locator('#representation-status').textContent()).toLowerCase().includes('estimate'));
    const source = await page.evaluate(() => window.__depthwizard.getState().source);
    assert.equal(source.provenance.model.run, process.env.EXPECTED_MODEL_RUN || 'chmv2-in3');
    assert.deepEqual(source.provenance, groundManifest.source.provenance);
    assert.equal(source.reconstruction.semantic_provenance.inference.provider, 'joint');
    const overview = await page.evaluate(() => window.__depthwizard.getStats());
    assert.ok(overview.foliageSamples > 0 && overview.estimatedStems > 0);
    assert.equal(overview.estimatedStems, packet.trunks.length, 'The overview must not duplicate source crown candidates');
    assert.equal(overview.crownMeshes, 0, 'The unified shell must not add competing crown skins');
    assert.ok(overview.canopySurfaceTriangles > 0);
    assert.ok(overview.estimatedBranches > 0);
    assert.ok(overview.meshedBuildings > 0);
    assert.equal(overview.canopyReliefVisible, false);
    assert.equal(overview.canopyGeometryVisible, true);
    assert.ok(overview.residentBytes <= overview.cacheBudgetBytes);
    await captureScene(page, `${output}/overview-${backend}.png`, { canvasOnly: true });
    const beforeFocus = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    const focused = await page.evaluate(() => window.__depthwizard.focusTree());
    assert.ok(focused);
    await settled(page, 'canopy', beforeFocus);
    await captureScene(page, `${output}/tree-evidence-${backend}.png`, { canvasOnly: true });
    const beforeOptical = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
    await page.evaluate(() => window.__depthwizard.setLayer('optical'));
    await settled(page, 'canopy', beforeOptical);
    await captureScene(page, `${output}/tree-optical-${backend}.png`, { canvasOnly: true });
    const geometry = await page.evaluate(() => {
      const app = window.__depthwizard;
      const { world } = app.getState().manifest;
      const visible = [];
      app.scene.traverse((object) => {
        if (object.visible && object.name.startsWith('TerrainTile:') && object.userData.tile?.canopies) {
          visible.push(object.userData.tile);
        }
      });
      let samples = 0, stems = 0, foliageVertices = 0, openGround = 0, picked = 0;
      let clickTarget = null, closedMeshes = 0;
      for (const tile of visible) {
        assertGround(tile);
        samples += tile.canopies.samples;
        stems += tile.canopies.stems;
        if (tile.canopies.meshes.some((mesh) => ['foliage', 'cluster'].includes(mesh.userData.kind))) {
          throw new Error('Competing crown surfaces remain above the unified shell');
        }
        const mesh = tile.canopySurface?.mesh;
        if (mesh && mesh.geometry.index.count) {
          if (mesh.isInstancedMesh || mesh.material.maskNode) throw new Error('Canopy still consists of cutout surfaces');
          mesh.updateWorldMatrix(true, false);
          const { position, nativeHeight, canopySide } = mesh.geometry.attributes;
          const indices = mesh.geometry.index, edges = new Map();
          for (let i = 0; i < indices.count; i += 3) {
            const face = [indices.getX(i), indices.getX(i + 1), indices.getX(i + 2)];
            for (let j = 0; j < 3; j += 1) {
              const a = face[j], b = face[(j + 1) % 3];
              const key = a < b ? `${a}/${b}` : `${b}/${a}`;
              edges.set(key, (edges.get(key) ?? 0) + 1);
            }
          }
          for (const [key, count] of edges) {
            if (count === 2) continue;
            if (count > 2) throw new Error('Canopy shell has a non-manifold edge');
            const [a, b] = key.split('/').map(Number);
            const onTileCut = ['getX', 'getZ'].some((axis) =>
              Math.abs(Math.abs(position[axis](a)) - 0.5) < 1e-5 &&
              Math.abs(position[axis](a) - position[axis](b)) < 1e-5);
            if (!onTileCut) throw new Error('Canopy shell has an open interior boundary');
          }
          closedMeshes += 1;
          foliageVertices += position.count;
          for (let i = 0; i < position.count; i += 1) {
            const point = app.camera.position.clone().fromBufferAttribute(position, i);
            mesh.localToWorld(point);
            if (Number.isFinite(nativeHeight.getX(i))) openGround += 1;
            if ((picked < 20 || !clickTarget) && i % 13 === 0 && canopySide.getX(i) === 0) {
              const ray = tile.canopySurface.raycaster.ray.clone();
              ray.origin.copy(point).addScaledVector(ray.direction.set(0, 1, 0), 10); ray.direction.set(0, -1, 0);
              const hit = app.pickTerrainRay(ray);
              if (hit?.representation === 'canopy-surface') {
                picked += 1;
                const point = hit.point.clone().project(app.camera);
                if (!clickTarget && Math.abs(point.x) < 0.75 && Math.abs(point.y) < 0.75) {
                  tile.canopySurface.raycaster.setFromCamera(point, app.camera);
                  const screenHit = app.pickTerrainRay(tile.canopySurface.raycaster.ray);
                  if (screenHit?.representation === 'canopy-surface') {
                    const rect = app.renderer.domElement.getBoundingClientRect();
                    clickTarget = { x: rect.left + (point.x + 1) * rect.width / 2,
                      y: rect.top + (1 - point.y) * rect.height / 2, pixel: screenHit.pixel };
                  }
                }
              }
            }
          }
        }
      }
      function assertGround(tile) {
        if (app.getState().source.ground_reference.kind === 'local-plane' && tile.heights.some((height) => height !== 0)) {
          throw new Error('AGL ground contains canopy displacement');
        }
        if (tile.mesh.geometry.hasAttribute('skirt')) throw new Error('Artificial terrain walls are present');
      }
      return { samples, stems, foliageVertices, closedMeshes, openGround, picked, clickTarget, stats: app.getStats() };
    });
    assert.ok(geometry.samples > 0);
    assert.equal(geometry.samples, geometry.stats.foliageSamples);
    assert.equal(geometry.stems, geometry.stats.estimatedStems);
    assert.ok(geometry.openGround >= geometry.foliageVertices * 0.99);
    assert.ok(geometry.closedMeshes > 0);
    assert.ok(geometry.picked > 0, 'Actual visible foliage must be ray-pickable');
    assert.ok(geometry.stats.residentBytes <= geometry.stats.cacheBudgetBytes);
    assert.ok(geometry.clickTarget, 'A visible foliage point is required for browser inspection');
    await page.mouse.click(geometry.clickTarget.x, geometry.clickTarget.y);
    await page.waitForFunction(() => document.getElementById('inspector-badge').textContent
      .includes('Canopy surface'), null, { timeout: 30000 });
    const pixel = geometry.clickTarget.pixel;
    const inspection = await json(`/api/inspect/${sceneId}?x=${pixel.x}&y=${pixel.y}`);
    const badge = await page.locator('#inspector-badge').textContent();
    assert.ok(badge.includes(`(${pixel.x}, ${pixel.y})`));
    assert.ok(badge.includes(`${Number(inspection.metrics.native_height.toFixed(3))} m`));
    for (const layer of ['heatmap', 'slope', 'shaded']) {
      const after = await page.evaluate(() => window.__depthwizard.getStats().renderedFrames);
      await page.evaluate((layer) => window.__depthwizard.setLayer(layer), layer);
      await settled(page, 'canopy', after);
      await captureScene(page, `${output}/tree-${layer}-${backend}.png`, { canvasOnly: true });
    }
    await page.selectOption('#representation-select', 'terrain');
    await settled(page, 'terrain');
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().foliageSamples), 0);
    assert.equal(await page.evaluate(() => window.__depthwizard.getStats().estimatedStems), 0);
    assert.deepEqual((await json(inspectionPath)).metrics, original.metrics);
    assert.deepEqual(errors, []);
    assert.deepEqual(failed, []);
    report.runs.push({ backend, overview, focused, geometry, original_height: original.metrics.native_height,
      model_sha256: source.provenance.model.checkpoint_sha256 });
    await writeFile(`${output}/canopy-integration.json`, JSON.stringify(report, null, 2));
    console.log(`${backend}: ${geometry.samples} source-bound foliage samples, ${geometry.stems} estimated stems, ground unchanged`);
    await page.close();
  }
} finally {
  await browser.close();
}
