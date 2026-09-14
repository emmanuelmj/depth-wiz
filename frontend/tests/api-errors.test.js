import test from 'node:test';
import assert from 'node:assert/strict';
import { Scene } from 'three/webgpu';
import { fetchSceneAssetResponse, fetchSceneDetails, fetchSourceRaster, responseError, uploadTile } from '../src/api.js';
import { StreamingTerrain } from '../src/3d/streaming/StreamingTerrain.js';

const failure = () => new Response(JSON.stringify({ detail: 'DEPTHWIZARD_CKPT points to a missing checkpoint' }), { status: 503 });

test('scene API failures retain the actionable backend reason', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => failure());
  await assert.rejects(fetchSceneDetails('fixture'), /HTTP 503: DEPTHWIZARD_CKPT/);
});

test('source export retains server failures instead of downloading error JSON', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ detail: 'Source raster missing' }), { status: 404 }));
  await assert.rejects(fetchSourceRaster('fixture'), /HTTP 404: Source raster missing/);
});

test('stream manifest failures show the same backend reason instead of only an asset URL', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => failure());
  const terrain = new StreamingTerrain(new Scene(), { shadowMap: {} });
  try {
    await assert.rejects(terrain.load({ id: 'fixture', view: 'terrain' }), /HTTP 503: DEPTHWIZARD_CKPT/);
    assert.equal(terrain.ready, false);
    assert.equal(terrain.loading, false);
  } finally {
    terrain.dispose();
  }
});

test('non-JSON or empty proxy errors retain their HTTP status', async () => {
  for (const body of ['Upstream unavailable', 'null']) {
    const error = await responseError(new Response(body, { status: 502, statusText: 'Bad Gateway' }));
    assert.equal(error.message, 'HTTP 502: Bad Gateway');
  }
});

test('aborted error responses are not disguised as HTTP failures', async () => {
  const aborted = new DOMException('Cancelled', 'AbortError');
  await assert.rejects(responseError({ json: async () => { throw aborted; } }), (error) => error === aborted);
});

test('temporary scene preparation follows Retry-After and returns the prepared asset', async (t) => {
  let requests = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    requests += 1;
    return requests === 1
      ? new Response('Preparing', { status: 503, headers: { 'Retry-After': '0' } })
      : new Response('ready');
  });
  const response = await fetchSceneAssetResponse('/fixture');
  assert.equal(await response.text(), 'ready');
  assert.equal(requests, 2);
});

test('scene retries stop immediately when the source is cancelled', async (t) => {
  const controller = new AbortController();
  const fetch = t.mock.method(globalThis, 'fetch', async () =>
    new Response('Preparing', { status: 503, headers: { 'Retry-After': '2' } }));
  const pending = fetchSceneAssetResponse('/fixture', controller.signal);
  const rejected = assert.rejects(pending, { name: 'AbortError' });
  await new Promise((resolve) => setTimeout(resolve, 10));
  controller.abort();
  await rejected;
  assert.equal(fetch.mock.callCount(), 1);
});

test('unavailable models and excessive retry delays still fail explicitly', async (t) => {
  for (const headers of [{}, { 'Retry-After': 'invalid' }, { 'Retry-After': '181' }]) {
    const fetch = t.mock.method(globalThis, 'fetch', async () =>
      new Response('Unavailable', { status: 503, headers }));
    const response = await fetchSceneAssetResponse('/fixture');
    assert.equal(response.status, 503);
    assert.equal(fetch.mock.callCount(), 1);
    fetch.mock.restore();
  }
});

test('optical-only uploads carry explicit GSD without requiring a height file', async (t) => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response('{}'));
  await uploadTile(new File(['image'], 'rgb.png', { type: 'image/png' }), { gsdM: 0.3 });
  const body = fetch.mock.calls[0].arguments[1].body;
  assert.equal(body.get('gsd_m'), '0.3');
  assert.equal(body.has('height_file'), false);
});
