import test from 'node:test';
import assert from 'node:assert/strict';
import { TileStore } from '../src/3d/streaming/TileStore.js';

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const node = (id) => ({ id });

test('bounded requests deduplicate, abort obsolete work, and release resources', async () => {
  let active = 0, peak = 0;
  const completed = [], disposed = [];
  const store = new TileStore({
    concurrency: 2,
    load: (n, signal) => new Promise((resolve, reject) => {
      peak = Math.max(peak, ++active);
      const timer = setTimeout(() => {
        active -= 1; completed.push(n.id);
        resolve({ id: n.id, bytes: 100, downloadBytes: 25 });
      }, 10);
      signal.addEventListener('abort', () => {
        clearTimeout(timer); active -= 1;
        reject(new DOMException('Aborted', 'AbortError'));
      }, { once: true });
    }),
    dispose: (resource) => disposed.push(resource.id),
  });
  const first = store.request(node('a'));
  assert.equal(first, store.request(node('a')));
  const pending = [first, store.request(node('b')), store.request(node('c'))].map((p) => p.catch((e) => e.name));
  store.want(new Map([['a', node('a')]]), new Map([['a', 1]]), new Set());
  await Promise.all(pending);
  assert.equal(peak, 2);
  assert.deepEqual(completed, ['a']);
  assert.equal(store.stats().pendingRequests, 0);
  assert.equal(store.stats().requestsAborted, 2);
  store.dispose();
  assert.deepEqual(disposed, ['a']);
});

test('LRU eviction respects pinned overview and the allocation budget', async () => {
  const disposed = [];
  const store = new TileStore({
    budgetBytes: 200,
    load: async (n) => ({ id: n.id, bytes: 100, downloadBytes: 20 }),
    dispose: (r) => disposed.push(r.id),
  });
  await store.request(node('root'));
  await store.request(node('old'));
  await store.request(node('recent'));
  store.trim(new Set(['root']));
  assert.equal(store.stats().residentBytes, 200);
  assert.deepEqual(disposed, ['old']);
  store.dispose();
});

test('failed tiles are surfaced once, not silently marked loaded or endlessly retried', async () => {
  const errors = [];
  const store = new TileStore({
    load: async () => { throw new Error('missing source'); },
    dispose() {}, onError: (error) => errors.push(error.message),
  });
  await assert.rejects(store.request(node('bad')), /missing source/);
  await tick();
  await assert.rejects(store.request(node('bad')), /missing source/);
  assert.deepEqual(errors, ['missing source']);
  assert.equal(store.stats().failedTiles, 1);
  assert.equal(store.stats().residentTiles, 0);
  store.dispose();
});
