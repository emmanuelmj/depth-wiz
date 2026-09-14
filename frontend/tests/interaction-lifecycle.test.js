import test from 'node:test';
import assert from 'node:assert/strict';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { setupTerrainPicking } from '../src/3d/picking.js';
import { disposeStreetNavigator, initStreetNavigator } from '../src/3d/streetNavigator.js';

class Target extends EventTarget {
  bindings = [];
  addEventListener(name, listener, options) {
    super.addEventListener(name, listener, options);
    this.bindings.push({ name, signal: options?.signal });
  }
}

function environment(t) {
  const window = new Target(), document = new Target();
  document.hidden = false;
  document.getElementById = () => null;
  const oldWindow = globalThis.window, oldDocument = globalThis.document;
  globalThis.window = window;
  globalThis.document = document;
  t.after(() => {
    disposeStreetNavigator();
    if (oldWindow === undefined) delete globalThis.window;
    else globalThis.window = oldWindow;
    if (oldDocument === undefined) delete globalThis.document;
    else globalThis.document = oldDocument;
  });
  return { window, document };
}

test('retired scene picking listeners cannot issue duplicate inspections', (t) => {
  environment(t);
  const canvas = new Target(), lifetime = new AbortController();
  let picks = 0;
  setupTerrainPicking(canvas, () => { picks += 1; }, { signal: lifetime.signal });
  const click = () => {
    for (const type of ['pointerdown', 'pointerup']) {
      const event = new Event(type);
      Object.assign(event, { pointerId: 1, isPrimary: true, button: 0, clientX: 10, clientY: 20 });
      canvas.dispatchEvent(event);
    }
  };
  click();
  assert.equal(picks, 1);
  lifetime.abort();
  click();
  assert.equal(picks, 1);
});

test('reinitializing and disposing navigation retires every previous DOM binding', (t) => {
  const { window, document } = environment(t), canvas = new Target();
  const init = () => initStreetNavigator(new PerspectiveCamera(), { target: new Vector3(), update() {} }, canvas, () => {});
  init();
  const previous = [...window.bindings, ...document.bindings, ...canvas.bindings];
  assert.ok(previous.length >= 8);
  assert.ok(previous.every((entry) => entry.signal && !entry.signal.aborted));
  init();
  assert.ok(previous.every((entry) => entry.signal.aborted));
  disposeStreetNavigator();
  assert.ok([...window.bindings, ...document.bindings, ...canvas.bindings].every((entry) => entry.signal.aborted));
});
