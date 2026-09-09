import { Scene, PerspectiveCamera, WebGPURenderer } from 'three/webgpu';
import {
  initTerrain, updateTerrainScene, updateTerrain, getTerrainState, getTerrainStats,
  setTerrainLayer, setTerrainQuality, setFootprintsVisible, setDisplacementMultiplier,
  getTerrainHeight, pickTerrainRay, setTerrainShadows,
} from '../src/3d/terrain.js';

const params = new URLSearchParams(location.search);
const renderer = new WebGPURenderer({
  canvas: document.getElementById('view'), forceWebGL: params.get('backend') === 'webgl',
  antialias: false, trackTimestamp: true,
});
const state = window.__fixture = { ready: false, error: null, frames: 0, renderer, cpuMs: [], gpuMs: [], frameMs: [] };

try {
  await renderer.init();
  renderer.setPixelRatio(1);
  renderer.setSize(640, 480, false);
  renderer.info.autoReset = false;
  const scene = new Scene();
  const camera = new PerspectiveCamera(50, 640 / 480, 0.1, 3000);
  camera.coordinateSystem = renderer.coordinateSystem;
  camera.updateProjectionMatrix();
  camera.position.set(0, 90, 80);
  camera.lookAt(0, 5, 0);
  let dirty = true, continuous = false;
  let last = performance.now();
  const controller = initTerrain(scene, renderer, {
    onInvalidate: () => { dirty = true; },
    onError: (error) => { state.error = String(error.stack || error); },
  });
  setTerrainQuality('low');
  setFootprintsVisible(false);
  Object.assign(state, {
    scene, camera, controller, backend: renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2',
    getStats: getTerrainStats, getState: getTerrainState,
    move(x, y, z, tx = 0, ty = 0, tz = 0) {
      camera.position.set(x, y, z); camera.lookAt(tx, ty, tz); dirty = true;
    },
    setLayer(mode) { setTerrainLayer(mode); dirty = true; },
    setQuality(mode) { setTerrainQuality(mode); dirty = true; },
    setFootprints(enabled) { setFootprintsVisible(enabled); dirty = true; },
    setRelief(value) { setDisplacementMultiplier(value); dirty = true; },
    setShadows(enabled) { setTerrainShadows(enabled); dirty = true; },
    getHeight: getTerrainHeight,
    pick: pickTerrainRay,
    async load(id, view = 'surface') { await updateTerrainScene({ id, view }); dirty = true; },
    setContinuous(value) { continuous = value; dirty = true; last = performance.now(); },
    snapshot() {
      renderer.info.reset();
      renderer.render(scene, camera);
      return renderer.domElement.toDataURL('image/png');
    },
  });
  await updateTerrainScene({ id: 'fixture' });
  async function frame(time) {
    try {
      const changed = updateTerrain(camera, 480);
      if (dirty || changed || continuous) {
        dirty = false;
        state.drawing = true;
        renderer.info.reset();
        const start = performance.now();
        renderer.render(scene, camera);
        state.cpuMs.push(performance.now() - start);
        state.info = { ...renderer.info.render };
        if (continuous) state.frameMs.push(time - last);
        last = time;
        if (renderer.backend.isWebGPUBackend) {
          await renderer.backend.device.queue.onSubmittedWorkDone();
        } else {
          const gl = renderer.backend.gl;
          const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
          gl.flush();
          for (;;) {
            const status = gl.clientWaitSync(fence, 0, 0);
            if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) break;
            if (status === gl.WAIT_FAILED) throw new Error('GPU fence failed');
            await new Promise((resolve) => setTimeout(resolve, 1));
          }
          gl.deleteSync(fence);
        }
        if (renderer.backend.trackTimestamp) {
          const duration = await renderer.resolveTimestampsAsync('render');
          if (Number.isFinite(duration) && duration > 0) state.gpuMs.push(duration);
        }
        state.frames += 1;
        state.drawing = false;
        state.ready = true;
      }
      requestAnimationFrame(frame);
    } catch (error) {
      state.error = String(error.stack || error);
    }
  }
  requestAnimationFrame(frame);
} catch (error) {
  state.error = String(error.stack || error);
}
