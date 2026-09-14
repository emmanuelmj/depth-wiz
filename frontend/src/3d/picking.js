import { Raycaster, Vector2 } from 'three/webgpu';
import { pickTerrainRay } from './terrain.js';

const raycaster = new Raycaster();
const pointer = new Vector2();

export function pickTerrainPixel(event, camera, canvas) {
  if (!camera || !canvas) return null;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  pointer.set(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1,
  );
  if (Math.abs(pointer.x) > 1 || Math.abs(pointer.y) > 1) return null;
  camera.updateMatrixWorld();
  raycaster.setFromCamera(pointer, camera);
  return pickTerrainRay(raycaster.ray);
}

export function setupTerrainPicking(canvas, onPick, { signal } = {}) {
  let start = null;
  const cancel = () => { start = null; };
  canvas.addEventListener('pointerdown', (event) => {
    if (!event.isPrimary || event.button !== 0 || start) {
      cancel();
      return;
    }
    start = { id: event.pointerId, x: event.clientX, y: event.clientY, dragged: false };
  }, { signal });
  canvas.addEventListener('pointermove', (event) => {
    if (start && event.pointerId === start.id &&
        Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) {
      start.dragged = true;
    }
  }, { signal });
  canvas.addEventListener('pointerup', (event) => {
    const isClick = start && event.pointerId === start.id && !start.dragged &&
      Math.hypot(event.clientX - start.x, event.clientY - start.y) <= 5;
    cancel();
    if (isClick) onPick(event);
  }, { signal });
  canvas.addEventListener('pointercancel', cancel, { signal });
  window.addEventListener('blur', cancel, { signal });
  document.addEventListener('visibilitychange', () => { if (document.hidden) cancel(); }, { signal });
}
