import { MathUtils, Vector3 } from 'three/webgpu';
import { getTerrainBounds, getTerrainHeight } from './terrain.js';

let flying = false;
let yaw = 0;
let pitch = 0;
let invalidate = () => {};
const keys = new Set();
const direction = new Vector3();
const forward = new Vector3();
const right = new Vector3();
const flightKeys = new Set([
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyW', 'KeyA', 'KeyS', 'KeyD',
  'KeyQ', 'KeyE', 'Space', 'ControlLeft', 'ControlRight', 'ShiftLeft', 'ShiftRight',
]);

function clearKeys() {
  keys.clear();
  invalidate();
}

function onVisibilityChange() {
  if (document.hidden) clearKeys();
}

function onKeyDown(event) {
  if (event.target?.closest?.('input, select, textarea, [contenteditable="true"]')) return;
  if (!flightKeys.has(event.code)) return;
  event.preventDefault();
  keys.add(event.code);
  invalidate();
}

function onKeyUp(event) {
  if (keys.delete(event.code)) invalidate();
}

export function configureFlight(onInvalidate) {
  invalidate = onInvalidate;
}

export function toggleFlight(camera, controls, onStateChange) {
  flying = !flying;
  keys.clear();
  if (flying) {
    camera.getWorldDirection(direction);
    yaw = Math.atan2(-direction.x, -direction.z);
    pitch = Math.asin(MathUtils.clamp(direction.y, -1, 1));
    controls.enabled = false;
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', clearKeys);
    document.addEventListener('visibilitychange', onVisibilityChange);
  } else {
    window.removeEventListener('keydown', onKeyDown);
    window.removeEventListener('keyup', onKeyUp);
    window.removeEventListener('blur', clearKeys);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    camera.up.set(0, 1, 0);
    camera.rotation.order = 'XYZ';
    camera.getWorldDirection(direction);
    const bounds = getTerrainBounds();
    controls.target.copy(camera.position).addScaledVector(direction, Math.min(bounds.width, bounds.depth) * 0.25);
    controls.enabled = true;
    controls.update();
  }
  const hint = document.getElementById('flight-hint');
  if (hint) hint.style.display = flying ? 'flex' : 'none';
  onStateChange?.(flying);
  invalidate();
}

export function getIsFlying() { return flying; }
export function getFlightNeedsFrame() {
  if (!flying) return false;
  for (const key of keys) if (key !== 'ShiftLeft' && key !== 'ShiftRight') return true;
  return false;
}

export function updateFlightLoop(camera, delta = 1 / 60) {
  if (!flying) return false;
  const dt = Math.min(Math.max(delta, 0), 0.05);
  const bounds = getTerrainBounds();
  const span = Math.min(bounds.width, bounds.depth);
  const moveSpeed = span * 0.22 * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 1.8 : 1);
  const x = camera.position.x, y = camera.position.y, z = camera.position.z;
  const oldYaw = yaw, oldPitch = pitch;
  if (keys.has('ArrowLeft')) yaw += 1.3 * dt;
  if (keys.has('ArrowRight')) yaw -= 1.3 * dt;
  if (keys.has('KeyQ')) pitch = Math.min(pitch + 0.7 * dt, 0.7);
  if (keys.has('KeyE')) pitch = Math.max(pitch - 0.7 * dt, -1.3);
  forward.set(-Math.sin(yaw), 0, -Math.cos(yaw));
  right.set(Math.cos(yaw), 0, -Math.sin(yaw));
  direction.set(0, 0, 0);
  if (keys.has('ArrowUp') || keys.has('KeyW')) direction.add(forward);
  if (keys.has('ArrowDown') || keys.has('KeyS')) direction.sub(forward);
  if (keys.has('KeyD')) direction.add(right);
  if (keys.has('KeyA')) direction.sub(right);
  if (direction.lengthSq() > 0) camera.position.addScaledVector(direction.normalize(), moveSpeed * dt);
  if (keys.has('Space')) camera.position.y += span * 0.14 * dt;
  if (keys.has('ControlLeft') || keys.has('ControlRight')) camera.position.y -= span * 0.14 * dt;
  camera.position.x = MathUtils.clamp(camera.position.x, -bounds.width * 0.499, bounds.width * 0.499);
  camera.position.z = MathUtils.clamp(camera.position.z, -bounds.depth * 0.499, bounds.depth * 0.499);
  const ground = getTerrainHeight(camera.position.x, camera.position.z);
  const clearance = Math.max(0.5, span * 0.015);
  if (ground !== null) camera.position.y = Math.max(ground + clearance, camera.position.y);
  camera.position.y = Math.min(bounds.maxY + Math.max(bounds.width, bounds.depth) * 2, camera.position.y);
  camera.rotation.set(pitch, yaw, 0, 'YXZ');
  return x !== camera.position.x || y !== camera.position.y || z !== camera.position.z ||
    oldYaw !== yaw || oldPitch !== pitch;
}
