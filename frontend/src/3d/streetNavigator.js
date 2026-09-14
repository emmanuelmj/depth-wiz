import { MathUtils, Vector3, Quaternion } from 'three/webgpu';
import { getTerrainBounds, getTerrainHeight } from './terrain.js';

let streetMode = false;
let pointerLocked = false;
let camera, controls, canvas;
let onStateChange = () => {};
let invalidate = () => {};
let yaw = 0, pitch = 0, speed = 0;
let lookChanged = false;
let eventBindings;
const keys = new Set();
const velocity = new Vector3();
const direction = new Vector3();
const forward = new Vector3();
const right = new Vector3();
const savedPosition = new Vector3();
const savedTarget = new Vector3();
const savedQuaternion = new Quaternion();
const movementKeys = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowLeft', 'ArrowDown', 'ArrowRight', 'ShiftLeft', 'ShiftRight']);

function clearKeys() {
  keys.clear();
  velocity.set(0, 0, 0);
  speed = 0;
  invalidate();
}

function updateLockUI(message) {
  const hint = document.getElementById('lock-hint-text');
  const status = document.getElementById('street-lock-status');
  const reticle = document.getElementById('street-reticle');
  if (hint) hint.textContent = message || (pointerLocked ? 'Mouse look active · Esc to unlock' : 'Click 3D view to lock cursor & look');
  status?.classList.toggle('locked', pointerLocked);
  status?.classList.toggle('unlocked', !pointerLocked);
  const icon = status?.querySelector('.lock-icon');
  if (icon) icon.textContent = pointerLocked ? '🔒' : '🔓';
  if (reticle) reticle.style.display = pointerLocked ? 'block' : 'none';
}

export function initStreetNavigator(cameraRef, controlsRef, canvasRef, stateChange, onInvalidate = () => {}) {
  disposeStreetNavigator();
  eventBindings = new AbortController();
  const { signal } = eventBindings;
  camera = cameraRef;
  controls = controlsRef;
  canvas = canvasRef;
  onStateChange = stateChange || (() => {});
  invalidate = onInvalidate;
  window.addEventListener('keydown', (event) => {
    if (!streetMode || event.target?.closest?.('input, select, textarea, [contenteditable="true"]')) return;
    if (event.code === 'Escape') {
      if (!pointerLocked) disableStreetMode();
      return;
    }
    if (movementKeys.has(event.code)) {
      event.preventDefault();
      keys.add(event.code);
      invalidate();
    }
  }, { signal });
  window.addEventListener('keyup', (event) => {
    if (keys.delete(event.code)) invalidate();
  }, { signal });
  window.addEventListener('blur', clearKeys, { signal });
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearKeys(); }, { signal });
  canvas.addEventListener('click', () => {
    if (!streetMode || pointerLocked) return;
    if (!canvas.requestPointerLock) {
      updateLockUI('Pointer lock unavailable; use WASD or orbit mode');
      return;
    }
    try {
      const request = canvas.requestPointerLock();
      request?.catch(() => updateLockUI('Pointer lock denied; click again or use orbit mode'));
    } catch {
      updateLockUI('Pointer lock unavailable; use orbit mode');
    }
  }, { signal });
  document.addEventListener('pointerlockchange', () => {
    pointerLocked = document.pointerLockElement === canvas;
    if (!pointerLocked) clearKeys();
    updateLockUI();
  }, { signal });
  document.addEventListener('pointerlockerror', () => updateLockUI('Pointer lock denied; use WASD or orbit mode'), { signal });
  window.addEventListener('mousemove', (event) => {
    if (!streetMode || !pointerLocked) return;
    yaw -= event.movementX * 0.0022;
    pitch = MathUtils.clamp(pitch - event.movementY * 0.0022, -1.46, 1.46);
    lookChanged = true;
    invalidate();
  }, { signal });
}

export function disposeStreetNavigator() {
  disableStreetMode();
  eventBindings?.abort();
  eventBindings = null;
  camera = null;
  controls = null;
  canvas = null;
  keys.clear();
  velocity.set(0, 0, 0);
  speed = 0;
  lookChanged = false;
  invalidate = () => {};
  onStateChange = () => {};
}

export function enableStreetMode() {
  if (!camera || streetMode) return;
  savedPosition.copy(camera.position);
  savedTarget.copy(controls.target);
  savedQuaternion.copy(camera.quaternion);
  const bounds = getTerrainBounds();
  const x = MathUtils.clamp(controls.target.x, -bounds.width * 0.49, bounds.width * 0.49);
  const z = MathUtils.clamp(controls.target.z, -bounds.depth * 0.49, bounds.depth * 0.49);
  const ground = getTerrainHeight(x, z);
  if (ground === null) return;
  streetMode = true;
  controls.enabled = false;
  const eyeHeight = Math.max(0.5, Math.min(bounds.width, bounds.depth) * 0.018);
  camera.position.set(x, ground + eyeHeight, z);
  camera.getWorldDirection(direction);
  yaw = Math.atan2(-direction.x, -direction.z);
  pitch = 0;
  camera.rotation.set(pitch, yaw, 0, 'YXZ');
  clearKeys();
  updateLockUI();
  onStateChange(true);
}

export function disableStreetMode() {
  if (!camera || !streetMode) return;
  streetMode = false;
  if (document.pointerLockElement === canvas) document.exitPointerLock?.();
  pointerLocked = false;
  clearKeys();
  updateLockUI();
  camera.position.copy(savedPosition);
  camera.quaternion.copy(savedQuaternion);
  camera.rotation.order = 'XYZ';
  controls.target.copy(savedTarget);
  controls.enabled = true;
  controls.update();
  onStateChange(false);
}

export function updateStreetNavigator(delta) {
  if (!streetMode || !camera) return false;
  const dt = MathUtils.clamp(delta, 0, 0.05);
  const bounds = getTerrainBounds();
  const span = Math.min(bounds.width, bounds.depth);
  forward.set(-Math.sin(yaw), 0, -Math.cos(yaw));
  right.set(Math.cos(yaw), 0, -Math.sin(yaw));
  direction.set(0, 0, 0);
  if (keys.has('KeyW') || keys.has('ArrowUp')) direction.add(forward);
  if (keys.has('KeyS') || keys.has('ArrowDown')) direction.sub(forward);
  if (keys.has('KeyD') || keys.has('ArrowRight')) direction.add(right);
  if (keys.has('KeyA') || keys.has('ArrowLeft')) direction.sub(right);
  const sprint = keys.has('ShiftLeft') || keys.has('ShiftRight');
  const targetSpeed = span * 0.15 * (sprint ? 1.8 : 1);
  if (direction.lengthSq() > 0) direction.normalize().multiplyScalar(targetSpeed);
  velocity.lerp(direction, 1 - Math.exp(-10 * dt));
  if (velocity.lengthSq() < 0.0001) velocity.set(0, 0, 0);
  const x = camera.position.x, y = camera.position.y, z = camera.position.z;
  const nextX = MathUtils.clamp(x + velocity.x * dt, -bounds.width * 0.499, bounds.width * 0.499);
  const nextZ = MathUtils.clamp(z + velocity.z * dt, -bounds.depth * 0.499, bounds.depth * 0.499);
  const ground = getTerrainHeight(nextX, nextZ);
  if (ground !== null) {
    camera.position.set(nextX, ground + Math.max(0.5, span * 0.018), nextZ);
  } else {
    velocity.set(0, 0, 0);
  }
  speed = dt > 0 ? Math.hypot(camera.position.x - x, camera.position.z - z) / dt : 0;
  camera.rotation.set(pitch, yaw, 0, 'YXZ');
  const changed = lookChanged || x !== camera.position.x || y !== camera.position.y || z !== camera.position.z;
  lookChanged = false;
  return changed;
}

export function getIsStreetMode() { return streetMode; }
export function getStreetNeedsFrame() {
  if (!streetMode) return false;
  if (velocity.lengthSq() > 0.0001 || lookChanged) return true;
  for (const key of keys) if (key !== 'ShiftLeft' && key !== 'ShiftRight') return true;
  return false;
}
export function getStreetTelemetry() { return { speedWorldUnits: speed, isLocked: pointerLocked }; }
