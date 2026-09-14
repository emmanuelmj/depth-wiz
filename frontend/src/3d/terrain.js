import { DirectionalLight, HemisphereLight, Color, PCFShadowMap } from 'three/webgpu';
import { StreamingTerrain } from './streaming/StreamingTerrain.js';

let terrain;
let sun;
let ambient;
let rendererRef;
let invalidate = () => {};
let generation = 0;

export function initTerrain(scene, renderer, options = {}) {
  disposeTerrain();
  rendererRef = renderer;
  invalidate = options.onInvalidate ?? (() => {});
  scene.background = new Color(0x121c2b);
  ambient = new HemisphereLight(0xd7e7ff, 0x526045, 2);
  ambient.name = 'TerrainAmbient';
  scene.add(ambient);
  sun = new DirectionalLight(0xffffff, 2.2);
  sun.name = 'TerrainSun';
  sun.position.set(-50, 100, 30);
  sun.castShadow = false;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -65;
  sun.shadow.camera.right = sun.shadow.camera.top = 65;
  sun.shadow.camera.near = 0.1;
  sun.shadow.camera.far = 500;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);
  renderer.shadowMap.enabled = false;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = PCFShadowMap;
  terrain = new StreamingTerrain(scene, renderer, options);
  return terrain;
}

export async function updateTerrainScene(sceneData) {
  const owner = terrain;
  const token = ++generation;
  if (!owner) throw new Error('Terrain renderer is not initialized');
  const manifest = await owner.load(sceneData);
  if (terrain !== owner || generation !== token) throw new DOMException('Scene changed', 'AbortError');
  const bounds = owner.bounds();
  sun.position.set(-bounds.width * 0.5, bounds.maxY + Math.max(bounds.width, bounds.depth), bounds.depth * 0.3);
  sun.target.position.set(0, (bounds.minY + bounds.maxY) / 2, 0);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -Math.max(bounds.width, bounds.depth) * 0.7;
  sun.shadow.camera.right = sun.shadow.camera.top = Math.max(bounds.width, bounds.depth) * 0.7;
  sun.shadow.camera.far = Math.max(bounds.width, bounds.depth) * 5 + bounds.maxY;
  sun.shadow.camera.updateProjectionMatrix();
  rendererRef.shadowMap.needsUpdate = true;
  return manifest;
}

export function updateTerrain(camera, viewportHeight) {
  return terrain?.update(camera, viewportHeight) ?? false;
}

export function getTerrainState() {
  return { manifest: terrain?.manifest ?? null, ready: terrain?.ready ?? false, loading: terrain?.loading ?? false };
}

export function getTerrainStats() { return terrain?.stats() ?? {}; }
export function getBuildingBounds() { return terrain?.buildingBounds() ?? []; }
export function getCrownCandidates() { return terrain?.crownCandidates() ?? []; }
export function getTerrainBounds() { return terrain?.bounds() ?? { width: 100, depth: 100, minY: 0, maxY: 0 }; }
export function getTerrainHeight(x, z) { return terrain?.heightAt(x, z) ?? null; }
export function pickTerrainRay(ray) { return terrain?.pick(ray) ?? null; }
export function getTerrainMesh() { return terrain?.group ?? null; }
export function getRaycastTargets() { return terrain ? [terrain.group] : []; }
export function getBuildingsMesh() { return null; }
export function setTerrainLayer(mode) { terrain?.setMode(mode); }
export function setDisplacementMultiplier(value) { terrain?.setRelief(value); }
export function setBuildingDisplay(heightFactor, crisp) { terrain?.setBuildingDisplay(heightFactor, crisp); }
export function setTerrainQuality(value) { terrain?.setQuality(value); }
export function setFootprintsVisible(value) { terrain?.setFootprints(value); }

export function setTerrainShadows(enabled) {
  if (!sun || !rendererRef) return;
  sun.castShadow = Boolean(enabled);
  rendererRef.shadowMap.enabled = Boolean(enabled);
  rendererRef.shadowMap.needsUpdate = true;
  invalidate();
}

export function setCanopyGroundMuted(enabled) { terrain?.setCanopyGroundMuted(enabled); }

export function disposeTerrain() {
  generation += 1;
  terrain?.dispose();
  terrain = null;
  sun?.removeFromParent();
  sun?.target.removeFromParent();
  sun?.dispose();
  ambient?.removeFromParent();
  sun = null;
  ambient = null;
  rendererRef = null;
}

export function cancelTerrainLoad() {
  generation += 1;
  terrain?.cancel();
}
