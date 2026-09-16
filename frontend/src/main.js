import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  initTerrain, updateTerrainScene, updateTerrain, getTerrainState, getTerrainStats,
  getTerrainBounds, setDisplacementMultiplier, setBuildingDisplay, setTerrainQuality, setFootprintsVisible,
  setTerrainShadows, setCanopyGroundMuted, cancelTerrainLoad, disposeTerrain,
  getBuildingBounds, getCrownCandidates, getTerrainHeight, pickTerrainRay,
} from './3d/terrain.js';
import { configureFlight, toggleFlight, updateFlightLoop, getIsFlying, getFlightNeedsFrame } from './3d/cameraFlight.js';
import {
  initStreetNavigator, disposeStreetNavigator, enableStreetMode, disableStreetMode, updateStreetNavigator,
  getIsStreetMode, getStreetNeedsFrame, getStreetTelemetry,
} from './3d/streetNavigator.js';
import { pickTerrainPixel, setupTerrainPicking } from './3d/picking.js';
import { setupLayerControls } from './hud/layers.js';
import { setupWorkspacePanel } from './hud/workspacePanel.js';
import { describeInspection, showInspectorBadge, showInspectorError, hideInspectorBadge } from './hud/inspector.js';
import { renderElevationProfile, closeTransectDrawer } from './chart/profileChart.js';
import { fetchScenes, fetchSceneDetails, inspectPoint, fetchTransect, fetchBenchmarks, fetchSourceRaster, fetchSceneMesh, calibrateGCP, uploadTile } from './api.js';
import { FrameMetrics, TimestampSampler, RenderTelemetry, diagnosticMessage } from './telemetry.js';

const query = new URLSearchParams(location.search);
const qualityCaps = { low: 1, balanced: 1.5, high: 2 };
let quality = Object.hasOwn(qualityCaps, query.get('quality')) ? query.get('quality') : 'balanced';
const requestedDpr = Number(query.get('dpr'));
const dprOverride = query.has('dpr') && Number.isFinite(requestedDpr) && requestedDpr > 0
  ? THREE.MathUtils.clamp(requestedDpr, 0.5, 2) : null;
let pixelRatio = dprOverride ?? Math.min(window.devicePixelRatio || 1, qualityCaps[quality]);
let continuous = query.get('continuous') === '1';
let representation = ['surface', 'structured', 'terrain', 'canopy'].includes(query.get('view')) ? query.get('view') :
  query.get('layer') === 'prediction' ? 'surface' : 'canopy';
let viewNotice = '';
let scene, camera, renderer, controls, telemetry, timestampSampler, resizeObserver, workspacePanel;
let backend = 'initializing';
let backendInfo = null;
let initialized = false;
let terrainInitialized = false;
let disposed = false;
let fatalError = false;
let appError = null;
let diagnosticError = null;
let ready = false;
let sceneStatus = 'initializing';
let activeSceneData = null;
let requestedSceneId = query.get('scene') || 'dc-03-26';
let source = null;
let loadGeneration = 0;
let sceneAbort, inspectAbort, transectAbort, uploadAbort, catalogueAbort, exportAbort, meshExportAbort, benchmarkAbort;
let raf = 0;
let rendering = false;
let dirty = true;
let frameChain = false;
let lastFrameAt = null;
let activity = 'loading';
let layer = ['optical', 'shaded', 'heatmap', 'slope', 'wireframe', 'canopy', 'prediction'].includes(query.get('layer')) ? query.get('layer') : 'optical';
let relief = 1;
const requestedBuildingFactor = Number(query.get('buildings'));
let buildingHeightFactor = query.has('buildings') && Number.isFinite(requestedBuildingFactor)
  ? THREE.MathUtils.clamp(requestedBuildingFactor, 0.5, 3) : 1;
let crispBuildings = true;
let predictionCamera = null;
let transectSelection = null;
let transectPoints = [];
let footprints = query.get('boundaries') === '1';
let shadows = false;
let muteCanopyGround = true;
let setLayer;
let profileRun = null;
let diagnosticTimer;
const metrics = new FrameMetrics();
const drawingSize = new THREE.Vector2();
const uiEvents = new AbortController();
const on = (target, event, listener, options = {}) =>
  target.addEventListener(event, listener, { ...options, signal: uiEvents.signal });
const element = (id) => document.getElementById(id);
const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const text = (id, value) => { if (element(id)) element(id).textContent = value; };
const nativeValue = (value) => finite(value) ? `${Number(value.toFixed(3))} ${source?.units === 'm' ? 'm' : 'relative'}` : 'Unavailable';

function showError(error, prefix = '') {
  appError = `${prefix}${error?.message || error}`;
  diagnosticError = prefix === 'Rendering stopped: ' ? diagnosticMessage(error) :
    requestDiagnostic(prefix.replace(/:\s*$/, '') || 'application', error);
  text('scene-error-message', appError);
  if (element('scene-error')) element('scene-error').hidden = false;
}

function clearError() {
  appError = null;
  diagnosticError = null;
  if (element('scene-error')) element('scene-error').hidden = true;
}

function logError(scope, error) {
  const message = ['renderer', 'timestamp-query'].includes(scope)
    ? diagnosticMessage(error) : requestDiagnostic(scope, error);
  telemetry?.record('event', { event: 'error', scope, message });
}

function requestDiagnostic(scope, error) {
  const status = String(error?.message || error).match(/(?:HTTP\s+|request failed\s*\()(\d{3})/i)?.[1];
  return `${scope}: ${status ? `HTTP ${status}` : 'request or source processing failed'}`;
}

function setLoader(visible, message = 'Loading source terrain…') {
  element('scene-loader')?.classList.toggle('visible', visible);
  text('scene-loader-message', message);
}

function handleRenderError(error) {
  if (disposed || fatalError) return;
  fatalError = true;
  ready = false;
  activity = 'error';
  if (!initialized) {
    backend = 'unavailable';
    text('hud-backend', 'Unavailable');
    telemetry?.record('session', { backend: 'unavailable', error: diagnosticMessage(error), quality, dpr: pixelRatio });
  }
  cancelAnimationFrame(raf);
  raf = 0;
  setLoader(false);
  showError(error, 'Rendering stopped: ');
  text('render-status', 'Rendering stopped · reload this page to retry');
  text('btn-retry-scene', 'Reload renderer');
  if (element('btn-retry-scene')) element('btn-retry-scene').onclick = () => location.reload();
  logError('renderer', error);
  cancelProfile('Rendering failed');
  updateDiagnostics();
}

function adapterSummary() {
  if (!renderer.backend.isWebGPUBackend) {
    return { type: 'unknown', label: 'WebGL2 adapter (hardware/software not identified)' };
  }
  const info = renderer.backend.device?.adapterInfo;
  const description = `${info?.description || ''} ${info?.vendor || ''} ${info?.architecture || ''}`;
  const software = /swiftshader|llvmpipe|lavapipe|software|swift shader/i.test(description);
  const vendor = ['Intel', 'NVIDIA', 'AMD', 'Apple', 'Qualcomm', 'ARM', 'Microsoft', 'Google']
    .find((name) => description.toLowerCase().includes(name.toLowerCase()));
  return {
    type: software ? 'software' : info?.isFallbackAdapter ? 'fallback' : vendor ? 'hardware' : 'unknown',
    label: software ? 'Software adapter (not a physical GPU)' :
      info?.isFallbackAdapter ? 'Fallback adapter (may be software; hardware not identified)' :
        vendor ? diagnosticMessage(info?.description || `${vendor} adapter`).slice(0, 160) : 'WebGPU adapter (identity unavailable)',
  };
}

async function init() {
  const canvas = element('three-canvas');
  telemetry = new RenderTelemetry({
    onStatus: (status) => {
      text('telemetry-status', `${status.state}${status.queued ? ` · ${status.queued} queued` : ''}${status.dropped ? ` · ${status.dropped} dropped` : ''}`);
      text('telemetry-detail', status.lastError ? `${status.lastError}; retrying with a bounded queue.` : 'Local rendering diagnostics only; no browsing/device fingerprint data.');
      element('telemetry-status')?.classList.toggle('error-text', status.state === 'retrying');
    },
  });
  telemetry.start(getTelemetrySample);
  setLoader(true, 'Initializing WebGPU (with labelled WebGL2 fallback)…');
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, 1, 0.05, 2000);
  renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: query.get('aa') !== '0' && quality !== 'low',
    powerPreference: 'high-performance',
    trackTimestamp: true,
    forceWebGL: query.get('backend') === 'webgl',
  });
  renderer.info.autoReset = false;
  let fallbackReason = query.get('backend') === 'webgl' ? 'Explicit compatibility selection (?backend=webgl).' : null;
  // r185 exposes the initialization error only to its fallback callback.
  const fallback = renderer._getFallback;
  if (fallback) renderer._getFallback = (error) => {
    fallbackReason = diagnosticMessage(`WebGPU initialization failed: ${error?.message || error}`);
    return fallback(error);
  };
  const originalDeviceLost = renderer.onDeviceLost.bind(renderer);
  renderer.onDeviceLost = (info) => {
    originalDeviceLost(info);
    handleRenderError(new Error(`${info.api || 'GPU'} device lost: ${info.message || info.reason || 'Unknown reason'}`));
  };
  renderer.onError = (info) => handleRenderError(new Error(`${info.api || 'Renderer'} ${info.type || 'error'}: ${info.message || 'Uncaptured rendering error'}`));
  await renderer.init();
  backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl';
  backendInfo = {
    api: backend === 'webgpu' ? 'WebGPU' : 'WebGL2',
    fallbackReason: backend === 'webgl' ? fallbackReason || 'WebGPU adapter/device initialization was unavailable.' : null,
    adapter: adapterSummary(),
  };
  text('hud-backend', backendInfo.api);
  text('backend-detail', [backendInfo.adapter.label, backendInfo.fallbackReason].filter(Boolean).join(' · '));
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.addEventListener('change', invalidate);
  initialized = true;
  applyResolution();
  configureFlight(invalidate);
  initStreetNavigator(camera, controls, canvas, updateNavigationModeUI, invalidate);
  setLayer = setupLayerControls((mode) => {
    const wasPrediction = layer === 'prediction';
    layer = mode;
    if (mode !== 'prediction') clearTransectSelection();
    if (ready && wasPrediction !== (mode === 'prediction')) updatePredictionCamera();
    updateGeometryControls();
    element('tree-legend').hidden = mode !== 'canopy';
    updateLayerInfo();
    updateSceneAddress();
    invalidate();
  }, { signal: uiEvents.signal });
  setupUIEvents();
  setupTerrainPicking(canvas, handleViewportClick, { signal: uiEvents.signal });
  resizeObserver = new ResizeObserver(applyResolution);
  resizeObserver.observe(canvas.parentElement);
  on(window, 'resize', applyResolution);
  on(document, 'visibilitychange', onVisibilityChange);
  on(window, 'keydown', (event) => {
    if (event.key === 'Escape' && transectSelection) clearTransectSelection();
  });

  timestampSampler = new TimestampSampler(renderer, (sample) => {
    if (sample.type !== 'render') return;
    metrics.recordGpu(sample.frame, sample.durationMs, sample.at);
    if (profileRun?.measuredGpuFrames.has(sample.frame)) {
      profileRun.metrics.recordGpu(sample.frame, sample.durationMs, sample.at);
    }
  }, (error) => {
    text('gpu-timing-note', 'GPU timing unavailable after query failure');
    logError('timestamp-query', error);
  });
  text('gpu-timing-note', timestampSampler.supported ? 'GPU timestamps sampled every 350 ms' : 'GPU timestamps unavailable on this adapter');
  telemetry.record('session', {
    backend: backendInfo,
    threeRevision: THREE.REVISION,
    quality,
    dpr: pixelRatio,
    timestampQueries: timestampSampler.supported,
    renderer: 'active-frontend',
  });
  diagnosticTimer = setInterval(() => {
    void timestampSampler.drain();
    updateDiagnostics();
  }, 350);
  await loadScene(requestedSceneId);
}

function applyResolution() {
  if (!initialized || disposed) return;
  const canvas = renderer.domElement;
  const width = Math.max(1, Math.floor(canvas.clientWidth));
  const height = Math.max(1, Math.floor(canvas.clientHeight));
  if (profileRun && (Math.floor(width * pixelRatio) !== profileRun.configuration.canvasWidth ||
      Math.floor(height * pixelRatio) !== profileRun.configuration.canvasHeight)) {
    cancelProfile('Profile cancelled because the canvas dimensions changed.');
  }
  if (renderer.getPixelRatio() !== pixelRatio) renderer.setPixelRatio(pixelRatio);
  renderer.getSize(drawingSize);
  if (drawingSize.x !== width || drawingSize.y !== height) renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  text('resolution-detail', `${canvas.width} × ${canvas.height} / DPR ${pixelRatio.toFixed(2)} / MSAA ${renderer.samples || 'off'}${dprOverride !== null ? ' (DPR override)' : ''}`);
  invalidate();
}

function setQuality(value) {
  if (!Object.hasOwn(qualityCaps, value)) throw new Error(`Unknown quality: ${value}`);
  if (profileRun) throw new Error('Quality is frozen during the orbit profile.');
  quality = value;
  pixelRatio = dprOverride ?? Math.min(window.devicePixelRatio || 1, qualityCaps[quality]);
  if (element('quality-select')) element('quality-select').value = quality;
  setTerrainQuality(quality);
  applyResolution();
  updateSceneAddress();
  telemetry?.record('event', { event: 'quality', quality, dpr: pixelRatio });
}

function updateSceneAddress() {
  if (!activeSceneData) return;
  const url = new URL(location.href);
  url.searchParams.set('scene', activeSceneData.id);
  url.searchParams.set('view', representation);
  url.searchParams.set('layer', layer);
  url.searchParams.set('quality', quality);
  url.searchParams.set('buildings', buildingHeightFactor);
  history.replaceState(history.state, '', url);
}

function resetCamera() {
  if (!controls || !getTerrainState().ready) return;
  stopNavigation();
  const bounds = getTerrainBounds();
  const span = Math.max(bounds.width, bounds.depth);
  const centerY = (bounds.minY + bounds.maxY) / 2;
  const verticalHalfFov = THREE.MathUtils.degToRad(camera.fov / 2);
  const horizontalHalfFov = Math.atan(Math.tan(verticalHalfFov) * camera.aspect);
  const distance = Math.max(bounds.depth / Math.tan(verticalHalfFov), bounds.width / Math.tan(horizontalHalfFov)) * 0.62;
  camera.near = Math.max(0.01, span / 4000);
  camera.far = Math.max(span * 12, distance * 6, bounds.maxY + span * 8);
  camera.updateProjectionMatrix();
  controls.minDistance = span * 0.025;
  controls.maxDistance = Math.max(span * 5, distance * 2);
  controls.target.set(0, centerY, 0);
  camera.position.set(0, bounds.maxY + distance * 0.7, distance * 0.8);
  const damping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = damping;
  if (layer === 'prediction') {
    predictionCamera = null;
    updatePredictionCamera();
  }
  invalidate();
}

let cinematicTourActive = false;
let tourCurve = null;
let tourTargetCurve = null;
let tourStartTime = 0;
const tourDurationMs = 24000;

function startCinematicTour() {
  if (cinematicTourActive) {
    stopCinematicTour();
    return;
  }
  if (!controls || !getTerrainState().ready) return;
  stopNavigation();
  cancelProfile('Tour started');
  const bounds = getTerrainBounds();
  const span = Math.max(bounds.width, bounds.depth);
  const centerY = (bounds.minY + bounds.maxY) / 2;
  const H = Math.max(bounds.maxY, 10);

  const waypoints = [
    new THREE.Vector3(0, H + span * 0.75, span * 0.8),
    new THREE.Vector3(span * 0.42, H + span * 0.28, span * 0.42),
    new THREE.Vector3(span * 0.15, H * 0.5 + span * 0.12, -span * 0.35),
    new THREE.Vector3(-span * 0.45, H + span * 0.3, -span * 0.1),
    new THREE.Vector3(-span * 0.25, H + span * 0.55, span * 0.65),
    new THREE.Vector3(0, H + span * 0.75, span * 0.8),
  ];

  const targetWaypoints = [
    new THREE.Vector3(0, centerY, 0),
    new THREE.Vector3(span * 0.05, centerY, span * 0.05),
    new THREE.Vector3(0, centerY + span * 0.05, 0),
    new THREE.Vector3(span * 0.05, centerY, 0),
    new THREE.Vector3(0, centerY, 0),
    new THREE.Vector3(0, centerY, 0),
  ];

  tourCurve = new THREE.CatmullRomCurve3(waypoints, false, 'catmullrom', 0.5);
  tourTargetCurve = new THREE.CatmullRomCurve3(targetWaypoints, false, 'catmullrom', 0.5);
  tourStartTime = performance.now();
  cinematicTourActive = true;
  controls.enabled = false;
  text('btn-cinematic-tour', '⏹ Stop Tour');
  invalidate();
}

function stopCinematicTour() {
  if (!cinematicTourActive) return;
  cinematicTourActive = false;
  controls.enabled = true;
  text('btn-cinematic-tour', '✨ Cinematic Tour');
  invalidate();
}

function updateCinematicTour(simulationDelta) {
  if (!cinematicTourActive || !tourCurve) return false;
  const elapsed = performance.now() - tourStartTime;
  const t = elapsed / tourDurationMs;
  if (t >= 1.0) {
    stopCinematicTour();
    return true;
  }
  const pos = tourCurve.getPoint(t);
  const target = tourTargetCurve.getPoint(t);
  camera.position.copy(pos);
  controls.target.copy(target);
  camera.lookAt(target);
  invalidate();
  return true;
}

function updatePredictionCamera() {
  if (!controls || !getTerrainState().ready) return;
  const active = layer === 'prediction';
  stopNavigation();
  if (active) {
    if (!predictionCamera) predictionCamera = { position: camera.position.clone(), target: controls.target.clone() };
    const bounds = getTerrainBounds();
    const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const distance = Math.max(bounds.depth / Math.tan(halfFov),
      bounds.width / (Math.tan(halfFov) * camera.aspect)) * 0.55;
    controls.target.set(0, 0, 0);
    camera.position.set(0, distance, 0.001);
  } else if (predictionCamera) {
    camera.position.copy(predictionCamera.position);
    controls.target.copy(predictionCamera.target);
    predictionCamera = null;
  }
  controls.enableRotate = !active;
  const damping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = damping;
  invalidate();
}

function focusBuilding() {
  if (!ready || profileRun || layer === 'prediction') return;
  const bounds = getBuildingBounds().sort((a, b) =>
    (a.minX + a.maxX) ** 2 + (a.minZ + a.maxZ) ** 2 -
    (b.minX + b.maxX) ** 2 - (b.minZ + b.maxZ) ** 2)[0];
  if (!bounds) return;
  stopNavigation();
  const x = (bounds.minX + bounds.maxX) / 2, z = (bounds.minZ + bounds.maxZ) / 2;
  const span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, bounds.maxY - bounds.minY, 1);
  controls.target.set(x, (bounds.minY + bounds.maxY) / 2, z);
  camera.position.set(x + span, bounds.maxY + span * 0.7, z + span * 1.2);
  const damping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = damping;
  invalidate();
}

function focusTree() {
  if (!ready || profileRun || layer === 'prediction') return null;
  const crown = getCrownCandidates().sort((a, b) =>
    Number(a.evidence === 'raised-vegetation') - Number(b.evidence === 'raised-vegetation') ||
    a.x ** 2 + a.z ** 2 - b.x ** 2 - b.z ** 2).find((candidate) =>
      representation !== 'canopy' || candidate.bounds);
  if (!crown) {
    showError(new Error('No supported crown centre is available. A canopy region is not necessarily a single tree.'));
    return null;
  }
  stopNavigation();
  if (representation !== 'canopy') setLayer('canopy');
  const spacing = source.reconstruction.trees.parameters.minimum_spacing_px;
  let span = Math.max(6, Math.min(16, spacing * 600 / (source.width - 1)));
  if (representation === 'canopy' && crown.bounds) {
    const bounds = crown.bounds;
    span = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ, bounds.maxY - bounds.minY,
      4 * getTerrainBounds().width / (source.width - 1));
    const x = (bounds.minX + bounds.maxX) / 2, y = (bounds.minY + bounds.maxY) / 2, z = (bounds.minZ + bounds.maxZ) / 2;
    controls.minDistance = Math.max(0.02, span * 0.15);
    controls.target.set(x, y, z);
    camera.position.set(x + span * 1.1, bounds.maxY + span * 0.7, z + span * 1.4);
  } else if (representation === 'canopy') {
    const ground = getTerrainHeight(crown.x, crown.z);
    if (!finite(ground)) {
      showError(new Error('The selected canopy candidate has no loaded ground reference.'));
      return null;
    }
    const rise = Math.max(0, crown.y - ground);
    span = Math.max(span, rise * 0.9);
    controls.target.set(crown.x, ground + rise * 0.55, crown.z);
    camera.position.set(crown.x + span * 0.85, ground + rise * 0.55 + span * 0.35, crown.z + span * 1.1);
  } else {
    controls.target.set(crown.x, crown.y, crown.z);
    camera.position.set(crown.x + span * 0.5,
      Math.max(crown.y + span * 1.8, getTerrainBounds().maxY + span * 0.5), crown.z + span * 0.65);
  }
  const damping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = damping;
  invalidate();
  return crown;
}

function stopNavigation() {
  stopCinematicTour();
  if (getIsFlying()) toggleFlight(camera, controls, updateFlightUI);
  if (getIsStreetMode()) disableStreetMode();
}

async function loadScene(sceneOrId, { preserveUpload = false } = {}) {
  if (!initialized || fatalError) throw new Error('Renderer is not available. Reload the page to retry.');
  const id = typeof sceneOrId === 'string' ? sceneOrId : sceneOrId?.id || sceneOrId?.scene_id;
  if (!id) throw new Error('A scene ID is required.');
  const generation = ++loadGeneration;
  requestedSceneId = id;
  if (!preserveUpload) uploadAbort?.abort();
  sceneAbort?.abort();
  inspectAbort?.abort();
  transectAbort?.abort();
  exportAbort?.abort();
  meshExportAbort?.abort();
  sceneAbort = new AbortController();
  const abort = sceneAbort;
  cancelProfile('Scene changed');
  stopNavigation();
  ready = false;
  activeSceneData = null;
  source = null;
  predictionCamera = null;
  if (controls) controls.enableRotate = layer !== 'prediction';
  viewNotice = '';
  sceneStatus = 'loading';
  activity = 'loading';
  metrics.resetWindow();
  clearError();
  hideInspectorBadge();
  closeTransectDrawer();
  clearTransectSelection();
  resetSceneUI(`Loading ${id}…`);
  setLoader(true, representation === 'canopy' ? 'Loading ground, building meshes and separate tree canopy...' :
    representation === 'terrain' ? 'Loading ground reference and supported building meshes...' :
    representation === 'structured' ? 'Determining objects and reconstructing roofs, roads and canopy...'
      : 'Loading raw numeric height surface...');
  if (!terrainInitialized) {
    scene = new THREE.Scene();
    initTerrain(scene, renderer, {
      onInvalidate: invalidate,
      onError: (error) => {
        if (error?.name === 'AbortError') return;
        showError(error, 'Terrain detail unavailable: ');
        logError('terrain-stream', error);
      },
    });
    terrainInitialized = true;
  }
  cancelTerrainLoad();
  setTerrainQuality(quality);
  setDisplacementMultiplier(relief);
  setBuildingDisplay(buildingHeightFactor, crispBuildings);
  setFootprintsVisible(footprints);
  setTerrainShadows(shadows);
  setCanopyGroundMuted(muteCanopyGround);
  setLayer(layer);
  invalidate();
  try {
    const data = typeof sceneOrId === 'string' ? await fetchSceneDetails(id, { signal: abort.signal }) : sceneOrId;
    if (generation !== loadGeneration || abort.signal.aborted) return null;
    if (['canopy', 'terrain'].includes(representation) && data.source?.ground_reference?.available !== true) {
      viewNotice = 'No aligned metric AGL reference. Showing the original source surface; ground and canopy separation are unavailable.';
      representation = 'surface';
      element('representation-select').value = representation;
    }
    const sceneData = { ...data, id, view: representation };
    const manifest = await updateTerrainScene(sceneData);
    if (generation !== loadGeneration || abort.signal.aborted) return null;
    activeSceneData = sceneData;
    source = manifest.source;
    sceneStatus = 'ready';
    updateSceneUI(manifest);
    updateSceneAddress();
    resetCamera();
    telemetry?.record('event', {
      event: 'scene-ready',
      sceneId: id,
      revision: manifest.revision,
      source: { width: source.width, height: source.height, units: source.units, calibrated: source.calibrated, product: source.product },
    });
    invalidate();
    return manifest;
  } catch (error) {
    if (generation !== loadGeneration || abort.signal.aborted || error?.name === 'AbortError') return null;
    ready = false;
    sceneStatus = 'error';
    activity = 'error';
    activeSceneData = null;
    source = null;
    abort.abort();
    cancelTerrainLoad();
    resetSceneUI(`Unable to load ${id}`);
    setLoader(false);
    showError(error, 'Scene load failed: ');
    logError('scene-load', error);
    invalidate();
    throw error;
  }
}

function resetSceneUI(name) {
  text('active-scene-name', name);
  element('active-scene-name').title = name;
  text('active-scene-sub', 'No active scene measurements');
  text('source-model-summary', '');
  text('hud-coord', 'Unavailable');
  text('hud-elev', 'Unavailable');
  text('hud-agl', 'Unavailable');
  element('header-inspection').hidden = true;
  element('inspection-hint').hidden = false;
  element('scene-stats-panel')?.replaceChildren();
  text('scene-warnings', '');
  text('reconstruction-summary', '');
  text('segmentation-status', '');
  text('tree-summary', 'Tree evidence is unavailable until the scene loads.');
  text('tree-evidence', '');
  text('height-scale-status', '');
  text('scene-scale-summary', '');
  text('canopy-coverage-summary', '');
  text('export-source-status', '');
  text('export-mesh-status', '');
  text('surface-data-legend', '');
  element('surface-data-legend').hidden = true;
  element('layer-canopy').disabled = true;
  element('layer-prediction').disabled = true;
  element('btn-focus-tree').disabled = true;
  element('tree-legend').hidden = true;
  if (element('object-budget-notice')) element('object-budget-notice').hidden = true;
}

function addStat(panel, label, value) {
  const row = document.createElement('div');
  row.className = 'stat-row';
  const name = document.createElement('span');
  name.className = 'stat-label';
  name.textContent = label;
  const content = document.createElement('span');
  content.className = 'stat-value';
  content.textContent = value;
  row.append(name, content);
  panel.append(row);
}

function updateLayerInfo() {
  const manifest = getTerrainState().manifest;
  const legend = element('surface-data-legend');
  legend.hidden = !manifest || !['heatmap', 'slope', 'prediction'].includes(layer);
  element('layer-height').textContent = representation === 'surface' ? 'Source height' : 'Display height';
  if (!manifest || legend.hidden) return;
  if (layer === 'prediction') {
    legend.textContent = `Original ${manifest.prediction.product} prediction: ${nativeValue(manifest.prediction.height_range[0])} to ` +
      `${nativeValue(manifest.prediction.height_range[1])}. ` +
      '2D source data, unaffected by display settings.';
  } else if (layer === 'heatmap') {
    const basis = representation === 'canopy' ? 'ground, buildings and estimated canopy geometry' :
      representation === 'terrain' ? 'ground reference and fitted building meshes' :
      representation === 'structured' ? 'derived structures and canopy surface' : 'source-height surface at displayed LOD';
    const range = manifest.display_height_range ?? manifest.height_range;
    legend.textContent = `${nativeValue(range[0])} to ${nativeValue(range[1])}: ${basis}. ` +
      `Includes ${buildingHeightFactor.toFixed(1)}x building display scale, not original source measurements.`;
  } else {
    legend.textContent = 'Color = rendered triangle slope, 0 to 90 degrees, including visual relief. ' +
      (manifest.world.height_scale_mode === 'metric' ? 'Use source inspection for original slope measurements.' :
        'Horizontal scale is unknown; this is a visual slope, not a measured terrain gradient.');
  }
}

function updateGeometryControls(stats = getTerrainStats()) {
  const blocked = layer === 'prediction' || Boolean(profileRun);
  for (const id of ['btn-mode-street', 'btn-drone-flight', 'relief-slider', 'building-height-slider',
    'building-crisp-toggle', 'shadows-toggle', 'footprints-toggle', 'ground-imagery-toggle']) {
    element(id).disabled = blocked;
  }
  element('btn-focus-building').disabled = blocked || !stats.meshedBuildings;
  element('btn-focus-tree').disabled = blocked || !(representation === 'canopy' ? stats.estimatedStems : stats.crownCandidates);
  element('building-height-slider').disabled = blocked || !stats.meshedBuildings;
  element('building-crisp-toggle').disabled = blocked || !stats.meshedBuildings;
  element('ground-imagery-toggle').disabled = blocked || representation !== 'canopy';
  element('btn-export-source').disabled = !ready || Boolean(exportAbort);
  const btnExportMesh = element('btn-export-mesh');
  if (btnExportMesh) btnExportMesh.disabled = !ready || Boolean(meshExportAbort);
}

function updateSceneUI(manifest) {
  text('active-scene-name', activeSceneData.name || activeSceneData.id);
  element('active-scene-name').title = activeSceneData.name || activeSceneData.id;
  const original = manifest.prediction ?? { product: source.product, height_range: manifest.height_range };
  text('active-scene-sub', `${original.product || 'Source'} / ${nativeValue(original.height_range?.[0])} to ${nativeValue(original.height_range?.[1])}`);
  const modelRun = source.provenance?.model?.run ?? activeSceneData.model?.run;
  text('source-model-summary', modelRun ? `Source model: ${modelRun}` : 'Source model not recorded');
  element('saved-scene-select').value = activeSceneData.id;
  text('hud-elev-label', source.ground_reference?.kind === 'local-plane' ? 'Source AGL' :
    source.product === 'DSM' ? 'Source elevation' : 'Source height');
  const reconstruction = source.reconstruction;
  element('layer-prediction').disabled = !manifest.prediction;
  text('height-scale-status', manifest.world.height_scale_label || 'Source-defined display scale.');
  const scaleMode = manifest.world.height_scale_mode;
  text('scene-scale-summary', scaleMode === 'metric'
    ? `${source.gsd_m} m / pixel${source.source_identity && source.gsd_source === source.source_identity.gsd_source
      ? ' / matched source' : ''}` :
    scaleMode === 'pixel-relative' ? 'GSD unknown / pixel-relative spacing' : 'Relative display scale');
  element('scene-scale-summary').classList.toggle('warning-text', scaleMode !== 'metric');
  const groundView = representation === 'terrain';
  const canopyView = representation === 'canopy';
  const groundOption = element('representation-select').querySelector('[value="terrain"]');
  groundOption.disabled = source.ground_reference?.available !== true;
  element('representation-select').querySelector('[value="canopy"]').disabled = source.ground_reference?.available !== true;
  text('representation-status', viewNotice || (canopyView
    ? source.ground_reference.kind === 'local-plane'
      ? 'Local ground plane. Buildings and canopy are estimates.'
      : 'Estimated buildings and canopy on reference ground.'
    : groundView
    ? source.ground_reference.kind === 'local-plane'
      ? 'Estimated buildings on a local plane, not absolute terrain.'
      : 'Estimated buildings on source-minus-AGL ground.'
    : representation === 'structured'
      ? 'Diagnostic heightfield, not bare-ground terrain.'
      : 'Original source heights at the displayed level of detail.'));
  const counts = reconstruction?.counts;
  const semanticInference = reconstruction?.semantic_provenance?.inference;
  text('segmentation-status', reconstruction
    ? semanticInference?.provider === 'joint'
      ? `Road/building/tree masks: ${reconstruction.model.id}. ` +
        (semanticInference.shared_forward ? 'Height and labels came from one shared inference pass. ' :
          'The selected trained head labels this existing scene. ') +
        'Class probabilities are estimates, not accuracy scores.'
      : `Road/building/tree masks: separate semantic model ${reconstruction.model.id}.`
    : 'Original height surface; no semantic geometry is applied.');
  text('reconstruction-summary', groundView || canopyView
    ? `${counts.meshed_buildings ?? 0} supported building meshes on the ground reference. ` +
      `${counts.hidden_unsupported_buildings ?? 0} unresolved candidates remain in the independent source prediction map. ` +
      (canopyView ? 'Tree foliage is separate; roads remain on the ground surface.' : 'Canopy is off; roads follow the ground surface.')
    : counts
    ? `${counts.meshed_buildings ?? 0} building meshes replace their terrain relief. ` +
      `${counts.unmeshed_buildings ?? counts.skipped_roofs ?? 0} unsupported regions remain in the source surface. ` +
      `${(100 * (counts.class_pixels?.road ?? 0) / (source.width * source.height)).toFixed(1)}% road coverage. ` +
      `${(100 * counts.unknown_or_low_confidence_pixels / (source.width * source.height)).toFixed(1)}% uncertain pixels left unchanged.`
    : 'Original numeric height data. No semantic shaping is applied.');
  const trees = reconstruction?.trees;
  const treesAvailable = trees?.status === 'available';
  const canopyCoverage = trees?.geometry_counts;
  text('canopy-coverage-summary', canopyView && canopyCoverage?.surface_supported_pixels !== undefined
    ? `${trees.counts.tree_pixels.toLocaleString()} source tree pixels. ` +
      `${canopyCoverage.canopy_regions ?? 'Source-bound'} canopy regions with estimated undersides; ` +
      `${canopyCoverage.supported_crown_candidates ?? canopyCoverage.estimated_crown_envelopes} supported crown candidates, not a verified tree inventory.`
    : '');
  element('layer-canopy').disabled = !treesAvailable;
  if (!treesAvailable && layer === 'canopy') setLayer('optical');
  element('tree-legend').hidden = layer !== 'canopy' || !treesAvailable;
  element('tree-legend').querySelector('.tree-possible').textContent = canopyView
    ? 'Amber: uncertain vegetation evidence only, without tree geometry.'
    : 'Amber: possible raised-vegetation canopy.';
  text('tree-summary', treesAvailable
    ? `${(100 * trees.counts.tree_pixels / (source.width * source.height)).toFixed(1)}% explicit tree-class canopy. ` +
      (semanticInference?.vegetation_semantics === 'low-vegetation'
        ? `${trees.counts.height_semantic_disagreements ?? 0} low-vegetation/height disagreements excluded. `
        : `${(100 * trees.counts.height_supported_pixels / (source.width * source.height)).toFixed(1)}% possible raised vegetation. `) +
      `${trees.counts.crown_candidates} estimated crown centres, not a tree count.`
    : trees?.reason || 'Separate tree labels are unavailable in the original surface view. Generic vegetation is not a tree mask.');
  text('tree-evidence', treesAvailable
    ? canopyView
      ? 'Connected crowns follow confident tree pixels and source top heights. Trunks and branches use supported crown candidates only; unresolved patches are not a verified tree inventory.'
      : `${trees.height_evidence} Leaf-off canopy and shadows remain difficult; these are estimates, not verified tree instances.`
    : groundView ? 'Tree relief, canopy overlays and crown markers are disabled in this view. Optical imagery may still contain photographed trees and shadows.'
    : 'The optical view remains available; trees are not guessed from image brightness or generic vegetation.');
  const panel = element('scene-stats-panel');
  panel.replaceChildren();
  for (const [label, value] of [
    ['View', canopyView ? 'Ground + buildings + separate canopy' : groundView ? 'Ground + supported building meshes' :
      representation === 'structured' ? 'Heightfield reconstruction (diagnostic)' : 'Raw diagnostic surface'],
    ['Source', source.label || 'Unavailable'],
    ['Pixels', `${source.width} × ${source.height}`],
    ['Native units', source.units === 'm' ? 'metres' : 'relative (unitless)'],
    ['Product', source.product || 'Unavailable'],
    ['Calibration', source.calibrated === true ? 'Declared by source; not an accuracy score' : 'Uncalibrated / estimate'],
    ['GSD', finite(source.gsd_m) && source.gsd_m > 0 ? `${source.gsd_m} m / pixel` : 'Unavailable'],
    ['Terrain reference', source.ground_reference?.kind === 'source-minus-agl' ? 'Aligned surface minus AGL; broad relief retained' :
      source.ground_reference?.kind === 'local-plane' ? 'Local plane only; no absolute terrain elevation' : 'Unavailable'],
    ['Model / engine', activeSceneData.engine_used || activeSceneData.elevation_stats?.height_model?.name || 'Not supplied'],
    ...(reconstruction ? [['Object segmentation', reconstruction.model.id],
      ['Surface reconstruction', reconstruction.algorithm]] : []),
    ...(treesAvailable ? [['Tree identification', trees.algorithm],
      ['Crown spacing', `${trees.parameters.minimum_spacing_px} source pixels`],
      ['Unresolved canopy regions', String(trees.counts.unresolved_components)]] : []),
    ['Georeference', activeSceneData.is_georeferenced === true ? activeSceneData.crs || 'Present; CRS unavailable' : 'Unavailable'],
  ]) addStat(panel, label, value);
  const warnings = [
    ...(viewNotice ? [viewNotice] : []),
    ...(Array.isArray(source.warnings) ? source.warnings : []),
    ...(Array.isArray(activeSceneData.warnings) ? activeSceneData.warnings : []),
    ...(Array.isArray(activeSceneData.elevation_stats?.warnings) ? activeSceneData.elevation_stats.warnings : []),
    ...(Array.isArray(trees?.warnings) ? trees.warnings : []),
  ];
  if (!source.calibrated) warnings.unshift('Heights are not surveyed truth. Model and legacy-source estimates remain estimates.');
  text('scene-warnings', [...new Set(warnings)].join(' '));
  updateLayerInfo();
}

async function handleViewportClick(event) {
  if (!ready || getIsFlying() || getIsStreetMode() || profileRun) return;
  const hit = pickTerrainPixel(event, camera, renderer.domElement);
  if (!hit) {
    if (transectSelection) text('transect-pick-status', 'Select a point inside the source image.');
    return;
  }
  if (transectSelection) {
    transectSelection.push(hit.pixel);
    transectPoints.push(hit.point.clone());
    updateTransectOverlay();
    if (transectSelection.length === 1) {
      text('transect-pick-status', `Start: pixel ${hit.pixel.x}, ${hit.pixel.y}. Select the end point.`);
    } else {
      const [start, end] = transectSelection;
      transectSelection = null;
      element('three-canvas').style.cursor = '';
      text('btn-sample-transect', 'Draw cross-section');
      text('transect-pick-status', `Source profile: (${start.x}, ${start.y}) to (${end.x}, ${end.y}).`);
      void requestTransect(start, end);
    }
    invalidate();
    return;
  }
  const generation = loadGeneration;
  inspectAbort?.abort();
  inspectAbort = new AbortController();
  const abort = inspectAbort;
  hideInspectorBadge();
  element('header-inspection').hidden = false;
  element('inspection-hint').hidden = true;
  for (const id of ['hud-coord', 'hud-elev', 'hud-agl']) text(id, 'Loading…');
  try {
    const result = await inspectPoint(activeSceneData.id, hit.pixel.x, hit.pixel.y, { signal: abort.signal });
    if (generation !== loadGeneration || abort.signal.aborted) return;
    showInspectorBadge(result, { source: { ...source, ...result.source }, hit });
    const values = describeInspection(result, source);
    text('hud-coord', values.coordinates);
    text('hud-elev', values.height);
    text('hud-agl', values.agl);
  } catch (error) {
    if (generation !== loadGeneration || abort.signal.aborted) return;
    showInspectorError(error);
    for (const id of ['hud-coord', 'hud-elev', 'hud-agl']) text(id, 'Unavailable');
    logError('inspect', error);
  }
}

function updateNavigationModeUI(street) {
  const flying = getIsFlying();
  for (const [id, active] of [['btn-mode-orbit', !street && !flying], ['btn-mode-street', street], ['btn-drone-flight', flying]]) {
    element(id)?.classList.toggle('active', active);
    element(id)?.setAttribute('aria-pressed', String(active));
  }
  if (element('street-hud')) element('street-hud').style.display = street ? 'block' : 'none';
  invalidate();
}

function updateFlightUI(flying) {
  text('btn-drone-flight', flying ? 'Stop flight' : 'Fly');
  element('btn-drone-flight')?.classList.toggle('flight-active', flying);
  updateNavigationModeUI(getIsStreetMode());
}

function setupUIEvents() {
  element('representation-select').value = representation;
  on(element('representation-select'), 'change', (event) => {
    representation = event.target.value;
    void loadScene(requestedSceneId).catch(() => {});
  });
  element('quality-select').value = quality;
  element('building-height-slider').value = buildingHeightFactor;
  text('building-height-val', `${buildingHeightFactor.toFixed(1)}x`);
  element('footprints-toggle').checked = footprints;
  on(element('quality-select'), 'change', (event) => setQuality(event.target.value));
  element('continuous-render').checked = continuous;
  on(element('continuous-render'), 'change', (event) => {
    continuous = event.target.checked;
    invalidate();
  });
  on(element('footprints-toggle'), 'change', (event) => {
    footprints = event.target.checked;
    setFootprintsVisible(footprints);
    invalidate();
  });
  on(element('shadows-toggle'), 'change', (event) => {
    shadows = event.target.checked;
    setTerrainShadows(shadows);
    invalidate();
  });
  on(element('ground-imagery-toggle'), 'change', (event) => {
    muteCanopyGround = event.target.checked;
    setCanopyGroundMuted(muteCanopyGround);
  });
  on(element('relief-slider'), 'input', (event) => {
    relief = Number(event.target.value);
    text('relief-val', `${relief.toFixed(1)}x`);
    setDisplacementMultiplier(relief);
    invalidate();
  });
  on(element('building-height-slider'), 'input', (event) => {
    buildingHeightFactor = Number(event.target.value);
    text('building-height-val', `${buildingHeightFactor.toFixed(1)}x`);
    setBuildingDisplay(buildingHeightFactor, crispBuildings);
    updateLayerInfo();
    updateSceneAddress();
    invalidate();
  });
  on(element('building-crisp-toggle'), 'change', (event) => {
    crispBuildings = event.target.checked;
    setBuildingDisplay(buildingHeightFactor, crispBuildings);
    invalidate();
  });
  on(element('btn-mode-orbit'), 'click', () => { stopNavigation(); invalidate(); });
  on(element('btn-mode-street'), 'click', () => {
    if (!ready || profileRun || layer === 'prediction') return;
    if (getIsFlying()) toggleFlight(camera, controls, updateFlightUI);
    enableStreetMode();
    workspacePanel.closeOverlay();
    invalidate();
  });
  on(element('btn-drone-flight'), 'click', () => {
    if (!ready || profileRun || layer === 'prediction') return;
    if (getIsStreetMode()) disableStreetMode();
    toggleFlight(camera, controls, updateFlightUI);
    workspacePanel.closeOverlay();
  });
  on(element('btn-reset-cam'), 'click', () => { cancelProfile('View reset'); resetCamera(); });
  const btnCinematicTour = element('btn-cinematic-tour');
  if (btnCinematicTour) on(btnCinematicTour, 'click', startCinematicTour);
  on(element('btn-focus-building'), 'click', focusBuilding);
  on(element('btn-focus-tree'), 'click', focusTree);
  on(element('btn-close-drawer'), 'click', () => {
    closeTransectDrawer();
    clearTransectSelection();
  });
  on(element('btn-sample-transect'), 'click', sampleTransect);
  on(element('btn-export-source'), 'click', downloadSourceRaster);
  const btnExportMesh = element('btn-export-mesh');
  if (btnExportMesh) on(btnExportMesh, 'click', downloadMesh);
  on(element('btn-reset-default-scene'), 'click', () => void loadScene('dc-03-26').catch(() => {}));
  on(element('btn-retry-scene'), 'click', () => void loadScene(requestedSceneId).catch(() => {}));
  on(element('btn-view-source'), 'click', () => {
    representation = 'surface';
    element('representation-select').value = representation;
    setLayer('prediction');
    void loadScene(requestedSceneId).catch(() => {});
  });
  on(element('btn-profile'), 'click', () => {
    void profile().catch((error) => text('profile-result', error.message));
  });
  on(element('btn-export-telemetry'), 'click', exportTelemetry);
  setupBenchmarkModal();
  setupUploadZone();
  setupGCPCalibration();
  on(element('saved-scene-select'), 'change', (event) => {
    if (event.target.value) void loadScene(event.target.value).catch(() => {});
  });
  void refreshSceneCatalogue();
}

async function refreshSceneCatalogue() {
  catalogueAbort?.abort();
  catalogueAbort = new AbortController();
  const { signal } = catalogueAbort;
  try {
    const scenes = await fetchScenes({ signal });
    if (signal.aborted) return;
    const select = element('saved-scene-select');
    select.replaceChildren(new Option('Choose a saved scene', ''));
    for (const item of scenes) {
      const label = [item.name, item.model_run, item.gsd_m ? `${item.gsd_m} m/px` : 'scale unknown'].filter(Boolean).join(' / ');
      select.add(new Option(label, item.id));
    }
    select.value = requestedSceneId;
    text('scene-catalog-status', `${scenes.length} saved scenes. Loading one does not replace its original height predictions.`);
  } catch (error) {
    if (error.name === 'AbortError') return;
    text('scene-catalog-status', `Saved scenes unavailable: ${error.message}`);
    logError('scene-catalogue', error);
  }
}

async function downloadSourceRaster() {
  if (!ready || !activeSceneData || exportAbort) return;
  exportAbort = new AbortController();
  const abort = exportAbort, id = activeSceneData.id;
  updateGeometryControls();
  text('export-source-status', 'Preparing original raster download...');
  try {
    const blob = await fetchSourceRaster(id, { signal: abort.signal });
    if (abort.signal.aborted) return;
    const url = URL.createObjectURL(blob), anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${id}_source${blob.type.includes('tiff') ? '.tif' : '.bin'}`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    text('export-source-status', 'Original source raster downloaded. Display changes are not included.');
  } catch (error) {
    if (error.name === 'AbortError') return;
    text('export-source-status', `Download failed: ${error.message}`);
    logError('source-export', error);
  } finally {
    if (exportAbort === abort) exportAbort = null;
    updateGeometryControls();
  }
}

async function downloadMesh() {
  if (!ready || !activeSceneData || meshExportAbort) return;
  meshExportAbort = new AbortController();
  const abort = meshExportAbort, id = activeSceneData.id;
  updateGeometryControls();
  text('export-mesh-status', 'Generating 3D binary glTF (.glb)...');
  try {
    const blob = await fetchSceneMesh(id, 'glb', { signal: abort.signal });
    if (abort.signal.aborted) return;
    const url = URL.createObjectURL(blob), anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${id}_mesh.glb`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    text('export-mesh-status', '3D glTF (.glb) exported successfully.');
  } catch (error) {
    if (error.name === 'AbortError') return;
    text('export-mesh-status', `Export failed: ${error.message}`);
    logError('mesh-export', error);
  } finally {
    if (meshExportAbort === abort) meshExportAbort = null;
    updateGeometryControls();
  }
}

function clearTransectSelection() {
  transectSelection = null;
  transectPoints = [];
  element('transect-overlay').setAttribute('hidden', '');
  element('transect-pick-status').hidden = true;
  element('three-canvas').style.cursor = '';
  text('btn-sample-transect', 'Draw cross-section');
}

function updateTransectOverlay() {
  const overlay = element('transect-overlay');
  const hidden = layer !== 'prediction' || !transectPoints.length;
  overlay.toggleAttribute('hidden', hidden);
  if (hidden) return;
  const width = renderer.domElement.clientWidth, height = renderer.domElement.clientHeight;
  const points = transectPoints.map((point) => {
    const projected = point.clone().project(camera);
    return [(projected.x + 1) * width / 2, (1 - projected.y) * height / 2];
  });
  overlay.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const [start, end = start] = points;
  for (const [id, point] of [['transect-start-marker', start], ['transect-end-marker', end]]) {
    element(id).setAttribute('cx', point[0]);
    element(id).setAttribute('cy', point[1]);
  }
  element('transect-end-marker').toggleAttribute('hidden', points.length < 2);
  const line = element('transect-selection-line');
  for (const [key, value] of [['x1', start[0]], ['y1', start[1]], ['x2', end[0]], ['y2', end[1]]]) {
    line.setAttribute(key, value);
  }
}

function sampleTransect() {
  if (!ready || profileRun) return;
  if (transectSelection) {
    clearTransectSelection();
    return;
  }
  if (!getTerrainState().manifest.prediction) {
    showError(new Error('The original source map is unavailable for selecting a cross-section.'));
    return;
  }
  transectAbort?.abort();
  clearTransectSelection();
  hideInspectorBadge();
  workspacePanel.closeOverlay();
  setLayer('prediction');
  transectSelection = [];
  text('btn-sample-transect', 'Cancel cross-section');
  text('transect-pick-status', 'Select the start and end pixels on the source map. Draw cross-section again to cancel.');
  element('transect-pick-status').hidden = false;
  element('three-canvas').style.cursor = 'crosshair';
}

async function requestTransect(start, end) {
  const generation = loadGeneration;
  transectAbort?.abort();
  transectAbort = new AbortController();
  const abort = transectAbort;
  const button = element('btn-sample-transect');
  button.disabled = true;
  try {
    const result = await fetchTransect(activeSceneData.id, start, end, 120, { signal: abort.signal });
    if (generation !== loadGeneration || abort.signal.aborted) return;
    renderElevationProfile({ ...result, source: { ...source, ...result.source }, scene_name: activeSceneData.name || activeSceneData.id });
  } catch (error) {
    if (generation !== loadGeneration || abort.signal.aborted) return;
    showError(error, 'Cross-section unavailable: ');
    logError('transect', error);
  } finally {
    button.disabled = false;
  }
}

function setupBenchmarkModal() {
  const modal = element('benchmarkModal');
  let reports = [];
  const showReport = () => {
    const report = reports.find((item) => item.id === element('benchmark-run').value);
    const body = element('benchmark-tbody');
    body.replaceChildren();
    if (!report) {
      text('benchmark-note', 'No recorded height evaluation is available.');
      return;
    }
    for (const entry of report.stratified_results || []) {
      const row = document.createElement('tr');
      for (const value of [
        entry.landscape_type,
        finite(entry.within_3m) ? `${(entry.within_3m * 100).toFixed(1)}%` : 'Unavailable',
        finite(entry.rmse_m) ? `${entry.rmse_m.toFixed(3)} m` : 'Unavailable',
        finite(entry.mae_m) ? `${entry.mae_m.toFixed(3)} m` : 'Unavailable',
        finite(entry.pearson_r) ? entry.pearson_r.toFixed(3) : 'Unavailable',
      ]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      body.append(row);
    }
    const sourceHash = source?.provenance?.model?.checkpoint_sha256;
    const configHash = source?.provenance?.model?.model_config_sha256;
    text('benchmark-note', [
      `${report.run}, ${report.tiles ?? 'unrecorded'} ${report.split} tiles. Metric AGL, not absolute DSM.`,
      report.checkpoint_sha256 ? `Checkpoint ${report.checkpoint_sha256.slice(0, 12)}.` : 'Checkpoint hash not recorded.',
      report.dataset_fingerprint ? `Selection ${report.dataset_fingerprint.slice(0, 12)}.` : 'Selection hash not recorded.',
      sourceHash && report.checkpoint_sha256 && sourceHash !== report.checkpoint_sha256
        ? 'This checkpoint differs from the active scene source.' : '',
      configHash && report.model_config_sha256 && configHash !== report.model_config_sha256
        ? 'This architecture configuration differs from the active scene source.' : '',
      report.note,
      'Compare only matching reference selections and protocols. These are not per-scene accuracy scores.',
    ].filter(Boolean).join(' '));
  };
  on(element('benchmark-run'), 'change', showReport);
  const closeModal = () => {
    benchmarkAbort?.abort();
    modal.classList.remove('open');
    modal.close();
    modal.hidden = true;
    if (element('workspace-panel').hidden) element('btn-toggle-panel').focus();
    else element('btn-open-benchmarks').focus();
  };
  on(element('btn-open-benchmarks'), 'click', async () => {
    stopNavigation();
    workspacePanel.closeOverlay({ restoreFocus: false });
    benchmarkAbort?.abort();
    benchmarkAbort = new AbortController();
    const abort = benchmarkAbort;
    modal.hidden = false;
    modal.showModal();
    modal.classList.add('open');
    element('btn-close-modal').focus();
    element('benchmark-tbody').replaceChildren();
    element('benchmark-run').replaceChildren(new Option('Loading reports', ''));
    text('benchmark-note', 'Loading recorded validation results…');
    try {
      const data = await fetchBenchmarks({ signal: abort.signal });
      if (!Array.isArray(data.runs)) throw new Error('The server did not return identified model reports.');
      reports = data.runs;
      const select = element('benchmark-run');
      select.replaceChildren();
      for (const report of reports) {
        select.add(new Option(`${report.run} / ${report.tiles ?? '?'} ${report.split} tiles`, report.id));
      }
      const model = source?.provenance?.model;
      const matching = reports.find((report) => model?.checkpoint_sha256 && report.checkpoint_sha256 === model.checkpoint_sha256)
        ?? reports.find((report) => report.run === model?.run) ?? reports[0];
      if (matching) select.value = matching.id;
      showReport();
    } catch (error) {
      if (error.name === 'AbortError') return;
      text('benchmark-note', `Validation results unavailable: ${error.message}`);
      logError('benchmarks', error);
    }
  });
  const updateAccuracyCard = (sm) => {
    if (!sm) return;
    if (element('metric-rmse') && finite(sm.overall_rmse_m)) text('metric-rmse', `${sm.overall_rmse_m.toFixed(2)} m`);
    if (element('metric-mae') && finite(sm.overall_mae_m)) text('metric-mae', `${sm.overall_mae_m.toFixed(2)} m`);
    if (element('metric-pearson') && finite(sm.overall_pearson_r)) text('metric-pearson', sm.overall_pearson_r.toFixed(3));
    if (element('metric-within3m') && finite(sm.within_3m)) text('metric-within3m', `${(sm.within_3m * 100).toFixed(1)}%`);
    if (element('accuracy-run-badge') && sm.run) text('accuracy-run-badge', sm.run);
  };
  void fetchBenchmarks().then((data) => updateAccuracyCard(data?.summary_metrics)).catch(() => {});

  on(element('btn-close-modal'), 'click', closeModal);
  on(modal, 'click', (event) => { if (event.target === modal) closeModal(); });
  on(modal, 'cancel', (event) => { event.preventDefault(); closeModal(); });
  on(modal, 'keydown', (event) => {
    event.stopPropagation();
    if (event.key === 'Escape') {
      event.preventDefault();
      closeModal();
    }
  });
}

function setupGCPCalibration() {
  const fileInput = element('gcp-file-input');
  const uploadBtn = element('btn-upload-gcp');
  if (!uploadBtn || !fileInput) return;

  on(uploadBtn, 'click', () => fileInput.click());
  on(fileInput, 'change', async () => {
    const file = fileInput.files?.[0];
    if (!file || !activeSceneData) return;
    text('gcp-status', `Calibrating with ${file.name}...`);
    uploadBtn.disabled = true;
    try {
      const res = await calibrateGCP(activeSceneData.id, file);
      text('gcp-status', `Calibration completed (${res.gcp_count} points).`);
      const card = element('gcp-results-card');
      if (card) card.style.display = 'block';
      text('gcp-fit-scale', res.fitted_scale);
      text('gcp-fit-offset', res.fitted_offset_m);
      text('gcp-fit-rmse', res.residual_rmse_m);
      text('gcp-fit-count', res.gcp_count);
    } catch (err) {
      text('gcp-status', `Calibration failed: ${err.message}`);
      logError('gcp-calibration', err);
    } finally {
      uploadBtn.disabled = false;
      fileInput.value = '';
    }
  });
}

function setupUploadZone() {
  const dropzone = element('upload-dropzone');
  const opticalInput = element('file-input');
  const heightInput = element('height-file-input');
  let opticalFile = null;
  let heightFile = null;
  const selectOptical = (file) => {
    opticalFile = file || null;
    text('upload-filename', opticalFile?.name || 'No optical file selected');
    setUploadStatus('Ready to estimate heights. Add an aligned height file only if you already have one.');
  };
  on(dropzone, 'click', () => opticalInput.click());
  on(dropzone, 'keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      opticalInput.click();
    }
  });
  on(opticalInput, 'change', () => selectOptical(opticalInput.files[0]));
  on(heightInput, 'change', () => {
    heightFile = heightInput.files[0] || null;
    element('height-options').hidden = !heightFile;
    if (heightFile) element('height-input-details').open = true;
  });
  on(dropzone, 'dragover', (event) => { event.preventDefault(); dropzone.classList.add('drag-over'); });
  on(dropzone, 'dragleave', () => dropzone.classList.remove('drag-over'));
  on(dropzone, 'drop', (event) => {
    event.preventDefault();
    dropzone.classList.remove('drag-over');
    if (event.dataTransfer.files.length !== 1) {
      setUploadStatus('Choose optical and height rasters in their separate labelled fields; file roles are never guessed.', true);
      return;
    }
    selectOptical(event.dataTransfer.files[0]);
  });
  on(element('height-encoding'), 'change', () => {
    const encoding = element('height-encoding').value;
    element('height-range-options').hidden = encoding !== 'png16-normalized';
    element('height-units-field').hidden = !['png16-normalized', 'float32'].includes(encoding);
  });
  on(element('btn-clear-height'), 'click', () => {
    heightInput.value = '';
    heightFile = null;
    element('height-options').hidden = true;
  });
  on(element('upload-form'), 'submit', async (event) => {
    event.preventDefault();
    if (!opticalFile) { setUploadStatus('Choose the optical image first.', true); return; }
    const encoding = element('height-encoding').value;
    if (heightFile && !encoding) { setUploadStatus('Choose the exact height encoding; it is not inferred from the file.', true); return; }
    const options = { heightFile };
    const gsd = element('height-gsd').value.trim();
    if (gsd) {
      options.gsdM = Number(gsd);
      if (!finite(options.gsdM) || options.gsdM <= 0 || options.gsdM > 100000) {
        setUploadStatus('Known GSD must be positive and at most 100000 m/pixel. Leave it blank if unknown.', true);
        return;
      }
    }
    if (heightFile) {
      const transforms = {
        'png16-metres': { heightUnits: 'm', heightScale: 65535, heightOffset: 0 },
        'png16-centimetres': { heightUnits: 'm', heightScale: 655.35, heightOffset: 0 },
        'png16-relative': { heightUnits: 'relative', heightScale: 65535, heightOffset: 0 },
      };
      options.heightEncoding = encoding === 'float32' ? 'float32' : 'png16-normalized';
      if (transforms[encoding]) Object.assign(options, transforms[encoding]);
      else {
        options.heightUnits = element('height-units').value;
        if (!['m', 'relative'].includes(options.heightUnits)) {
          setUploadStatus('Declare the native output units explicitly: metres or relative.', true);
          return;
        }
      }
      options.heightProduct = element('height-product').value;
      if (options.heightUnits === 'relative' && options.heightProduct === 'DSM') {
        setUploadStatus('Absolute DSM requires declared metre units; use rDSM for relative heights.', true);
        return;
      }
    }
    if (heightFile && encoding === 'png16-normalized') {
      const minimum = element('height-min').value;
      const maximum = element('height-max').value;
      if (!minimum.trim() || !maximum.trim() || !finite(Number(minimum)) || !finite(Number(maximum)) ||
          !finite(Number(maximum) - Number(minimum)) || Number(maximum) < Number(minimum)) {
        setUploadStatus('Provide a finite native range for normalized uint16 (maximum must be at least minimum; equal values declare a flat raster).', true);
        return;
      }
      options.heightScale = Number(maximum) - Number(minimum);
      options.heightOffset = Number(minimum);
    }
    uploadAbort?.abort();
    uploadAbort = new AbortController();
    const abort = uploadAbort;
    const button = element('btn-upload');
    button.disabled = true;
    setUploadStatus(heightFile ? 'Uploading aligned rasters and preparing streamed terrain…' : 'Uploading optical image and running the configured height model…');
    try {
      const result = await uploadTile(opticalFile, { ...options, signal: abort.signal });
      if (abort.signal.aborted) return;
      const id = result.id || result.scene_id;
      if (!id) throw new Error('Upload response did not include a scene ID.');
      await loadScene(id, { preserveUpload: true });
      if (!abort.signal.aborted) {
        setUploadStatus('Source loaded.');
        void refreshSceneCatalogue();
        workspacePanel.select('view');
        workspacePanel.closeOverlay();
      }
    } catch (error) {
      if (abort.signal.aborted) return;
      setUploadStatus(`Upload failed: ${error.message}`, true);
      logError('upload', error);
    } finally {
      if (uploadAbort === abort) button.disabled = false;
    }
  });
}

function setUploadStatus(message, failed = false) {
  text('upload-status-msg', message);
  element('upload-status-msg')?.classList.toggle('error-text', failed);
}

function invalidate() {
  dirty = true;
  if (ready && !disposed && !fatalError && !document.hidden) activity = 'active';
  if (!initialized || disposed || fatalError || document.hidden || rendering || raf) return;
  raf = requestAnimationFrame(renderLoop);
}

function renderLoop(time) {
  raf = 0;
  if (disposed || fatalError || document.hidden) return;
  rendering = true;
  const renderGapMs = lastFrameAt === null ? null : time - lastFrameAt;
  const frameIntervalMs = frameChain ? renderGapMs : null;
  const simulationDelta = frameChain && renderGapMs !== null ? Math.min(renderGapMs / 1000, 0.05) : 1 / 60;
  let controlsChanged = false;
  try {
    let changed = false;
    if (profileRun && !profileRun.finishing) {
      updateProfileCamera();
      changed = true;
    } else if (cinematicTourActive) {
      changed = updateCinematicTour(simulationDelta);
    } else if (getIsStreetMode()) {
      changed = updateStreetNavigator(simulationDelta);
    } else if (getIsFlying()) {
      changed = updateFlightLoop(camera, simulationDelta);
    } else {
      controlsChanged = controls.update();
    }
    camera.updateMatrixWorld();
    updateTransectOverlay();
    const terrainChanged = updateTerrain(camera, renderer.domElement.clientHeight);
    const shouldRender = dirty || changed || controlsChanged || terrainChanged || (continuous && ready);
    dirty = false;
    if (shouldRender) {
      renderer.info.reset();
      const submitStart = performance.now();
      renderer.render(scene, camera);
      const submitEnd = performance.now();
      // Read before any await or later frame reset. render.calls is cumulative,
      // whereas r185 render.drawCalls counts this frame's actual draws.
      const info = renderer.info.render;
      const frame = {
        at: time, frameIntervalMs, renderGapMs,
        cpuSubmitMs: submitEnd - submitStart,
        drawCalls: info.drawCalls, triangles: info.triangles,
        lines: info.lines, points: info.points, renderCalls: info.calls, gpuFrame: renderer.info.frame,
      };
      metrics.recordFrame(frame);
      lastFrameAt = time;
      if (sceneStatus === 'ready' && getTerrainState().ready) {
        ready = true;
        setLoader(false);
      }
      if (profileRun && !profileRun.finishing) advanceProfile(frame);
    }
  } catch (error) {
    handleRenderError(error);
  } finally {
    rendering = false;
  }
  if (fatalError) return;
  const keepRendering = controlsChanged || getStreetNeedsFrame() || getFlightNeedsFrame() ||
    (continuous && ready) || (profileRun && !profileRun.finishing) || dirty;
  frameChain = Boolean(keepRendering);
  activity = document.hidden ? 'paused' : sceneStatus === 'error' ? 'error' :
    sceneStatus !== 'ready' ? 'loading' : keepRendering ? 'active' : 'idle';
  if (keepRendering) invalidate();
}

function updateDiagnostics() {
  if (!renderer || !initialized) return;
  const stats = getStats();
  const fps = stats.fps === null ? activity === 'idle' ? 'Idle' : activity === 'paused' ? 'Paused' : '—' : stats.fps.toFixed(1);
  text('hud-fps', fps);
  text('render-status', fatalError ? 'Rendering stopped' : activity === 'idle' ? 'Idle · demand rendering' : activity === 'paused' ? 'Paused · background tab' : `${activity} · ${backendInfo.api}`);
  text('frame-time', stats.frameIntervalMs.mean === null ? '—' : `${stats.frameIntervalMs.mean.toFixed(2)} ms (p95 ${stats.frameIntervalMs.p95.toFixed(2)})`);
  text('cpu-time', stats.cpuSubmitMs.mean === null ? '—' : `${stats.cpuSubmitMs.mean.toFixed(2)} ms`);
  text('gpu-time', stats.gpuMs.mean === null ? 'Unavailable / no recent sample' : `${stats.gpuMs.mean.toFixed(2)} ms · ${stats.gpuMs.samples} samples`);
  text('draw-count', `${stats.drawCalls} draws · ${Math.round(stats.triangles).toLocaleString()} triangles`);
  text('tile-status', `${stats.visibleTiles || 0} visible / ${stats.residentTiles || 0} resident · LOD ${stats.minLevel ?? '—'}–${stats.maxLevel ?? '—'}`);
  text('building-status', `${stats.meshedBuildings || 0} visible mesh buildings · ${stats.buildingMeshParts || 0} roof/wall batches · ${(stats.buildingTriangles || 0).toLocaleString()} object triangles`);
  updateGeometryControls(stats);
  text('stream-status', `${stats.activeRequests || 0} active / ${stats.pendingRequests || 0} queued · ${((stats.bytesDownloaded || 0) / 1048576).toFixed(2)} MiB received`);
  text('memory-status', `${((stats.residentBytes || 0) / 1048576).toFixed(1)} / ${((stats.cacheBudgetBytes || 0) / 1048576).toFixed(0)} MiB tile budget`);
  text('allocation-status', `${(stats.rendererAllocatedBytes / 1048576).toFixed(1)} MiB renderer-tracked allocation estimate`);
  const objectNotice = element('object-budget-notice');
  if (objectNotice) {
    const deferred = stats.deferredObjectTiles ?? 0;
    objectNotice.hidden = deferred <= 0;
    const budget = finite(stats.objectBudgetBytes) ? ` · ${(stats.objectBudgetBytes / 1048576).toFixed(1)} MiB object budget` : '';
    objectNotice.textContent = deferred > 0
      ? `Object detail limited by memory budget · ${deferred} tile${deferred === 1 ? '' : 's'} deferred${budget}. Terrain remains available.`
      : '';
  }
  const speed = getStreetTelemetry().speedWorldUnits;
  text('street-speed', (speed || 0).toFixed(1));
}

function getStats() {
  const stream = getTerrainStats();
  const status = document.hidden ? 'paused' : activity;
  return {
    ...metrics.snapshot({ activity: status }),
    ...stream,
    statisticsWindowMs: 2500,
    backend, backendInfo, quality, layer, relief, buildingHeightFactor, crispBuildings, footprints, shadows, representation,
    dpr: pixelRatio,
    canvasWidth: renderer?.domElement.width ?? 0,
    canvasHeight: renderer?.domElement.height ?? 0,
    rendererAllocatedBytes: renderer?.info.memory.total ?? 0,
    allocationNote: 'Tracked allocations, not total VRAM; tile and renderer estimates overlap.',
    timestampQueries: timestampSampler?.supported ?? false,
    stream,
  };
}

function getTelemetrySample() {
  const stats = getStats();
  return {
    sceneId: activeSceneData?.id ?? null,
    sceneStatus,
    backend,
    quality,
    layer,
    canvas: { width: stats.canvasWidth, height: stats.canvasHeight, dpr: pixelRatio },
    activity: stats.activity,
    frames: stats.renderedFrames,
    fps: stats.fps,
    frameIntervalMs: stats.frameIntervalMs,
    statisticsWindowMs: stats.statisticsWindowMs,
    cpuSubmitMs: stats.cpuSubmitMs,
    gpuMs: stats.gpuMs,
    gpuSampleFrame: stats.gpuSampleFrame,
    gpuSamplesTotal: stats.gpuSamplesTotal,
    drawCalls: stats.drawCalls,
    triangles: stats.triangles,
    rendererAllocatedBytes: stats.rendererAllocatedBytes,
    stream: stats.stream,
    error: diagnosticError,
  };
}

function onVisibilityChange() {
  if (document.hidden) {
    cancelAnimationFrame(raf);
    raf = 0;
    frameChain = false;
    activity = 'paused';
    cancelProfile('Profile cancelled because the tab became hidden');
  } else {
    frameChain = false;
    invalidate();
  }
  updateDiagnostics();
}

function profile({ frames = 120, warmupFrames = 30 } = {}) {
  if (!ready || fatalError) return Promise.reject(new Error('Load a scene before profiling.'));
  if (profileRun) return Promise.reject(new Error('An orbit profile is already running.'));
  if (layer === 'prediction') return Promise.reject(new Error('Switch to a 3D geometry layer before running an orbit profile.'));
  if (document.hidden) return Promise.reject(new Error('Keep this tab visible while profiling.'));
  if (!Number.isInteger(frames) || frames < 8 || frames > 600 ||
      !Number.isInteger(warmupFrames) || warmupFrames < 0 || warmupFrames > 120) {
    return Promise.reject(new Error('Use 8–600 measured frames and 0–120 warmup frames.'));
  }
  stopNavigation();
  const bounds = getTerrainBounds();
  const saved = {
    position: camera.position.clone(), quaternion: camera.quaternion.clone(), target: controls.target.clone(),
    enabled: controls.enabled, damping: controls.enableDamping,
  };
  controls.enabled = false;
  controls.enableDamping = false;
  frameChain = false;
  for (const control of document.querySelectorAll('[data-profile-freeze]')) control.disabled = true;
  text('profile-result', 'Running deterministic orbit; quality and DPR frozen…');
  return new Promise((resolve, reject) => {
    profileRun = {
      frames, warmupFrames, index: 0, bounds, saved, resolve, reject,
      metrics: new FrameMetrics(600), measuredGpuFrames: new Set(), startedAt: performance.now(), measuring: false,
      streamStart: getTerrainStats(),
      sceneId: activeSceneData.id, revision: getTerrainState().manifest?.revision,
      sourceSize: { width: source.width, height: source.height }, finishing: false,
      configuration: { backend, adapter: backendInfo.adapter, quality, dpr: pixelRatio, layer, relief, footprints, shadows, representation,
        canvasWidth: renderer.domElement.width, canvasHeight: renderer.domElement.height },
    };
    invalidate();
  });
}

function updateProfileCamera() {
  const run = profileRun;
  run.measuring = run.index >= run.warmupFrames;
  if (run.index === run.warmupFrames) run.measureStartedAt = performance.now();
  const step = run.measuring ? run.index - run.warmupFrames : 0;
  const angle = (step / run.frames) * Math.PI * 2;
  const span = Math.max(run.bounds.width, run.bounds.depth);
  controls.target.set(0, (run.bounds.minY + run.bounds.maxY) / 2, 0);
  camera.position.set(Math.cos(angle) * span * 0.75, run.bounds.maxY + span * 0.65, Math.sin(angle) * span * 0.75);
  camera.lookAt(controls.target);
}

function advanceProfile(frame) {
  const run = profileRun;
  if (run.measuring) {
    run.metrics.recordFrame(frame);
    run.measuredGpuFrames.add(frame.gpuFrame);
  }
  run.index++;
  if (run.index < run.frames + run.warmupFrames) return;
  run.finishing = true;
  void finishProfile(run);
}

async function finishProfile(run) {
  await timestampSampler?.drain();
  await timestampSampler?.drain();
  if (profileRun !== run) return;
  const result = {
    name: 'deterministic-orbit-v1',
    sceneId: run.sceneId,
    revision: run.revision,
    sourceSize: run.sourceSize,
    configuration: run.configuration,
    warmupFrames: run.warmupFrames,
    measuredFrames: run.metrics.renderedFrames,
    elapsedMs: performance.now() - run.measureStartedAt,
    metrics: run.metrics.snapshot({ windowMs: Infinity, activity: 'active' }),
    streamStart: run.streamStart,
    streamEnd: getTerrainStats(),
    note: 'Display-paced orbit, not maximum GPU throughput. GPU samples are periodic. Streaming may refine during the run.',
  };
  restoreProfile(run);
  telemetry?.record('benchmark', result);
  const fps = result.metrics.fps;
  text('profile-result', `${result.measuredFrames} measured frames · ${fps === null ? 'FPS unavailable' : `${fps.toFixed(1)} display-paced FPS`} · export diagnostics for full results.`);
  run.resolve(result);
}

function restoreProfile(run) {
  camera.position.copy(run.saved.position);
  camera.quaternion.copy(run.saved.quaternion);
  controls.target.copy(run.saved.target);
  controls.enabled = run.saved.enabled;
  controls.enableDamping = run.saved.damping;
  profileRun = null;
  for (const control of document.querySelectorAll('[data-profile-freeze]')) control.disabled = false;
  controls.update();
  frameChain = false;
  invalidate();
}

function cancelProfile(reason) {
  if (!profileRun) return;
  const run = profileRun;
  restoreProfile(run);
  text('profile-result', reason);
  telemetry?.record('event', { event: 'profile-cancelled', reason });
  run.reject(new Error(reason));
}

function exportTelemetry() {
  if (!telemetry) return;
  const blob = new Blob([telemetry.exportJSON()], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `depthwizard-render-${telemetry.sessionId}.json`;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function disposeApp() {
  if (disposed) return;
  disposed = true;
  stopNavigation();
  cancelProfile('Renderer disposed');
  uiEvents.abort();
  ready = false;
  cancelAnimationFrame(raf);
  clearInterval(diagnosticTimer);
  telemetry?.stop();
  sceneAbort?.abort();
  inspectAbort?.abort();
  transectAbort?.abort();
  uploadAbort?.abort();
  catalogueAbort?.abort();
  exportAbort?.abort();
  meshExportAbort?.abort();
  benchmarkAbort?.abort();
  resizeObserver?.disconnect();
  workspacePanel?.dispose();
  disposeStreetNavigator();
  closeTransectDrawer();
  controls?.removeEventListener('change', invalidate);
  controls?.dispose();
  disposeTerrain();
  terrainInitialized = false;
  renderer?.dispose();
}

window.__depthwizard = {
  get ready() { return ready; },
  get error() { return appError; },
  get renderer() { return renderer; },
  get scene() { return scene; },
  get camera() { return camera; },
  get controls() { return controls; },
  get backend() { return backend; },
  get telemetry() { return telemetry; },
  invalidate,
  getStats,
  getState: () => ({
    ...activeSceneData, sceneData: activeSceneData, source, sceneStatus,
    ...getTerrainState(), terrain: getTerrainState(), ready, error: appError,
  }),
  loadScene,
  setQuality,
  setLayer: (mode) => {
    if (profileRun) throw new Error('Layer is frozen during the orbit profile.');
    if (!setLayer) throw new Error('Renderer is not initialized.');
    setLayer(mode);
  },
  profile,
  focusBuilding,
  getBuildingBounds,
  focusTree,
  getCrownCandidates,
  getTerrainHeight,
  pickTerrainRay,
  startCinematicTour,
  stopCinematicTour,
};

function start() {
  workspacePanel = setupWorkspacePanel({ onOpen: stopNavigation });
  on(window, 'pagehide', disposeApp, { once: true });
  void init().catch((error) => {
    if (!initialized) handleRenderError(error);
    else if (!appError) showError(error);
    setLoader(false);
  });
}
if (document.readyState === 'loading') on(window, 'DOMContentLoaded', start, { once: true });
else start();

if (import.meta.hot) import.meta.hot.dispose(disposeApp);
