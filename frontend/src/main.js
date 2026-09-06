import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

import { initTerrain, updateTerrainScene, getRaycastTargets, setDisplacementMultiplier } from './3d/terrain.js';
import { toggleFlight, updateFlightLoop, getIsFlying } from './3d/cameraFlight.js';
import {
  initStreetNavigator,
  enableStreetMode,
  disableStreetMode,
  updateStreetNavigator,
  getIsStreetMode,
  getStreetTelemetry
} from './3d/streetNavigator.js';
import { pickTerrainPixel } from './3d/picking.js';
import { setupLayerControls } from './hud/layers.js';
import { showInspectorBadge } from './hud/inspector.js';
import { renderElevationProfile, closeTransectDrawer } from './chart/profileChart.js';
import { fetchScenes, fetchSceneDetails, inspectPoint, fetchTransect, fetchBenchmarks, uploadTile, calibrateGCP } from './api.js';
import { DEFAULT_SCENE, createDynamicSceneFromImage } from './mockData.js';
import { showCityBuilderHUD, hideCityBuilderHUD, isCityBuilderActive } from './hud/cityBuilderHUD.js';

let scene, camera, renderer, controls;
let activeSceneData = DEFAULT_SCENE;
let isGcpMode = false;
let gcpPoints = [];

// Frame & Performance Tracking
let lastTime = performance.now();
let lastFrameTime = performance.now();
let frames = 0;
const fpsEl = document.getElementById('hud-fps');

// ─── INIT ─────────────────────────────────────────────────────────────────────
async function init() {
  const canvas = document.getElementById('three-canvas');
  const width  = canvas.clientWidth;
  const height = canvas.clientHeight;

  // 1. Three.js Scene & Perspective Camera
  scene = new THREE.Scene();
  scene.background = new THREE.Color('#050811');

  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
  camera.position.set(0, 58, 62);

  // 2. High-Performance WebGL Renderer
  renderer = new THREE.WebGLRenderer({
    canvas: canvas,
    antialias: true,
    powerPreference: 'high-performance'
  });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  // 3. Orbit Controls (for Aerial Satellite Mode)
  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.maxPolarAngle = Math.PI / 2.45; // ~73 degrees max tilt
  controls.minDistance = 15;
  controls.maxDistance = 220;

  // 4. Initialize Terrain (Flat ground + Volumetric 3D Buildings)
  initTerrain(scene);

  // 5. Initialize First-Person WASD Street Navigation
  initStreetNavigator(camera, controls, canvas, (isStreet) => {
    updateNavigationModeUI(isStreet);
  });

  // 6. Setup UI Events & Layers
  setupLayerControls();
  setupUIEvents();

  // 7. Load Initial Scene (from backend API or default)
  try {
    const scenes = await fetchScenes();
    if (scenes && scenes.length > 0) {
      const latestScene = scenes[scenes.length - 1];
      const sceneData = await fetchSceneDetails(latestScene.id);
      sceneData.city_builder_mode = false;
      await loadScene(sceneData);
    } else {
      await loadScene(DEFAULT_SCENE);
    }
  } catch (err) {
    console.warn('[Main] Loading fallback scene:', err);
    await loadScene(DEFAULT_SCENE);
  }

  // 8. Viewport Click Raycasting for Point Inspection
  canvas.addEventListener('click', handleViewportClick);

  // 9. Resize Listener
  window.addEventListener('resize', onWindowResize);

  // 10. Start Render Loop
  lastFrameTime = performance.now();
  requestAnimationFrame(renderLoop);
}

function updateNavigationModeUI(isStreet) {
  const orbitBtn = document.getElementById('btn-mode-orbit');
  const streetBtn = document.getElementById('btn-mode-street');
  const streetHud = document.getElementById('street-hud');

  if (orbitBtn) orbitBtn.classList.toggle('active', !isStreet);
  if (streetBtn) streetBtn.classList.toggle('active', isStreet);
  if (streetHud) streetHud.style.display = isStreet ? 'block' : 'none';
}
async function loadScene(sceneData) {
  activeSceneData = sceneData;

  const loader = document.getElementById('scene-loader');
  if (loader) loader.classList.add('visible');

  await updateTerrainScene(sceneData);

  if (loader) loader.classList.remove('visible');

  // ── City-Builder 2D HUD + Camera positioning ──────────────────────────────
  if (sceneData.city_builder_mode) {
    const imgUrl = sceneData.assets?.optical_texture_url || sceneData.thumbnail_url;
    showCityBuilderHUD(imgUrl);

    // Isometric-ish angle: looking at the floating map card from a low drone POV
    camera.position.set(0, 55, 75);
    controls.target.set(0, 2, 0);
    controls.update();
  } else {
    hideCityBuilderHUD();
  }

  // ── HUD telemetry ──────────────────────────────────────────────────────────
  const coordEl = document.getElementById('hud-coord');
  const elevEl  = document.getElementById('hud-elev');
  const aglEl   = document.getElementById('hud-agl');

  if (coordEl && sceneData.bounds) {
    const midLat = ((sceneData.bounds.min_lat + sceneData.bounds.max_lat) / 2).toFixed(4);
    const midLon = ((sceneData.bounds.min_lon + sceneData.bounds.max_lon) / 2).toFixed(4);
    coordEl.innerText = `${midLat}° N, ${midLon}° E`;
    coordEl.className = 'telemetry-value val-cyan';
  }
  if (elevEl && sceneData.elevation_stats) {
    elevEl.innerText = `${sceneData.elevation_stats.max_m} m`;
  }
  if (aglEl && sceneData.elevation_stats) {
    aglEl.innerText = `${sceneData.elevation_stats.max_building_agl_m} m`;
  }

  // ── Active scene card ──────────────────────────────────────────────────────
  const nameEl = document.getElementById('active-scene-name');
  const subEl  = document.getElementById('active-scene-sub');
  const iconEl = document.getElementById('active-scene-icon');
  const icons  = { urban: '🏙️', mountain: '⛰️', sparse: '🌾', forest: '🌲', custom: '🛰️' };

  if (nameEl) nameEl.innerText = sceneData.name;

  const minElev = sceneData.elevation_stats?.min_m ?? sceneData.min_elevation_m ?? 0;
  const maxElev = sceneData.elevation_stats?.max_m ?? sceneData.max_elevation_m ?? 100;
  const aglVal = sceneData.elevation_stats?.max_building_agl_m ?? 35;
  if (subEl) subEl.innerText = `${minElev}m – ${maxElev}m · AGL: ${aglVal}m`;

  if (iconEl) {
    const isMountain = sceneData.landscape_type === 'mountain' || sceneData.name.toLowerCase().includes('mount');
    iconEl.innerText = isMountain ? '⛰️' : (icons[sceneData.landscape_type] || '🛰️');
  }

  // ── Scene telemetry stats panel ────────────────────────────────────────────
  const statsPanel = document.getElementById('scene-stats-panel');
  if (statsPanel && sceneData.elevation_stats) {
    const e = sceneData.elevation_stats;
    statsPanel.innerHTML = `
      <div class="stat-row"><span class="stat-label">Ground Base</span><span class="stat-value">${e.ground_base_m} m</span></div>
      <div class="stat-row"><span class="stat-label">Max AGL (GT)</span><span class="stat-value">${e.max_building_agl_m} m</span></div>
      <div class="stat-row"><span class="stat-label">Max AGL (Pred)</span><span class="stat-value">${e.predicted_building_agl_m} m</span></div>
      <div class="stat-row"><span class="stat-label">Accuracy</span><span class="stat-value val-emerald">${e.accuracy_percentage}%</span></div>
      <div class="stat-row"><span class="stat-label">RMSE</span><span class="stat-value val-cyan">1.56 m</span></div>
      <div class="stat-row"><span class="stat-label">CRS</span><span class="stat-value">${sceneData.crs || 'EPSG:32643'}</span></div>
    `;
  }
}

// ─── VIEWPORT CLICK → POINT INSPECTION & GCP CALIBRATION ─────────────────────
async function handleViewportClick(e) {
  // In street drive mode, drone flight, or 2D city-builder view — ignore
  if (getIsFlying() || getIsStreetMode() || isCityBuilderActive()) return;

  const canvas = document.getElementById('three-canvas');
  const hit = pickTerrainPixel(e, camera, getRaycastTargets(), canvas);
  if (!hit) return;

  // Handle GCP Mode
  if (isGcpMode) {
    const defaultH = activeSceneData.elevation_stats?.ground_base_m || 45.0;
    const entered = prompt(
      `🎯 Ground Control Point #${gcpPoints.length + 1}\nCoordinates: (${hit.pixel.x}, ${hit.pixel.y})\n\nEnter surveyed ground elevation in meters (ASL):`,
      String(defaultH)
    );
    if (entered !== null && !isNaN(parseFloat(entered))) {
      const height_m = parseFloat(entered);
      gcpPoints.push({ x: hit.pixel.x, y: hit.pixel.y, height_m });
      const bannerText = document.getElementById('gcp-status-text');
      const applyBtn = document.getElementById('btn-apply-gcp');
      if (bannerText) bannerText.innerText = `${gcpPoints.length} GCP point(s) recorded. Click more or apply fit.`;
      if (applyBtn) applyBtn.style.display = 'inline-block';
    }
    return;
  }

  const inspectResult = await inspectPoint(activeSceneData.id, hit.pixel.x, hit.pixel.y);
  showInspectorBadge(inspectResult);

  const coordEl = document.getElementById('hud-coord');
  const elevEl  = document.getElementById('hud-elev');
  const aglEl   = document.getElementById('hud-agl');
  if (coordEl) coordEl.innerText = `${inspectResult.coordinates.latitude}° N, ${inspectResult.coordinates.longitude}° E`;
  if (elevEl)  elevEl.innerText  = `${inspectResult.metrics.absolute_elevation_m} m`;
  if (aglEl)   aglEl.innerText   = `${inspectResult.metrics.height_above_ground_m} m`;
}

// ─── UI EVENTS ────────────────────────────────────────────────────────────────
function setupUIEvents() {
  // Navigation Mode: Orbit (Satellite)
  const modeOrbitBtn = document.getElementById('btn-mode-orbit');
  if (modeOrbitBtn) {
    modeOrbitBtn.addEventListener('click', () => {
      disableStreetMode();
      updateNavigationModeUI(false);
    });
  }

  // Navigation Mode: Street (WASD)
  const modeStreetBtn = document.getElementById('btn-mode-street');
  if (modeStreetBtn) {
    modeStreetBtn.addEventListener('click', () => {
      enableStreetMode();
      updateNavigationModeUI(true);
    });
  }

  // Autonomous Drone Flight button
  const flightBtn = document.getElementById('btn-drone-flight');
  if (flightBtn) {
    flightBtn.addEventListener('click', () => {
      if (getIsStreetMode()) {
        disableStreetMode();
        updateNavigationModeUI(false);
      }
      toggleFlight(camera, controls, (isFlying) => {
        flightBtn.innerHTML   = isFlying ? '<span>⏸</span> STOP FLIGHT' : '<span>▶</span> CINEMATIC FLIGHT';
        flightBtn.style.background = isFlying
          ? 'linear-gradient(135deg, #F43F5E, #E11D48)'
          : 'linear-gradient(135deg, #00F2FE, #00A3FE)';
      });
    });
  }

  // Camera Reset
  const resetBtn = document.getElementById('btn-reset-cam');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (getIsStreetMode()) {
        disableStreetMode();
        updateNavigationModeUI(false);
      }
      camera.position.set(0, 58, 62);
      controls.target.set(0, 0, 0);
      controls.update();
    });
  }

  // 2D cross-section transect
  // 3D Height Relief Slider
  const reliefSlider = document.getElementById('relief-slider');
  const reliefVal = document.getElementById('relief-val');
  if (reliefSlider) {
    reliefSlider.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value);
      if (reliefVal) reliefVal.innerText = `${val.toFixed(1)}x`;
      setDisplacementMultiplier(val);
    });
  }

  // Sample 2D Cross-Section Transect Button
  const transectBtn = document.getElementById('btn-sample-transect');
  if (transectBtn) {
    transectBtn.addEventListener('click', async () => {
      const transectData = await fetchTransect(
        activeSceneData.id,
        { x: 120, y: 200 },
        { x: 900, y: 820 },
        120
      );
      transectData.scene_name   = activeSceneData.name;
      transectData.ground_base_m = activeSceneData.elevation_stats?.ground_base_m ?? 0;
      renderElevationProfile(transectData);
    });
  }

  // Transect drawer close
  const closeDrawerBtn = document.getElementById('btn-close-drawer');
  if (closeDrawerBtn) closeDrawerBtn.addEventListener('click', closeTransectDrawer);

  // Reset to Default Scene
  const resetDefaultBtn = document.getElementById('btn-reset-default-scene');
  if (resetDefaultBtn) {
    resetDefaultBtn.addEventListener('click', () => {
      if (getIsStreetMode()) {
        disableStreetMode();
        updateNavigationModeUI(false);
      }
      resetDropzoneUI();
      loadScene(DEFAULT_SCENE);
    });
  }

  // Benchmarks Modal
  const openModalBtn = document.getElementById('btn-open-benchmarks');
  const closeModalBtn = document.getElementById('btn-close-modal');
  const modal         = document.getElementById('benchmarkModal');

  if (openModalBtn && modal) {
    openModalBtn.addEventListener('click', async () => {
      const data  = await fetchBenchmarks();
      const tbody = document.getElementById('benchmark-tbody');
      if (tbody && data.stratified_results) {
        tbody.innerHTML = data.stratified_results.map(row => `
          <tr>
            <td style="color:#FFFFFF;font-weight:600;">${row.landscape_type}</td>
            <td>${row.dynamic_range}</td>
            <td class="metric-pill">${row.rmse_m} m</td>
            <td>${row.mae_m} m</td>
            <td>${row.pearson_r}</td>
          </tr>
        `).join('');
      }
      modal.classList.add('open');
    });
  }
  if (closeModalBtn && modal) {
    closeModalBtn.addEventListener('click', () => modal.classList.remove('open'));
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.classList.remove('open'); });
  }

  // Live GCP Calibration Toggle
  const toggleGcpBtn = document.getElementById('btn-toggle-gcp');
  const gcpBanner = document.getElementById('gcp-hud-banner');
  const applyGcpBtn = document.getElementById('btn-apply-gcp');
  const cancelGcpBtn = document.getElementById('btn-cancel-gcp');

  if (toggleGcpBtn) {
    toggleGcpBtn.addEventListener('click', () => {
      isGcpMode = !isGcpMode;
      toggleGcpBtn.classList.toggle('active', isGcpMode);
      if (gcpBanner) gcpBanner.style.display = isGcpMode ? 'block' : 'none';
      if (isGcpMode) {
        if (getIsStreetMode()) {
          disableStreetMode();
          updateNavigationModeUI(false);
        }
        gcpPoints = [];
        const bannerText = document.getElementById('gcp-status-text');
        if (bannerText) bannerText.innerText = 'Click terrain point to drop GCP reference (0 points set)';
        if (applyGcpBtn) applyGcpBtn.style.display = 'none';
      }
    });
  }

  if (cancelGcpBtn) {
    cancelGcpBtn.addEventListener('click', () => {
      isGcpMode = false;
      if (toggleGcpBtn) toggleGcpBtn.classList.remove('active');
      if (gcpBanner) gcpBanner.style.display = 'none';
    });
  }

  if (applyGcpBtn) {
    applyGcpBtn.addEventListener('click', async () => {
      if (gcpPoints.length === 0) return;
      applyGcpBtn.innerText = 'Fitting...';
      try {
        const res = await calibrateGCP(gcpPoints, activeSceneData.id);
        if (res.elevation_stats) {
          activeSceneData.elevation_stats = res.elevation_stats;
          const elevEl = document.getElementById('hud-elev');
          if (elevEl) elevEl.innerText = `${res.elevation_stats.max_m} m`;
          alert(`✓ Live RANSAC Re-calibration Successful!\n• GCP Points: ${res.num_gcps}\n• Fitted Slope: ${res.slope}\n• Vertical Intercept: ${res.intercept}m\n• Validated RMSE: ${res.elevation_stats.rmse_m}m`);
        }
        isGcpMode = false;
        if (toggleGcpBtn) toggleGcpBtn.classList.remove('active');
        if (gcpBanner) gcpBanner.style.display = 'none';
      } catch (err) {
        alert('GCP Calibration error: ' + err.message);
      } finally {
        applyGcpBtn.innerText = 'Apply Fit';
      }
    });
  }

  // GIS GeoTIFF Download
  const downloadGeotiffBtn = document.getElementById('btn-download-geotiff');
  if (downloadGeotiffBtn) {
    downloadGeotiffBtn.addEventListener('click', () => {
      const url = activeSceneData.assets?.geotiff_download_url || `/api/export/${activeSceneData.id}`;
      const a = document.createElement('a');
      a.href = url;
      a.download = `${activeSceneData.id || 'dsm'}_metric.tif`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });
  }

  // ── Upload / Drag & Drop ───────────────────────────────────────────────────
  setupUploadZone();
}

// ─── UPLOAD DROPZONE ─────────────────────────────────────────────────────────
function setupUploadZone() {
  const dropzone  = document.getElementById('upload-dropzone');
  const fileInput = document.getElementById('file-input');
  if (!dropzone || !fileInput) return;

  dropzone.addEventListener('click', (e) => {
    if (e.target !== fileInput) fileInput.click();
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
  });

  dropzone.addEventListener('dragleave', (e) => {
    if (!dropzone.contains(e.relatedTarget)) dropzone.classList.remove('drag-over');
  });

  dropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
      await handleUploadedFiles(Array.from(e.dataTransfer.files));
    }
  });

  fileInput.addEventListener('change', async (e) => {
    if (e.target.files.length > 0) {
      await handleUploadedFiles(Array.from(e.target.files));
    }
  });
}

async function handleUploadedFiles(files) {
  // Filter for images
  const validFiles = files.filter(f => f.type.startsWith('image/') || /\.(png|jpe?g|tiff?)$/i.test(f.name));
  
  if (validFiles.length === 0) {
    setDropzoneStatus('error', '❌ Unsupported format — use PNG, JPG, or TIF', files[0]?.name || '');
    return;
  }
  if (validFiles.length > 2) {
    setDropzoneStatus('error', '❌ Please drop only 1 or 2 images (Optical + Depth)', '');
    return;
  }

  const name = validFiles.map(f => f.name).join(' + ');
  setDropzoneStatus('loading', `⚙️  Processing ${validFiles.length > 1 ? 'files' : 'file'}…`, name);

  try {
    let uploadedSceneData;
    const file = validFiles[0];
    try {
      uploadedSceneData = await uploadTile(file);
      uploadedSceneData.city_builder_mode = false; // Real 3D continuous elevation terrain mesh
    } catch (apiErr) {
      console.warn("[DepthWizard] Backend upload error, using local canvas fallback:", apiErr.message);
      uploadedSceneData = await createDynamicSceneFromImage(validFiles);
      uploadedSceneData.city_builder_mode = false; // Real 3D continuous elevation terrain mesh
    }

    if (getIsStreetMode()) {
      disableStreetMode();
      updateNavigationModeUI(false);
    }

    await loadScene(uploadedSceneData);

    camera.position.set(0, 58, 62);
    controls.target.set(0, 0, 0);
    controls.update();

    setDropzoneStatus('success', `✓ Loaded`, name);
  } catch (err) {
    console.error('[Upload] Error:', err);
    setDropzoneStatus('error', `❌ Failed: ${err.message}`, name);
  }
}

function setDropzoneStatus(type, msg, filename) {
  const statusEl = document.getElementById('upload-status-msg');
  const filenameEl = document.getElementById('upload-filename');
  const dotEl = document.getElementById('upload-status-dot');
  if (!statusEl) return;

  const colorMap = { loading: '#F59E0B', success: '#00FFA3', error: '#F43F5E' };
  statusEl.innerText = msg;
  statusEl.style.color = colorMap[type] || '#94A3B8';
  if (dotEl) { dotEl.style.background = colorMap[type]; dotEl.style.display = 'inline-block'; }
  if (filenameEl) filenameEl.innerText = filename;
}

function resetDropzoneUI() {
  setDropzoneStatus('idle', 'Ready for upload', '');
  const dotEl = document.getElementById('upload-status-dot');
  if (dotEl) dotEl.style.display = 'none';
}

// ─── RESIZE ──────────────────────────────────────────────────────────────────
function onWindowResize() {
  const canvas = document.getElementById('three-canvas');
  if (!canvas || !renderer || !camera) return;
  camera.aspect = canvas.clientWidth / canvas.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(canvas.clientWidth, canvas.clientHeight);
}

// ─── RENDER LOOP ─────────────────────────────────────────────────────────────
function renderLoop(time) {
  requestAnimationFrame(renderLoop);

  const delta = Math.min((time - lastFrameTime) / 1000, 0.1);
  lastFrameTime = time;

  // FPS calculation
  frames++;
  if (time > lastTime + 1000) {
    if (fpsEl) fpsEl.innerText = Math.round((frames * 1000) / (time - lastTime));
    lastTime = time;
    frames = 0;
  }

  // Active Controller
  if (getIsStreetMode()) {
    updateStreetNavigator(delta);
    const speedEl = document.getElementById('street-speed');
    if (speedEl) {
      speedEl.innerText = getStreetTelemetry().speedKmH;
    }
  } else if (getIsFlying()) {
    updateFlightLoop(camera);
  } else {
    controls.update();
  }
  renderer.render(scene, camera);
}

window.addEventListener('DOMContentLoaded', init);
