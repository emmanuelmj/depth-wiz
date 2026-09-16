export async function responseError(response) {
  let detail;
  try {
    const body = await response.json();
    detail = body && typeof body === 'object' ? body.message || body.detail || body.error : response.statusText;
    if (typeof detail !== 'string') detail = JSON.stringify(detail);
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    detail = response.statusText;
  }
  return new Error(`HTTP ${response.status}: ${detail || 'Request failed'}`);
}

function waitForRetry(milliseconds, signal) {
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, milliseconds);
    signal?.addEventListener('abort', abort, { once: true });
  });
}

export async function fetchSceneAssetResponse(path, signal) {
  const deadline = performance.now() + 180000;
  for (;;) {
    signal?.throwIfAborted();
    const response = await fetch(path, { signal });
    const retryAfter = response.headers.get('Retry-After');
    // Retry only explicitly temporary preparation failures, never broken model configurations.
    if (response.status !== 503 || retryAfter === null || !/^\d+$/.test(retryAfter)) return response;
    const delay = Math.max(250, Number(retryAfter) * 1000);
    if (!Number.isFinite(delay) || performance.now() + delay > deadline) return response;
    await response.body?.cancel();
    await waitForRetry(delay, signal);
  }
}

async function request(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

const scenePath = (sceneId) => `/api/scenes/${encodeURIComponent(sceneId)}`;

export async function uploadTile(file, {
  heightFile, heightEncoding, heightUnits, heightScale, heightOffset, heightProduct, gsdM, signal,
} = {}) {
  const formData = new FormData();
  formData.append('file', file);
  if (gsdM !== undefined) formData.append('gsd_m', String(gsdM));
  if (heightFile) {
    if (!['png16-normalized', 'float32'].includes(heightEncoding)) {
      throw new Error('Choose the supplied height raster encoding explicitly.');
    }
    if (!['m', 'relative'].includes(heightUnits)) throw new Error('Declare metres or relative height units explicitly.');
    formData.append('height_file', heightFile);
    formData.append('height_encoding', heightEncoding);
    formData.append('height_units', heightUnits);
    if (heightScale !== undefined) formData.append('height_scale', String(heightScale));
    if (heightOffset !== undefined) formData.append('height_offset', String(heightOffset));
    if (heightProduct !== undefined) formData.append('height_product', heightProduct);
  }
  return request('/api/upload', { method: 'POST', body: formData, signal });
}

export function fetchScenes({ signal } = {}) {
  return request('/api/scenes', { signal });
}

export function fetchSceneDetails(sceneId, { signal } = {}) {
  return request(scenePath(sceneId), { signal });
}

export function inspectPoint(sceneId, x, y, { signal } = {}) {
  const query = new URLSearchParams({ x: String(x), y: String(y) });
  return request(`/api/inspect/${encodeURIComponent(sceneId)}?${query}`, { signal });
}

export function fetchTransect(sceneId, startPixel, endPixel, samples = 100, { signal } = {}) {
  return request(`/api/transect/${encodeURIComponent(sceneId)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ start_pixel: startPixel, end_pixel: endPixel, samples }),
    signal,
  });
}

export function fetchBenchmarks({ signal } = {}) {
  return request('/api/benchmarks', { signal });
}

export async function fetchSourceRaster(sceneId, { signal } = {}) {
  const response = await fetch(`/api/export/${encodeURIComponent(sceneId)}`, { signal });
  if (!response.ok) throw await responseError(response);
  return response.blob();
}

export async function fetchSceneMesh(sceneId, format = 'glb', { signal } = {}) {
  const response = await fetch(`/api/export/${encodeURIComponent(sceneId)}/mesh?format=${encodeURIComponent(format)}`, { signal });
  if (!response.ok) throw await responseError(response);
  return response.blob();
}

export async function calibrateGCP(sceneId, file, { signal } = {}) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}/calibrate/gcp`, {
    method: 'POST',
    body: formData,
    signal,
  });
  if (!response.ok) throw await responseError(response);
  return response.json();
}

