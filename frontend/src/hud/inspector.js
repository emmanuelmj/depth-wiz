const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const formatted = (value, suffix = '') => finite(value) ? `${Number(value.toFixed(3))}${suffix}` : 'Unavailable';

export function describeInspection(data, source = {}) {
  const metrics = data.metrics || {};
  const units = data.source?.units ?? source.units ?? data.units ?? metrics.units ?? metrics.unit;
  const metric = ['m', 'meters', 'metres'].includes(units);
  const relative = units === 'relative';
  const nativeHeight = metrics.surface_height ?? metrics.native_height ?? metrics.height ?? data.height ??
    (metric ? metrics.surface_elevation_m ?? metrics.absolute_elevation_m ?? metrics.elevation_m : metrics.relative_height ?? metrics.relative_elevation);
  const coordinates = data.coordinates;
  const coordinateText = !relative && finite(coordinates?.latitude) && finite(coordinates?.longitude)
    ? `${coordinates.latitude.toFixed(5)}°, ${coordinates.longitude.toFixed(5)}°`
    : 'Unavailable';
  return {
    heightLabel: metric ? 'Native height (m)' : relative ? 'Relative height' : 'Native height',
    height: formatted(nativeHeight, metric ? ' m' : relative ? ' relative' : ''),
    agl: metric ? formatted(metrics.height_above_ground_m, ' m') : 'Unavailable',
    coordinates: coordinateText,
    slope: metric ? formatted(metrics.slope_degrees, '°') : 'Unavailable',
    pixel: finite(data.pixel?.x) && finite(data.pixel?.y) ? `(${data.pixel.x}, ${data.pixel.y})` : 'Unavailable',
  };
}

function createHeader(badge, title) {
  badge.replaceChildren();
  const header = document.createElement('div');
  header.className = 'inspector-title';
  const name = document.createElement('span');
  name.textContent = title;
  const close = document.createElement('button');
  close.id = 'inspector-close-btn';
  close.className = 'drawer-close';
  close.type = 'button';
  close.textContent = '×';
  close.setAttribute('aria-label', 'Close point inspection');
  close.addEventListener('click', hideInspectorBadge);
  header.append(name, close);
  badge.append(header);
  badge.classList.add('visible');
}

export function showInspectorBadge(data, { source = {}, hit } = {}) {
  const badge = document.getElementById('inspector-badge');
  if (!badge) return;
  const values = describeInspection(data, source);
  createHeader(badge, 'Point inspection · source raster');
  const grid = document.createElement('div');
  grid.className = 'inspector-grid';
  const meshHit = hit?.representation === 'building-mesh';
  const groundHit = hit?.representation === 'terrain-ground';
  const canopyHit = hit?.representation === 'canopy-proxy';
  const predictionHit = hit?.representation === 'source-prediction-map';
  for (const [label, value] of [
    [values.heightLabel, values.height],
    ['AGL (source values)', values.agl],
    ['Coordinates', values.coordinates],
    ['Source pixel (X, Y)', values.pixel],
    ['Slope', values.slope],
    ...(meshHit ? [
      ['Rendered object', 'Fitted building roof/wall mesh'],
      ['Displayed mesh height', formatted(hit.height, source.units === 'm' ? ' m' : ' relative')],
      ['Building display factor', `${hit.buildingHeightFactor ?? 1}x above foundation; visual only`],
      ['Roof display style', hit.buildingRoofStyle || 'Source-fitted shape'],
    ] : []),
    ...(groundHit ? [
      ['Rendered surface', source.representation === 'canopy' ? 'Ground reference beneath separate canopy' : 'Ground reference; canopy relief hidden'],
      ['Rendered ground height', formatted(hit.height, source.units === 'm' ? ' m' : ' relative')],
    ] : []),
    ...(canopyHit ? [
      ['Rendered object', {
        foliage: 'Source-bound crown envelope', cluster: 'Unresolved canopy envelope',
        trunk: 'Estimated tree trunk', branch: 'Estimated tree branch',
      }[hit.canopyKind] || 'Estimated canopy geometry'],
      ['Proxy height', formatted(hit.height, source.units === 'm' ? ' m' : ' relative')],
    ] : []),
    ...(predictionHit ? [
      ['View', `Original ${hit.predictionProduct || 'source'} map (2D), independent of rendered geometry`],
      ['Map sample at displayed resolution', formatted(hit.height, source.units === 'm' ? ' m' : ' relative')],
    ] : []),
  ]) {
    const cell = document.createElement('div');
    const name = document.createElement('div');
    name.className = 'inspector-metric-label';
    name.textContent = label;
    const content = document.createElement('div');
    content.className = 'inspector-metric-value';
    content.textContent = value;
    cell.append(name, content);
    grid.append(cell);
  }
  badge.append(grid);
  const note = document.createElement('p');
  note.className = 'diagnostic-note';
  note.textContent = [
    meshHit ? 'Ray hit an actual building mesh; source measurements above are kept separate from the fitted display geometry.' :
      groundHit ? 'Ray hit the derived ground reference. Original source heights above may include tree tops or unsupported objects.' :
      canopyHit ? 'Ray hit estimated canopy geometry. Source heights above remain the original raster measurements, not measured stem or leaf anatomy.' :
      predictionHit ? 'The map samples the original prediction, including regions without replacement meshes. Its flat display is not a zero-height prediction.' :
      hit ? `Visual hit approximate at LOD ${hit.lod}; values sampled from the source raster.` : '',
    'Visual relief does not change measurements.',
    source.calibrated === false ? 'Uncalibrated data; no surveyed accuracy is implied.' : '',
    ...(source.warnings || []),
  ].filter(Boolean).join(' ');
  badge.append(note);
}

export function showInspectorError(error) {
  const badge = document.getElementById('inspector-badge');
  if (!badge) return;
  createHeader(badge, 'Point inspection unavailable');
  const message = document.createElement('p');
  message.className = 'diagnostic-note error-text';
  message.textContent = error.message || String(error);
  badge.append(message);
}

export function hideInspectorBadge() {
  document.getElementById('inspector-badge')?.classList.remove('visible');
}
