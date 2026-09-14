const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const formatted = (value, suffix = '') => finite(value) ? `${Number(value.toFixed(3))}${suffix}` : 'Unavailable';

export function describeInspection(data, source = {}) {
  const metrics = data.metrics || {};
  const units = data.source?.units ?? source.units ?? data.units ?? metrics.units ?? metrics.unit;
  const metric = ['m', 'meters', 'metres'].includes(units);
  const relative = units === 'relative';
  const product = data.source?.product ?? source.product;
  const isAGL = product === 'AGL' || (product === 'rDSM' &&
    (data.source?.ground_reference?.kind ?? source.ground_reference?.kind) === 'local-plane');
  const nativeHeight = metrics.surface_height ?? metrics.native_height ?? metrics.height ?? data.height ??
    (metric ? metrics.surface_elevation_m ?? metrics.absolute_elevation_m ?? metrics.elevation_m : metrics.relative_height ?? metrics.relative_elevation);
  const coordinates = data.coordinates;
  const coordinateText = !relative && finite(coordinates?.latitude) && finite(coordinates?.longitude)
    ? `${coordinates.latitude.toFixed(5)}°, ${coordinates.longitude.toFixed(5)}°`
    : 'Unavailable';
  return {
    heightLabel: metric ? isAGL ? 'Original AGL' : product === 'DSM' ? 'Original surface elevation' : 'Original source height'
      : relative ? 'Original relative height' : 'Original source height',
    isAGL,
    height: formatted(nativeHeight, metric ? ' m' : relative ? ' relative' : ''),
    agl: metric ? formatted(metrics.height_above_ground_m, ' m') : 'Unavailable',
    ground: metric ? formatted(metrics.estimated_ground_level_m, ' m') : 'Unavailable',
    coordinates: coordinateText,
    slope: metric ? formatted(metrics.slope_degrees, '°') : 'Unavailable',
    pixel: finite(data.pixel?.x) && finite(data.pixel?.y) ? `(${data.pixel.x}, ${data.pixel.y})` : 'Unavailable',
  };
}

export function inspectionDisplay(hit, source = {}) {
  if (!hit || hit.representation === 'source-prediction-map') return null;
  const names = {
    'building-mesh': 'Fitted building',
    'terrain-ground': source.ground_reference?.kind === 'local-plane' ? 'Local ground plane' : 'Ground reference',
    'canopy-surface': hit.hasCrownCandidate ? 'Canopy surface at candidate crown' : 'Canopy surface, unresolved instance',
    'canopy-proxy': {
      foliage: 'Estimated crown', trunk: 'Estimated trunk', branch: 'Estimated branch', cluster: 'Canopy diagnostic',
    }[hit.canopyKind] || 'Estimated canopy',
  };
  return {
    name: names[hit.representation] || 'Source surface at displayed LOD',
    height: formatted(hit.height, source.units === 'm' ? ' m' : ' relative'),
    aboveFoundation: finite(hit.foundationHeight) && finite(hit.height)
      ? formatted(hit.height - hit.foundationHeight, source.units === 'm' ? ' m' : ' relative') : null,
    warning: hit.representation === 'terrain-ground'
      ? 'The source pixel below may contain an above-ground prediction. It is not the displayed ground height.'
      : hit.representation === 'canopy-surface'
        ? 'The canopy top is supported by the source. Individual trees and hidden anatomy are unresolved.'
        : 'Display geometry is fitted or approximated. Original source values remain separate.',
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
  const display = inspectionDisplay(hit, source);
  createHeader(badge, display?.name || 'Original source inspection');
  if (display) {
    const summary = document.createElement('p');
    summary.className = 'inspector-display';
    summary.textContent = `Displayed height: ${display.height}` +
      (display.aboveFoundation ? ` / ${display.aboveFoundation} above foundation` : '');
    badge.append(summary);
    const explanation = document.createElement('p');
    explanation.className = 'diagnostic-note';
    explanation.textContent = display.warning;
    badge.append(explanation);
  }
  const grid = document.createElement('div');
  grid.className = 'inspector-grid';
  const meshHit = hit?.representation === 'building-mesh';
  const groundHit = hit?.representation === 'terrain-ground';
  const canopyHit = ['canopy-proxy', 'canopy-surface'].includes(hit?.representation);
  const predictionHit = hit?.representation === 'source-prediction-map';
  for (const [label, value] of [
    [values.heightLabel, values.height],
    ...(!values.isAGL ? [['Original AGL', values.agl]] : []),
    ['Source ground estimate', values.ground],
    ['Coordinates', values.coordinates],
    ['Source pixel (X, Y)', values.pixel],
    ['Source slope', values.slope],
    ...(meshHit ? [
      ['Building display factor', `${hit.buildingHeightFactor ?? 1}x above foundation; visual only`],
      ['Roof display style', hit.buildingRoofStyle || 'Source-fitted shape'],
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
    source.calibrated === false ? 'Estimated or supplied values, not independently verified survey measurements.' : '',
  ].filter(Boolean).join(' ');
  badge.append(note);
  if (source.warnings?.length) {
    const details = document.createElement('details');
    details.className = 'panel-details';
    const title = document.createElement('summary');
    title.textContent = 'Source limitations';
    const limitations = document.createElement('p');
    limitations.className = 'diagnostic-note';
    limitations.textContent = [...new Set(source.warnings)].join(' ');
    details.append(title, limitations);
    badge.append(details);
  }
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
  const inspection = document.getElementById('header-inspection');
  const hint = document.getElementById('inspection-hint');
  if (inspection) inspection.hidden = true;
  if (hint) hint.hidden = false;
}
