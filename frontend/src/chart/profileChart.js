import Chart from 'chart.js/auto';

let profileChart = null;
const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const format = (value, unit) => finite(value) ? `${Number(value.toFixed(3))} ${unit}` : 'Unavailable';

export function renderElevationProfile(transectData) {
  const canvas = document.getElementById('profileChartCanvas');
  const drawer = document.getElementById('transectDrawer');
  if (!canvas || !drawer) return;
  profileChart?.destroy();
  const source = transectData.source || {};
  const units = source.units ?? transectData.units ?? transectData.unit;
  const metric = ['m', 'meters', 'metres'].includes(units);
  const heightUnit = metric ? 'm' : units === 'relative' ? 'relative' : 'native units';
  const profile = transectData.profile || [];
  const metricDistance = finite(transectData.distance_total_m);
  const pixelDistance = finite(transectData.distance_total_px);
  const distanceUnit = metricDistance ? 'm' : pixelDistance ? 'px' : 'sample';
  const points = profile.map((point, index) => ({
    x: metricDistance ? point.distance_m ?? point.dist_m : pixelDistance ? point.distance_px ?? point.dist_px : index,
    y: point.surface_height ?? point.native_height ?? point.height ?? point.elevation ??
      (metric ? point.elevation_m : point.relative_height ?? point.relative_elevation),
  }));
  const heights = points.map((point) => point.y).filter(finite);
  const minimum = heights.length ? Math.min(...heights) : null;
  const maximum = heights.length ? Math.max(...heights) : null;
  const agls = metric ? profile.map((point) => point.height_above_ground_m).filter(finite) : [];
  const maxAgl = metric ? transectData.max_height_above_ground_m ?? (agls.length ? Math.max(...agls) : null) : null;
  const update = (id, value) => {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
  };
  update('drawer-stat-dist', format(transectData.distance_total_m ?? transectData.distance_total_px, distanceUnit));
  update('drawer-stat-min', format(minimum, heightUnit));
  update('drawer-stat-max', format(maximum, heightUnit));
  update('drawer-stat-agl', format(maxAgl, 'm'));
  update('drawer-title-text', `2D source profile: ${transectData.scene_name || 'Scene'}`);
  update('drawer-note', [
    `Original ${source.product || 'source'} values, unaffected by display geometry.`,
    !metricDistance ? 'Horizontal distances are pixels; GSD is unknown.' : '',
    source.calibrated === false ? 'Estimates, not surveyed truth.' : '',
  ].filter(Boolean).join(' '));

  drawer.classList.add('open');
  profileChart = new Chart(canvas.getContext('2d'), {
    type: 'line',
    data: {
      datasets: [{
        label: metric ? `Original ${source.product || 'surface'} height (m)` : 'Original relative height',
        data: points,
        borderColor: '#00F2FE',
        borderWidth: 2,
        backgroundColor: 'rgba(0, 242, 254, 0.12)',
        fill: true,
        tension: 0,
        pointRadius: 0,
        pointHoverRadius: 4,
        spanGaps: false,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      interaction: { intersect: false, mode: 'nearest' },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(15, 23, 42, 0.95)',
          callbacks: {
            title: (items) => items.length ? format(items[0].parsed.x, distanceUnit) : '',
            label: (context) => format(context.parsed.y, heightUnit),
          },
        },
      },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: metricDistance ? 'Distance (m)' : pixelDistance ? 'Distance (pixels)' : 'Source sample index', color: '#94A3B8' },
          grid: { color: 'rgba(255,255,255,0.05)' },
          ticks: { color: '#94A3B8', maxTicksLimit: 10 },
        },
        y: {
          title: { display: true, text: `Height (${heightUnit})`, color: '#94A3B8' },
          grid: { color: 'rgba(255,255,255,0.08)' },
          ticks: { color: '#94A3B8' },
        },
      },
    },
  });
}

export function closeTransectDrawer() {
  document.getElementById('transectDrawer')?.classList.remove('open');
  profileChart?.destroy();
  profileChart = null;
}
