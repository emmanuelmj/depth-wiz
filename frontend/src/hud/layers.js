import { setTerrainLayer } from '../3d/terrain.js';

const modes = new Set(['optical', 'shaded', 'heatmap', 'slope', 'wireframe', 'canopy', 'prediction']);

export function setupLayerControls(onChange = () => {}, { signal } = {}) {
  const buttons = document.querySelectorAll('.layer-btn[data-mode]');
  const setLayer = (mode) => {
    if (!modes.has(mode)) throw new Error(`Unknown terrain layer: ${mode}`);
    setTerrainLayer(mode);
    for (const button of buttons) {
      const active = button.dataset.mode === mode;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    onChange(mode);
  };
  for (const button of buttons) {
    button.addEventListener('click', () => setLayer(button.dataset.mode), { signal });
  }
  return setLayer;
}
