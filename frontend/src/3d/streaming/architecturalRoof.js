export function architecturalRoof(fit) {
  if (fit.model !== 'interior-supported-grid') return fit;
  if (fit.architectural_fit) return fit.architectural_fit;
  const { x, y, heights } = fit.grid;
  const meanX = x.reduce((a, b) => a + b, 0) / x.length;
  const meanY = y.reduce((a, b) => a + b, 0) / y.length;
  const mean = heights.reduce((a, b) => a + b, 0) / heights.length;
  let xx = 0, yy = 0, xh = 0, yh = 0;
  for (let row = 0; row < y.length; row += 1) {
    for (let column = 0; column < x.length; column += 1) {
      const dx = x[column] - meanX, dy = y[row] - meanY, height = heights[row * x.length + column] - mean;
      xx += dx * dx; yy += dy * dy; xh += dx * height; yh += dy * height;
    }
  }
  let slopeX = xh / xx, slopeY = yh / yy;
  const changes = [x[0], x.at(-1)].flatMap((px) => [y[0], y.at(-1)]
    .map((py) => slopeX * (px - meanX) + slopeY * (py - meanY)));
  let scale = 1;
  for (const change of changes) {
    if (change > 0) scale = Math.min(scale, (fit.height_range[1] - mean) / change);
    if (change < 0) scale = Math.min(scale, (fit.height_range[0] - mean) / change);
  }
  slopeX *= scale; slopeY *= scale;
  const range = Math.max(...heights) - Math.min(...heights);
  const roughness = fit.source_fit?.local_roughness_estimate_native;
  const precision = Math.max(1e-6, ...heights.map((height) => Math.abs(height) * 2 ** -23 * 4));
  const tolerance = Math.max(range * 0.03, Number.isFinite(roughness) && roughness > 0 ? roughness * 3 : 0, precision);
  // A plane may remove only source-noise-scale or near-planar deviations. Its
  // difference from each grid triangle is linear, so checking every control
  // bounds every clipped footprint part, courtyard edge and eave as well.
  if (heights.some((height, index) => {
    const plane = mean + slopeX * (x[index % x.length] - meanX) + slopeY * (y[Math.floor(index / x.length)] - meanY);
    return Math.abs(plane - height) > tolerance;
  })) return fit;
  return { model: 'robust-plane', coefficients: [mean, slopeX, slopeY], origin_px: [meanX, meanY],
    scale_px: [1, 1], height_range: [...fit.height_range], hinge: null };
}
