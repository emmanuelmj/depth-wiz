import { DataTexture, RedFormat, UnsignedByteType, NearestFilter, Vector2 } from 'three/webgpu';
import { buildingFootprintParts } from './buildingGeometry.js';

// Coverage uses source-pixel centers, not the much coarser terrain grid.
// This prevents interpolated terrain triangles from protruding through roofs.
export function createBuildingCoverage(payload, manifest, node) {
  const { width, height } = manifest.source;
  const bounds = node.bounds;
  const x0 = bounds[0] * (width - 1), y0 = bounds[1] * (height - 1);
  const x1 = bounds[2] * (width - 1), y1 = bounds[3] * (height - 1);
  const originX = Math.floor(x0) - 1, originY = Math.floor(y0) - 1;
  const cols = Math.ceil(x1) - originX + 2, rows = Math.ceil(y1) - originY + 2;
  if (cols * rows > 4_220_000) throw new Error('Building coverage exceeds the source-pixel budget');
  const data = new Uint8Array(cols * rows);
  for (const part of payload.objects.flatMap(buildingFootprintParts)) {
    const crossings = new Map();
    for (const ring of [part.polygon, ...(part.holes ?? [])]) {
      ring.forEach((a, i) => {
        const b = ring[(i + 1) % ring.length];
        if (a[1] === b[1]) return;
        const first = Math.max(0, Math.ceil(Math.min(a[1], b[1]) - originY));
        const last = Math.min(rows, Math.ceil(Math.max(a[1], b[1]) - originY));
        for (let row = first; row < last; row += 1) {
          const x = a[0] + (row + originY - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
          if (!crossings.has(row)) crossings.set(row, []);
          crossings.get(row).push(x);
        }
      });
    }
    for (const [row, values] of crossings) {
      values.sort((a, b) => a - b);
      for (let i = 0; i + 1 < values.length; i += 2) {
        const first = Math.max(0, Math.ceil(values[i] - originX));
        const last = Math.min(cols, Math.ceil(values[i + 1] - originX));
        if (last > first) data.fill(255, row * cols + first, row * cols + last);
      }
    }
  }
  const texture = new DataTexture(data, cols, rows, RedFormat, UnsignedByteType);
  texture.minFilter = texture.magFilter = NearestFilter;
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return {
    data, texture, cols, rows, originX, originY,
    uvScale: new Vector2((x1 - x0) / cols, (y1 - y0) / rows),
    uvOffset: new Vector2((x0 - originX + 0.5) / cols, (y0 - originY + 0.5) / rows),
    bytes: data.byteLength * 2,
  };
}

export function coverageAt(coverage, manifest, worldX, worldZ) {
  if (!coverage) return false;
  const px = (worldX / manifest.world.width + 0.5) * (manifest.source.width - 1);
  const py = (worldZ / manifest.world.depth + 0.5) * (manifest.source.height - 1);
  const x = Math.floor(px - coverage.originX + 0.5), y = Math.floor(py - coverage.originY + 0.5);
  return x >= 0 && x < coverage.cols && y >= 0 && y < coverage.rows &&
    coverage.data[y * coverage.cols + x] !== 0;
}
