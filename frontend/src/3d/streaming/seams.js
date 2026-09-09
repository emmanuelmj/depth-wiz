import { tileHeightAt } from './picking.js';

// Fine boundary vertices follow the already stitched coarser edge. Interior
// samples and downloaded heights stay untouched; no vertical walls are added.
export function stitchTileEdges(tiles, manifest) {
  const { segments, border, height_samples: size } = manifest;
  const ordered = [...tiles].sort((a, b) => a.node.z - b.node.z || a.node.id.localeCompare(b.node.id));
  const prepared = new Map();
  const contains = (node, u, v) => {
    const [u0, v0, u1, v1] = node.bounds;
    return u >= u0 && u <= u1 && v >= v0 && v <= v1;
  };
  for (const tile of ordered) {
    if (tile.heights.length !== size * size || prepared.has(tile.node.id)) {
      throw new Error('Cannot stitch incompatible or duplicate terrain tiles');
    }
    const rendered = tile.heights.slice();
    const [u0, v0, u1, v1] = tile.node.bounds;
    const assign = (col, row) => {
      const u = u0 + col / segments * (u1 - u0);
      const v = v0 + row / segments * (v1 - v0);
      const owner = ordered.find((other) => other.node.z < tile.node.z && contains(other.node, u, v));
      if (!owner) return;
      const coarse = prepared.get(owner.node.id);
      const value = tileHeightAt({ node: owner.node, heights: coarse.heights }, manifest, u, v);
      if (!Number.isFinite(value)) throw new Error('Coarser terrain edge has no aligned height');
      rendered[(row + border) * size + col + border] = value;
    };
    for (let i = 0; i <= segments; i += 1) {
      assign(i, 0);
      assign(i, segments);
      if (i > 0 && i < segments) {
        assign(0, i);
        assign(segments, i);
      }
    }
    let modified = 0, maxChange = 0;
    let min = tile.node.min_height, max = tile.node.max_height;
    for (let row = 0; row <= segments; row += 1) for (let col = 0; col <= segments; col += 1) {
      const index = (row + border) * size + col + border;
      const value = rendered[index];
      min = Math.min(min, value);
      max = Math.max(max, value);
      if (value !== tile.heights[index]) {
        modified += 1;
        maxChange = Math.max(maxChange, Math.abs(value - tile.heights[index]));
      }
    }
    prepared.set(tile.node.id, { heights: rendered, min, max, modified, maxChange });
  }
  return prepared;
}
