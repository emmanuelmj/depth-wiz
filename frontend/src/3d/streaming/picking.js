import { Vector3 } from 'three/webgpu';
import { sampleGrid } from './spatial.js';

const a = new Vector3(), b = new Vector3(), c = new Vector3(), d = new Vector3(), hit = new Vector3();

export function intersectPrediction(ray, tile, manifest) {
  if (!tile.sourceHeights || Math.abs(ray.direction.y) < 1e-12) return null;
  const distance = -ray.origin.y / ray.direction.y;
  if (distance < 0) return null;
  const point = ray.at(distance, new Vector3());
  const { world, source, segments, border, height_samples: size } = manifest;
  const u = point.x / world.width + 0.5, v = point.z / world.depth + 0.5;
  const [u0, v0, u1, v1] = tile.node.bounds;
  if (u < u0 || u > u1 || v < v0 || v > v1) return null;
  return {
    point, distance, uv: { x: u, y: 1 - v },
    pixel: { x: Math.round(u * (source.width - 1)), y: Math.round(v * (source.height - 1)) },
    height: sampleGrid(tile.sourceHeights, size, border + (u - u0) / (u1 - u0) * segments,
      border + (v - v0) / (v1 - v0) * segments),
    lod: tile.node.z, representation: 'source-prediction-map', predictionProduct: manifest.prediction?.product, approximate: true,
  };
}

export function rayBoxInterval(ray, box) {
  let enter = 0, exit = Infinity;
  for (const [axis, lo, hi] of [
    ['x', box.minX, box.maxX], ['y', box.minY, box.maxY], ['z', box.minZ, box.maxZ],
  ]) {
    const direction = ray.direction[axis], origin = ray.origin[axis];
    if (Math.abs(direction) < 1e-12) {
      if (origin < lo - 1e-7 || origin > hi + 1e-7) return null;
      continue;
    }
    const first = (lo - origin) / direction, second = (hi - origin) / direction;
    enter = Math.max(enter, Math.min(first, second));
    exit = Math.min(exit, Math.max(first, second));
    if (enter > exit + 1e-7) return null;
  }
  return [enter, exit];
}

// Traverse crossed grid cells, not tiny fixed-length steps along an entire ray.
// Height vertices and triangle winding match the GPU-displaced tile grid exactly.
export function intersectTile(ray, tile, manifest, relief = 1, acceptHit = null) {
  const { node } = tile;
  const heights = tile.renderHeights ?? tile.heights;
  const { world, segments, border, height_samples: size, source } = manifest;
  const [u0, v0, u1, v1] = node.bounds;
  const sx = world.width * (u1 - u0) / segments;
  const sz = world.depth * (v1 - v0) / segments;
  const minX = (u0 - 0.5) * world.width, minZ = (v0 - 0.5) * world.depth;
  const factor = world.height_scale * relief;
  const box = {
    minX, maxX: minX + sx * segments, minZ, maxZ: minZ + sz * segments,
    minY: ((tile.renderMinHeight ?? node.min_height) - world.height_offset) * factor - 1e-6,
    maxY: ((tile.renderMaxHeight ?? node.max_height) - world.height_offset) * factor + 1e-6,
  };
  const interval = rayBoxInterval(ray, box);
  if (!interval) return null;
  const [enter, exit] = interval;
  const x = ray.origin.x + ray.direction.x * enter;
  const z = ray.origin.z + ray.direction.z * enter;
  let col = Math.min(segments - 1, Math.max(0, Math.floor((x - minX) / sx)));
  let row = Math.min(segments - 1, Math.max(0, Math.floor((z - minZ) / sz)));
  const dx = Math.sign(ray.direction.x), dz = Math.sign(ray.direction.z);
  const deltaX = dx ? Math.abs(sx / ray.direction.x) : Infinity;
  const deltaZ = dz ? Math.abs(sz / ray.direction.z) : Infinity;
  let nextX = dx ? (minX + (col + (dx > 0 ? 1 : 0)) * sx - ray.origin.x) / ray.direction.x : Infinity;
  let nextZ = dz ? (minZ + (row + (dz > 0 ? 1 : 0)) * sz - ray.origin.z) / ray.direction.z : Infinity;
  const point = (column, r, target) => target.set(
    minX + column * sx,
    (heights[(r + border) * size + column + border] - world.height_offset) * factor,
    minZ + r * sz,
  );
  for (let visits = 0; visits <= segments * 2 + 2; visits += 1) {
    point(col, row, a); point(col, row + 1, b);
    point(col + 1, row + 1, c); point(col + 1, row, d);
    let nearest = null;
    for (const triangle of [[a, b, d], [b, c, d]]) {
      if (ray.intersectTriangle(...triangle, false, hit)) {
        const distance = ray.origin.distanceTo(hit);
        if (distance >= enter - 1e-5 && distance <= exit + 1e-5 &&
            (!acceptHit || acceptHit(hit)) &&
            (!nearest || distance < nearest.distance)) nearest = { point: hit.clone(), distance };
      }
    }
    if (nearest) {
      const u = nearest.point.x / world.width + 0.5;
      const v = nearest.point.z / world.depth + 0.5;
      return {
        ...nearest, uv: { x: u, y: 1 - v },
        pixel: {
          x: Math.max(0, Math.min(source.width - 1, Math.round(u * (source.width - 1)))),
          y: Math.max(0, Math.min(source.height - 1, Math.round(v * (source.height - 1)))),
        },
        height: nearest.point.y / factor + world.height_offset,
        lod: node.z, approximate: true, visitedCells: visits + 1,
      };
    }
    if (!dx && !dz) break;
    const next = Math.min(nextX, nextZ);
    if (next > exit + 1e-7) break;
    if (nextX <= next + 1e-7) { col += dx; nextX += deltaX; }
    if (nextZ <= next + 1e-7) { row += dz; nextZ += deltaZ; }
    if (col < 0 || col >= segments || row < 0 || row >= segments) break;
  }
  return null;
}

export function tileHeightAt(tile, manifest, u, v) {
  const [u0, v0, u1, v1] = tile.node.bounds;
  if (u < u0 || u > u1 || v < v0 || v > v1) return null;
  const x = (u - u0) / (u1 - u0) * manifest.segments;
  const y = (v - v0) / (v1 - v0) * manifest.segments;
  const col = Math.min(manifest.segments - 1, Math.floor(x));
  const row = Math.min(manifest.segments - 1, Math.floor(y));
  const fx = x - col, fy = y - row;
  const index = (row + manifest.border) * manifest.height_samples + col + manifest.border;
  const heights = tile.renderHeights ?? tile.heights;
  const a = heights[index], b = heights[index + manifest.height_samples];
  const c = heights[index + manifest.height_samples + 1], d = heights[index + 1];
  return fx + fy <= 1
    ? a + (d - a) * fx + (b - a) * fy
    : c + (b - c) * (1 - fx) + (d - c) * (1 - fy);
}
