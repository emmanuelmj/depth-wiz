import { BufferGeometry, Float32BufferAttribute } from 'three/webgpu';
import { roofTriangles } from './buildingGeometry.js';

export function createCanopyShell(packet, node, manifest) {
  if (!packet || packet.version !== 1 || packet.representation !== 'canopy-shell-footprints' ||
      packet.scene_id !== manifest.scene_id || packet.revision !== manifest.revision ||
      packet.tile_id !== node.id || packet.estimated !== true || packet.instances_verified !== false ||
      !Array.isArray(packet.patches) || packet.patches.length > 2048) {
    throw new Error('Canopy shell does not match the source tile');
  }
  const { source, segments } = manifest;
  const bounds = node.bounds.map((value, i) => value * (i % 2 ? source.height - 1 : source.width - 1));
  let count = 0;
  const parts = packet.patches.map((patch) => {
    if (!Array.isArray(patch.polygon) || !Array.isArray(patch.holes)) throw new Error('Invalid canopy shell rings');
    return [patch.polygon, ...patch.holes].map((ring) => {
      if (!Array.isArray(ring)) throw new Error('Invalid canopy shell ring');
      count += ring.length;
      if (ring.length < 3 || ring.length > 8192 || count > 32768 ||
          !ring.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite) &&
            p[0] >= 0 && p[0] <= source.width - 1 && p[1] >= 0 && p[1] <= source.height - 1)) {
        throw new Error('Canopy shell outline exceeds its source bounds');
      }
      return ring;
    });
  });
  const fit = { model: 'interior-supported-grid', grid: {
    x: Array.from({ length: segments + 1 }, (_, i) => bounds[0] + i / segments * (bounds[2] - bounds[0])),
    y: Array.from({ length: segments + 1 }, (_, i) => bounds[1] + i / segments * (bounds[3] - bounds[1])),
    heights: new Array((segments + 1) ** 2).fill(0),
  } };
  const xy = [], lookup = new Map(), faces = [], edges = new Map();
  const vertex = (point) => {
    const key = point.map((value) => Math.round(value * 1e7)).join('/');
    if (!lookup.has(key)) {
      if (xy.length >= 80000) throw new Error('Canopy shell exceeds its vertex budget');
      lookup.set(key, xy.length);
      xy.push(point);
    }
    return lookup.get(key);
  };
  for (const points of roofTriangles(parts, fit, bounds, 196608)) {
    const face = points.map(vertex);
    if (new Set(face).size !== 3) continue;
    const [a, b, c] = points;
    const signed = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(signed) < 1e-8) continue;
    if (signed > 0) face.reverse();
    faces.push(face);
    if (faces.length > 160000) throw new Error('Canopy shell exceeds its triangle budget');
    for (let i = 0; i < 3; i += 1) {
      const a = face[i], b = face[(i + 1) % 3];
      const key = a < b ? `${a}/${b}` : `${b}/${a}`;
      const previous = edges.get(key);
      if (previous) previous.count += 1;
      else edges.set(key, { a, b, count: 1 });
    }
  }
  const boundary = new Set();
  for (const edge of edges.values()) {
    if (edge.count > 2) throw new Error('Non-manifold canopy shell');
    if (edge.count !== 1) continue;
    const a = xy[edge.a], b = xy[edge.b];
    const tileCut = [
      [0, bounds[0], bounds[0] > 0], [0, bounds[2], bounds[2] < source.width - 1],
      [1, bounds[1], bounds[1] > 0], [1, bounds[3], bounds[3] < source.height - 1],
    ].some(([axis, coordinate, internal]) => internal && Math.abs(a[axis] - coordinate) < 1e-6 &&
      Math.abs(b[axis] - coordinate) < 1e-6);
    if (!tileCut) { boundary.add(edge.a); boundary.add(edge.b); }
  }
  const splitEdges = new Map();
  for (const [key, edge] of edges) {
    if (edge.count === 2 && boundary.has(edge.a) && boundary.has(edge.b)) {
      splitEdges.set(key, vertex([(xy[edge.a][0] + xy[edge.b][0]) / 2, (xy[edge.a][1] + xy[edge.b][1]) / 2]));
    }
  }
  const refined = [];
  for (const face of faces) {
    const outline = [];
    for (let i = 0; i < 3; i += 1) {
      const a = face[i], b = face[(i + 1) % 3], key = a < b ? `${a}/${b}` : `${b}/${a}`;
      outline.push(a);
      if (splitEdges.has(key)) outline.push(splitEdges.get(key));
    }
    if (outline.length > 3 || face.every((index) => boundary.has(index))) {
      const point = face.reduce((sum, index) => [sum[0] + xy[index][0] / 3, sum[1] + xy[index][1] / 3], [0, 0]);
      const center = vertex(point);
      for (let i = 0; i < outline.length; i += 1) refined.push([outline[i], outline[(i + 1) % outline.length], center]);
    } else refined.push(face);
  }
  if (refined.length > 160000) throw new Error('Canopy shell exceeds its refined triangle budget');
  const positions = [], uvs = [], layers = [], top = [], bottom = [];
  const emit = ([x, y], layer) => {
    const index = layers.length;
    const u = (x - bounds[0]) / (bounds[2] - bounds[0]);
    const v = (y - bounds[1]) / (bounds[3] - bounds[1]);
    positions.push(u - 0.5, 0, v - 0.5);
    uvs.push(u, 1 - v);
    layers.push(layer);
    return index;
  };
  for (const [i, point] of xy.entries()) {
    top[i] = emit(point, 0);
    bottom[i] = boundary.has(i) ? top[i] : emit(point, 1);
  }
  const indices = [];
  for (const [a, b, c] of refined) {
    indices.push(top[a], top[b], top[c]);
    if (bottom[a] !== top[a] || bottom[b] !== top[b] || bottom[c] !== top[c]) indices.push(bottom[a], bottom[c], bottom[b]);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  geometry.setAttribute('canopySide', new Float32BufferAttribute(layers, 1));
  geometry.setAttribute('nativeHeight', new Float32BufferAttribute(layers.length, 1));
  geometry.setIndex(indices);
  geometry.userData.surfaceTriangles = indices.length / 3;
  geometry.userData.shell = true;
  return geometry;
}
