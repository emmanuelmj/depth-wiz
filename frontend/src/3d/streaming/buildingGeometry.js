import { BufferGeometry, Float32BufferAttribute, ShapeUtils, Vector2, Vector3 } from 'three/webgpu';
import { boundaryNormals } from './wallNormals.js';
import { architecturalRoof } from './architecturalRoof.js';
import { compactPlanarRing, triangulateCoplanarPieces } from './buildingRoofTessellation.js';

const EPS = 1e-8;
const MAX_VERTICES = 80000;
const MAX_TRIANGLES = 80000;
const MAX_FOOTPRINT_VERTICES = 32768;
const MAX_FOOTPRINT_COORDINATES = 65536;
const MAX_ROOF_PIECES = 16384;
const MAX_BOUNDARY_EDGES = 32768;
const MAX_PARTS = 512;
const MAX_GRID_VERTICES = 324;
const GRID_MODEL = 'interior-supported-grid';
const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const fitHinges = (fit) => fit.hinges ?? (fit.hinge ? [fit.hinge] : []);
const area2 = (points) => points.reduce((sum, a, i) => {
  const b = points[(i + 1) % points.length];
  return sum + a[0] * b[1] - b[0] * a[1];
}, 0);

export function evaluatePlane(fit, point, clampHeight = true) {
  if (fit.model === GRID_MODEL) {
    const { tx, ty, a, b, c, d } = gridCell(fit, point);
    const height = tx >= ty ? a + (b - a) * tx + (d - b) * ty : a + (d - c) * tx + (c - a) * ty;
    return clampHeight ? Math.max(fit.height_range[0], Math.min(fit.height_range[1], height)) : height;
  }
  const x = (point[0] - fit.origin_px[0]) / fit.scale_px[0];
  const y = (point[1] - fit.origin_px[1]) / fit.scale_px[1];
  let height = fit.coefficients[0] + fit.coefficients[1] * x + fit.coefficients[2] * y;
  for (const [i, hinge] of fitHinges(fit).entries()) {
    height += fit.coefficients[3 + i] * Math.max(0, hinge[0] * x + hinge[1] * y - hinge[2]);
  }
  return clampHeight ? Math.max(fit.height_range[0], Math.min(fit.height_range[1], height)) : height;
}

function knotIndex(knots, value) {
  let low = 0, high = knots.length - 1;
  while (low + 1 < high) {
    const middle = (low + high) >> 1;
    if (knots[middle] <= value) low = middle;
    else high = middle;
  }
  return Math.min(low, knots.length - 2);
}

function gridCell(fit, point) {
  const { x, y, heights } = fit.grid;
  const ix = knotIndex(x, point[0]), iy = knotIndex(y, point[1]);
  const dx = x[ix + 1] - x[ix], dy = y[iy + 1] - y[iy];
  const offset = iy * x.length + ix;
  return { ix, iy, dx, dy, tx: Math.max(0, Math.min(1, (point[0] - x[ix]) / dx)),
    ty: Math.max(0, Math.min(1, (point[1] - y[iy]) / dy)),
    a: heights[offset], b: heights[offset + 1], c: heights[offset + x.length], d: heights[offset + x.length + 1] };
}

export const buildingFootprintParts = (building) => building.footprint_parts ?? [building];

export function clipPolygon(points, signedDistance) {
  const out = [];
  for (let i = 0; i < points.length; i += 1) {
    const a = points[i], b = points[(i + 1) % points.length];
    const da = signedDistance(a), db = signedDistance(b);
    if (da >= -EPS) out.push(a);
    if ((da > EPS && db < -EPS) || (da < -EPS && db > EPS)) {
      const t = da / (da - db);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }
  return out.filter((point, i) => !i || Math.hypot(point[0] - out[i - 1][0], point[1] - out[i - 1][1]) > EPS);
}

function splitPolygons(polygons, distance) {
  return polygons.flatMap((polygon) => {
    const values = polygon.map(distance);
    if (values.every((value) => value >= -EPS) || values.every((value) => value <= EPS)) return [polygon];
    return [clipPolygon(polygon, distance), clipPolygon(polygon, (p) => -distance(p))]
      .filter((part) => part.length >= 3 && Math.abs(area2(part)) > EPS);
  });
}

function hingeDistance(fit, point, hinge = fit.hinge) {
  return hinge[0] * (point[0] - fit.origin_px[0]) / fit.scale_px[0] +
    hinge[1] * (point[1] - fit.origin_px[1]) / fit.scale_px[1] - hinge[2];
}

function roofPieces(triangle, fit, bounds) {
  if (fit.model === GRID_MODEL) {
    let polygon = triangle;
    for (const distance of [(p) => p[0] - bounds[0], (p) => bounds[2] - p[0],
      (p) => p[1] - bounds[1], (p) => bounds[3] - p[1]]) polygon = clipPolygon(polygon, distance);
    if (polygon.length < 3 || Math.abs(area2(polygon)) <= EPS) return [];
    const { x, y } = fit.grid;
    const x0 = knotIndex(x, Math.min(...polygon.map((p) => p[0])));
    const x1 = knotIndex(x, Math.max(...polygon.map((p) => p[0])) - EPS);
    const y0 = knotIndex(y, Math.min(...polygon.map((p) => p[1])));
    const y1 = knotIndex(y, Math.max(...polygon.map((p) => p[1])) - EPS);
    const pieces = [];
    for (let iy = y0; iy <= y1; iy += 1) {
      for (let ix = x0; ix <= x1; ix += 1) {
        let piece = polygon;
        for (const distance of [(p) => p[0] - x[ix], (p) => x[ix + 1] - p[0],
          (p) => p[1] - y[iy], (p) => y[iy + 1] - p[1]]) piece = clipPolygon(piece, distance);
        if (piece.length < 3 || Math.abs(area2(piece)) <= EPS) continue;
        pieces.push(...splitPolygons([piece], (p) => (p[0] - x[ix]) / (x[ix + 1] - x[ix]) -
          (p[1] - y[iy]) / (y[iy + 1] - y[iy])));
      }
    }
    return pieces;
  }
  let pieces = [triangle];
  for (const hinge of fitHinges(fit)) pieces = splitPolygons(pieces, (point) => hingeDistance(fit, point, hinge));
  for (const height of fit.height_range) {
    pieces = splitPolygons(pieces, (point) => evaluatePlane(fit, point, false) - height);
  }
  const distances = [
    (p) => p[0] - bounds[0], (p) => bounds[2] - p[0],
    (p) => p[1] - bounds[1], (p) => bounds[3] - p[1],
  ];
  for (const distance of distances) {
    pieces = pieces.map((piece) => clipPolygon(piece, distance))
      .filter((piece) => piece.length >= 3 && Math.abs(area2(piece)) > EPS);
  }
  return pieces;
}

export function* roofTriangles(parts, fit, bounds, maxPieces = MAX_ROOF_PIECES) {
  const groups = new Map();
  let count = 0;
  for (const rings of parts) {
    const points = rings.flat();
    const faces = ShapeUtils.triangulateShape(
      rings[0].map((point) => new Vector2(...point)),
      rings.slice(1).map((ring) => ring.map((point) => new Vector2(...point))),
    );
    for (const face of faces) {
      for (const piece of roofPieces(face.map((index) => points[index]), fit, bounds)) {
        if (fit.model !== GRID_MODEL) {
          for (let i = 1; i < piece.length - 1; i += 1) yield [piece[0], piece[i], piece[i + 1]];
          continue;
        }
        if (++count > maxPieces) throw new Error('Surface exceeds the coplanar tessellation work budget');
        const center = piece.reduce((sum, point) => [sum[0] + point[0] / piece.length, sum[1] + point[1] / piece.length], [0, 0]);
        const cell = gridCell(fit, center);
        const key = `${cell.ix}/${cell.iy}/${cell.tx >= cell.ty ? 1 : 0}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(piece);
      }
    }
  }
  for (const pieces of groups.values()) yield* triangulateCoplanarPieces(pieces);
}

function gridNormal(fit, point, source, world) {
  const { x, y, heights } = fit.grid;
  const { ix, iy, tx, ty } = gridCell(fit, point);
  const gradient = (column, row) => {
    const left = Math.max(0, column - 1), right = Math.min(x.length - 1, column + 1);
    const above = Math.max(0, row - 1), below = Math.min(y.length - 1, row + 1);
    return [(heights[row * x.length + right] - heights[row * x.length + left]) / (x[right] - x[left]),
      (heights[below * x.length + column] - heights[above * x.length + column]) / (y[below] - y[above])];
  };
  const a = gradient(ix, iy), b = gradient(ix + 1, iy), c = gradient(ix, iy + 1), d = gradient(ix + 1, iy + 1);
  const [dx, dy] = a.map((value, axis) => tx >= ty
    ? value + (b[axis] - value) * tx + (d[axis] - b[axis]) * ty
    : value + (d[axis] - c[axis]) * tx + (c[axis] - value) * ty);
  return new Vector3(-dx * world.height_scale * (source.width - 1) / world.width, 1,
    -dy * world.height_scale * (source.height - 1) / world.depth).normalize().toArray();
}

function roofNormal(fit, points, source, world) {
  const center = points.reduce((sum, point) => [sum[0] + point[0] / points.length, sum[1] + point[1] / points.length], [0, 0]);
  const height = evaluatePlane(fit, center, false);
  let dx = 0, dy = 0;
  if (height > fit.height_range[0] && height < fit.height_range[1]) {
    dx = fit.coefficients[1] / fit.scale_px[0];
    dy = fit.coefficients[2] / fit.scale_px[1];
    for (const [i, hinge] of fitHinges(fit).entries()) if (hingeDistance(fit, center, hinge) > 0) {
      dx += fit.coefficients[3 + i] * hinge[0] / fit.scale_px[0];
      dy += fit.coefficients[3 + i] * hinge[1] / fit.scale_px[1];
    }
  }
  return new Vector3(-dx * world.height_scale * (source.width - 1) / world.width, 1,
    -dy * world.height_scale * (source.height - 1) / world.depth).normalize().toArray();
}

function clippedEdge(a, b, bounds) {
  let low = 0, high = 1;
  for (const [axis, minimum, maximum] of [[0, bounds[0], bounds[2]], [1, bounds[1], bounds[3]]]) {
    const delta = b[axis] - a[axis];
    if (Math.abs(delta) < EPS) {
      if (a[axis] < minimum - EPS || a[axis] > maximum + EPS) return null;
      continue;
    }
    const first = (minimum - a[axis]) / delta, second = (maximum - a[axis]) / delta;
    low = Math.max(low, Math.min(first, second));
    high = Math.min(high, Math.max(first, second));
    if (low >= high - EPS) return null;
  }
  return [low, high];
}

function validateFit(fit, roof = false) {
  const base = fit && Array.isArray(fit.origin_px) && fit.origin_px.length === 2 && fit.origin_px.every(finite) &&
    Array.isArray(fit.scale_px) && fit.scale_px.length === 2 && fit.scale_px.every((v) => finite(v) && v > 0) &&
    Array.isArray(fit.height_range) && fit.height_range.length === 2 && fit.height_range.every(finite) &&
    fit.height_range[0] <= fit.height_range[1];
  if (!base) return false;
  if (fit.architectural_fit && (!roof ||
      !['robust-plane', 'continuous-two-plane', 'continuous-multi-plane'].includes(fit.architectural_fit.model) ||
      fit.architectural_fit.architectural_fit || !validateFit(fit.architectural_fit, true))) return false;
  if (fit.model === GRID_MODEL) {
    const grid = fit.grid;
    return roof && grid && ['x', 'y'].every((axis) => Array.isArray(grid[axis]) && grid[axis].length >= 2 &&
      grid[axis].every((value, index) => finite(value) && (!index || value > grid[axis][index - 1]))) &&
      grid.x.length * grid.y.length <= MAX_GRID_VERTICES && Array.isArray(grid.heights) &&
      grid.heights.length === grid.x.length * grid.y.length &&
      grid.heights.every((value) => finite(value) && value >= fit.height_range[0] && value <= fit.height_range[1]);
  }
  if (fit.hinges && (!roof || fit.hinge || !Array.isArray(fit.hinges) || !fit.hinges.length || fit.hinges.length > 2)) return false;
  const hinges = fitHinges(fit);
  return Array.isArray(fit.coefficients) && fit.coefficients.length === 3 + hinges.length && fit.coefficients.every(finite) &&
    (!hinges.length || roof && hinges.every((hinge) => Array.isArray(hinge) && hinge.length === 3 && hinge.every(finite)));
}

export function validateBuildingPayload(payload, manifest) {
  if (!payload || payload.version !== 1 || payload.representation !== 'building-meshes' ||
      !Array.isArray(payload.objects) || payload.objects.length > 512) throw new Error('Invalid building mesh packet');
  const ids = new Set();
  const { width, height } = manifest.source;
  let vertices = 0, coordinateEntries = 0, boundaryCount = 0;
  const validPoint = (point) => Array.isArray(point) && point.length === 2 && point.every(finite) &&
    point[0] >= 0 && point[0] <= width - 1 && point[1] >= 0 && point[1] <= height - 1;
  for (const building of payload.objects) {
    if (typeof building.id !== 'string' || ids.has(building.id) || building.kind !== 'building' ||
        !validateFit(building.roof_fit, true) || !validateFit(building.foundation_fit)) {
      throw new Error(`Invalid building definition: ${building?.id}`);
    }
    ids.add(building.id);
    const footprintVertices = new Set();
    const parts = buildingFootprintParts(building);
    if (!Array.isArray(parts) || !parts.length || parts.length > MAX_PARTS) throw new Error('Invalid building footprint parts');
    if (building.footprint_parts) {
      if (building.polygon !== undefined || building.holes !== undefined || !Array.isArray(building.boundary_edges) ||
          !building.boundary_edges.length || !building.boundary_edges.every((edge) => Array.isArray(edge) && edge.length === 2 &&
            edge.every(validPoint) && Math.hypot(edge[0][0] - edge[1][0], edge[0][1] - edge[1][1]) > EPS)) {
        throw new Error('Invalid building boundary edges');
      }
      boundaryCount += building.boundary_edges.length;
    }
    for (const part of parts) {
      if (!Array.isArray(part.polygon) || !Array.isArray(part.holes ?? []) || (part.holes ?? []).length > 63) {
        throw new Error(`Invalid building footprint: ${building.id}`);
      }
      let count = 0;
      for (const ring of [part.polygon, ...(part.holes ?? [])]) {
        if (!Array.isArray(ring) || ring.length < 3 || ring.length > 512 || !ring.every(validPoint) ||
            Math.abs(area2(ring)) <= EPS) throw new Error(`Invalid building footprint: ${building.id}`);
        count += ring.length;
        ring.forEach((point) => footprintVertices.add(point.join(',')));
        if (building.roof_fit.model === GRID_MODEL) {
          const { x, y } = building.roof_fit.grid;
          if (x[0] < 0 || y[0] < 0 || x.at(-1) > width - 1 || y.at(-1) > height - 1 ||
              ring.some((p) => p[0] < x[0] || p[0] > x.at(-1) || p[1] < y[0] || p[1] > y.at(-1))) {
            throw new Error('Building roof grid does not cover its footprint');
          }
        }
      }
      if (count > 2048) throw new Error('Building footprint exceeds the complexity budget');
      coordinateEntries += count;
      if (!building.footprint_parts) boundaryCount += count;
    }
    vertices += footprintVertices.size;
  }
  if (vertices > MAX_FOOTPRINT_VERTICES || coordinateEntries > MAX_FOOTPRINT_COORDINATES ||
      boundaryCount > MAX_BOUNDARY_EDGES) throw new Error('Building footprint exceeds the complexity budget');
}

export function createBuildingGeometry(payload, manifest, node) {
  validateBuildingPayload(payload, manifest);
  const { source, world } = manifest;
  const [u0, v0, u1, v1] = node.bounds;
  const bounds = [u0 * (source.width - 1), v0 * (source.height - 1),
    u1 * (source.width - 1), v1 * (source.height - 1)];
  const buffer = () => ({ positions: [], normals: [], uv: [], heights: [], foundations: [], architectural: [],
    ids: [], indices: [], vertices: new Map() });
  const buffers = { roof: buffer(), wall: buffer() };
  let vertexCount = 0, triangleCount = 0;
  let currentRoof, displayRoof;
  const triangle = (kind, points, heights, id, normal, foundation) => {
    if (++triangleCount > MAX_TRIANGLES) throw new Error('Building tile exceeds the mesh complexity budget');
    const buffer = buffers[kind];
    points.forEach(([x, y], i) => {
      const u = x / (source.width - 1), v = y / (source.height - 1);
      const vertexNormal = Array.isArray(normal[0]) ? normal[i] : normal;
      const values = [(u - 0.5) * world.width, (heights[i] - world.height_offset) * world.height_scale,
        (v - 0.5) * world.depth, ...vertexNormal, (u - u0) / (u1 - u0), (v - v0) / (v1 - v0),
        heights[i], evaluatePlane(foundation, [x, y])].map(Math.fround);
      const originalTop = evaluatePlane(currentRoof, [x, y]);
      const alternativeTop = evaluatePlane(displayRoof, [x, y]);
      const fraction = kind === 'roof' ? 1 : originalTop > values[9]
        ? Math.max(0, Math.min(1, (values[8] - values[9]) / (originalTop - values[9]))) : 0;
      values.push(Math.fround(values[9] + fraction * (alternativeTop - values[9])));
      const key = (kind === 'wall' ? values : [...values.slice(0, 3), ...values.slice(6)]).join(',');
      let index = buffer.vertices.get(key);
      if (index === undefined) {
        if (++vertexCount > MAX_VERTICES) throw new Error('Building tile exceeds the mesh complexity budget');
        index = buffer.heights.length;
        buffer.vertices.set(key, index);
        buffer.positions.push(...values.slice(0, 3));
        buffer.normals.push(...values.slice(3, 6));
        buffer.uv.push(...values.slice(6, 8));
        buffer.heights.push(values[8]);
        buffer.foundations.push(values[9]);
        buffer.architectural.push(values[10]);
      }
      buffer.indices.push(index);
    });
    buffer.ids.push(id);
  };
  for (const building of payload.objects) {
    const roof = building.roof_fit, foundation = building.foundation_fit;
    currentRoof = roof;
    displayRoof = architecturalRoof(roof);
    if (roof.grid && [roof.grid.x[0], roof.grid.x.at(-1)].some((x) =>
      [roof.grid.y[0], roof.grid.y.at(-1)].some((y) => evaluatePlane(displayRoof, [x, y]) <= evaluatePlane(foundation, [x, y])))) {
      displayRoof = roof;
    }
    const parts = buildingFootprintParts(building).map((part) => [part.polygon, ...(part.holes ?? [])].map((points, i) => {
      const positive = area2(points) > 0;
      return positive === (i === 0) ? points : [...points].reverse();
    }));
    for (const originalTriangle of roofTriangles(parts, roof, bounds)) {
      const pieces = displayRoof === roof ? [originalTriangle] : roofPieces(originalTriangle, displayRoof, bounds);
      for (const piece of pieces) for (let i = 1; i < piece.length - 1; i += 1) {
        const coordinates = [piece[0], piece[i], piece[i + 1]];
        if (Math.abs(area2(coordinates)) <= EPS) continue;
        if (area2(coordinates) > 0) coordinates.reverse();
        const heights = coordinates.map((point) => evaluatePlane(roof, point));
        if (coordinates.some((point, vertex) => evaluatePlane(foundation, point) > heights[vertex] + EPS)) {
          throw new Error(`Inverted building roof: ${building.id}`);
        }
        triangle('roof', coordinates, heights, building.id, roof.model === GRID_MODEL
          ? coordinates.map((point) => gridNormal(roof, point, source, world)) : roofNormal(roof, coordinates, source, world), foundation);
      }
    }
    const edges = building.boundary_edges ?? parts.flatMap((rings) => rings.flatMap((ring) =>
      ring.map((a, i) => [a, ring[(i + 1) % ring.length]])));
    const wallNormal = boundaryNormals(edges, source, world);
    for (const [edgeIndex, [a, b]] of edges.entries()) {
      if ((Math.abs(a[0] - bounds[2]) < EPS && Math.abs(b[0] - bounds[2]) < EPS && bounds[2] < source.width - 1) ||
          (Math.abs(a[1] - bounds[3]) < EPS && Math.abs(b[1] - bounds[3]) < EPS && bounds[3] < source.height - 1)) continue;
      const interval = clippedEdge(a, b, bounds);
      if (!interval) continue;
      const point = (t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      let ticks = interval;
      const addCrossing = (distance) => {
        const next = [...ticks];
        for (let j = 0; j < ticks.length - 1; j += 1) {
          const start = ticks[j], end = ticks[j + 1];
          const da = distance(point(start)), db = distance(point(end));
          if (da * db < -EPS) next.push(start + (end - start) * da / (da - db));
        }
        ticks = [...new Set(next)].sort((a, b) => a - b);
      };
      if (roof.model === GRID_MODEL) {
        const { x, y } = roof.grid;
        for (const knot of x) addCrossing((p) => p[0] - knot);
        for (const knot of y) addCrossing((p) => p[1] - knot);
        const next = [...ticks];
        for (let j = 0; j < ticks.length - 1; j += 1) {
          const start = ticks[j], end = ticks[j + 1];
          const { ix, iy, dx, dy } = gridCell(roof, point((start + end) / 2));
          const distance = (p) => (p[0] - x[ix]) / dx - (p[1] - y[iy]) / dy;
          const da = distance(point(start)), db = distance(point(end));
          if (da * db < -EPS) next.push(start + (end - start) * da / (da - db));
        }
        ticks = [...new Set(next)].sort((a, b) => a - b);
      }
      for (const fit of new Set([roof, displayRoof])) {
        for (const hinge of fitHinges(fit)) addCrossing((p) => hingeDistance(fit, p, hinge));
      }
      for (const fit of new Set([roof, displayRoof, foundation])) {
        for (const value of fit.height_range) addCrossing((p) => evaluatePlane(fit, p, false) - value);
      }
      const top = ticks.map((t) => [t, evaluatePlane(roof, point(t))]);
      const bottom = ticks.map((t) => [t, evaluatePlane(foundation, point(t))]);
      if (top.some((value, index) => bottom[index][1] > value[1] + EPS)) {
        throw new Error(`Inverted building walls: ${building.id}`);
      }
      if (top.every((value, index) => value[1] - bottom[index][1] < EPS)) continue;
      // Each actual boundary edge is one vertical planar facade. Retain every
      // eave kink, but do not duplicate collinear foundation vertices per roof cell.
      const profile = compactPlanarRing([...top, ...bottom.reverse()]);
      const faces = ShapeUtils.triangulateShape(profile.map((value) => new Vector2(...value)), []);
      for (const face of faces) {
        const polygon = face.map((index) => profile[index]);
        if (Math.abs(area2(polygon)) <= EPS) continue;
        if (area2(polygon) > 0) polygon.reverse();
        triangle('wall', polygon.map(([t]) => point(t)), polygon.map(([, height]) => height),
          building.id, polygon.map(([t]) => wallNormal(edgeIndex, t)), foundation);
      }
    }
  }
  const result = {};
  for (const [kind, buffer] of Object.entries(buffers)) {
    if (!buffer.positions.length) continue;
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(buffer.positions, 3));
    geometry.setAttribute('normal', new Float32BufferAttribute(buffer.normals, 3));
    geometry.setAttribute('tileUV', new Float32BufferAttribute(buffer.uv, 2));
    geometry.setAttribute('nativeHeight', new Float32BufferAttribute(buffer.heights, 1));
    geometry.setAttribute('foundationHeight', new Float32BufferAttribute(buffer.foundations, 1));
    geometry.setAttribute('architecturalHeight', new Float32BufferAttribute(buffer.architectural, 1));
    geometry.setIndex(buffer.indices);
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    geometry.userData.buildingIds = buffer.ids;
    geometry.userData.requiresFlatShading = kind === 'roof';
    result[kind] = geometry;
  }
  return result;
}
