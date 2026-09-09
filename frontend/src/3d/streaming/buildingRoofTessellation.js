import { ShapeUtils, Vector2 } from 'three/webgpu';

const EPS = 1e-8;
const MAX_EDGES = 131072;
const area = (ring) => ring.reduce((sum, a, i) => {
  const b = ring[(i + 1) % ring.length];
  return sum + a[0] * b[1] - b[0] * a[1];
}, 0) / 2;
const fan = (pieces) => pieces.flatMap((piece) => piece.slice(1, -1).map((point, i) => [piece[0], point, piece[i + 2]]))
  .filter((triangle) => Math.abs(area(triangle)) > EPS);
const pointKey = (point) => point.map((value) => Math.round(value / EPS)).join(',');

function inside(point, ring) {
  let result = false;
  for (let i = 0; i < ring.length; i += 1) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    if ((a[1] > point[1]) !== (b[1] > point[1]) &&
        point[0] < a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])) result = !result;
  }
  return result;
}

export function compactPlanarRing(ring) {
  let changed = true;
  while (changed && ring.length > 3) {
    changed = false;
    ring = ring.filter((point, i) => {
      const before = ring[(i + ring.length - 1) % ring.length], after = ring[(i + 1) % ring.length];
      const ax = point[0] - before[0], ay = point[1] - before[1];
      const bx = after[0] - point[0], by = after[1] - point[1];
      const straight = Math.abs(ax * by - ay * bx) <= EPS * (Math.hypot(ax, ay) + Math.hypot(bx, by)) * 2 &&
        ax * bx + ay * by >= 0;
      changed ||= straight;
      return !straight;
    });
  }
  return ring;
}

export function triangulateCoplanarPieces(pieces) {
  if (pieces.length < 2) return fan(pieces);
  const edges = new Map(), coordinates = new Map(), axial = new Map();
  const addEdge = (start, end) => {
    const key = `${start}/${end}`, reverse = `${end}/${start}`;
    if (edges.has(reverse)) edges.delete(reverse);
    else if (edges.has(key)) return false;
    else edges.set(key, { start, end, key });
    return true;
  };
  let work = 0;
  for (const raw of pieces) {
    const piece = area(raw) < 0 ? [...raw].reverse() : raw;
    for (let i = 0; i < piece.length; i += 1) {
      const a = piece[i], b = piece[(i + 1) % piece.length];
      const start = pointKey(a), end = pointKey(b);
      if (start === end) continue;
      if (++work > MAX_EDGES) throw new Error('Building roof exceeds the coplanar tessellation work budget');
      if (!coordinates.has(start)) coordinates.set(start, a);
      if (!coordinates.has(end)) coordinates.set(end, b);
      const first = start.split(',').map(Number), last = end.split(',').map(Number);
      const axis = first[0] === last[0] ? 1 : first[1] === last[1] ? 0 : -1;
      if (axis < 0) {
        if (!addEdge(start, end)) return fan(pieces);
      } else {
        const line = `${axis}:${first[1 - axis]}`;
        if (!axial.has(line)) axial.set(line, new Map());
        const events = axial.get(line);
        for (const [at, key, delta] of [[first[axis], start, 1], [last[axis], end, -1]]) {
          if (!events.has(at)) events.set(at, { key, delta: 0 });
          events.get(at).delta += delta;
        }
      }
    }
  }
  // Partition seams may have T-junctions. Split collinear edge intervals before
  // cancellation so a long edge cancels its several shorter neighbors exactly.
  for (const events of axial.values()) {
    const ordered = [...events.entries()].sort((a, b) => a[0] - b[0]);
    let winding = 0;
    for (let i = 0; i < ordered.length; i += 1) {
      winding += ordered[i][1].delta;
      if (Math.abs(winding) > 1) return fan(pieces);
      if (!winding || i + 1 === ordered.length) continue;
      const a = ordered[i][1].key, b = ordered[i + 1][1].key;
      if (!addEdge(winding > 0 ? a : b, winding > 0 ? b : a)) return fan(pieces);
    }
    if (winding) return fan(pieces);
  }
  const outgoing = new Map();
  for (const edge of edges.values()) {
    if (!outgoing.has(edge.start)) outgoing.set(edge.start, []);
    outgoing.get(edge.start).push(edge);
  }
  const rings = [];
  while (edges.size) {
    const start = edges.values().next().value.start;
    const visited = new Set(), ring = [];
    let current = start;
    do {
      if (visited.has(current)) return fan(pieces);
      visited.add(current);
      ring.push(coordinates.get(current));
      const candidates = outgoing.get(current)?.filter((candidate) => edges.has(candidate.key)) ?? [];
      if (ring.length > 1 && candidates.length > 1) {
        const previous = ring[ring.length - 2], point = coordinates.get(current);
        const dx = point[0] - previous[0], dy = point[1] - previous[1];
        const turn = (candidate) => {
          const end = coordinates.get(candidate.end), ex = end[0] - point[0], ey = end[1] - point[1];
          return Math.atan2(dx * ey - dy * ex, dx * ex + dy * ey);
        };
        candidates.sort((a, b) => turn(b) - turn(a));
      }
      const edge = candidates[0];
      if (!edge) return fan(pieces);
      edges.delete(edge.key);
      current = edge.end;
    } while (current !== start);
    const reduced = compactPlanarRing(ring);
    if (reduced.length >= 3 && Math.abs(area(reduced)) > EPS) rings.push(reduced);
  }
  const shapes = rings.filter((ring) => area(ring) > 0).map((polygon) => ({ polygon, holes: [] }));
  for (const hole of rings.filter((ring) => area(ring) < 0)) {
    const candidates = shapes.filter((shape) => inside(hole[0], shape.polygon))
      .sort((a, b) => area(a.polygon) - area(b.polygon));
    if (!candidates.length) return fan(pieces);
    candidates[0].holes.push(hole);
  }
  const triangles = shapes.flatMap(({ polygon, holes }) => {
    const points = [polygon, ...holes].flat();
    return ShapeUtils.triangulateShape(polygon.map((point) => new Vector2(...point)),
      holes.map((hole) => hole.map((point) => new Vector2(...point)))).map((face) => face.map((index) => points[index]));
  });
  const before = pieces.reduce((sum, piece) => sum + Math.abs(area(piece)), 0);
  const after = triangles.reduce((sum, triangle) => sum + Math.abs(area(triangle)), 0);
  // A failed polygon union never becomes a hull or filled courtyard: keep the
  // original exact clipped roof pieces, subject to the same renderer mesh caps.
  return Math.abs(before - after) <= Math.max(1e-7, before * EPS) ? triangles : fan(pieces);
}
