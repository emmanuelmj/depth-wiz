import { Vector3 } from 'three/webgpu';

const REACH_PX = 3;
const CORNER_EDGE_PX = 4;

export function boundaryNormals(edges, source, world) {
  const starts = new Map(), ends = new Map();
  const key = (point) => point.join(',');
  const append = (map, point, index) => {
    const id = key(point);
    if (!map.has(id)) map.set(id, []);
    map.get(id).push(index);
  };
  const lengths = edges.map(([a, b], index) => {
    append(starts, a, index);
    append(ends, b, index);
    return Math.hypot(b[0] - a[0], b[1] - a[1]);
  });
  const hardCorner = (first, second) => {
    if (lengths[first] < CORNER_EDGE_PX || lengths[second] < CORNER_EDGE_PX) return false;
    const [a, b] = edges[first], [c, d] = edges[second];
    return ((b[0] - a[0]) * (d[0] - c[0]) + (b[1] - a[1]) * (d[1] - c[1])) /
      (lengths[first] * lengths[second]) < Math.SQRT1_2;
  };
  const sample = (index, fraction, direction) => {
    let remaining = REACH_PX;
    for (let step = 0; step < 64; step += 1) {
      const [a, b] = edges[index], length = lengths[index];
      const available = (direction > 0 ? 1 - fraction : fraction) * length;
      if (remaining <= available) {
        const t = fraction + direction * remaining / length;
        return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      }
      remaining -= available;
      const endpoint = direction > 0 ? b : a;
      const candidates = (direction > 0 ? starts : ends).get(key(endpoint));
      if (candidates?.length !== 1 || hardCorner(index, candidates[0])) return endpoint;
      index = candidates[0];
      fraction = direction > 0 ? 0 : 1;
    }
    return edges[index][direction > 0 ? 1 : 0];
  };
  return (index, fraction) => {
    const a = sample(index, fraction, -1), b = sample(index, fraction, 1);
    let dx = b[0] - a[0], dy = b[1] - a[1];
    if (Math.hypot(dx, dy) < 1e-8) {
      dx = edges[index][1][0] - edges[index][0][0];
      dy = edges[index][1][1] - edges[index][0][1];
    }
    return new Vector3(dy * world.depth / (source.height - 1), 0,
      -dx * world.width / (source.width - 1)).normalize().toArray();
  };
}
