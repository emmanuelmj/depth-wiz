import {
  Group, BufferGeometry, Float32BufferAttribute, LineSegments, LineBasicNodeMaterial,
} from 'three/webgpu';

const boundaryMaterial = new LineBasicNodeMaterial({ vertexColors: true, transparent: true, opacity: 0.9 });
boundaryMaterial.depthWrite = false;
const MAX_EDGE_SEGMENTS = 8;

function validate(payload, source) {
  if (!payload || !Array.isArray(payload.objects) || payload.objects.length > 2048) {
    throw new Error('Invalid object-boundary tile');
  }
  const validRing = (ring) => Array.isArray(ring) && ring.length >= 3 && ring.length <= 512 &&
    ring.every((point) => Array.isArray(point) && point.length === 2 && point.every(Number.isFinite) &&
      point[0] >= 0 && point[0] <= source.width - 1 && point[1] >= 0 && point[1] <= source.height - 1);
  const validHeights = (heights, ring) => Array.isArray(heights) && heights.length === ring.length &&
    heights.every(Number.isFinite);
  for (const object of payload.objects) {
    if (!object || !['building', 'tree', 'vegetation', 'road', 'ground', 'water'].includes(object.kind) ||
        !validRing(object.polygon)) {
      throw new Error(`Invalid object boundary: ${object?.id}`);
    }
    if (object.vertex_heights) {
      if (!validHeights(object.vertex_heights, object.polygon)) throw new Error(`Invalid boundary heights: ${object.id}`);
    } else if (!Number.isFinite(object.base_height) || !Number.isFinite(object.top_height) ||
        object.top_height < object.base_height) {
      throw new Error(`Missing boundary heights: ${object.id}`);
    }
    if (object.holes && (!Array.isArray(object.holes) || object.holes.length > 32 ||
        object.holes.some((ring, i) => !validRing(ring) || !validHeights(object.hole_vertex_heights?.[i], ring)) ||
        object.holes.reduce((sum, ring) => sum + ring.length, object.polygon.length) > 2048)) {
      throw new Error(`Invalid boundary holes: ${object.id}`);
    }
  }
}

export function estimateObjectBytes(payload, manifest) {
  validate(payload, manifest.source);
  // Two endpoints with position/color, retained on CPU and GPU, subdivided so
  // annotations follow the displayed surface rather than cut through it.
  return payload.objects.reduce((sum, object) => sum +
    (object.polygon.length + (object.holes ?? []).reduce((count, ring) => count + ring.length, 0)) *
    MAX_EDGE_SEGMENTS * 96, 0);
}

export function buildObjects(payload, manifest, unusedMaterial, sampleWorldHeight = null) {
  validate(payload, manifest.source);
  const { source, world } = manifest;
  const group = new Group();
  group.name = 'InputObjectBoundaries';
  const positions = [], colors = [];
  const append = (x, y, nativeHeight, color) => {
    const wx = (x / (source.width - 1) - 0.5) * world.width;
    const wz = (y / (source.height - 1) - 0.5) * world.depth;
    const sampled = sampleWorldHeight?.(wx, wz);
    const elevation = Number.isFinite(sampled) ? sampled :
      (nativeHeight - world.height_offset) * world.height_scale;
    positions.push(wx, elevation + 0.02, wz);
    colors.push(...color);
  };
  for (const object of payload.objects) {
    const color = object.kind === 'building' ? [0.1, 0.85, 1] :
      object.kind === 'road' ? [1, 0.75, 0.25] :
      object.kind === 'water' ? [0.25, 0.55, 1] : [0.45, 0.85, 0.35];
    const rings = [{ points: object.polygon, heights: object.vertex_heights },
      ...(object.holes ?? []).map((points, i) => ({ points, heights: object.hole_vertex_heights[i] }))];
    for (const { points, heights } of rings) {
      points.forEach((a, i) => {
        const next = (i + 1) % points.length;
        const b = points[next];
        const za = heights?.[i] ?? object.top_height;
        const zb = heights?.[next] ?? object.top_height;
        const count = Math.min(MAX_EDGE_SEGMENTS, Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 2)));
        for (let j = 0; j < count; j += 1) {
          for (const t of [j / count, (j + 1) / count]) {
            append(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, za + (zb - za) * t, color);
          }
        }
      });
    }
  }
  let geometry, material;
  if (positions.length) {
    geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    material = boundaryMaterial.clone();
    const lines = new LineSegments(geometry, material);
    lines.name = 'SurfaceObjectBoundaries';
    group.add(lines);
  }
  return {
    group, objects: payload.objects.length, bytes: positions.length * 4 * 4,
    dispose() {
      group.removeFromParent();
      material?.dispose();
      if (geometry) {
        geometry.dispose();
        for (const name of Object.keys(geometry.attributes)) geometry.deleteAttribute(name);
      }
      group.clear();
    },
  };
}
