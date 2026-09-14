import { sourceMaskLayout } from './sourceMask.js';

const finite = (value) => typeof value === 'number' && Number.isFinite(value);

export function validateManifest(value) {
  if (!value || value.version !== 1 || !value.source || !value.world ||
      typeof value.scene_id !== 'string' || typeof value.revision !== 'string') {
    throw new Error('Unsupported scene-stream manifest');
  }
  const { source, world, segments, border, height_samples: samples } = value;
  if (source.representation === 'canopy' && (source.units !== 'm' || source.ground_reference?.available !== true ||
      source.reconstruction?.trees?.geometry !== 'ground-separated-canopy')) {
    throw new Error('Canopy geometry requires a declared metric ground reference and separate tree assets');
  }
  if (![source.width, source.height].every((n) => Number.isInteger(n) && n >= 2) ||
      !['m', 'relative'].includes(source.units) ||
      ![world.width, world.depth, world.height_scale].every((n) => finite(n) && n > 0) ||
      !finite(world.height_offset) || segments !== 64 || border !== 1 || samples !== 67) {
    throw new Error('Invalid scene dimensions, units, or tile encoding');
  }
  if (!Array.isArray(value.height_range) || value.height_range.length !== 2 ||
      !value.height_range.every(finite) || value.height_range[0] > value.height_range[1] ||
      !Number.isInteger(value.max_level) || value.max_level < 0 || value.max_level > 10 ||
      !Array.isArray(value.tiles) || !value.tiles.length || value.tiles.length > 100000) {
    throw new Error('Invalid terrain pyramid');
  }
  if (value.prediction && (typeof value.prediction.source_revision !== 'string' ||
      !Array.isArray(value.prediction.height_range) || value.prediction.height_range.length !== 2 ||
      !value.prediction.height_range.every(finite) || value.prediction.height_range[0] > value.prediction.height_range[1])) {
    throw new Error('Invalid original prediction reference');
  }
  const nodes = new Map();
  for (const tile of value.tiles) {
    const n = 2 ** tile.z;
    if (!Number.isInteger(tile.z) || tile.z < 0 || tile.z > value.max_level ||
        !Number.isInteger(tile.x) || !Number.isInteger(tile.y) ||
        tile.x < 0 || tile.y < 0 || tile.x >= n || tile.y >= n ||
        tile.id !== `${tile.z}/${tile.x}/${tile.y}` || nodes.has(tile.id) ||
        ![tile.min_height, tile.max_height, tile.error].every(finite) ||
        tile.min_height > tile.max_height || tile.error < 0 ||
        !Array.isArray(tile.bounds) || tile.bounds.length !== 4 ||
        !Array.isArray(tile.children) || tile.children.length !== (tile.z < value.max_level ? 4 : 0)) {
      throw new Error(`Invalid terrain tile: ${tile.id}`);
    }
    const expected = [tile.x / n, tile.y / n, (tile.x + 1) / n, (tile.y + 1) / n];
    if (tile.bounds.some((coordinate, i) => !finite(coordinate) || Math.abs(coordinate - expected[i]) > 1e-8)) {
      throw new Error(`Misaligned terrain tile: ${tile.id}`);
    }
    const urls = ['height_url', 'color_url', 'objects_url'];
    if (value.prediction) urls.push('prediction_url');
    if (source.reconstruction?.representation === 'terrain-and-building-meshes' && (!tile.ground_url || !tile.meshes_url)) {
      throw new Error(`Missing replacement mesh assets for ${tile.id}`);
    }
    if (tile.ground_url || tile.meshes_url) urls.push('ground_url', 'meshes_url');
    if (source.reconstruction?.trees?.status === 'available' && (!tile.canopy_url || !tile.crowns_url)) {
      throw new Error(`Missing source-bound tree evidence for ${tile.id}`);
    }
    if (tile.canopy_url || tile.crowns_url) urls.push('canopy_url', 'crowns_url');
    if (tile.canopy_color_url) urls.push('canopy_color_url');
    if (source.representation === 'canopy') {
      if (source.reconstruction?.trees?.geometry_parameters?.surface_fallback) {
        const layout = sourceMaskLayout(source, tile.bounds), support = tile.canopy_support;
        if (!support || support.encoding !== 'uint8:0=none,128=crown,255=surface' ||
            support.origin?.[0] !== layout.originX || support.origin?.[1] !== layout.originY ||
            support.size?.[0] !== layout.cols || support.size?.[1] !== layout.rows) {
          throw new Error(`Canopy support metadata missing or misaligned for ${tile.id}`);
        }
        urls.push('canopy_height_url', 'canopy_support_url');
        if (source.reconstruction.trees.geometry_parameters.shell) urls.push('canopy_base_url', 'canopy_shell_url');
      }
      if (source.reconstruction?.trees?.geometry_parameters?.optical_texture && !tile.canopy_color_url) {
        throw new Error(`Source-projected canopy texture missing for ${tile.id}`);
      }
      if (!Number.isInteger(tile.canopy_sampling_side) || tile.canopy_sampling_side < 2 || tile.canopy_sampling_side > 64) {
        throw new Error(`Invalid canopy sampling grid for ${tile.id}`);
      }
      urls.push('foliage_url');
      const bounds = tile.canopy_bounds_px;
      if (tile.canopy_color_url && !bounds) throw new Error(`Canopy texture bounds missing for ${tile.id}`);
      if (bounds && (!Array.isArray(bounds) || bounds.length !== 4 || !bounds.every(finite) ||
          bounds[0] < 0 || bounds[1] < 0 || bounds[2] > source.width - 1 || bounds[3] > source.height - 1 ||
          bounds[0] > expected[0] * (source.width - 1) || bounds[1] > expected[1] * (source.height - 1) ||
          bounds[2] < expected[2] * (source.width - 1) || bounds[3] < expected[3] * (source.height - 1))) {
        throw new Error(`Invalid complete canopy bounds for ${tile.id}`);
      }
    }
    for (const key of urls) {
      if (typeof tile[key] !== 'string' || !tile[key].startsWith('/') || tile[key].startsWith('//')) {
        throw new Error(`Invalid ${key} for ${tile.id}`);
      }
    }
    nodes.set(tile.id, tile);
  }
  if (!nodes.has('0/0/0')) throw new Error('Terrain overview is missing');
  for (const node of nodes.values()) {
    const expected = new Set([0, 1].flatMap((y) =>
      [0, 1].map((x) => `${node.z + 1}/${node.x * 2 + x}/${node.y * 2 + y}`)));
    if (node.children.some((id) => !nodes.has(id) || !expected.delete(id))) {
      throw new Error(`Invalid children for ${node.id}`);
    }
  }
  return nodes;
}

export function tileBounds(node, world, relief = 1, source = null) {
  const [u0, v0, u1, v1] = node.bounds;
  const heightScale = world.height_scale * relief;
  // A source pixel can straddle a tile edge even though its centre has one owner.
  const paddingX = node.foliage_url && source ? world.width / (source.width - 1) * 0.5 : 0;
  const paddingZ = node.foliage_url && source ? world.depth / (source.height - 1) * 0.5 : 0;
  const canopy = source && node.canopy_bounds_px;
  return {
    minX: canopy ? (canopy[0] / (source.width - 1) - 0.5) * world.width : (u0 - 0.5) * world.width - paddingX,
    maxX: canopy ? (canopy[2] / (source.width - 1) - 0.5) * world.width : (u1 - 0.5) * world.width + paddingX,
    minZ: canopy ? (canopy[1] / (source.height - 1) - 0.5) * world.depth : (v0 - 0.5) * world.depth - paddingZ,
    maxZ: canopy ? (canopy[3] / (source.height - 1) - 0.5) * world.depth : (v1 - 0.5) * world.depth + paddingZ,
    minY: (node.min_height - world.height_offset) * heightScale,
    maxY: (node.max_height - world.height_offset) * heightScale,
  };
}

export function boxDistance(point, box) {
  return Math.hypot(
    Math.max(box.minX - point.x, 0, point.x - box.maxX),
    Math.max(box.minY - point.y, 0, point.y - box.maxY),
    Math.max(box.minZ - point.z, 0, point.z - box.maxZ),
  );
}

export function ancestorIds(node) {
  const ids = [];
  let { z, x, y } = node;
  for (;;) {
    ids.push(`${z}/${x}/${y}`);
    if (z === 0) return ids.reverse();
    z -= 1;
    x = Math.floor(x / 2);
    y = Math.floor(y / 2);
  }
}

// A budgeted quadtree cover: replacement happens atomically at a parent, never as
// overlapping high/low-detail meshes. Previously split nodes get hysteresis.
export function selectTiles(nodes, {
  world, source, position, projectionScale, isVisible = () => true,
  maxTiles = 32, pixelError = 3, textureError = 1.5, previousSplits = new Set(), relief = 1, prediction = false,
}) {
  const root = nodes.get('0/0/0');
  const selected = new Map();
  const splits = new Set();
  const score = (node) => {
    const box = tileBounds(node, world, relief, prediction ? null : source);
    if (prediction) box.minY = box.maxY = 0;
    const distance = Math.max(0.02, boxDistance(position, box));
    const scale = projectionScale / distance;
    const geometric = prediction ? 0 : node.error * world.height_scale * relief * scale / pixelError;
    const n = 2 ** node.z;
    const detail = prediction ? 65 : node.canopy_sampling_side ?? 256;
    const colorWidth = Math.min(detail, Math.ceil((source.width - 1) / n) + 1);
    const colorHeight = Math.min(detail, Math.ceil((source.height - 1) / n) + 1);
    const texel = Math.max(
      (box.maxX - box.minX) / Math.max(1, colorWidth - 1),
      (box.maxZ - box.minZ) / Math.max(1, colorHeight - 1),
    ) * scale / textureError;
    return Math.max(geometric, texel);
  };
  if (!isVisible(root)) return { selected, splits, priorities: new Map() };
  const queue = [{ node: root, score: score(root) }];
  selected.set(root.id, root);
  while (queue.length) {
    queue.sort((a, b) => b.score - a.score || a.node.id.localeCompare(b.node.id));
    const candidate = queue.shift();
    const { node } = candidate;
    if (!node.children.length || candidate.score < (previousSplits.has(node.id) ? 0.7 : 1)) continue;
    const children = node.children.map((id) => nodes.get(id)).filter(isVisible);
    if (!children.length || selected.size - 1 + children.length > maxTiles) continue;
    selected.delete(node.id);
    splits.add(node.id);
    for (const child of children) {
      selected.set(child.id, child);
      queue.push({ node: child, score: score(child) });
    }
  }
  const priorities = new Map([['0/0/0', Number.MAX_SAFE_INTEGER]]);
  for (const node of selected.values()) {
    for (const id of ancestorIds(node)) {
      const ancestor = nodes.get(id);
      priorities.set(id, Math.max(priorities.get(id) ?? 0, 10000 / (ancestor.z + 1) + score(node)));
    }
  }
  return { selected, splits, priorities };
}

export function availableCover(nodes, desired, isLoaded) {
  if (!desired.size) return [];
  const needed = new Set();
  for (const node of desired.values()) {
    for (const id of ancestorIds(node)) needed.add(id);
  }
  const visit = (id) => {
    if (!needed.has(id)) return [];
    const node = nodes.get(id);
    if (!desired.has(id)) {
      const children = node.children.map(visit);
      if (children.every((result) => result !== null)) return children.flat();
    }
    return isLoaded(id) ? [id] : null;
  };
  return visit('0/0/0') ?? [];
}

export function sampleGrid(data, size, x, y) {
  x = Math.max(0, Math.min(size - 1, x));
  y = Math.max(0, Math.min(size - 1, y));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(x0 + 1, size - 1), y1 = Math.min(y0 + 1, size - 1);
  const fx = x - x0, fy = y - y0;
  return (data[y0 * size + x0] * (1 - fx) + data[y0 * size + x1] * fx) * (1 - fy) +
    (data[y1 * size + x0] * (1 - fx) + data[y1 * size + x1] * fx) * fy;
}
