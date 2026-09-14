import { BufferGeometry, Color, Float32BufferAttribute, SRGBColorSpace, Vector3 } from 'three/webgpu';

export const MAX_CROWN_RADIUS_PX = 32;
export const MAX_SOURCE_SAMPLES = 512 * 49 + 48 * 48;
export const MAX_TOP_TRIANGLES = 512 * 72 + 48 * 48 * 2;
export const SAMPLE_ENCODING = ['x_px', 'y_px', 'ground_native', 'top_native', 'r', 'g', 'b'];
export const LEGACY_ENCODING = ['x_px', 'y_px', 'ground_native', 'top_native', 'radius_px', 'r', 'g', 'b'];

const area = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const indexIn = (n, array) => Number.isInteger(n) && n >= 0 && n < array.length;

export function trianglePatchCount(faces) {
  const parents = Uint32Array.from({ length: faces.length }, (_, i) => i), edges = new Map();
  let count = faces.length;
  const root = (start) => {
    let i = start;
    while (parents[i] !== i) { parents[i] = parents[parents[i]]; i = parents[i]; }
    return i;
  };
  for (let i = 0; i < faces.length; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      const a = faces[i][j], b = faces[i][(j + 1) % 3];
      const key = a < b ? `${a}/${b}` : `${b}/${a}`;
      if (!edges.has(key)) edges.set(key, i);
      const first = root(i), second = root(edges.get(key));
      if (first !== second) { parents[first] = second; count -= 1; }
    }
  }
  return count;
}

function topology(faces, samples, center = null) {
  const edges = new Map(), used = new Set(), adjacent = new Map(), unique = new Set();
  for (const face of faces) {
    if (!Array.isArray(face) || face.length !== 3 || new Set(face).size !== 3 ||
        !face.every((i) => indexIn(i, samples)) || area(...face.map((i) => samples[i])) <= 0) {
      throw new Error('Invalid connected canopy triangle');
    }
    const key = [...face].sort((a, b) => a - b).join('/');
    if (unique.has(key)) throw new Error('Duplicate connected canopy triangle');
    unique.add(key);
    for (let i = 0; i < 3; i += 1) {
      const a = face[i], b = face[(i + 1) % 3];
      used.add(a);
      if (!adjacent.has(a)) adjacent.set(a, new Set());
      adjacent.get(a).add(b);
      const edge = a < b ? `${a}/${b}` : `${b}/${a}`;
      if (!edges.has(edge)) edges.set(edge, []);
      edges.get(edge).push([a, b]);
    }
  }
  for (const owners of edges.values()) {
    if (owners.length > 2 || (owners.length === 2 && owners[0][0] === owners[1][0])) {
      throw new Error('Non-manifold connected canopy surface');
    }
  }
  if (center !== null) {
    const seen = new Set(), pending = [center];
    while (pending.length) {
      const next = pending.pop();
      if (seen.has(next)) continue;
      seen.add(next);
      for (const neighbor of adjacent.get(next) ?? []) pending.push(neighbor);
    }
    if (seen.size !== used.size || !used.has(center)) throw new Error('Disconnected candidate crown');
    const boundaryDegrees = new Map();
    for (const owners of edges.values()) {
      if (owners.length !== 1) continue;
      for (const index of owners[0]) boundaryDegrees.set(index, (boundaryDegrees.get(index) ?? 0) + 1);
    }
    if (!boundaryDegrees.size || [...boundaryDegrees.values()].some((degree) => degree !== 2)) {
      throw new Error('Invalid candidate crown boundary');
    }
  }
  return { used, boundary: [...edges.values()].filter((owners) => owners.length === 1).map((owners) => owners[0]) };
}

function splitVertexFans(samples, faces) {
  const parents = Uint32Array.from({ length: faces.length * 3 }, (_, i) => i);
  const edges = new Map();
  const root = (start) => {
    let i = start;
    while (parents[i] !== i) { parents[i] = parents[parents[i]]; i = parents[i]; }
    return i;
  };
  for (let face = 0; face < faces.length; face += 1) {
    for (let corner = 0; corner < 3; corner += 1) {
      const next = (corner + 1) % 3, a = faces[face][corner], b = faces[face][next];
      const key = a < b ? `${a}/${b}` : `${b}/${a}`;
      const ends = a < b ? [face * 3 + corner, face * 3 + next] : [face * 3 + next, face * 3 + corner];
      const previous = edges.get(key);
      if (previous) {
        for (let side = 0; side < 2; side += 1) parents[root(ends[side])] = root(previous[side]);
      } else edges.set(key, ends);
    }
  }
  const observations = [], vertices = new Map();
  const triangles = faces.map((face, index) => face.map((sample, corner) => {
    const fan = root(index * 3 + corner);
    if (!vertices.has(fan)) {
      vertices.set(fan, observations.length);
      observations.push(samples[sample]);
    }
    return vertices.get(fan);
  }));
  return { samples: observations, faces: triangles };
}

export function validateConnected(payload, manifest, node, owned, validHeight) {
  const samples = payload.samples;
  if (payload.geometry !== 'connected-source-envelopes' ||
      payload.ownership !== 'source-centre-owned-complete-envelope' ||
      JSON.stringify(payload.sample_encoding) !== JSON.stringify(SAMPLE_ENCODING) ||
      samples.length > MAX_SOURCE_SAMPLES || !Array.isArray(payload.crowns) || payload.crowns.length > 512 ||
      !Array.isArray(payload.cluster_triangles) || payload.cluster_triangles.length > 48 * 48 * 2 ||
      !Number.isInteger(payload.unresolved_source_pixels) || payload.unresolved_source_pixels < 0 ||
      payload.unresolved_source_pixels > manifest.source.width * manifest.source.height) {
    throw new Error('Invalid connected canopy encoding');
  }
  const bounds = payload.bounds;
  const { source } = manifest;
  if (!bounds || bounds.padding_px !== MAX_CROWN_RADIUS_PX ||
      !Array.isArray(bounds.bounds_px) || bounds.bounds_px.length !== 4 || !bounds.bounds_px.every(Number.isFinite) ||
      bounds.bounds_px[0] < 0 || bounds.bounds_px[1] < 0 ||
      bounds.bounds_px[2] > source.width - 1 || bounds.bounds_px[3] > source.height - 1 ||
      bounds.bounds_px[0] > bounds.bounds_px[2] || bounds.bounds_px[1] > bounds.bounds_px[3] ||
      !((bounds.min_height === null && bounds.max_height === null && !samples.length) ||
        (Number.isFinite(bounds.min_height) && Number.isFinite(bounds.max_height) &&
          bounds.min_height <= bounds.max_height))) {
    throw new Error('Invalid connected canopy bounds');
  }
  const points = new Set();
  if (payload.display_tops !== undefined && (!Array.isArray(payload.display_tops) ||
      payload.display_tops.length !== samples.length || payload.display_tops.some((height, i) =>
        !Number.isFinite(height) || height <= samples[i]?.[2] || height > bounds.max_height + 1e-4))) {
    throw new Error('Invalid estimated canopy display heights');
  }
  if (payload.display_bases !== undefined && (!Array.isArray(payload.display_bases) ||
      payload.display_bases.length !== samples.length || payload.display_bases.some((height, i) =>
        !Number.isFinite(height) || height < samples[i]?.[2] ||
        height > (payload.display_tops?.[i] ?? samples[i]?.[3])))) {
    throw new Error('Invalid estimated canopy underside heights');
  }
  for (const item of samples) {
    if (!Array.isArray(item) || item.length !== 7 || !item.every(Number.isFinite) ||
        !Number.isInteger(item[0]) || !Number.isInteger(item[1]) ||
        item[0] < bounds.bounds_px[0] || item[0] > bounds.bounds_px[2] ||
        item[1] < bounds.bounds_px[1] || item[1] > bounds.bounds_px[3] ||
        !validHeight(item[2], item[3]) || item[2] < bounds.min_height - 1e-4 || item[3] > bounds.max_height + 1e-4 ||
        item.slice(4).some((c) => !Number.isInteger(c) || c < 0 || c > 255)) {
      throw new Error('Invalid source-bound canopy observation');
    }
    const key = `${item[0]}/${item[1]}`;
    if (points.has(key)) throw new Error('Duplicate source-bound canopy observation');
    points.add(key);
  }
  const used = new Set(), crowns = new Map();
  let triangleCount = payload.cluster_triangles.length;
  for (const crown of payload.crowns) {
    if (!crown || !/^[a-f0-9]{20}$/.test(crown.id) || crowns.has(crown.id) || crown.estimated !== true ||
        !Array.isArray(crown.source_pixel) || crown.source_pixel.length !== 2 || !owned(...crown.source_pixel) ||
        !indexIn(crown.center, samples) || crown.source_pixel.some((v, i) => v !== samples[crown.center][i]) ||
        !Array.isArray(crown.triangles) || !crown.triangles.length || crown.triangles.length > 72 ||
        !Array.isArray(crown.bounds_px) || crown.bounds_px.length !== 4 || !crown.bounds_px.every(Number.isFinite)) {
      throw new Error('Invalid source-supported crown');
    }
    const { used: indices } = topology(crown.triangles, samples, crown.center);
    if (indices.size > 49) throw new Error('Candidate crown exceeds its vertex budget');
    const xs = [...indices].map((i) => samples[i][0]), ys = [...indices].map((i) => samples[i][1]);
    const actual = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    if (actual.some((v, i) => v !== crown.bounds_px[i])) throw new Error('Crown bounds omit its geometry');
    for (const i of indices) {
      if (used.has(i) || Math.abs(samples[i][0] - crown.source_pixel[0]) > MAX_CROWN_RADIUS_PX ||
          Math.abs(samples[i][1] - crown.source_pixel[1]) > MAX_CROWN_RADIUS_PX) {
        throw new Error('Crown crosses its source ownership or footprint limit');
      }
      used.add(i);
    }
    crowns.set(crown.id, { crown, indices });
    triangleCount += crown.triangles.length;
  }
  const cluster = topology(payload.cluster_triangles, samples);
  if (cluster.used.size > 48 * 48 || triangleCount > MAX_TOP_TRIANGLES) {
    throw new Error('Connected canopy exceeds its triangle budget');
  }
  for (const i of cluster.used) {
    if (used.has(i) || !owned(samples[i][0], samples[i][1])) {
      throw new Error('Unresolved canopy crosses its tile or crown ownership');
    }
    used.add(i);
  }
  if (used.size !== samples.length) throw new Error('Orphaned canopy observation');
  const ids = new Set();
  for (const trunk of payload.trunks) {
    const supported = crowns.get(trunk?.id);
    if (!supported || ids.has(trunk.id) || trunk.estimated !== true ||
        !Array.isArray(trunk.source_pixel) || trunk.source_pixel.length !== 2 ||
        trunk.source_pixel.some((v, i) => v !== supported.crown.source_pixel[i]) ||
        !validHeight(trunk.ground_height, trunk.top_height) ||
        trunk.ground_height !== samples[supported.crown.center][2] || trunk.top_height !== samples[supported.crown.center][3] ||
        !Number.isFinite(trunk.radius_px) || trunk.radius_px <= 0 || trunk.radius_px > 0.5 ||
        !Array.isArray(trunk.branch_samples) || trunk.branch_samples.length > 3 ||
        new Set(trunk.branch_samples).size !== trunk.branch_samples.length ||
        trunk.branch_samples.some((i) => !supported.indices.has(i) || i === supported.crown.center)) {
      throw new Error('Estimated anatomy is not attached to a supported crown');
    }
    if (trunk.display_top_height !== undefined && (!Number.isFinite(trunk.display_top_height) ||
        trunk.display_top_height <= trunk.ground_height || trunk.display_top_height > bounds.max_height + 1e-4)) {
      throw new Error('Invalid estimated stem display height');
    }
    if (trunk.display_base_height !== undefined && (!Number.isFinite(trunk.display_base_height) ||
        trunk.display_base_height < trunk.ground_height ||
        trunk.display_base_height > (trunk.display_top_height ?? trunk.top_height))) {
      throw new Error('Invalid estimated stem attachment height');
    }
    ids.add(trunk.id);
  }
  if (ids.size !== crowns.size) throw new Error('Connected crown is missing its estimated stem');
  if (payload.display_counts !== undefined) {
    const counts = payload.display_counts;
    if (!counts || typeof counts !== 'object' || Array.isArray(counts) ||
        counts.source_observations !== samples.length || counts.crown_envelopes !== crowns.size ||
        counts.estimated_stems !== ids.size ||
        counts.estimated_branches !== payload.trunks.reduce((n, trunk) => n + trunk.branch_samples.length, 0) ||
        counts.unresolved_patches !== trianglePatchCount(payload.cluster_triangles) ||
        counts.unresolved_top_triangles !== payload.cluster_triangles.length) {
      throw new Error('Canopy display counts do not describe its source geometry');
    }
  }
  if (node.canopy_bounds_px && bounds.bounds_px.some((v, i) =>
    i < 2 ? v < node.canopy_bounds_px[i] - 1e-6 : v > node.canopy_bounds_px[i] + 1e-6)) {
    throw new Error('Canopy geometry exceeds its manifest culling bounds');
  }
}

export function profileHeight(points, faces, x, y) {
  for (const [ia, ib, ic] of faces) {
    const a = points.get(ia), b = points.get(ib), c = points.get(ic);
    const det = area(a, b, c);
    const u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det;
    const v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / det;
    if (u >= -1e-7 && v >= -1e-7 && u + v <= 1 + 1e-7) return a[2] * (1 - u - v) + b[2] * u + c[2] * v;
  }
  return null;
}

function profileFits(top, bottom, faces) {
  for (const p of bottom.values()) {
    const height = profileHeight(top, faces, p[0], p[1]);
    if (height === null || p[2] > height - 1e-5) return false;
  }
  for (const p of top.values()) {
    const height = profileHeight(bottom, faces, p[0], p[1]);
    if (height !== null && height > p[2] - 1e-5) return false;
  }
  const edges = new Map();
  for (const face of faces) {
    for (let i = 0; i < 3; i += 1) {
      const a = face[i], b = face[(i + 1) % 3];
      edges.set(a < b ? `${a}/${b}` : `${b}/${a}`, [a, b]);
    }
  }
  // The gap between two piecewise-linear surfaces is bounded at vertices
  // and projected edge intersections, not merely at their own sample points.
  for (const [ia, ib] of edges.values()) {
    const a = top.get(ia), b = top.get(ib), dx = b[0] - a[0], dy = b[1] - a[1];
    for (const [ic, id] of edges.values()) {
      const c = bottom.get(ic), d = bottom.get(id), ex = d[0] - c[0], ey = d[1] - c[1];
      const det = dx * ey - dy * ex;
      if (Math.abs(det) < 1e-9) continue;
      const u = ((c[0] - a[0]) * ey - (c[1] - a[1]) * ex) / det;
      const v = ((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) / det;
      if (u < 0 || u > 1 || v < 0 || v > 1) continue;
      if (c[2] + (d[2] - c[2]) * v > a[2] + (b[2] - a[2]) * u - 1e-5) return false;
    }
  }
  return true;
}

export function fittedCrownProfile(samples, faces, center, branchSamples = []) {
  const used = new Set(faces.flat()), middle = samples[center];
  const radius = Math.max(1, ...[...used].map((i) =>
    Math.hypot(samples[i][0] - middle[0], samples[i][1] - middle[1])));
  const top = new Map([...used].map((i) => [i, [samples[i][0], samples[i][1], samples[i][3]]]));
  for (const contraction of [0.78, 0.89, 1]) {
    const bottom = new Map();
    for (const i of used) {
      const [x, y, ground, height] = samples[i];
      const fraction = 0.55 + 0.18 * Math.hypot(x - middle[0], y - middle[1]) / radius;
      bottom.set(i, [middle[0] + (x - middle[0]) * contraction, middle[1] + (y - middle[1]) * contraction,
        ground + (height - ground) * fraction]);
    }
    if (contraction === 1 || (profileFits(top, bottom, faces) && branchSamples.every((i) =>
      profileHeight(bottom, faces, samples[i][0], samples[i][1]) !== null))) {
      return { top, bottom, contraction };
    }
  }
}

class GeometryPart {
  constructor(kind, manifest) {
    this.kind = kind;
    this.manifest = manifest;
    this.positions = [];
    this.heights = [];
    this.colors = [];
    this.sourcePixels = [];
    this.sourceHeights = [];
    this.sourceUV = [];
    this.indices = [];
    this.parts = [];
    this.color = new Color();
  }

  vertex(point, sample) {
    const { source, world } = this.manifest;
    const id = this.heights.length;
    this.positions.push((point[0] / (source.width - 1) - 0.5) * world.width,
      (point[1] - world.height_offset) * world.height_scale,
      (point[2] / (source.height - 1) - 0.5) * world.depth);
    this.heights.push(point[1]);
    this.color.setRGB(sample[4] / 255, sample[5] / 255, sample[6] / 255, SRGBColorSpace);
    this.colors.push(this.color.r, this.color.g, this.color.b);
    this.sourcePixels.push(sample[0], sample[1]);
    this.sourceHeights.push(sample[3]);
    this.sourceUV.push(point[0] / (source.width - 1), point[2] / (source.height - 1));
    return id;
  }

  envelope(samples, faces, { id = null, center = null, estimatedKind, legacy = false, branchSamples = [] } = {}) {
    if (center === null) {
      // Patches touching at only one pixel must not share a four-sided vertical seam.
      const separated = splitVertexFans(samples, faces);
      samples = separated.samples;
      faces = separated.faces;
    }
    const { used, boundary } = topology(faces, samples);
    const top = new Map(), bottom = new Map();
    const profile = center === null ? null : fittedCrownProfile(samples, faces, center, branchSamples);
    const start = this.indices.length / 3;
    for (const i of used) {
      const sample = samples[i], [x, y, ground, height] = sample;
      const observation = legacy ? samples[center] : sample;
      top.set(i, this.vertex([x, height, y], observation));
      const lower = profile?.bottom.get(i) ?? [x, y, ground + (height - ground) * 0.8];
      bottom.set(i, this.vertex([lower[0], lower[2], lower[1]], observation));
    }
    for (const [a, b, c] of faces) {
      this.indices.push(top.get(a), top.get(c), top.get(b), bottom.get(a), bottom.get(b), bottom.get(c));
    }
    for (const [a, b] of boundary) {
      this.indices.push(top.get(a), top.get(b), bottom.get(a), top.get(b), bottom.get(b), bottom.get(a));
    }
    this.parts.push({ start, count: this.indices.length / 3 - start, id, estimatedKind,
      lowerRadialFraction: profile?.contraction ?? 1 });
    return profile;
  }

  segment(start, end, radius, sampleA, sampleB, id, estimatedKind) {
    const a = new Vector3(...start), b = new Vector3(...end);
    const direction = b.clone().sub(a).normalize();
    const side = new Vector3().crossVectors(direction, new Vector3(0, 1, 0));
    if (side.lengthSq() < 1e-8) side.set(1, 0, 0);
    else side.normalize();
    const other = new Vector3().crossVectors(direction, side).normalize();
    const rings = [[], []], steps = 6, first = this.indices.length / 3;
    for (let ring = 0; ring < 2; ring += 1) {
      for (let i = 0; i < steps; i += 1) {
        const angle = i / steps * Math.PI * 2, r = radius * (ring ? 0.55 : 1);
        const point = (ring ? b : a).clone().addScaledVector(side, Math.cos(angle) * r)
          .addScaledVector(other, Math.sin(angle) * r);
        rings[ring].push(this.vertex(point.toArray(), ring ? sampleB : sampleA));
      }
    }
    const capA = this.vertex(start, sampleA), capB = this.vertex(end, sampleB);
    for (let i = 0; i < steps; i += 1) {
      const j = (i + 1) % steps, [lower, upper] = rings;
      this.indices.push(lower[i], lower[j], upper[i], lower[j], upper[j], upper[i],
        capA, lower[j], lower[i], capB, upper[i], upper[j]);
    }
    this.parts.push({ start: first, count: this.indices.length / 3 - first, id, estimatedKind });
  }

  finish() {
    if (!this.indices.length) return null;
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute('nativeHeight', new Float32BufferAttribute(this.heights, 1));
    geometry.setAttribute('sampleColor', new Float32BufferAttribute(this.colors, 3));
    geometry.setAttribute('sourcePixel', new Float32BufferAttribute(this.sourcePixels, 2));
    geometry.setAttribute('sourceHeight', new Float32BufferAttribute(this.sourceHeights, 1));
    geometry.setAttribute('sourceUV', new Float32BufferAttribute(this.sourceUV, 2));
    geometry.setIndex(this.indices);
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return { kind: this.kind, geometry, parts: this.parts };
  }
}

export function connectedGeometry(payload, manifest, { includeClusters = true, includeCrownEnvelopes = true } = {}) {
  const foliage = new GeometryPart('foliage', manifest), cluster = new GeometryPart('cluster', manifest);
  const trunks = new GeometryPart('trunk', manifest), branches = new GeometryPart('branch', manifest);
  const profiles = new Map();
  const stems = new Map(payload.trunks.map((trunk) => [trunk.id, trunk]));
  const displaySamples = payload.display_tops
    ? payload.samples.map((sample, i) => [sample[0], sample[1], sample[2], payload.display_tops[i], ...sample.slice(4)])
    : payload.samples;
  if (payload.version === 1) {
    // Old revisioned packets only prove a conservative sample footprint. Keep
    // their closed envelopes explicitly legacy; do not infer new tree centres.
    for (const [x, y, ground, height, radius, r, g, b] of payload.samples) {
      const points = [[x, y, ground, height, r, g, b]];
      for (let i = 0; i < 12; i += 1) {
        const angle = i / 12 * Math.PI * 2;
        points.push([x + Math.cos(angle) * radius, y + Math.sin(angle) * radius, ground, height, r, g, b]);
      }
      const faces = Array.from({ length: 12 }, (_, i) => [0, i + 1, (i + 1) % 12 + 1]);
      foliage.envelope(points, faces, { center: 0, estimatedKind: 'legacy-unresolved-envelope', legacy: true });
    }
  } else {
    for (const crown of payload.crowns) {
      const profile = includeCrownEnvelopes ? foliage.envelope(payload.samples, crown.triangles, {
        id: crown.id, center: crown.center, estimatedKind: 'source-supported-crown-envelope',
        branchSamples: stems.get(crown.id).branch_samples,
      }) : payload.display_bases ? null : fittedCrownProfile(displaySamples, crown.triangles, crown.center, stems.get(crown.id).branch_samples);
      profiles.set(crown.id, { ...profile, faces: crown.triangles });
    }
    if (includeClusters && payload.cluster_triangles.length) {
      cluster.envelope(payload.samples, payload.cluster_triangles, { estimatedKind: 'unresolved-canopy-cluster' });
    }
  }
  for (const trunk of payload.trunks) {
    const [x, y] = trunk.source_pixel, agl = (trunk.display_top_height ?? trunk.top_height) - trunk.ground_height;
    const sample = [x, y, trunk.ground_height, trunk.top_height, 100, 75, 45];
    const attachment = trunk.display_base_height === undefined ? trunk.ground_height + agl * 0.8
      : (trunk.display_base_height + (trunk.display_top_height ?? trunk.top_height)) / 2;
    trunks.segment([x, trunk.ground_height, y], [x, attachment, y],
      trunk.radius_px, sample, sample, trunk.id, 'estimated-trunk');
    for (const i of trunk.branch_samples ?? []) {
      const target = payload.samples[i];
      const profile = profiles.get(trunk.id);
      const base = payload.display_bases?.[i] ?? profileHeight(profile.bottom, profile.faces, target[0], target[1]);
      const displayHeight = displaySamples[i][3];
      const height = (base + displayHeight) * 0.5;
      branches.segment([x, trunk.ground_height + agl * 0.5, y],
        [target[0], height, target[1]], Math.min(trunk.radius_px * 0.45, (displayHeight - base) * 0.25),
        sample, target, trunk.id, 'estimated-branch');
    }
  }
  return [foliage, cluster, trunks, branches].map((part) => part.finish()).filter(Boolean);
}
