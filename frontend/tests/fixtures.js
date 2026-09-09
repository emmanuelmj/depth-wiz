export function makeManifest(maxLevel = 2, options = {}) {
  const manifest = {
    version: 1, scene_id: 'fixture', revision: 'fixture-v1',
    source: { width: 257, height: 257, units: 'm', product: 'rDSM', calibrated: true, label: 'Test fixture', warnings: [] },
    world: { width: 100, depth: 100, height_offset: 0, height_scale: 1 },
    height_range: [0, 20], segments: 64, border: 1, height_samples: 67, max_level: maxLevel, tiles: [],
  };
  for (let z = 0; z <= maxLevel; z += 1) {
    const n = 2 ** z;
    for (let y = 0; y < n; y += 1) {
      for (let x = 0; x < n; x += 1) {
        const id = `${z}/${x}/${y}`;
        manifest.tiles.push({
          id, z, x, y, bounds: [x / n, y / n, (x + 1) / n, (y + 1) / n],
          min_height: 0, max_height: 20, error: options.error ?? 10 / 2 ** z,
          children: z < maxLevel ? [0, 1].flatMap((dy) => [0, 1].map((dx) => `${z + 1}/${x * 2 + dx}/${y * 2 + dy}`)) : [],
          height_url: `/fixture/${id}/height.f32`,
          color_url: `/fixture/${id}/color.jpg`,
          objects_url: `/fixture/${id}/objects.json`,
        });
      }
    }
  }
  return manifest;
}

export function heightData(node, manifest, sample = (u, v) => 5 + 3 * u + 2 * v) {
  const data = new Float32Array(manifest.height_samples ** 2);
  const [u0, v0, u1, v1] = node.bounds;
  for (let y = 0; y < manifest.height_samples; y += 1) {
    for (let x = 0; x < manifest.height_samples; x += 1) {
      const u = Math.min(1, Math.max(0, u0 + (x - 1) / manifest.segments * (u1 - u0)));
      const v = Math.min(1, Math.max(0, v0 + (y - 1) / manifest.segments * (v1 - v0)));
      data[y * manifest.height_samples + x] = sample(u, v);
    }
  }
  return data;
}

export function makeTreeManifest(maxLevel = 2) {
  const manifest = makeManifest(maxLevel);
  manifest.scene_id = 'fixture-trees';
  manifest.revision = 'trees-v1';
  manifest.source.representation = 'structured';
  manifest.source.reconstruction = {
    representation: 'terrain-and-building-meshes', original_height_range: [0, 20],
    trees: { status: 'available', source_revision: 'tree-input-v1', semantic_revision: 'tree-model-v1' },
  };
  for (const tile of manifest.tiles) {
    const prefix = `/fixture-trees/${tile.id}`;
    Object.assign(tile, {
      height_url: `${prefix}/height.f32`, ground_url: `${prefix}/ground.f32`,
      color_url: `${prefix}/color.jpg`, objects_url: `${prefix}/objects.json`, meshes_url: `${prefix}/meshes.json`,
      canopy_url: `${prefix}/canopy.png`, crowns_url: `${prefix}/crowns.json`,
    });
  }
  return manifest;
}

export function treePacket(manifest, node) {
  const count = 2 ** node.z;
  const crowns = [[48, 80], [210, 205]].map((source_pixel, i) => ({
    id: String(i + 1).repeat(20), source_pixel, native_height: 6, component_id: i + 1,
    evidence: i ? 'raised-vegetation' : 'tree-class-and-agl', model_probability: 0.9,
    prominence_native: 1.5, estimated: true,
  })).filter(({ source_pixel: [x, y] }) =>
    Math.min(count - 1, Math.floor(x / (manifest.source.width - 1) * count)) === node.x &&
    Math.min(count - 1, Math.floor(y / (manifest.source.height - 1) * count)) === node.y);
  return {
    version: 1, representation: 'tree-crown-candidates', scene_id: manifest.scene_id,
    revision: manifest.revision, tile_id: node.id, ...manifest.source.reconstruction.trees,
    estimated: true, instances_verified: false, crowns,
  };
}

export function makeCanopyManifest(maxLevel = 2) {
  const manifest = makeTreeManifest(maxLevel);
  manifest.scene_id = 'fixture-canopy';
  manifest.revision = 'separate-canopy-v1';
  manifest.source.representation = 'canopy';
  manifest.source.ground_reference = { available: true, kind: 'source-minus-agl' };
  manifest.source.reconstruction.trees.geometry = 'ground-separated-canopy';
  for (const tile of manifest.tiles) {
    tile.error = 0;
    for (const key of ['height_url', 'ground_url', 'color_url', 'objects_url', 'meshes_url', 'canopy_url', 'crowns_url']) {
      tile[key] = tile[key].replace('/fixture-trees/', '/fixture-canopy/');
    }
    tile.foliage_url = tile.crowns_url.replace('crowns.json', 'foliage.json');
    tile.canopy_sampling_side = 48;
  }
  return manifest;
}

export function foliagePacket(manifest, node) {
  const crowns = treePacket(manifest, node).crowns.filter((crown) => crown.evidence !== 'raised-vegetation');
  return {
    version: 1, representation: 'ground-separated-canopy', scene_id: manifest.scene_id,
    revision: manifest.revision, tile_id: node.id, ...manifest.source.reconstruction.trees,
    estimated: true, instances_verified: false,
    sample_encoding: ['x_px', 'y_px', 'ground_native', 'top_native', 'radius_px', 'r', 'g', 'b'],
    samples: crowns.map((crown) => [...crown.source_pixel, 1, 12, 5, 60, 150, 45]),
    trunks: crowns.map((crown) => ({
      id: crown.id, source_pixel: crown.source_pixel, ground_height: 1, top_height: 12, radius_px: 0.4, estimated: true,
    })),
  };
}

export function connectedFoliagePacket(manifest, node) {
  const candidate = treePacket(manifest, node).crowns.find((crown) => crown.evidence !== 'raised-vegetation');
  const samples = [], crowns = [], trunks = [];
  if (candidate) {
    const [x, y] = candidate.source_pixel;
    samples.push([x, y, 1, 12, 60, 150, 45]);
    for (const [dx, dy] of [[5, 0], [0, 5], [-5, 0], [0, -5]]) samples.push([x + dx, y + dy, 1, 10, 60, 150, 45]);
    crowns.push({ id: candidate.id, source_pixel: [x, y], center: 0,
      triangles: [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
      bounds_px: [x - 5, y - 5, x + 5, y + 5], estimated: true });
    trunks.push({ id: candidate.id, source_pixel: [x, y], ground_height: 1, top_height: 12,
      radius_px: 0.35, branch_samples: [1, 2, 3], estimated: true });
  }
  return {
    version: 2, representation: 'ground-separated-canopy', geometry: 'connected-source-envelopes',
    scene_id: manifest.scene_id, revision: manifest.revision, tile_id: node.id,
    source_revision: manifest.source.reconstruction.trees.source_revision,
    semantic_revision: manifest.source.reconstruction.trees.semantic_revision,
    sample_encoding: ['x_px', 'y_px', 'ground_native', 'top_native', 'r', 'g', 'b'],
    samples, crowns, trunks, cluster_triangles: [], unresolved_source_pixels: 0,
    ownership: 'source-centre-owned-complete-envelope',
    bounds: { bounds_px: node.bounds.map((value) => value * 256),
      min_height: candidate ? 1 : null, max_height: candidate ? 12 : null, padding_px: 32 },
    estimated: true, instances_verified: false,
  };
}
