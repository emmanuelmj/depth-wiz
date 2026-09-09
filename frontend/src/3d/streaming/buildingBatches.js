import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { createBuildingGeometry, validateBuildingPayload } from './buildingGeometry.js';

const MAX_BATCH_VERTICES = 80000;
const MAX_BATCH_TRIANGLES = 80000;
const MAX_BYTES = 128 * 1048576;

export function createBuildingBatches(payload, manifest, node, budgetBytes = MAX_BYTES) {
  validateBuildingPayload(payload, manifest);
  if (!Number.isFinite(budgetBytes) || budgetBytes <= 0 || budgetBytes > MAX_BYTES) {
    throw new Error('Invalid building allocation budget');
  }
  const batches = [], pending = new Map();
  let bytes = 0, completed = false, unqueued = [];
  const flush = (kind) => {
    const bucket = pending.get(kind);
    if (!bucket?.geometries.length) return;
    const parts = bucket.geometries;
    const geometry = parts.length === 1 ? parts[0] : mergeGeometries(parts);
    if (!geometry) throw new Error('Building batches contain incompatible vertex buffers');
    geometry.userData.buildingIds = parts.flatMap((part) => part.userData.buildingIds);
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    if (parts.length > 1) for (const part of parts) part.dispose();
    batches.push({ kind, geometry });
    pending.delete(kind);
  };
  try {
    // Bound each material batch, not the sum of unrelated roofs and walls.
    // The tile's allocation budget still bounds their combined geometry.
    for (const building of payload.objects) {
      unqueued = Object.entries(createBuildingGeometry({ ...payload, objects: [building] }, manifest, node));
      for (let i = 0; i < unqueued.length; i += 1) {
        const [kind, geometry] = unqueued[i];
        const allocation = Object.values(geometry.attributes).reduce((sum, attr) => sum + attr.array.byteLength * 2, 0)
          + geometry.index.count * 4 * 2 + geometry.userData.buildingIds.length * 16;
        if (bytes + allocation > budgetBytes) {
          throw new Error('Building geometry exceeds the selected tile allocation budget');
        }
        bytes += allocation;
        const vertices = geometry.attributes.position.count, triangles = geometry.index.count / 3;
        let bucket = pending.get(kind);
        if (bucket && (bucket.vertices + vertices > MAX_BATCH_VERTICES || bucket.triangles + triangles > MAX_BATCH_TRIANGLES)) {
          flush(kind);
          bucket = null;
        }
        if (!bucket) {
          bucket = { geometries: [], vertices: 0, triangles: 0 };
          pending.set(kind, bucket);
        }
        bucket.geometries.push(geometry);
        bucket.vertices += vertices;
        bucket.triangles += triangles;
        unqueued[i] = null;
      }
    }
    for (const kind of [...pending.keys()]) flush(kind);
    completed = true;
    return batches;
  } finally {
    for (const item of unqueued) item?.[1].dispose();
    for (const bucket of pending.values()) for (const geometry of bucket.geometries) geometry.dispose();
    if (!completed) for (const { geometry } of batches) geometry.dispose();
  }
}
