import { BufferGeometry, Float32BufferAttribute } from 'three/webgpu';

export function createTileGrid(segments = 64) {
  const positions = [], normals = [], uvs = [], indices = [];
  const vertex = (u, v) => {
    const index = positions.length / 3;
    positions.push(u - 0.5, 0, v - 0.5);
    normals.push(0, 1, 0);
    uvs.push(u, 1 - v);
    return index;
  };
  for (let y = 0; y <= segments; y += 1) {
    for (let x = 0; x <= segments; x += 1) vertex(x / segments, y / segments);
  }
  for (let y = 0; y < segments; y += 1) {
    for (let x = 0; x < segments; x += 1) {
      const a = y * (segments + 1) + x;
      const b = a + segments + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.userData.surfaceTriangles = segments * segments * 2;
  geometry.userData.triangles = indices.length / 3;
  geometry.userData.bytes = Object.values(geometry.attributes).reduce((sum, a) => sum + a.array.byteLength, 0) +
    geometry.index.array.byteLength;
  return geometry;
}
