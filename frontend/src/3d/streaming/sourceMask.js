import { DataTexture, RedFormat, UnsignedByteType, NearestFilter, Vector2 } from 'three/webgpu';

export function sourceMaskLayout(source, bounds) {
  const [x0, y0, x1, y1] = bounds.map((value, index) => value * (index % 2 ? source.height - 1 : source.width - 1));
  const originX = Math.floor(x0) - 1, originY = Math.floor(y0) - 1;
  const cols = Math.ceil(x1) - originX + 2, rows = Math.ceil(y1) - originY + 2;
  if (cols * rows > 4220000) throw new Error('Canopy support exceeds the source-pixel budget');
  return { originX, originY, cols, rows,
    uvScale: new Vector2((x1 - x0) / cols, (y1 - y0) / rows),
    uvOffset: new Vector2((x0 - originX + 0.5) / cols, (y0 - originY + 0.5) / rows) };
}

export function createSourceMask(buffer, source, node) {
  const layout = sourceMaskLayout(source, node.bounds);
  const metadata = node.canopy_support;
  if (!metadata || metadata.encoding !== 'uint8:0=none,128=crown,255=surface' ||
      metadata.origin?.[0] !== layout.originX || metadata.origin?.[1] !== layout.originY ||
      metadata.size?.[0] !== layout.cols || metadata.size?.[1] !== layout.rows ||
      buffer.byteLength !== layout.cols * layout.rows) {
    throw new Error('Canopy support does not match its source-pixel grid');
  }
  const data = new Uint8Array(buffer);
  if (!data.every((value) => value === 0 || value === 128 || value === 255)) {
    throw new Error('Invalid canopy support category');
  }
  const texture = new DataTexture(data, layout.cols, layout.rows, RedFormat, UnsignedByteType);
  texture.minFilter = texture.magFilter = NearestFilter;
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return { ...layout, data, texture, bytes: data.byteLength * 2 };
}

export function sourceMaskAt(mask, manifest, worldX, worldZ) {
  const px = (worldX / manifest.world.width + 0.5) * (manifest.source.width - 1);
  const py = (worldZ / manifest.world.depth + 0.5) * (manifest.source.height - 1);
  const x = Math.floor(px - mask.originX + 0.5), y = Math.floor(py - mask.originY + 0.5);
  return x >= 0 && x < mask.cols && y >= 0 && y < mask.rows ? mask.data[y * mask.cols + x] : 0;
}
