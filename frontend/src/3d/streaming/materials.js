import {
  DataTexture, RedFormat, RGBAFormat, FloatType, UnsignedByteType, LinearFilter, NearestFilter,
  ClampToEdgeWrapping, SRGBColorSpace, Texture, MeshStandardNodeMaterial, MeshBasicNodeMaterial,
  Vector2,
} from 'three/webgpu';
import {
  texture, uv, uniform, positionLocal, normalWorldGeometry,
  vec2, vec3, mix, clamp, smoothstep, acos, vertexColor,
} from 'three/tsl';

export function heightTexture(data, size) {
  const result = new DataTexture(data, size, size, RedFormat, FloatType);
  result.minFilter = result.magFilter = LinearFilter;
  result.wrapS = result.wrapT = ClampToEdgeWrapping;
  result.generateMipmaps = false;
  result.flipY = false;
  result.unpackAlignment = 1;
  result.needsUpdate = true;
  return result;
}

export function colorTexture(bitmap) {
  const result = new Texture(bitmap);
  result.colorSpace = SRGBColorSpace;
  result.flipY = false;
  result.anisotropy = 4;
  result.needsUpdate = true;
  return result;
}

export function canopyTexture(bitmap) {
  const result = new Texture(bitmap);
  result.minFilter = result.magFilter = LinearFilter;
  result.flipY = false;
  result.generateMipmaps = false;
  result.needsUpdate = true;
  return result;
}

export function ramp(t) {
  let value = mix(vec3(0.12, 0.2, 0.42), vec3(0.08, 0.58, 0.56), smoothstep(0, 0.4, t));
  value = mix(value, vec3(0.6, 0.79, 0.26), smoothstep(0.35, 0.75, t));
  return mix(value, vec3(0.99, 0.9, 0.62), smoothstep(0.7, 1, t));
}

export class TerrainMaterials {
  constructor(renderer, manifest) {
    this.manifest = manifest;
    const size = manifest.height_samples;
    this.dummyHeight = heightTexture(new Float32Array(size * size), size);
    this.dummyColor = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1, RGBAFormat);
    this.dummyColor.needsUpdate = true;
    this.dummyCoverage = new DataTexture(new Uint8Array([0]), 1, 1, RedFormat, UnsignedByteType);
    this.dummyCoverage.minFilter = this.dummyCoverage.magFilter = NearestFilter;
    this.dummyCoverage.needsUpdate = true;
    this.variants = new Map();
    this.muteCanopyGround = true;
    this.objectMaterial = new MeshStandardNodeMaterial({ roughness: 1 });
    this.objectMaterial.colorNode = vertexColor();
  }

  get(mode) {
    if (!this.variants.has(mode)) this.variants.set(mode, this.build(mode));
    return this.variants.get(mode);
  }

  lease(mode) {
    const source = this.get(mode);
    const material = source.clone();
    // NodeMaterial.copy keeps the shader nodes shared, but its JSON userData
    // copy deliberately omits functions. The lease gives a render slot its own
    // disposal event without creating input-specific shader graphs.
    material.userData.bind = source.userData.bind;
    material.flatShading = source.flatShading;
    return material;
  }

  release(tile) {
    for (const material of this.variants.values()) material.userData.release(tile);
  }

  configure(manifest) {
    this.manifest = manifest;
    for (const material of this.variants.values()) material.userData.configure(manifest);
  }

  setCanopyGroundMuted(value) {
    this.muteCanopyGround = Boolean(value);
    for (const material of this.variants.values()) material.userData.setCanopyGroundMuted(this.muteCanopyGround);
  }

  build(mode) {
    const manifest = this.manifest;
    const dataLayer = ['heatmap', 'slope', 'prediction'].includes(mode);
    const material = mode === 'shaded'
      ? new MeshStandardNodeMaterial({ roughness: 1, metalness: 0 })
      : new MeshBasicNodeMaterial();
    material.name = `streamed-terrain-${mode}`;
    material.wireframe = mode === 'wireframe';
    material.flatShading = true;
    material.toneMapped = !dataLayer;
    const localUV = vec2(uv().x, uv().y.oneMinus());
    const texUV = localUV.mul(manifest.segments).add(manifest.border + 0.5).div(manifest.height_samples);
    const colorSize = uniform(new Vector2(258, 258));
    const maskScale = uniform(new Vector2(1, 1));
    const maskOffset = uniform(new Vector2());
    const canopySupportScale = uniform(new Vector2(1, 1)), canopySupportOffset = uniform(new Vector2());
    const muteCanopyGround = uniform(this.muteCanopyGround ? 1 : 0);
    const height = texture(this.dummyHeight, texUV);
    const prediction = texture(this.dummyHeight, texUV);
    const coverage = texture(this.dummyCoverage, localUV.mul(maskScale).add(maskOffset));
    const support = texture(this.dummyCoverage, localUV.mul(canopySupportScale).add(canopySupportOffset));
    const optical = texture(this.dummyColor,
      localUV.mul(colorSize.sub(3)).add(1.5).div(colorSize));
    const canopy = texture(this.dummyCoverage,
      localUV.mul(colorSize.sub(3)).add(1.5).div(colorSize));
    const offset = uniform(manifest.world.height_offset);
    const scale = uniform(manifest.world.height_scale);
    const range = uniform(new Vector2(...(manifest.display_height_range ?? manifest.height_range)));
    const predictionRange = uniform(new Vector2(...(manifest.prediction?.height_range ?? manifest.height_range)));
    const nativeHeight = height.sample(texUV).level(0).r;
    // Sample in the vertex stage once. Fragment texture resampling would colour
    // a different bilinear surface than the actual triangulated geometry.
    const renderedHeight = nativeHeight.toVarying('vTerrainNativeHeight');
    material.positionNode = vec3(positionLocal.x,
      mode === 'prediction' ? 0 : nativeHeight.sub(offset).mul(scale), positionLocal.z);
    if (mode !== 'prediction') material.maskNode = coverage.r.lessThan(0.5);

    if (mode === 'prediction') {
      material.colorNode = ramp(clamp(prediction.r.sub(predictionRange.x)
        .div(predictionRange.y.sub(predictionRange.x).max(1e-6)), 0, 1));
    } else if (mode === 'canopy') {
      const explicit = mix(optical.rgb, vec3(0.08, 0.82, 0.3), canopy.r.mul(0.45));
      material.colorNode = mix(explicit, vec3(1, 0.48, 0.04), canopy.g.mul(0.55));
    } else if (mode === 'heatmap') {
      material.colorNode = ramp(clamp(renderedHeight.sub(range.x).div(range.y.sub(range.x).max(0.000001)), 0, 1));
    } else if (mode === 'slope') {
      material.colorNode = ramp(acos(clamp(normalWorldGeometry.y, 0, 1)).div(Math.PI / 2));
    } else if (mode === 'shaded') {
      material.colorNode = vec3(0.52, 0.62, 0.69);
    } else {
      material.colorNode = mix(optical.rgb, vec3(0.035, 0.045, 0.03),
        smoothstep(0, 0.25, support.r).mul(muteCanopyGround));
    }
    material.userData.bind = (tile) => {
      height.value = tile.heightTexture;
      prediction.value = tile.predictionTexture ?? this.dummyHeight;
      optical.value = tile.colorTexture;
      canopy.value = tile.canopyTexture ?? this.dummyCoverage;
      coverage.value = tile.coverage?.texture ?? this.dummyCoverage;
      support.value = tile.canopySupport?.texture ?? this.dummyCoverage;
      if (tile.canopySupport) {
        canopySupportScale.value.copy(tile.canopySupport.uvScale);
        canopySupportOffset.value.copy(tile.canopySupport.uvOffset);
      }
      if (tile.coverage) {
        maskScale.value.copy(tile.coverage.uvScale);
        maskOffset.value.copy(tile.coverage.uvOffset);
      } else {
        maskScale.value.set(1, 1);
        maskOffset.value.set(0, 0);
      }
      colorSize.value.set(tile.colorTexture.image.width, tile.colorTexture.image.height);
    };
    material.userData.configure = (next) => {
      offset.value = next.world.height_offset;
      scale.value = next.world.height_scale;
      range.value.set(...(next.display_height_range ?? next.height_range));
      predictionRange.value.set(...(next.prediction?.height_range ?? next.height_range));
    };
    material.userData.setCanopyGroundMuted = (muted) => { muteCanopyGround.value = muted ? 1 : 0; };
    material.userData.release = (tile) => {
      if (height.value === tile.heightTexture) height.value = this.dummyHeight;
      if (prediction.value === tile.predictionTexture) prediction.value = this.dummyHeight;
      if (optical.value === tile.colorTexture) optical.value = this.dummyColor;
      if (canopy.value === tile.canopyTexture) canopy.value = this.dummyCoverage;
      if (coverage.value === tile.coverage?.texture) coverage.value = this.dummyCoverage;
      if (support.value === tile.canopySupport?.texture) support.value = this.dummyCoverage;
    };
    return material;
  }

  dispose() {
    for (const material of this.variants.values()) material.dispose();
    this.objectMaterial.dispose();
    this.dummyHeight.dispose();
    this.dummyColor.dispose();
    this.dummyCoverage.dispose();
  }
}
