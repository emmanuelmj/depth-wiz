import test from 'node:test';
import assert from 'node:assert/strict';
import { Ray, Vector3 } from 'three/webgpu';
import { intersectPrediction } from '../src/3d/streaming/picking.js';
import { TerrainMaterials, heightTexture } from '../src/3d/streaming/materials.js';
import { selectTiles, validateManifest } from '../src/3d/streaming/spatial.js';
import { heightData, makeManifest } from './fixtures.js';

function fixture() {
  const manifest = makeManifest(0);
  manifest.prediction = { source_revision: 'original', height_range: [0, 20], units: 'm', product: 'AGL' };
  manifest.tiles[0].prediction_url = '/original/0/0/0/height.bin';
  const node = manifest.tiles[0];
  return { manifest, tile: { node, sourceHeights: heightData(node, manifest, () => 12),
    heights: heightData(node, manifest, () => 0), renderHeights: heightData(node, manifest, () => 0) } };
}

test('prediction map intersects a flat sheet but reads original heights rather than ground', () => {
  const { manifest, tile } = fixture();
  const ray = new Ray(new Vector3(0, 50, 0), new Vector3(0, -1, 0));
  const hit = intersectPrediction(ray, tile, manifest);
  assert.equal(hit.point.y, 0);
  assert.equal(hit.height, 12);
  assert.equal(hit.representation, 'source-prediction-map');
  tile.renderHeights.fill(8);
  assert.equal(intersectPrediction(ray, tile, manifest).height, 12);
  ray.origin.x = 60;
  assert.equal(intersectPrediction(ray, tile, manifest), null);
});

test('prediction maps require original-data URLs, not a silent ground-height substitute', () => {
  const { manifest } = fixture();
  validateManifest(manifest);
  delete manifest.tiles[0].prediction_url;
  assert.throws(() => validateManifest(manifest), /prediction_url/);
});

test('prediction material is unlit and ignores footprint cutouts', () => {
  const { manifest, tile } = fixture();
  const materials = new TerrainMaterials({}, manifest);
  const material = materials.lease('prediction');
  assert.ok(material.isMeshBasicNodeMaterial);
  assert.equal(material.toneMapped, false);
  assert.equal(material.maskNode, null);
  tile.heightTexture = heightTexture(tile.renderHeights, 67);
  tile.predictionTexture = heightTexture(tile.sourceHeights, 67);
  tile.colorTexture = materials.dummyColor;
  material.userData.bind(tile);
  materials.release(tile);
  material.dispose();
  tile.predictionTexture.dispose();
  tile.heightTexture.dispose();
  materials.dispose();
});

test('prediction LOD does not depend on ground or object geometry heights', () => {
  const source = makeManifest(3), ground = structuredClone(source);
  for (const node of ground.tiles) {
    node.error = 0;
    node.min_height = node.max_height = 0;
    node.canopy_sampling_side = 48;
  }
  const options = { world: source.world, source: source.source, position: new Vector3(0, 80, 0),
    projectionScale: 500, maxTiles: 32, prediction: true };
  const first = selectTiles(validateManifest(source), options);
  const second = selectTiles(validateManifest(ground), options);
  assert.deepEqual([...first.selected.keys()], [...second.selected.keys()]);
});
