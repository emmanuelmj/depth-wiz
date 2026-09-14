import test from 'node:test';
import assert from 'node:assert/strict';
import { describeInspection, inspectionDisplay } from '../src/hud/inspector.js';

test('AGL-only ground clicks distinguish original predictions from displayed local ground', () => {
  const source = { units: 'm', product: 'rDSM', ground_reference: { kind: 'local-plane' } };
  const values = describeInspection({ source, pixel: { x: 20, y: 30 },
    metrics: { native_height: 12, height_above_ground_m: 12, estimated_ground_level_m: 0 } });
  assert.equal(values.heightLabel, 'Original AGL');
  assert.equal(values.height, '12 m');
  assert.equal(values.ground, '0 m');
  const display = inspectionDisplay({ representation: 'terrain-ground', height: 0 }, source);
  assert.equal(display.name, 'Local ground plane');
  assert.equal(display.height, '0 m');
  assert.match(display.warning, /not the displayed ground/);
});

test('absolute surfaces and building display factors do not replace original AGL', () => {
  const source = { units: 'm', product: 'DSM' };
  const values = describeInspection({ source,
    metrics: { native_height: 212, height_above_ground_m: 12, estimated_ground_level_m: 200 } });
  assert.equal(values.heightLabel, 'Original surface elevation');
  assert.equal(values.agl, '12 m');
  const display = inspectionDisplay({ representation: 'building-mesh', height: 224, foundationHeight: 200 }, source);
  assert.equal(display.height, '224 m');
  assert.equal(display.aboveFoundation, '24 m');
});

test('unresolved canopy is explicitly a surface, not a verified tree or ground prediction', () => {
  const display = inspectionDisplay({ representation: 'canopy-surface', height: 8 }, { units: 'm' });
  assert.match(display.name, /unresolved instance/);
  assert.match(display.warning, /hidden anatomy/);
  assert.equal(inspectionDisplay({ representation: 'source-prediction-map' }), null);
  const relative = describeInspection({ source: { units: 'relative' }, metrics: { native_height: 0.8 } });
  assert.equal(relative.heightLabel, 'Original relative height');
  assert.equal(relative.agl, 'Unavailable');
});
