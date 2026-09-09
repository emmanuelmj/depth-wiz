"""Semantic single-surface fixtures: no model download, checkpoint execution or live DB."""
import asyncio
import contextlib
import json
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import numpy as np

import test_scene_streaming as fixture_support
from backend.main import app
from backend.services import reconstruction, scene_source, scene_stream, semantic_model


MODEL = {"id": "fixture-transformer", "revision": "a" * 40, "license": "MIT", "license_verified": True,
         "mapping_source": "hand-authored test fixture; no model execution", "architecture": "SegformerForSemanticSegmentation"}
CLASS_MAP = {str(index): kind for kind, index in semantic_model.CLASS_IDS.items()}


class StructuredReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_support.BackendSceneStreamingTests()
        self.fixture.setUp()
        self.client, self.data, self.root = self.fixture.client, self.fixture.data, self.fixture.root
        self.patches = [
            patch.object(reconstruction, "CACHE_ROOT", (self.data / "reconstruction").resolve()),
            patch.dict("os.environ", {"DEPTHWIZARD_SEMANTIC_MODEL_DIR": "", "DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE": "0"}),
        ]
        for item in self.patches:
            item.start()
        reconstruction.clear_cache()
        semantic_model.clear_cache()

    def tearDown(self):
        reconstruction.clear_cache()
        semantic_model.clear_cache()
        for item in reversed(self.patches):
            item.stop()
        self.fixture.tearDown()

    def make_scene(self, heights, labels, confidence=None, name="fixture", units="m"):
        directory = self.fixture.scene(name, surface=heights, units=units, product="DSM" if units == "m" else "rDSM",
                                       gsd=0.5, calibrated=units == "m")
        with scene_source.open_source(name) as source:
            revision = source.revision
        if confidence is None:
            confidence = np.ones(heights.shape, np.float32)
        np.save(directory / "semantic_labels.npy", labels.astype(np.uint8), allow_pickle=False)
        np.save(directory / "semantic_confidence.npy", confidence.astype(np.float32), allow_pickle=False)
        metadata = {"version": 1, "source_revision": revision, "width": heights.shape[1], "height": heights.shape[0],
                    "labels_file": "semantic_labels.npy", "confidence_file": "semantic_confidence.npy",
                    "class_map": CLASS_MAP, "class_mapping_verified": True, "model": MODEL,
                    "confidence_kind": "mapped_softmax_probability", "confidence_threshold": 0.65}
        (directory / "semantics.json").write_text(json.dumps(metadata))
        return directory

    def structured(self, name="fixture"):
        with scene_source.open_view(name, "structured") as source:
            return source

    def roof_fixture(self, *, pitched=False, courtyard=False):
        yy, xx = np.mgrid[:97, :129]
        ground = (2 + xx * 0.03 + yy * 0.01).astype(np.float32)
        if pitched:
            mask = (xx >= 20) & (xx <= 100) & (yy >= 20) & (yy <= 75)
            roof = 30 - np.abs(xx - 60) * 0.3 + yy * 0.02
        elif courtyard:
            mask = (xx >= 20) & (xx <= 90) & (yy >= 15) & (yy <= 75)
            mask &= ~((xx >= 42) & (xx <= 58) & (yy >= 35) & (yy <= 50))
            roof = 20 + xx * 0.12 - yy * 0.08
        else:
            mask = ((xx >= 20) & (xx <= 45) & (yy >= 15) & (yy <= 70)) | (
                (xx >= 20) & (xx <= 80) & (yy >= 50) & (yy <= 70))
            roof = 20 + xx * 0.12 - yy * 0.08
        noise = np.random.default_rng(123).normal(0, 0.15, ground.shape)
        heights = ground.copy()
        heights[mask] = (roof + noise)[mask]
        heights[40, 25] += 12
        labels = np.where(mask, semantic_model.CLASS_IDS["building"], 0).astype(np.uint8)
        return heights, labels, roof, mask

    def test_irregular_roof_is_clean_constrained_and_not_a_second_solid(self):
        heights, labels, roof, mask = self.roof_fixture()
        self.make_scene(heights, labels)
        source = self.structured()
        self.assertLess(float(np.mean(np.abs(source.surface[mask] - roof[mask]))), 0.04)
        np.testing.assert_array_equal(source.surface[~mask], heights[~mask])
        self.assertGreater(float(source.surface[30, 20] - source.surface[30, 19]), 10)
        self.assertEqual(source.source["representation"], "structured")
        self.assertFalse(source.source["calibrated"])
        self.assertTrue(source.source["source_calibrated"])
        buildings = [item for item in source.objects["objects"] if item["kind"] == "building"]
        self.assertEqual(len(buildings), 1)
        building = buildings[0]
        self.assertGreater(len(building["polygon"]), 4)
        self.assertEqual(building["roof_fit"]["model"], "robust-plane")
        self.assertEqual(len(building["polygon"]), len(building["vertex_heights"]))
        self.assertEqual(building["representation"], "outline")
        self.assertNotIn("base_height", building)
        self.assertNotIn("top_height", building)
        self.assertNotIn("mesh", building)
        self.assertFalse(source.objects["solid_objects"])
        self.assertIn("NOT ground-truth", building["roof_fit"]["source_fit"]["meaning"])

    def test_pitched_roof_uses_evidence_supported_two_planes(self):
        heights, labels, roof, mask = self.roof_fixture(pitched=True)
        self.make_scene(heights, labels)
        source = self.structured()
        self.assertLess(float(np.mean(np.abs(source.surface[mask] - roof[mask]))), 0.06)
        building = next(item for item in source.objects["objects"] if item["kind"] == "building")
        self.assertEqual(building["roof_fit"]["model"], "continuous-two-plane")
        self.assertGreater(float(source.surface[45, 60] - source.surface[45, 25]), 9)
        self.assertGreater(float(source.surface[45, 60] - source.surface[45, 95]), 9)

    def test_boundary_only_building_fragments_are_not_fitted_or_turned_into_towers(self):
        heights = np.zeros((65, 97), np.float32)
        labels = np.zeros(heights.shape, np.uint8)
        labels[10:40, 10:12] = 1
        labels[12:16, 30:35] = 1
        labels[45:47, 25:65] = 1
        heights[labels == 1] = 40
        self.make_scene(heights, labels)
        source = self.structured()
        np.testing.assert_array_equal(source.surface, heights)
        np.testing.assert_array_equal(source.terrain_surface, heights)
        self.assertEqual(source.buildings["objects"], [])
        counts = source.source["reconstruction"]["counts"]
        self.assertEqual(counts["building_components"], 3)
        self.assertEqual(counts["fitted_roofs"], 0)
        self.assertEqual(counts["skipped_roofs"], 3)
        self.assertEqual(source.source["reconstruction"]["roof_support"]["rejections"]["insufficient-interior-support"], 3)

    def test_curved_interior_roof_retains_local_structure_instead_of_a_global_plane(self):
        yy, xx = np.mgrid[:129, :129]
        mask = (xx >= 15) & (xx <= 113) & (yy >= 15) & (yy <= 113)
        roof = 18 + 12 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 729)
        heights = np.where(mask, roof, 0).astype(np.float32)
        self.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.structured()
        fit = source.buildings["objects"][0]["roof_fit"]
        self.assertEqual(fit["model"], "interior-supported-grid")
        self.assertLess(len(fit["grid"]["heights"]), reconstruction.MAX_GRID_VERTICES + 1)
        self.assertGreater(float(source.surface[64, 64] - source.surface[30, 64]), 8)
        self.assertLess(float(np.mean(np.abs(source.surface[mask] - roof[mask]))), 0.2)
        self.assertGreaterEqual(fit["interior_support"]["pixels"], 16)
        self.assertEqual(fit["interior_support"]["boundary_samples_used"], 0)
        self.assertLessEqual(fit["source_fit"]["held_out_trimmed_mae_native"],
                             fit["source_fit"]["acceptance_tolerance_native"])
        self.assertGreater(fit["source_fit"]["held_out_improvement_fraction"], 0.35)
        self.assertIn("NOT ground-truth", fit["source_fit"]["meaning"])
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, heights)

    def test_local_roof_controls_do_not_sample_semantic_boundary_height_contamination(self):
        yy, xx = np.mgrid[:97, :129]
        occupied = np.zeros(xx.shape, bool)
        occupied[10:87, 10:119] = True
        surface = (12 + 8 * np.exp(-((xx - 60) ** 2 + (yy - 45) ** 2) / 600)).astype(np.float32)
        region = (slice(10, 87), slice(10, 119))
        mask = occupied[region]
        fit, _ = reconstruction._roof_fit(surface, mask, region, 4096)
        contaminated = surface.copy()
        distance = reconstruction.ndimage.distance_transform_edt(occupied)
        contaminated[occupied & (distance < 1.5)] = 10000
        other, _ = reconstruction._roof_fit(contaminated, mask, region, 4096)
        self.assertEqual(fit["model"], "interior-supported-grid")
        self.assertEqual(fit["grid"], other["grid"])
        self.assertEqual(fit["interior_support"], other["interior_support"])
        self.assertLess(max(other["grid"]["heights"]), 21)

    def test_grid_geometry_bounds_do_not_advertise_rejected_boundary_height_spikes(self):
        yy, xx = np.mgrid[:129, :129]
        mask = (xx >= 15) & (xx <= 113) & (yy >= 15) & (yy <= 113)
        roof = 18 + 12 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 729)
        heights = np.where(mask, roof, 0).astype(np.float32)
        distance = reconstruction.ndimage.distance_transform_edt(mask)
        heights[mask & (distance < 1.5)] = 10000
        self.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.structured()
        fit = source.buildings["objects"][0]["roof_fit"]
        self.assertEqual(fit["model"], "interior-supported-grid")
        self.assertLess(fit["height_range"][1], 31)
        self.assertEqual(fit["observed_height_range"][1], 10000)
        self.assertEqual(source.source["reconstruction"]["original_height_range"][1], 10000)
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, heights)

    def test_compact_roofs_still_require_interior_support_and_preserve_a_supported_dome(self):
        yy, xx = np.mgrid[:129, :129]
        region = (slice(15, 114), slice(15, 114))
        mask = np.ones((99, 99), bool)
        surface = (18 + 12 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 729)).astype(np.float32)
        fit, used = reconstruction._roof_fit(surface, mask, region, 4096, compact=True)
        self.assertEqual(fit["model"], "interior-supported-grid", 'A flat mean must not erase the dome')
        self.assertTrue(fit["source_fit"]["compact_budget_fit"])
        self.assertLessEqual(used, 4096)
        self.assertLessEqual(fit["source_fit"]["held_out_trimmed_mae_native"],
                             fit["source_fit"]["acceptance_tolerance_native"])
        values = reconstruction._roof_values(fit, np.array([64, 25]), np.array([64, 64]))
        self.assertGreater(values[0] - values[1], 4)
        thin = np.ones((2, 50), bool)
        fit, used = reconstruction._roof_fit(surface, thin, (slice(5, 7), slice(10, 60)), 4096, compact=True)
        self.assertIsNone(fit)
        self.assertEqual(used, 0)

    def test_courtyard_and_low_confidence_pixels_remain_raw(self):
        heights, labels, _, _ = self.roof_fixture(courtyard=True)
        confidence = np.ones(heights.shape, np.float32)
        confidence[60:64, 25:30] = 0.4
        heights[61, 27] = 91.123
        self.make_scene(heights, labels, confidence)
        source = self.structured()
        preserved = (labels == 0) | (confidence < 0.65)
        np.testing.assert_array_equal(source.surface[preserved], heights[preserved])
        building = next(item for item in source.objects["objects"] if item["kind"] == "building")
        self.assertGreaterEqual(len(building["holes"]), 1)
        self.assertTrue(all(len(polygon) == len(values) for polygon, values in zip(building["holes"], building["hole_vertex_heights"])))
        self.assertGreater(source.source["reconstruction"]["counts"]["unknown_or_low_confidence_pixels"], 0)

    def test_road_grade_and_building_edges_are_preserved(self):
        yy, xx = np.mgrid[:65, :193]
        grade = (3 + xx * 0.08 + np.sin(xx / 45) * 1.5).astype(np.float32)
        road = (yy >= 28) & (yy <= 34)
        labels = np.zeros(grade.shape, np.uint8)
        labels[road] = semantic_model.CLASS_IDS["road"]
        heights = grade.copy()
        heights[31, 90] += 9
        building = (yy >= 15) & (yy <= 27) & (xx >= 70) & (xx <= 110)
        labels[building] = semantic_model.CLASS_IDS["building"]
        heights[building] = 50
        self.make_scene(heights, labels)
        source = self.structured()
        self.assertAlmostEqual(float(source.surface[31, 90]), float(grade[31, 90]), delta=0.12)
        self.assertAlmostEqual(float(source.surface[31, -4] - source.surface[31, 3]),
                               float(grade[31, -4] - grade[31, 3]), delta=0.05)
        self.assertLess(float(np.max(np.abs(source.surface[28, 70:111] - grade[28, 70:111]))), 0.1)
        self.assertGreater(float(source.surface[27, 90] - source.surface[28, 90]), 30)
        self.assertEqual(source.source["reconstruction"]["road_reference"], "source surface")
        self.assertTrue(any(item["kind"] == "road" for item in source.objects["objects"]))

    def test_hills_and_organic_vegetation_are_not_flattened(self):
        yy, xx = np.mgrid[:129, :129]
        hill = (4 + 20 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 1800)).astype(np.float32)
        heights = hill.copy()
        heights[45, 45] += 35
        labels = np.full(hill.shape, semantic_model.CLASS_IDS["ground"], np.uint8)
        vegetation = (xx > 95) & (yy > 85)
        labels[vegetation] = semantic_model.CLASS_IDS["vegetation"]
        heights[vegetation] += (3 + np.sin(xx[vegetation] / 5) + np.cos(yy[vegetation] / 7)).astype(np.float32)
        self.make_scene(heights, labels)
        source = self.structured()
        self.assertAlmostEqual(float(source.surface[64, 64]), float(hill[64, 64]), delta=0.05)
        self.assertGreater(float(source.surface[64, 64] - source.surface[5, 5]), 18)
        self.assertAlmostEqual(float(source.surface[45, 45]), float(hill[45, 45]), delta=0.2)
        self.assertGreater(float(np.std(source.surface[vegetation])), 0.5)
        self.assertTrue(all(item["representation"] == "outline" for item in source.objects["objects"]))
        self.assertFalse(any("sphere" in item or "instance" in item for item in source.objects["objects"]))

    def test_raw_source_inspection_and_world_reference_do_not_change(self):
        heights, labels, _, _ = self.roof_fixture()
        directory = self.make_scene(heights, labels)
        before = (directory / "surface.tif").read_bytes()
        raw_manifest = self.client.get("/api/scenes/fixture/stream?view=surface").json()
        with scene_source.open_source("fixture") as raw:
            saved = raw.surface.copy()
        structured = self.client.get("/api/scenes/fixture/stream?view=structured")
        self.assertEqual(structured.status_code, 200, structured.text)
        manifest = structured.json()
        self.assertNotEqual(raw_manifest["revision"], manifest["revision"])
        self.assertEqual(raw_manifest["world"], manifest["world"])
        self.assertIn("?view=structured", manifest["tiles"][0]["height_url"])
        self.assertIn("?view=surface", raw_manifest["tiles"][0]["height_url"])
        self.assertEqual((manifest["segments"], manifest["border"], manifest["height_samples"]), (64, 1, 67))
        self.assertEqual(self.client.get("/api/inspect/fixture?x=25&y=40").json()["metrics"]["native_height"], float(heights[40, 25]))
        with scene_source.open_source("fixture") as raw:
            np.testing.assert_array_equal(raw.surface, saved)
            self.assertEqual(raw.source["representation"], "surface")
            self.assertFalse(raw.surface.flags.writeable)
        self.assertEqual((directory / "surface.tif").read_bytes(), before)
        wrong_view = manifest["tiles"][0]["height_url"].replace("view=structured", "view=surface")
        self.assertEqual(self.client.get(wrong_view).status_code, 409)
        self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=guess").status_code, 422)

    def test_structured_tiles_keep_gutters_and_semantic_outline_ownership(self):
        yy, xx = np.mgrid[:129, :257]
        heights = (2 + xx * 0.02 + yy * 0.03).astype(np.float32)
        labels = np.full(heights.shape, 4, np.uint8)
        labels[20:50, 20:70] = 1
        labels[80:115, 175:215] = 1
        heights[labels == 1] += 12
        self.make_scene(heights, labels)
        manifest = self.client.get("/api/scenes/fixture/stream?view=structured").json()
        tiles = {tile["id"]: tile for tile in manifest["tiles"]}
        left = self.fixture.height_tile(tiles["1/0/0"])
        right = self.fixture.height_tile(tiles["1/1/0"])
        np.testing.assert_array_equal(left[:, 65], right[:, 1])
        np.testing.assert_array_equal(left[:, 66], right[:, 2])
        seen = []
        for tile in manifest["tiles"]:
            if tile["z"] == 1:
                payload = self.client.get(tile["objects_url"]).json()
                self.assertFalse(payload["solid_objects"])
                self.assertEqual(payload["representation"], "outline-only")
                seen.extend(item["id"] for item in payload["objects"])
        root = self.client.get(tiles["0/0/0"]["objects_url"]).json()["objects"]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), {item["id"] for item in root})

    def test_cached_structured_assets_accept_parallel_browser_requests(self):
        heights, labels, _, _ = self.roof_fixture()
        self.make_scene(heights, labels)
        manifest = self.client.get("/api/scenes/fixture/stream?view=structured").json()
        urls = [tile[key] for tile in manifest["tiles"][:5] for key in ("height_url", "color_url", "objects_url")]
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(self.client.get, urls))
        for response in results:
            self.assertEqual(response.status_code, 200, response.text[:300])

    def test_raw_and_structured_tile_reads_share_the_disk_cache_lease(self):
        heights, labels, _, _ = self.roof_fixture()
        self.make_scene(heights, labels)
        raw = self.client.get("/api/scenes/fixture/stream?view=surface").json()
        structured = self.client.get("/api/scenes/fixture/stream?view=structured").json()
        entered, release = threading.Event(), threading.Event()
        actual_read = Path.read_bytes
        started_second = threading.Event()

        def paused_read(path):
            if path.name == "0-0-0-height.bin" and path.parent.name == f"structured-{structured['revision']}":
                entered.set()
                if not release.wait(3):
                    raise TimeoutError("Test tile read was not released")
            return actual_read(path)

        def other_view():
            started_second.set()
            return self.client.get(raw["tiles"][0]["height_url"])

        with patch.object(scene_stream, "MAX_DISK_REVISIONS", 1), \
                patch.object(Path, "read_bytes", paused_read), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.client.get, structured["tiles"][0]["height_url"])
            try:
                self.assertTrue(entered.wait(2))
                second = pool.submit(other_view)
                self.assertTrue(started_second.wait(2))
                with self.assertRaises(FutureTimeoutError):
                    second.result(timeout=0.1)
            finally:
                release.set()
            for response in (first.result(timeout=3), second.result(timeout=3)):
                self.assertEqual(response.status_code, 200, response.text[:300])

    def test_outer_and_hole_roof_annotations_use_the_surface_height_clamp(self):
        heights, labels, _, _ = self.roof_fixture(courtyard=True)
        self.make_scene(heights, labels)
        source = self.structured()
        roof = next(item for item in source.objects["objects"] if item["kind"] == "building")
        fit = roof["roof_fit"]
        low, high = fit["height_range"]
        for values in [roof["vertex_heights"], *roof["hole_vertex_heights"]]:
            self.assertGreaterEqual(min(values), low)
            self.assertLessEqual(max(values), high)
        saturated = dict(fit, coefficients=[10000, 0, 0], hinge=None)
        values = reconstruction._polygon_heights(np.asarray(roof["polygon"]), source.surface,
                                                (slice(None), slice(None)), labels == 1, saturated)
        self.assertTrue(all(value == high for value in values))

    def test_missing_semantics_is_explicit_and_raw_surface_stays_available(self):
        self.fixture.scene(surface=np.ones((33, 33), np.float32))
        with patch.object(semantic_model, "_predict", side_effect=AssertionError("No model execution")):
            response = self.client.get("/api/scenes/fixture/stream?view=structured")
        self.assertEqual(response.status_code, 503)
        self.assertIn("semantic", response.text.lower())
        self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=surface").status_code, 200)
        self.assertFalse(reconstruction.CACHE_ROOT.exists())

    def test_offline_cache_binding_confidence_mapping_and_paths_are_validated(self):
        heights = np.ones((33, 33), np.float32)
        directory = self.make_scene(heights, np.full(heights.shape, 4, np.uint8))
        path = directory / "semantics.json"
        original = json.loads(path.read_text())
        for replacement, expected in (
            ({"source_revision": "wrong"}, 409),
            ({"width": 32}, 422),
            ({"labels_file": "../semantic_labels.npy"}, 422),
            ({"class_mapping_verified": False}, 503),
            ({"model": {**MODEL, "license_verified": False}}, 503),
            ({"class_map": {"4": "guessed-colour-class"}}, 422),
        ):
            path.write_text(json.dumps({**original, **replacement}))
            self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=structured").status_code, expected)
        path.write_text(json.dumps(original))
        confidence = np.ones(heights.shape, np.float32)
        confidence[0, 0] = np.nan
        np.save(directory / "semantic_confidence.npy", confidence, allow_pickle=False)
        self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=structured").status_code, 422)
        np.save(directory / "semantic_confidence.npy", np.ones(heights.shape, np.float32), allow_pickle=False)
        np.save(directory / "semantic_labels.npy", np.full(heights.shape, 9, np.uint8), allow_pickle=False)
        self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=structured").status_code, 422)

    def test_mask_and_algorithm_revisions_invalidate_derived_caches(self):
        heights, labels, _, _ = self.roof_fixture()
        directory = self.make_scene(heights, labels)
        first = self.structured()
        labels[20, 20] = 0
        np.save(directory / "semantic_labels.npy", labels, allow_pickle=False)
        second = self.structured()
        self.assertNotEqual(first.revision, second.revision)
        metadata = json.loads((directory / "semantics.json").read_text())
        metadata["model"]["revision"] = "b" * 40
        (directory / "semantics.json").write_text(json.dumps(metadata))
        model_changed = self.structured()
        self.assertNotEqual(second.revision, model_changed.revision)
        with patch.object(reconstruction, "ALGORITHM_VERSION", "fixture-algorithm-v2"):
            third = self.structured()
        self.assertNotEqual(model_changed.revision, third.revision)
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Bounded disk cache should avoid repeated prediction")):
            restored = self.structured()
        self.assertEqual(restored.revision, model_changed.revision)
        np.testing.assert_array_equal(restored.surface, model_changed.surface)
        self.assertLessEqual(len(reconstruction._cache), reconstruction.MAX_CACHE_SCENES)

    def test_model_loader_requires_reviewed_safe_local_assets_and_opt_in(self):
        self.fixture.scene(surface=np.ones((33, 33), np.float32))
        directory = self.root / "semantic-model"
        directory.mkdir()
        model = {**MODEL, "architecture": "SegformerForSemanticSegmentation"}
        config = {"version": 1, "class_mapping_verified": True, "model": model,
                  "class_map": {"0": "unknown", "1": "building"}, "expected_id2label": {"0": "void", "1": "building"}}
        (directory / "semantic_config.json").write_text(json.dumps(config))
        (directory / "config.json").write_text(json.dumps({"architectures": ["SegformerForSemanticSegmentation"],
                                                         "model_type": "segformer", "id2label": config["expected_id2label"]}))
        (directory / "preprocessor_config.json").write_text(json.dumps({"do_resize": True, "size": {"height": 512, "width": 512}}))
        (directory / "pytorch_model.bin").write_bytes(b"must never be read as a checkpoint")
        with patch.dict("os.environ", {"DEPTHWIZARD_SEMANTIC_MODEL_DIR": str(directory.resolve())}):
            response = self.client.get("/api/scenes/fixture/stream?view=structured")
            self.assertEqual(response.status_code, 503)
            (directory / "model.safetensors").write_bytes(b"fixture placeholder; opt-in must fail before loading")
            response = self.client.get("/api/scenes/fixture/stream?view=structured")
            self.assertEqual(response.status_code, 503)
            self.assertIn("disabled", response.text)
            model_config = json.loads((directory / "config.json").read_text())
            model_config["auto_map"] = {"AutoModel": "untrusted.Module"}
            (directory / "config.json").write_text(json.dumps(model_config))
            response = self.client.get("/api/scenes/fixture/stream?view=structured")
            self.assertEqual(response.status_code, 503)
            self.assertIn("code", response.text)

    def test_slow_semantics_does_not_hold_raw_source_or_async_event_loop(self):
        heights = np.ones((33, 33), np.float32)
        self.make_scene(heights, np.full(heights.shape, 4, np.uint8))
        entered, release = threading.Event(), threading.Event()
        real_predict = semantic_model.predict

        def slow(source, plan):
            entered.set()
            release.wait(3)
            return real_predict(source, plan)

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                structured = asyncio.create_task(client.get("/api/scenes/fixture/stream?view=structured"))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    health = await asyncio.wait_for(client.get("/api/health"), 0.5)
                    raw = await asyncio.wait_for(client.get("/api/scenes/fixture/stream?view=surface"), 0.5)
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(raw.status_code, 200)
                    busy = await client.get("/api/scenes/fixture/stream?view=structured")
                    self.assertEqual(busy.status_code, 503)
                finally:
                    release.set()
                response = await structured
                self.assertEqual(response.status_code, 200, response.text)
        with patch.object(semantic_model, "predict", side_effect=slow):
            asyncio.run(exercise())

    def test_all_uncertain_relative_data_stays_raw_and_explicitly_unknown(self):
        heights = np.arange(33 * 33, dtype=np.float32).reshape(33, 33) / 100
        confidence = np.full(heights.shape, 0.4, np.float32)
        self.make_scene(heights, np.full(heights.shape, 1, np.uint8), confidence, units="relative")
        source = self.structured()
        np.testing.assert_array_equal(source.surface, heights)
        self.assertEqual(source.source["units"], "relative")
        self.assertFalse(source.source["calibrated"])
        self.assertEqual(source.objects["objects"], [])
        self.assertEqual(source.source["reconstruction"]["counts"]["modified_pixels"], 0)
        self.assertTrue(any("All pixels are unknown" in warning for warning in source.source["warnings"]))

    def test_semantic_disk_and_memory_caches_remain_bounded(self):
        with patch.object(reconstruction, "MAX_DISK_REVISIONS", 2):
            for index in range(5):
                heights = np.full((33, 33), index + 1, np.float32)
                name = f"fixture-{index}"
                self.make_scene(heights, np.full(heights.shape, 4, np.uint8), name=name)
                self.structured(name)
                self.assertLessEqual(len(list(reconstruction.CACHE_ROOT.glob("*/*"))), 2)
                self.assertLessEqual(len(reconstruction._cache), reconstruction.MAX_CACHE_SCENES)
                self.assertLessEqual(sum(item.cache_bytes for item in reconstruction._cache.values()), reconstruction.MAX_CACHE_BYTES)
            size = sum(path.stat().st_size for path in reconstruction.CACHE_ROOT.rglob("*") if path.is_file())
            self.assertLessEqual(size, reconstruction.MAX_DISK_BYTES)

    def test_mocked_local_loader_uses_only_safe_reviewed_local_factories(self):
        self.fixture.scene(surface=np.ones((33, 33), np.float32))
        directory = self.root / "mock-safe-model"
        directory.mkdir()
        config = {"version": 1, "class_mapping_verified": True, "model": MODEL,
                  "class_map": {"0": "unknown", "1": "building"}, "expected_id2label": {"0": "void", "1": "building"}}
        (directory / "semantic_config.json").write_text(json.dumps(config))
        (directory / "config.json").write_text(json.dumps({"architectures": ["SegformerForSemanticSegmentation"],
                                                         "model_type": "segformer", "id2label": config["expected_id2label"]}))
        (directory / "preprocessor_config.json").write_text(json.dumps({"do_resize": True, "size": {"height": 512, "width": 512}}))
        (directory / "model.safetensors").write_bytes(b"fixture; factories below are fully mocked")

        class Tensor:
            def __init__(self, array):
                self.array = np.asarray(array)
                self.shape, self.ndim = self.array.shape, self.array.ndim
            def to(self, device):
                return self
            def float(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return self.array
            def __getitem__(self, index):
                return Tensor(self.array[index])

        class Processor:
            def __call__(self, images, return_tensors):
                return {"pixel_values": Tensor(np.asarray(images).transpose(2, 0, 1)[None].astype(np.float32))}

        class SegformerForSemanticSegmentation:
            def eval(self):
                return self
            def to(self, device):
                return self
            def __call__(self, **kwargs):
                return types.SimpleNamespace(logits=Tensor(np.array([[[[0]], [[4]]]], np.float32)))

        def interpolate(logits, size, mode, align_corners):
            self.assertEqual(mode, "bilinear")
            self.assertFalse(align_corners)
            return Tensor(np.broadcast_to(logits.array, (1, 2, *size)))

        def softmax(logits, dim):
            probabilities = np.exp(logits.array)
            return Tensor(probabilities / probabilities.sum(axis=dim, keepdims=True))

        shape_config = types.SimpleNamespace(sr_ratios=[8, 4, 2, 1], strides=[4, 2, 2, 2],
                                             num_attention_heads=[1, 2, 5, 8], num_channels=3,
                                             hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2],
                                             patch_sizes=[7, 3, 3, 3], mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=256)
        config_loader = Mock(return_value=shape_config)
        processor_loader = Mock(return_value=Processor())
        model_loader = Mock(return_value=SegformerForSemanticSegmentation())
        fake_transformers = types.SimpleNamespace(AutoConfig=types.SimpleNamespace(from_pretrained=config_loader),
                                                   AutoImageProcessor=types.SimpleNamespace(from_pretrained=processor_loader),
                                                   AutoModelForSemanticSegmentation=types.SimpleNamespace(from_pretrained=model_loader))
        fake_torch = types.SimpleNamespace(float32=np.float32, get_num_threads=lambda: 4, set_num_threads=Mock(),
                                           inference_mode=contextlib.nullcontext, softmax=softmax,
                                           nn=types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=interpolate)))
        with patch.dict("os.environ", {"DEPTHWIZARD_SEMANTIC_MODEL_DIR": str(directory.resolve()),
                                       "DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE": "1"}), \
                patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}), \
                scene_source.open_source("fixture") as source:
            plan = semantic_model.plan_for(source)
            result = semantic_model.predict(source, plan)
        np.testing.assert_array_equal(result.labels, np.ones((33, 33), np.uint8))
        self.assertGreater(float(result.confidence.min()), 0.98)
        for loader in (config_loader, processor_loader, model_loader):
            self.assertTrue(loader.call_args.kwargs["local_files_only"])
            self.assertFalse(loader.call_args.kwargs["trust_remote_code"])
        self.assertTrue(model_loader.call_args.kwargs["use_safetensors"])
        self.assertFalse(processor_loader.call_args.kwargs["use_fast"])
        self.assertEqual(fake_torch.set_num_threads.call_args_list[0].args, (2,))
        self.assertEqual(fake_torch.set_num_threads.call_args_list[-1].args, (4,))


if __name__ == "__main__":
    unittest.main()
