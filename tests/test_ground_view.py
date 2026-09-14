"""Ground-view fixtures never run models or modify the live catalogue."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import test_reconstruction as fixtures
from backend.services import ground_view, scene_source, scene_stream, semantic_model


class GroundViewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StructuredReconstructionTests()
        self.fixture.setUp()
        self.client = self.fixture.client
        ground_view.clear_cache()

    def tearDown(self):
        ground_view.clear_cache()
        self.fixture.tearDown()

    def scene(self, *, local_plane=False):
        yy, xx = np.mgrid[:97, :129]
        ground = np.zeros(xx.shape, np.float32) if local_plane else (
            100 + 0.04 * xx + 0.01 * yy + 12 * np.exp(-((xx - 115) ** 2 + (yy - 85) ** 2) / 90)).astype(np.float32)
        labels = np.full(xx.shape, semantic_model.CLASS_IDS["ground"], np.uint8)
        canopy = (xx > 96) & (yy > 57)
        road = (yy >= 89) & (yy <= 93) & ~canopy
        building = (xx >= 25) & (xx <= 70) & (yy >= 15) & (yy <= 53)
        labels[canopy] = semantic_model.CLASS_IDS["tree"]
        labels[road] = semantic_model.CLASS_IDS["road"]
        labels[building] = semantic_model.CLASS_IDS["building"]
        labels[3:5, 3:5] = semantic_model.CLASS_IDS["building"]
        agl = np.zeros(xx.shape, np.float32)
        agl[canopy] = (18 + 4 * np.sin(xx[canopy] / 3) ** 2).astype(np.float32)
        agl[road] = (2 + np.sin(xx[road]) ** 2).astype(np.float32)
        agl[building] = (25 + 0.02 * xx[building] if local_plane else 130 + 0.02 * xx[building] - ground[building])
        agl[3:5, 3:5] = 9
        surface = (ground + agl).astype(np.float32)
        directory = self.fixture.make_scene(surface, labels)
        stats_path = directory / "stats.json"
        stats = json.loads(stats_path.read_text())
        if local_plane:
            stats.update(product="AGL", surface_is_agl=True, calibrated=False, gsd_m=None, gsd_source=None)
        else:
            np.save(directory / "agl.npy", agl, allow_pickle=False)
            stats["agl_native_file"] = "agl.npy"
        stats_path.write_text(json.dumps(stats))
        semantics_path = directory / "semantics.json"
        semantics = json.loads(semantics_path.read_text())
        with scene_source.open_source("fixture") as original:
            semantics["source_revision"] = original.revision
        semantics_path.write_text(json.dumps(semantics))
        return ground, surface, canopy, road, directory

    def test_terrain_preserves_hill_and_road_grade_while_removing_object_bumps(self):
        expected, surface, canopy, road, _ = self.scene()
        with scene_source.open_view("fixture", "structured") as structured:
            buildings = structured.buildings
            original_world = scene_stream.manifest(structured)["world"]
        with scene_source.open_view("fixture", "terrain") as terrain:
            np.testing.assert_allclose(terrain.surface, expected, atol=2e-5, rtol=0)
            np.testing.assert_allclose(terrain.surface[road], expected[road], atol=2e-5, rtol=0)
            self.assertGreater(float(np.ptp(terrain.surface)), 10, "Real broad terrain relief must not be flattened")
            self.assertGreater(float((surface - terrain.surface)[canopy].min()), 17)
            self.assertFalse(terrain.surface.flags.writeable)
            self.assertEqual(terrain.buildings, buildings)
            self.assertGreater(len(buildings["objects"]), 0)
            manifest = scene_stream.manifest(terrain)
            self.assertEqual(manifest["world"], original_world)
            self.assertEqual(manifest["prediction"]["product"], "AGL")
            self.assertIn("/agl.bin?view=surface", manifest["tiles"][0]["prediction_url"])
            self.assertLess(manifest["prediction"]["height_range"][1], manifest["world"]["height_offset"])
            self.assertEqual(terrain.source["reconstruction"]["trees"]["status"], "hidden")
            self.assertFalse(terrain.source["reconstruction"]["canopy_visible"])
            self.assertGreater(terrain.source["reconstruction"]["counts"]["hidden_unsupported_buildings"], 0)
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, surface)

    def test_agl_only_scene_uses_a_labelled_plane_and_keeps_source_measurements(self):
        expected, surface, _, _, directory = self.scene(local_plane=True)
        original_bytes = (directory / "surface.tif").read_bytes()
        response = self.client.get("/api/scenes/fixture/stream?view=terrain")
        self.assertEqual(response.status_code, 200, response.text)
        manifest = response.json()
        self.assertEqual(manifest["source"]["ground_reference"]["kind"], "local-plane")
        self.assertIn("not recovered mountain", manifest["source"]["ground_reference"]["label"])
        root = manifest["tiles"][0]
        data = self.client.get(root["ground_url"])
        self.assertEqual(data.status_code, 200)
        self.assertTrue(np.all(np.frombuffer(data.content, dtype="<f4") == 0))
        buildings = self.client.get(root["meshes_url"]).json()["objects"]
        self.assertGreater(len(buildings), 0)
        self.assertTrue(all(item["foundation_fit"]["height_range"] == [0.0, 0.0] for item in buildings))
        result = self.client.get("/api/inspect/fixture?x=110&y=80").json()
        self.assertEqual(result["metrics"]["native_height"], float(surface[80, 110]))
        self.assertEqual((directory / "surface.tif").read_bytes(), original_bytes)

    def test_no_canopy_assets_or_tree_annotations_are_advertised(self):
        self.scene()
        with scene_source.open_view("fixture", "terrain") as terrain:
            manifest = scene_stream.manifest(terrain)
            for tile in manifest["tiles"]:
                self.assertNotIn("canopy_url", tile)
                self.assertNotIn("crowns_url", tile)
                self.assertTrue(tile["ground_url"].endswith("view=terrain"))
                self.assertTrue(tile["meshes_url"].endswith("view=terrain"))
        objects = self.client.get(manifest["tiles"][0]["objects_url"]).json()
        self.assertFalse(any(obj["kind"] in ("tree", "vegetation") for obj in objects["objects"]))
        url = manifest["tiles"][0]["height_url"].replace("height.bin", "canopy.png")
        self.assertEqual(self.client.get(url).status_code, 404)
        with scene_source.open_view("fixture", "structured") as canopy_view:
            self.assertEqual(canopy_view.source["reconstruction"]["trees"]["status"], "available")
            self.assertIn("canopy_url", scene_stream.manifest(canopy_view)["tiles"][0])

    def test_missing_ground_reference_fails_instead_of_inventing_a_dem(self):
        heights = np.ones((32, 32), np.float32) * 12
        self.fixture.make_scene(heights, np.full(heights.shape, 6, np.uint8), units="relative")
        source = self.client.get("/api/scenes/fixture").json()["source"]
        self.assertFalse(source["ground_reference"]["available"])
        response = self.client.get("/api/scenes/fixture/stream?view=terrain")
        self.assertEqual(response.status_code, 422)
        self.assertIn("AGL reference", response.json()["detail"])
        self.assertEqual(self.client.get("/api/scenes/fixture/stream?view=surface").status_code, 200)

    def test_explicit_agl_ground_view_can_mesh_roofs_without_fabricating_absolute_terrain(self):
        heights = np.full((65, 65), 3, np.float32)
        labels = np.zeros(heights.shape, np.uint8)
        labels[10:40, 10:40] = 1
        heights[labels == 1] = 15
        directory = self.fixture.make_scene(heights, labels)
        path = directory / "stats.json"
        stats = json.loads(path.read_text())
        stats.update(product="AGL", surface_is_agl=True, calibrated=False)
        path.write_text(json.dumps(stats))
        path = directory / "semantics.json"
        semantics = json.loads(path.read_text())
        with scene_source.open_source("fixture") as original:
            semantics["source_revision"] = original.revision
        path.write_text(json.dumps(semantics))
        with scene_source.open_view("fixture", "structured") as observed:
            self.assertEqual(len(observed.buildings["objects"]), 1)
            self.assertEqual(observed.buildings["objects"][0]["foundation_fit"]["method"], "local-agl-zero-plane")
        with scene_source.open_view("fixture", "terrain") as ground:
            self.assertEqual(len(ground.buildings["objects"]), 1)
            self.assertEqual(ground.buildings["objects"][0]["foundation_fit"]["method"], "local-agl-zero-plane")
            self.assertFalse(ground.source["calibrated"])
            self.assertEqual(ground.source["ground_reference"]["kind"], "local-plane")
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, heights)

    def test_ground_cache_is_bounded_and_revision_bound(self):
        self.scene()
        with scene_source.open_view("fixture", "terrain") as first:
            original_revision = first.revision
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Reuse the structured cache")):
            with scene_source.open_view("fixture", "terrain") as again:
                self.assertIs(again, first)
        self.assertLessEqual(sum(item.cache_bytes for item in ground_view._cache.values()), ground_view.MAX_CACHE_BYTES)
        with patch.object(ground_view, "ALGORITHM_VERSION", "fixture-next-ground"):
            with scene_source.open_view("fixture", "terrain") as changed:
                self.assertNotEqual(changed.revision, original_revision)


if __name__ == "__main__":
    unittest.main()
