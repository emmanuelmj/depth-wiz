"""Isolated tree asset integration; never reads evaluation labels or the live DB."""
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import test_reconstruction as fixtures
from backend.services import reconstruction, scene_source, scene_stream, semantic_model, semantic_unet


class TreeStreamingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StructuredReconstructionTests()
        self.fixture.setUp()
        self.client = self.fixture.client

    def tearDown(self):
        self.fixture.tearDown()

    def make_scene(self, *, metric=False, legacy=False):
        yy, xx = np.mgrid[:129, :257]
        height = (10 * np.exp(-((xx - 64) ** 2 + (yy - 40) ** 2) / 90)
                  + 8 * np.exp(-((xx - 128) ** 2 + (yy - 90) ** 2) / 80)).astype(np.float32)
        labels = np.full(height.shape, semantic_model.CLASS_IDS["ground"], np.uint8)
        labels[((xx - 64) ** 2 + (yy - 40) ** 2 < 15 ** 2)
               | ((xx - 128) ** 2 + (yy - 90) ** 2 < 15 ** 2)] = semantic_model.CLASS_IDS["tree"]
        labels[70:95, 190:220] = semantic_model.CLASS_IDS["vegetation"]
        height[70:95, 190:220] = 4
        labels[10:20, 10:20] = semantic_model.CLASS_IDS["tree"]
        height[10:20, 10:20] = 0.5
        if legacy:
            labels[labels == semantic_model.CLASS_IDS["tree"]] = semantic_model.CLASS_IDS["vegetation"]
        surface = height + (100 if metric else 0)
        directory = self.fixture.make_scene(surface, labels, units="m" if metric else "relative")
        semantic_path = directory / "semantics.json"
        metadata = json.loads(semantic_path.read_text())
        if legacy:
            del metadata["class_map"]["6"]
        if metric:
            stats_path = directory / "stats.json"
            stats = json.loads(stats_path.read_text())
            stats["agl_native_file"] = "agl.npy"
            np.save(directory / "agl.npy", height, allow_pickle=False)
            stats_path.write_text(json.dumps(stats))
            with scene_source.open_source("fixture") as source:
                metadata["source_revision"] = source.revision
        semantic_path.write_text(json.dumps(metadata))
        return surface, directory

    def test_tree_assets_are_aligned_revision_bound_and_keep_original_surface_unchanged(self):
        original, _ = self.make_scene()
        source = self.fixture.structured()
        manifest = scene_stream.manifest(source)
        root = manifest["tiles"][0]
        summary = manifest["source"]["reconstruction"]["trees"]
        self.assertEqual(summary["status"], "available")
        self.assertGreater(summary["counts"]["tree_pixels"], 0)
        self.assertEqual(summary["counts"]["height_supported_pixels"], 0)
        self.assertIsNone(summary["minimum_height_m"])
        self.assertFalse(source.canopy_mask.flags.writeable)
        self.assertGreaterEqual(summary["counts"]["crown_candidates"], 2)
        image_response = self.client.get(root["canopy_url"])
        self.assertEqual(image_response.status_code, 200, image_response.text if image_response.status_code != 200 else "")
        self.assertEqual(image_response.headers["content-type"], "image/png")
        image = np.asarray(Image.open(io.BytesIO(image_response.content)))
        self.assertEqual(image.shape[:2], tuple(reversed(root["color_size"])))
        self.assertGreater(int(image[..., 0].max()), 0)
        self.assertEqual(int(image[..., 1:].max()), 0)
        self.assertEqual(self.client.get(root["canopy_url"].replace(source.revision, "a" * 24)).status_code, 409)
        crowns = self.client.get(root["crowns_url"]).json()
        self.assertEqual(crowns["revision"], source.revision)
        self.assertEqual(crowns["source_revision"], summary["source_revision"])
        self.assertEqual(crowns["semantic_revision"], summary["semantic_revision"])
        self.assertFalse(crowns["instances_verified"])
        for crown in crowns["crowns"]:
            x, y = crown["source_pixel"]
            self.assertEqual(crown["native_height"], float(original[int(y), int(x)]))
        with scene_source.open_source("fixture") as raw:
            np.testing.assert_array_equal(raw.surface, original)
            self.assertIsNone(raw.canopy_mask)
            self.assertIsNone(raw.trees)

    def test_metric_height_supported_vegetation_is_separate_not_confirmed_tree_evidence(self):
        self.make_scene(metric=True)
        source = self.fixture.structured()
        summary = source.trees["summary"]
        self.assertEqual(summary["minimum_height_m"], 2)
        self.assertGreater(summary["counts"]["rejected_low_height_pixels"], 0)
        self.assertGreater(summary["counts"]["height_supported_pixels"], 0)
        self.assertTrue(np.all(source.canopy_mask[10:20, 10:20] == 0))
        self.assertTrue(np.all(source.canopy_mask[70:95, 190:220] == 2))
        image = np.asarray(scene_stream.color_image(source, (0, 0, 1, 1), canopy=True))
        self.assertGreater(int(image[..., 1].max()), 0)
        self.assertEqual(int(image[..., 2].max()), 0)

    def test_each_crown_has_one_owner_at_every_level_including_tile_boundaries(self):
        self.make_scene()
        source = self.fixture.structured()
        root = scene_stream.crowns_for_tile(source, 0, 0, 0)
        expected = sorted(crown["id"] for crown in root["crowns"])
        self.assertGreaterEqual(len(expected), 2)
        for z in range(scene_stream.max_level(source) + 1):
            actual = [crown["id"] for y in range(1 << z) for x in range(1 << z)
                      for crown in scene_stream.crowns_for_tile(source, z, x, y)["crowns"]]
            self.assertEqual(sorted(actual), expected)
            self.assertEqual(len(actual), len(set(actual)))

    def test_cache_preserves_tree_evidence_and_rejects_corrupted_mask(self):
        self.make_scene()
        first = self.fixture.structured()
        expected = first.canopy_mask.copy()
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Valid disk cache should be reused")):
            cached = self.fixture.structured()
        np.testing.assert_array_equal(cached.canopy_mask, expected)
        self.assertEqual(cached.trees, first.trees)
        path = reconstruction.CACHE_ROOT / "fixture" / first.revision / "canopy.npy"
        np.save(path, np.zeros(expected.shape, np.uint8), allow_pickle=False)
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", wraps=semantic_model.predict) as predict:
            repaired = self.fixture.structured()
        self.assertEqual(predict.call_count, 1)
        np.testing.assert_array_equal(repaired.canopy_mask, expected)

    def test_legacy_unsplit_vegetation_is_explicitly_unavailable_not_guessed(self):
        self.make_scene(metric=True, legacy=True)
        source = self.fixture.structured()
        self.assertEqual(source.trees["summary"]["status"], "unavailable")
        self.assertTrue(source.trees["summary"]["reason"])
        manifest = scene_stream.manifest(source)
        self.assertNotIn("canopy_url", manifest["tiles"][0])
        self.assertFalse(source.canopy_mask.any())
        cached_semantics = json.loads((reconstruction.CACHE_ROOT / "fixture" / source.revision / "semantics.json").read_text())
        self.assertNotIn("tree", cached_semantics["class_map"].values())
        path = f"/api/scenes/fixture/stream/{source.revision}/0/0/0/canopy.png?view=structured"
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_tree_algorithm_identity_invalidates_old_assets(self):
        self.make_scene()
        first = self.fixture.structured()
        url = scene_stream.manifest(first)["tiles"][0]["canopy_url"]
        with patch.object(reconstruction, "TREE_ALGORITHM_VERSION", "next-tree-policy"):
            self.assertNotEqual(self.fixture.structured().revision, first.revision)
            self.assertEqual(self.client.get(url).status_code, 409)

    def test_reviewed_legacy_unet_mapping_upgrades_only_the_known_tree_channel(self):
        directory = scene_source.PROJECT_ROOT / "checkpoints" / "semantic"
        path = directory / "semantic_config.json"
        if not (directory / "openearthmap-unet.safetensors").is_file():
            self.skipTest("Local reviewed weights are unavailable; no download performed")
        metadata = json.loads(path.read_text())
        metadata["class_map"] = semantic_unet.LEGACY_CLASS_MAP.copy()
        plan = semantic_model._unet_plan(directory, path, metadata)
        self.assertEqual(plan.metadata["class_map"]["5"], "tree")
        self.assertEqual(plan.metadata["class_map"]["2"], "vegetation")
        self.assertEqual(metadata["class_map"]["5"], "vegetation")


if __name__ == "__main__":
    unittest.main()
