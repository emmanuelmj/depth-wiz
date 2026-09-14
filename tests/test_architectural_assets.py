"""Source-bound semantic fixtures only: no models, live DB, or native asset edits."""
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from unittest.mock import patch

import numpy as np

import test_reconstruction as fixtures
from backend.services import reconstruction, scene_source, scene_stream, semantic_model


class ArchitecturalAssetTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StructuredReconstructionTests()
        self.fixture.setUp()
        self.client = self.fixture.client

    def tearDown(self):
        self.fixture.tearDown()

    def scene(self, *, courtyard=False, confidence_hole=False, units="m", name="fixture", width=129):
        yy, xx = np.mgrid[:97, :width]
        ground = (100 + xx * 0.07 + yy * 0.03).astype(np.float32)
        if courtyard:
            mask = (xx >= 20) & (xx <= 90) & (yy >= 15) & (yy <= 75)
            mask &= ~((xx >= 42) & (xx <= 58) & (yy >= 35) & (yy <= 50))
        else:
            mask = ((xx >= 20) & (xx <= 45) & (yy >= 15) & (yy <= 70)) | (
                (xx >= 20) & (xx <= 80) & (yy >= 50) & (yy <= 70))
        heights = ground.copy()
        heights[mask] += 12
        labels = np.where(mask, semantic_model.CLASS_IDS["building"], semantic_model.CLASS_IDS["ground"]).astype(np.uint8)
        confidence = np.ones(heights.shape, np.float32)
        if confidence_hole:
            confidence[60:64, 25:30] = 0.4
            heights[61, 27] += 20
            mask &= confidence >= 0.65
        directory = self.fixture.make_scene(heights, labels, confidence, units=units, name=name)
        return directory, ground, heights, labels, mask

    def add_agl(self, directory, agl, *, product=None, surface_is_agl=False):
        stats_path = directory / "stats.json"
        stats = json.loads(stats_path.read_text())
        if surface_is_agl:
            stats["surface_is_agl"] = True
        else:
            np.save(directory / "agl.npy", agl.astype(np.float32), allow_pickle=False)
            stats["agl_native_file"] = "agl.npy"
        if product:
            stats["product"] = product
        stats_path.write_text(json.dumps(stats))
        semantic_path = directory / "semantics.json"
        semantics = json.loads(semantic_path.read_text())
        with scene_source.open_source(directory.name) as source:
            semantics["source_revision"] = source.revision
        semantic_path.write_text(json.dumps(semantics))

    def manifest(self, view="structured"):
        response = self.client.get(f"/api/scenes/fixture/stream?view={view}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def ground_tile(self, tile):
        response = self.client.get(tile["ground_url"])
        self.assertEqual(response.status_code, 200, response.text[:100] if response.status_code != 200 else "")
        self.assertEqual(response.headers["content-type"], "application/octet-stream")
        self.assertEqual(len(response.content), 67 * 67 * 4)
        return np.frombuffer(response.content, dtype="<f4").reshape(67, 67)

    def test_fitted_roof_replaces_heightfield_with_source_ground_and_raw_stays_unchanged(self):
        directory, expected_ground, heights, _, mask = self.scene()
        raw_bytes = (directory / "surface.tif").read_bytes()
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        building = source.buildings["objects"][0]
        self.assertEqual(building["kind"], "building")
        self.assertGreater(len(building["polygon"]), 4)
        self.assertEqual(building["roof_fit"]["model"], "robust-plane")
        self.assertEqual(building["foundation_fit"]["method"], "nearby-confident-ground-road")
        self.assertTrue(building["estimated"])
        self.assertIn("not surveyed", building["label"])
        np.testing.assert_allclose(source.terrain_surface[mask], expected_ground[mask], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(source.terrain_surface[~mask], source.surface[~mask])
        self.assertTrue(np.all(source.surface[mask] - source.terrain_surface[mask] > 11.9))
        self.assertFalse(source.terrain_surface.flags.writeable)
        self.assertFalse(source.objects["solid_objects"])
        self.assertTrue(all(item["representation"] == "outline" for item in source.objects["objects"]))
        metadata = source.source["reconstruction"]
        self.assertEqual(metadata["representation"], "terrain-and-building-meshes")
        self.assertEqual(metadata["counts"]["meshed_buildings"], 1)
        self.assertEqual(metadata["counts"]["unmeshed_buildings"], 0)
        self.assertEqual(metadata["counts"]["replaced_terrain_pixels"], int(mask.sum()))
        self.assertGreater(source.cache_bytes, source.surface.nbytes + source.rgb.nbytes + source.terrain_surface.nbytes)
        with scene_source.open_source("fixture") as raw:
            np.testing.assert_array_equal(raw.surface, heights)
            self.assertIsNone(raw.terrain_surface)
            self.assertIsNone(raw.buildings)
        self.assertEqual((directory / "surface.tif").read_bytes(), raw_bytes)
        inspection = self.client.get("/api/inspect/fixture?x=25&y=40").json()
        self.assertEqual(inspection["metrics"]["native_height"], float(heights[40, 25]))

    def test_courtyards_and_low_confidence_holes_are_not_filled_or_lowered(self):
        _, expected_ground, heights, _, mask = self.scene(courtyard=True, confidence_hole=True)
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        building = source.buildings["objects"][0]
        self.assertEqual(len(building["holes"]), 2)
        yy, xx = np.mgrid[:source.height, :source.width]
        points = np.column_stack((xx.ravel(), yy.ravel()))
        represented = reconstruction._inside_ring(points, np.asarray(building["polygon"]))
        for hole in building["holes"]:
            represented &= ~reconstruction._inside_ring(points, np.asarray(hole))
        np.testing.assert_array_equal(represented.reshape(mask.shape), mask)
        np.testing.assert_allclose(source.terrain_surface[mask], expected_ground[mask], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(source.terrain_surface[~mask], source.surface[~mask])
        self.assertEqual(source.terrain_surface[61, 27], heights[61, 27])
        self.assertLess(source.terrain_surface[40, 50], 110)
        self.assertGreater(source.source["reconstruction"]["counts"]["low_confidence_building_pixels"], 0)
        self.assertEqual(building["mask"]["source_pixels"], int(mask.sum()))

    def test_unsupported_roofs_missing_foundations_and_small_components_keep_relief(self):
        yy, xx = np.mgrid[:65, :129]
        heights = (10 + xx * 0.02 + yy * 0.01).astype(np.float32)
        labels = np.zeros(heights.shape, np.uint8)
        labels[10:35, 10:35] = 1
        labels[10:35, 65:90] = 1
        labels[50:52, 50:52] = 1
        heights[labels == 1] += 20
        self.fixture.make_scene(heights, labels)
        fit_roof = reconstruction._roof_fit

        def reject_second(surface, occupied, region, budget):
            return (None, 0) if region[1].start > 60 else fit_roof(surface, occupied, region, budget)

        with patch.object(reconstruction, "_roof_fit", side_effect=reject_second):
            source = self.fixture.structured()
        self.assertEqual(source.buildings["objects"], [])
        np.testing.assert_array_equal(source.terrain_surface, source.surface)
        np.testing.assert_array_equal(source.terrain_surface[10:35, 65:90], heights[10:35, 65:90])
        counts = source.source["reconstruction"]["counts"]
        self.assertEqual(counts["fitted_roofs"], 1)
        self.assertEqual(counts["unmeshed_buildings"], 3)
        self.assertEqual(counts["replaced_terrain_pixels"], 0)
        rejections = source.source["reconstruction"]["foundation"]["rejections"]
        self.assertEqual(rejections["insufficient-ground-samples"], 1)
        self.assertEqual(rejections["unsupported-roof"], 1)

    def test_inverted_foundation_rejects_solid_including_a_valley_roof_hinge(self):
        yy, xx = np.mgrid[:97, :129]
        mask = (xx >= 20) & (xx <= 100) & (yy >= 20) & (yy <= 75)
        heights = np.full(xx.shape, 105, np.float32)
        heights[mask] = (100 + np.abs(xx - 60) * 0.5)[mask]
        labels = np.where(mask, 1, 4).astype(np.uint8)
        self.fixture.make_scene(heights, labels)
        source = self.fixture.structured()
        outline = next(item for item in source.objects["objects"] if item["kind"] == "building")
        self.assertEqual(outline["roof_fit"]["model"], "continuous-two-plane")
        self.assertEqual(source.buildings["objects"], [])
        np.testing.assert_array_equal(source.terrain_surface, source.surface)
        self.assertEqual(source.source["reconstruction"]["foundation"]["rejections"]["foundation-not-below-roof"], 1)

    def test_sloped_foundation_clearance_covers_clamped_roof_and_courtyard_edges(self):
        yy, xx = np.mgrid[:97, :129]
        ground = (3 + xx * 0.09 + yy * 0.02).astype(np.float32)
        mask = (xx >= 20) & (xx <= 100) & (yy >= 20) & (yy <= 75)
        mask &= ~((xx >= 45) & (xx <= 75) & (yy >= 35) & (yy <= 50))
        heights = ground.copy()
        heights[mask] = (30 - np.abs(xx - 60) * 0.3 + yy * 0.02)[mask]
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.fixture.structured()
        building = source.buildings["objects"][0]
        roof, foundation = building["roof_fit"], building["foundation_fit"]
        self.assertEqual(roof["model"], "continuous-two-plane")
        self.assertEqual(len(building["holes"]), 1)
        rings = [np.asarray(building["polygon"]), *map(np.asarray, building["holes"])]
        vertices = np.concatenate(rings)
        self.assertLess(float(reconstruction._roof_values(roof, vertices[:, 0], vertices[:, 1]).min()),
                        roof["height_range"][0])
        for ring in rings:
            for start, end in zip(ring, np.roll(ring, -1, axis=0)):
                points = start + np.linspace(0, 1, 1001)[:, None] * (end - start)
                top = np.clip(reconstruction._roof_values(roof, points[:, 0], points[:, 1]), *roof["height_range"])
                bottom = reconstruction._roof_values(foundation, points[:, 0], points[:, 1])
                self.assertTrue(np.all(top > bottom))
                self.assertGreaterEqual(float((top - bottom).min()),
                                        foundation["minimum_roof_clearance_native"] - 1e-9)

    def test_unsupported_footprint_complexity_never_creates_an_unpaired_ground_hole(self):
        self.scene(courtyard=True)
        with patch.object(reconstruction, "MAX_MESH_RINGS", 1), patch.object(reconstruction, "MAX_BUILDING_PARTS", 1):
            source = self.fixture.structured()
        self.assertEqual(source.source["reconstruction"]["counts"]["fitted_roofs"], 1)
        self.assertEqual(source.buildings["objects"], [])
        self.assertEqual(source.source["reconstruction"]["counts"]["unmeshed_buildings"], 1)
        np.testing.assert_array_equal(source.terrain_surface, source.surface)
        self.assertEqual(source.source["reconstruction"]["foundation"]["rejections"]["exact-footprint-partition-budget"], 1)

    def test_exact_partitions_preserve_parent_count_courtyards_and_all_confidence_holes(self):
        _, expected_ground, _, _, mask = self.scene(courtyard=True, confidence_hole=True)
        with patch.object(reconstruction, "MAX_MESH_RINGS", 1):
            source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        building = source.buildings["objects"][0]
        self.assertNotIn("polygon", building)
        self.assertNotIn("holes", building)
        self.assertGreater(len(building["footprint_parts"]), 1)
        yy, xx = np.mgrid[:source.height, :source.width]
        points = np.column_stack((xx.ravel(), yy.ravel()))
        represented = np.zeros(len(points), bool)
        for part in building["footprint_parts"]:
            occupied = reconstruction._inside_ring(points, np.asarray(part["polygon"]))
            for hole in part["holes"]:
                occupied &= ~reconstruction._inside_ring(points, np.asarray(hole))
            self.assertFalse(np.any(represented & occupied))
            represented |= occupied
        np.testing.assert_array_equal(represented.reshape(mask.shape), mask)
        np.testing.assert_allclose(source.terrain_surface[mask], expected_ground[mask], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(source.terrain_surface[~mask], source.surface[~mask])
        self.assertEqual(source.source["reconstruction"]["counts"]["meshed_buildings"], 1)
        self.assertEqual(building["mask"]["source_pixels"], int(mask.sum()))
        for edge in building["boundary_edges"]:
            a, b = np.asarray(edge)
            middle = (a + b) / 2
            normal = np.array([b[1] - a[1], a[0] - b[0]])
            normal /= np.linalg.norm(normal)
            inside, outside = np.rint([middle - normal * 0.25, middle + normal * 0.25]).astype(int)
            self.assertTrue(mask[inside[1], inside[0]], "Interior side of each real boundary must be occupied")
            self.assertFalse(mask[outside[1], outside[0]], "No partition-cut wall is published")

    def test_large_staircase_footprint_is_vectorized_not_dropped_for_pixel_edge_count(self):
        yy, xx = np.mgrid[:193, :225]
        ground = (10 + xx * 0.005 + yy * 0.002).astype(np.float32)
        mask = (yy >= 15) & (yy <= 175) & (xx >= 20 + yy // 2) & (xx <= 210 - yy % 2)
        heights = ground.copy()
        heights[mask] += 15
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        building = source.buildings["objects"][0]
        self.assertLessEqual(len(building["polygon"]), reconstruction.MAX_MESH_RING_VERTICES)
        self.assertLessEqual(building["mask"]["display_fit"]["max_boundary_shift_px"], 1)
        self.assertGreaterEqual(building["mask"]["display_fit"]["source_mask_iou"], 0.98)
        with scene_source.open_source("fixture") as original:
            self.assertTrue(reconstruction._valid_building_packet(source.buildings, original))
        self.assertEqual(source.source["reconstruction"]["counts"]["replaced_terrain_pixels"], int(mask.sum()))
        np.testing.assert_allclose(source.terrain_surface[mask], ground[mask], atol=2e-5, rtol=0)
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Partitioned disk cache should restore")):
            restored = self.fixture.structured()
        self.assertEqual(restored.buildings, source.buildings)

    def test_exact_partition_work_is_globally_bounded_and_unpublished_pixels_are_not_lowered(self):
        self.scene(courtyard=True)
        with patch.object(reconstruction, "MAX_MESH_RINGS", 1), patch.object(reconstruction, "MAX_PARTITION_WORK_PIXELS", 1):
            source = self.fixture.structured()
        self.assertEqual(source.buildings["objects"], [])
        self.assertLessEqual(source.source["reconstruction"]["foundation"]["partition_work_pixels"], 1)
        np.testing.assert_array_equal(source.terrain_surface, source.surface)

    def test_partition_vertices_share_the_budget_instead_of_rejecting_a_supported_parent(self):
        yy, xx = np.mgrid[:129, :129]
        mask = (xx >= 15) & (xx <= 113) & (yy >= 15) & (yy <= 113)
        roof = 18 + 12 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 729)
        heights = np.where(mask, roof, 0).astype(np.float32)
        region = (slice(15, 114), slice(15, 114))
        fit, _ = reconstruction._roof_fit(heights, mask[region], region, 4096)
        parts, _ = reconstruction._partition_footprint(mask[region], region, 129, 129, fit)
        coordinates = np.concatenate([ring for rings in parts for ring in rings])
        count = len(np.unique(coordinates, axis=0))
        self.assertLess(count, len(coordinates))
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        with patch.object(reconstruction, "MAX_MESH_VERTICES", count), \
                patch.object(reconstruction, "vector_footprint", return_value=None):
            source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        self.assertEqual(source.source["reconstruction"]["foundation"]["footprint_vertices"], count)
        self.assertGreater(source.source["reconstruction"]["foundation"]["footprint_coordinate_entries"], count)
        self.assertEqual(source.source["reconstruction"]["counts"]["replaced_terrain_pixels"], int(mask.sum()))

    def test_curved_supported_roof_keeps_the_observed_metric_foundation_grade(self):
        yy, xx = np.mgrid[:129, :129]
        ground = (100 + xx * 0.07 + yy * 0.03).astype(np.float32)
        mask = (xx >= 15) & (xx <= 113) & (yy >= 15) & (yy <= 113)
        roof = ground + 12 + 12 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 729)
        heights = np.where(mask, roof, ground).astype(np.float32)
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        building = source.buildings["objects"][0]
        self.assertEqual(building["roof_fit"]["model"], "interior-supported-grid")
        self.assertEqual(building["foundation_fit"]["method"], "nearby-confident-ground-road")
        self.assertGreater(building["foundation_fit"]["height_range"][0], 100)
        np.testing.assert_allclose(source.terrain_surface[mask], ground[mask], atol=2e-5, rtol=0)
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Grid roofs must round-trip through disk")):
            restored = self.fixture.structured()
        self.assertEqual(restored.buildings, source.buildings)
        malformed = json.loads(json.dumps(source.buildings))
        malformed["objects"][0]["roof_fit"]["grid"]["x"][1] = malformed["objects"][0]["roof_fit"]["grid"]["x"][0]
        with scene_source.open_source("fixture") as original:
            self.assertFalse(reconstruction._valid_building_packet(malformed, original))

    def test_curved_roof_foundation_clearance_checks_interior_grid_valleys_not_only_outer_walls(self):
        yy, xx = np.mgrid[:129, :129]
        mask = (xx >= 15) & (xx <= 113) & (yy >= 15) & (yy <= 113)
        roof = 100 + 0.005 * ((xx - 64) ** 2 + (yy - 64) ** 2)
        heights = np.where(mask, roof, 105).astype(np.float32)
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        source = self.fixture.structured()
        self.assertEqual(source.source["reconstruction"]["counts"]["fitted_roofs"], 1)
        self.assertEqual(source.buildings["objects"], [])
        self.assertEqual(source.source["reconstruction"]["foundation"]["rejections"]["foundation-not-below-roof"], 1)
        np.testing.assert_array_equal(source.terrain_surface, source.surface)

    def test_multi_plane_architectural_fit_keeps_source_pixels_out_of_display_calibration(self):
        yy, xx = np.mgrid[:49, :65]
        x, y = (xx.ravel() - 32) / 32, (yy.ravel() - 24) / 24
        heights = 20 + x + y - 3 * np.maximum(0, x - 0.1) - 2 * np.maximum(0, y + 0.1)
        held_out = np.arange(len(x)) % 5 == 0
        simple = reconstruction._robust_fit(reconstruction._design(x, y), heights)
        score = reconstruction._source_score(heights[held_out] - reconstruction._design(x, y)[held_out] @ simple)
        before = heights.copy()
        fit = reconstruction._architectural_fit(x, y, heights, held_out, simple, None,
                                               (32, 24), (32, 24), 0.25, score)
        self.assertIsNotNone(fit)
        self.assertEqual(fit["model"], "continuous-multi-plane")
        self.assertEqual(len(fit["hinges"]), 2)
        self.assertLess(fit["source_fit"]["held_out_trimmed_mae_native"], score)
        np.testing.assert_array_equal(heights, before)

    def test_source_minus_agl_foundation_keeps_native_grade_and_no_zero_asl_guess(self):
        directory, expected_ground, heights, labels, mask = self.scene()
        labels[~mask] = 0
        np.save(directory / "semantic_labels.npy", labels, allow_pickle=False)
        self.add_agl(directory, heights - expected_ground)
        source = self.fixture.structured()
        building = source.buildings["objects"][0]
        foundation = building["foundation_fit"]
        self.assertEqual(foundation["method"], "source-surface-minus-AGL")
        self.assertEqual(foundation["origin_px"], building["roof_fit"]["origin_px"])
        self.assertEqual(foundation["scale_px"], building["roof_fit"]["scale_px"])
        np.testing.assert_allclose(source.terrain_surface[mask], expected_ground[mask], atol=2e-5, rtol=0)
        polygon = np.asarray(building["polygon"])
        predicted = reconstruction._roof_values(foundation, polygon[:, 0], polygon[:, 1])
        np.testing.assert_allclose(predicted, 100 + polygon[:, 0] * 0.07 + polygon[:, 1] * 0.03, atol=2e-5, rtol=0)
        self.assertGreater(foundation["height_range"][0], 100)
        self.assertGreater(foundation["height_range"][1] - foundation["height_range"][0], 4)

    def test_dem_fused_dsm_keeps_broad_ground_relief_and_native_elevation_foundations(self):
        yy, xx = np.mgrid[:129, :257]
        ground = (1641.7279 + 223.56128 * (xx / 256) ** 2).astype(np.float32)
        mask = ((xx >= 50) & (xx <= 72) & (yy >= 30) & (yy <= 66)) | (
            (xx >= 170) & (xx <= 194) & (yy >= 60) & (yy <= 92))
        agl = np.where(mask, 15, 0).astype(np.float32)
        heights = ground + agl
        directory = self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        self.add_agl(directory, agl, product="DSM")
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 2)
        self.assertEqual(source.source["reconstruction"]["foundation_policy"], "observed-source-ground")
        for building in source.buildings["objects"]:
            foundation = building["foundation_fit"]
            self.assertEqual(foundation["method"], "source-surface-minus-AGL")
            self.assertGreater(foundation["height_range"][0], 1600)
            self.assertGreater(foundation["minimum_roof_clearance_native"], 0)
        self.assertGreater(float(np.ptp(source.terrain_surface)), 220)
        self.assertGreater(float(source.terrain_surface.min()), 1600)
        np.testing.assert_array_equal(source.terrain_surface[~mask], source.surface[~mask])
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, heights)
            np.testing.assert_array_equal(original.agl, agl)

    def test_agl_only_source_does_not_invent_absolute_foundations(self):
        heights = np.full((65, 65), 3, np.float32)
        labels = np.zeros(heights.shape, np.uint8)
        labels[10:40, 10:40] = 1
        heights[labels == 1] = 15
        directory = self.fixture.make_scene(heights, labels)
        self.add_agl(directory, heights, product="AGL", surface_is_agl=True)
        source = self.fixture.structured()
        self.assertEqual(len(source.buildings["objects"]), 1)
        foundation = source.buildings["objects"][0]["foundation_fit"]
        self.assertEqual(foundation["method"], "local-agl-zero-plane")
        self.assertEqual(foundation["height_range"], [0.0, 0.0])
        self.assertTrue(np.all(source.terrain_surface[labels == 1] == 0))
        with scene_source.open_source("fixture") as original:
            np.testing.assert_array_equal(original.surface, heights)
            self.assertEqual(original.source["ground_reference"]["kind"], "local-plane")

    def test_assets_intersect_both_tiles_while_annotations_keep_centroid_ownership(self):
        yy, xx = np.mgrid[:129, :257]
        heights = (40 + xx * 0.04 + yy * 0.01).astype(np.float32)
        mask = (xx >= 100) & (xx <= 170) & (yy >= 20) & (yy <= 50)
        heights[mask] += 20
        self.fixture.make_scene(heights, np.where(mask, 1, 4).astype(np.uint8))
        manifest = self.manifest()
        tiles = {tile["id"]: tile for tile in manifest["tiles"]}
        left = self.client.get(tiles["1/0/0"]["meshes_url"]).json()
        right = self.client.get(tiles["1/1/0"]["meshes_url"]).json()
        self.assertEqual(left["version"], 1)
        self.assertEqual(left["representation"], "building-meshes")
        self.assertEqual(left["revision"], manifest["revision"])
        self.assertEqual(left["scene_id"], "fixture")
        self.assertEqual(left["tile_id"], "1/0/0")
        self.assertEqual(len(left["objects"]), 1)
        self.assertEqual(left["objects"], right["objects"])
        self.assertEqual(self.client.get(tiles["1/0/1"]["meshes_url"]).json()["objects"], [])
        outlines = [item for tile in (tiles["1/0/0"], tiles["1/1/0"])
                    for item in self.client.get(tile["objects_url"]).json()["objects"] if item["kind"] == "building"]
        self.assertEqual(len(outlines), 1)
        left_grid, right_grid = self.ground_tile(tiles["1/0/0"]), self.ground_tile(tiles["1/1/0"])
        np.testing.assert_array_equal(left_grid[:, 65], right_grid[:, 1])
        np.testing.assert_array_equal(left_grid[:, 66], right_grid[:, 2])
        np.testing.assert_array_equal(left_grid[:, 64], right_grid[:, 0])
        above, below = self.ground_tile(tiles["1/0/0"]), self.ground_tile(tiles["1/0/1"])
        np.testing.assert_array_equal(above[65], below[1])
        np.testing.assert_array_equal(above[66], below[2])

    def test_manifest_world_bounds_asset_protocol_and_revision_binding(self):
        heights = np.full((97, 129), 100, np.float32)
        labels = np.full(heights.shape, 4, np.uint8)
        labels[20:70, 30:90] = 1
        heights[labels == 1] = 120
        directory = self.fixture.make_scene(heights, labels, units="relative")
        self.add_agl(directory, heights - 90)
        raw, structured = self.manifest("surface"), self.manifest()
        self.assertEqual(raw["world"], structured["world"])
        self.assertEqual(structured["world"]["height_offset"], 100)
        self.assertEqual(structured["world"]["height_scale"], 0.6)
        np.testing.assert_allclose(structured["height_range"], [90, 120], atol=1e-8, rtol=0)
        self.assertNotIn("reconstruction", raw["source"])
        self.assertNotIn("ground_url", raw["tiles"][0])
        root = structured["tiles"][0]
        np.testing.assert_allclose((root["min_height"], root["max_height"]), (90, 120), atol=1e-8, rtol=0)
        self.assertTrue(root["ground_url"].endswith("/ground.bin?view=structured"))
        self.assertTrue(root["meshes_url"].endswith("/meshes.json?view=structured"))
        self.assertEqual((structured["segments"], structured["border"], structured["height_samples"]), (64, 1, 67))
        ground = self.ground_tile(root)
        composite = self.fixture.fixture.height_tile(root)
        self.assertLess(float(ground.min()), float(composite.min()))
        np.testing.assert_array_equal(ground[0], ground[1])
        np.testing.assert_array_equal(ground[:, 0], ground[:, 1])
        for tile in structured["tiles"]:
            payload = self.client.get(tile["meshes_url"]).json()
            for building in payload["objects"]:
                self.assertLessEqual(tile["min_height"], building["foundation_fit"]["height_range"][0])
                self.assertGreaterEqual(tile["max_height"], building["roof_fit"]["height_range"][1])
        mesh = self.client.get(root["meshes_url"])
        self.assertEqual(mesh.headers["content-type"], "application/json")
        self.assertIn("immutable", mesh.headers["cache-control"])
        self.assertIn(structured["revision"], mesh.headers["etag"])
        for kind in ("ground.bin", "meshes.json"):
            self.assertEqual(self.client.get(raw["tiles"][0]["height_url"].replace("height.bin", kind)).status_code, 404)
        self.assertEqual(self.client.get(root["ground_url"].replace("view=structured", "view=surface")).status_code, 409)
        with patch.object(reconstruction, "ALGORITHM_VERSION", "test-new-architecture"):
            changed = self.manifest()
            self.assertNotEqual(changed["revision"], structured["revision"])
            self.assertEqual(self.client.get(root["ground_url"]).status_code, 409)
            self.assertEqual(self.client.get(root["meshes_url"]).status_code, 409)

    def test_checked_disk_assets_restore_and_corruption_regenerates_without_model_execution(self):
        self.scene()
        original = self.fixture.structured()
        cache = reconstruction.CACHE_ROOT / "fixture" / original.revision
        record = json.loads((cache / "reconstruction.json").read_text())
        self.assertEqual(record["ground_sha256"], reconstruction._file_hash(cache / "ground.npy"))
        self.assertEqual(record["buildings_sha256"], reconstruction._file_hash(cache / "buildings.json"))
        reconstruction.clear_cache()
        with patch.object(semantic_model, "predict", side_effect=AssertionError("Validated derived cache must avoid prediction")):
            restored = self.fixture.structured()
        np.testing.assert_array_equal(restored.terrain_surface, original.terrain_surface)
        self.assertEqual(restored.buildings, original.buildings)
        for asset in ("ground.npy", "buildings.json"):
            with self.subTest(asset=asset):
                reconstruction.clear_cache()
                (cache / asset).write_bytes(b"corrupted fixture cache")
                with patch.object(semantic_model, "predict", wraps=semantic_model.predict) as predict:
                    repaired = self.fixture.structured()
                self.assertEqual(predict.call_count, 1)
                np.testing.assert_array_equal(repaired.terrain_surface, original.terrain_surface)
                self.assertEqual(repaired.buildings, original.buildings)
        self.assertLessEqual(sum(item.cache_bytes for item in reconstruction._cache.values()), reconstruction.MAX_CACHE_BYTES)

    def test_mesh_asset_size_bound_and_requested_cache_file_survives_pruning(self):
        self.scene()
        structured = self.manifest()
        root = structured["tiles"][0]
        with patch.object(scene_stream, "MAX_JSON_BYTES", 100):
            self.assertEqual(self.client.get(root["meshes_url"]).status_code, 413)
        self.assertFalse(any(scene_stream.CACHE_ROOT.rglob("*.part")))
        with patch.object(scene_stream, "MAX_DISK_BYTES", 20_000):
            for key in ("ground_url", "height_url", "ground_url"):
                response = self.client.get(root[key])
                self.assertEqual(response.status_code, 200)
            size = sum(path.stat().st_size for path in scene_stream.CACHE_ROOT.rglob("*") if path.is_file())
            self.assertLessEqual(size, 20_000)
        self.assertEqual(self.client.get(root["meshes_url"]).status_code, 200)

    def test_ground_and_mesh_reads_share_raw_structured_pruning_lease(self):
        self.scene()
        raw, structured = self.manifest("surface"), self.manifest()
        for key, filename in (("ground_url", "ground.bin"), ("meshes_url", "meshes.json")):
            with self.subTest(asset=filename):
                entered, release, second_started = threading.Event(), threading.Event(), threading.Event()
                actual_read = Path.read_bytes

                def paused_read(path):
                    if path.name == f"0-0-0-{filename}" and path.parent.name == f"structured-{structured['revision']}":
                        entered.set()
                        if not release.wait(3):
                            raise TimeoutError("Fixture read was not released")
                    return actual_read(path)

                def raw_read():
                    second_started.set()
                    return self.client.get(raw["tiles"][0]["height_url"])

                with patch.object(scene_stream, "MAX_DISK_REVISIONS", 1), \
                        patch.object(Path, "read_bytes", paused_read), ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(self.client.get, structured["tiles"][0][key])
                    try:
                        self.assertTrue(entered.wait(2))
                        second = pool.submit(raw_read)
                        self.assertTrue(second_started.wait(2))
                        with self.assertRaises(FutureTimeoutError):
                            second.result(timeout=0.1)
                    finally:
                        release.set()
                    for response in (first.result(timeout=3), second.result(timeout=3)):
                        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
