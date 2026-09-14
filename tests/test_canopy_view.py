"""Ground-separated canopy fixtures; no model execution or live catalogue writes."""
import copy
import json
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import test_ground_view as ground_fixtures
from backend.services import canopy_geometry, canopy_view, scene_source, scene_stream


class CanopyViewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ground_fixtures.GroundViewTests()
        self.fixture.setUp()
        self.client = self.fixture.client
        canopy_view.clear_cache()

    def tearDown(self):
        canopy_view.clear_cache()
        self.fixture.tearDown()

    def test_supported_crowns_use_denser_native_boundary_samples(self):
        candidate = {"id": "a" * 20, "source_pixel": [40, 40]}
        valid = np.ones((81, 81), bool)
        crown = canopy_geometry._crown_proxy(candidate, [candidate], valid)
        self.assertIsNotNone(crown)
        self.assertGreater(len(crown["points"]), 25)
        self.assertLessEqual(len(crown["points"]), 49)
        self.assertLessEqual(len(crown["triangles"]), 72)
        self.assertLessEqual(len(crown["branch_samples"]), 3)
        for face in crown["triangles"]:
            yy, xx = canopy_geometry.triangle_pixels([crown["points"][i] for i in face], valid.shape)
            self.assertTrue(valid[yy, xx].all())

    def test_crown_does_not_bridge_a_height_valley_into_a_neighboring_tree(self):
        candidate = {"id": "a" * 20, "source_pixel": [40, 40]}
        valid = np.ones((81, 81), bool)
        agl = np.full(valid.shape, 10, np.float32)
        agl[:, 47:49] = 3
        agl[:, 49:] = 18
        original = agl.copy()
        crown = canopy_geometry._crown_proxy(candidate, [candidate], valid, agl)
        self.assertIsNotNone(crown)
        self.assertLess(crown["bounds_px"][2], 47)
        np.testing.assert_array_equal(agl, original)
    def test_canopy_is_separate_from_ground_and_source_heights_are_not_rewritten(self):
        ground, original, _, _, directory = self.fixture.scene(local_plane=True)
        unchanged = (directory / "surface.tif").read_bytes()
        with scene_source.open_view("fixture", "canopy") as source:
            np.testing.assert_array_equal(source.surface, ground)
            np.testing.assert_array_equal(source.canopy_surface, original)
            self.assertFalse(source.surface.flags.writeable)
            self.assertFalse(source.canopy_surface.flags.writeable)
            packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
            self.assertEqual(packet["version"], 2)
            self.assertEqual(packet["geometry"], "connected-source-envelopes")
            self.assertTrue(np.any(canopy_view.support_mask(source, (0, 0, 1, 1)) > 0))
            self.assertLessEqual(len(packet["samples"]), canopy_view.MAX_SOURCE_SAMPLES)
            self.assertEqual(packet["cluster_triangles"], [])
            self.assertEqual(len({tuple(sample[:2]) for sample in packet["samples"]}), len(packet["samples"]))
            for x, y, base, top, *rgb in packet["samples"]:
                self.assertEqual(source.canopy_mask[y, x], 1)
                self.assertEqual(base, float(ground[y, x]))
                self.assertEqual(top, float(original[y, x]))
                self.assertEqual(rgb, source.rgb[y, x].tolist())
            for face in packet["cluster_triangles"] + [face for crown in packet["crowns"] for face in crown["triangles"]]:
                yy, xx = canopy_geometry.triangle_pixels([packet["samples"][i][:2] for i in face], source.surface.shape)
                self.assertTrue(np.all(source.canopy_mask[yy, xx] == 1))
            manifest = scene_stream.manifest(source)
            self.assertGreaterEqual(manifest["tiles"][0]["max_height"],
                                    float(source.canopy_surface[source.canopy_mask == 1].max()))
            root = manifest["tiles"][0]
        response = self.client.get(root["ground_url"])
        self.assertEqual(response.status_code, 200)
        self.assertTrue(np.all(np.frombuffer(response.content, dtype="<f4") == 0))
        foliage = self.client.get(root["foliage_url"])
        self.assertEqual(foliage.status_code, 200)
        self.assertEqual(foliage.json()["samples"], packet["samples"])
        self.assertFalse(foliage.json()["instances_verified"])
        texture = self.client.get(root["canopy_color_url"])
        self.assertEqual(texture.status_code, 200)
        self.assertEqual(texture.headers["content-type"], "image/jpeg")
        self.assertEqual((directory / "surface.tif").read_bytes(), unchanged)
        self.assertEqual(self.client.get("/api/inspect/fixture?x=110&y=80").json()["metrics"]["native_height"],
                         float(original[80, 110]))
        upper = self.client.get(root["canopy_height_url"])
        self.assertEqual(upper.status_code, 200)
        self.assertTrue(np.any(np.frombuffer(upper.content, dtype="<f4") > 2))
        base = self.client.get(root["canopy_base_url"])
        self.assertEqual(base.status_code, 200)
        self.assertTrue(np.all(np.frombuffer(base.content, dtype="<f4") <= np.frombuffer(upper.content, dtype="<f4")))
        shell = self.client.get(root["canopy_shell_url"])
        self.assertEqual(shell.status_code, 200)
        self.assertEqual(shell.json()["representation"], "canopy-shell-footprints")
        self.assertGreater(len(shell.json()["patches"]), 0)
        support = self.client.get(root["canopy_support_url"])
        self.assertEqual(support.status_code, 200)
        self.assertEqual(len(support.content), int(np.prod(root["canopy_support"]["size"])))
        self.assertTrue(set(support.content) <= {0, 128, 255})

    def test_canopy_does_not_flatten_actual_terrain_slopes(self):
        ground, original, _, _, _ = self.fixture.scene()
        with scene_source.open_view("fixture", "canopy") as source:
            np.testing.assert_allclose(source.surface, ground, atol=2e-5, rtol=0)
            np.testing.assert_array_equal(source.canopy_surface, original)
            self.assertGreater(float(np.ptp(source.surface)), 10)

    def test_complete_crowns_and_estimated_stems_have_one_tile_owner(self):
        self.fixture.scene(local_plane=True)
        with scene_source.open_view("fixture", "canopy") as source:
            source.trees = copy.deepcopy(source.trees)
            source.trees["crowns"] = [
                {"id": "a" * 20, "source_pixel": [110, 80], "evidence": "tree-class-and-agl"},
                {"id": "b" * 20, "source_pixel": [20, 72], "evidence": "raised-vegetation"},
            ]
            root = canopy_view.foliage_for_tile(source, 0, 0, 0)
            root_crown = root["crowns"][0]
            root_points = [root["samples"][i] for i in sorted({i for face in root_crown["triangles"] for i in face})]
            for z in range(3):
                crowns, stems = [], []
                for y in range(1 << z):
                    for x in range(1 << z):
                        packet = canopy_view.foliage_for_tile(source, z, x, y)
                        crowns.extend(item["id"] for item in packet["crowns"])
                        stems.extend(item["id"] for item in packet["trunks"])
                        self.assertLessEqual(len(packet["samples"]), canopy_view.MAX_SOURCE_SAMPLES)
                        for crown in packet["crowns"]:
                            points = [packet["samples"][i] for i in sorted({i for face in crown["triangles"] for i in face})]
                            self.assertEqual(points, root_points, "LOD must not replace half of a centre-owned crown")
                self.assertEqual(crowns, ["a" * 20])
                self.assertEqual(stems, ["a" * 20])

    def test_ground_view_omits_foliage_and_canopy_requires_real_ground_evidence(self):
        self.fixture.scene(local_plane=True)
        response = self.client.get("/api/scenes/fixture/stream?view=terrain")
        root = response.json()["tiles"][0]
        self.assertNotIn("foliage_url", root)
        self.assertEqual(self.client.get(root["height_url"].replace("height.bin", "foliage.json")).status_code, 404)
        with scene_source.open_source("fixture") as original:
            original.agl = None
            with self.assertRaisesRegex(HTTPException, "AGL"):
                with canopy_view.open_canopy(original):
                    pass

    def test_uncertain_vegetation_cannot_create_canopy_or_stem_geometry(self):
        self.fixture.scene(local_plane=True)
        with scene_source.open_view("fixture", "structured") as structured:
            structured = copy.deepcopy(structured)
        structured.canopy_mask[82, 116] = 2
        structured.trees["crowns"] = [
            {"id": "a" * 20, "source_pixel": [110, 80], "evidence": "tree-class-and-agl"},
            {"id": "b" * 20, "source_pixel": [116, 82], "evidence": "raised-vegetation"},
        ]
        with scene_source.open_source("fixture") as original:
            source = canopy_view.canopy_source(original, structured)
        packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertFalse(any(sample[:2] == [116, 82] for sample in packet["samples"]))
        self.assertEqual([trunk["id"] for trunk in packet["trunks"]], ["a" * 20])
        self.assertEqual([crown["id"] for crown in source.trees["crowns"]], ["a" * 20])
        self.assertEqual(source.source["reconstruction"]["trees"]["counts"]["crown_candidates"], 1)
        self.assertEqual([crown["id"] for crown in packet["crowns"]], ["a" * 20])
        for crown in packet["crowns"]:
            for face in crown["triangles"]:
                yy, xx = canopy_geometry.triangle_pixels([packet["samples"][i][:2] for i in face], source.surface.shape)
                self.assertTrue(np.all(source.canopy_mask[yy, xx] == 1))

    def test_canopy_assets_have_separate_revision_and_bounded_cache(self):
        self.fixture.scene(local_plane=True)
        with scene_source.open_view("fixture", "canopy") as first:
            revision = first.revision
        with scene_source.open_view("fixture", "terrain") as ground:
            self.assertNotEqual(revision, ground.revision)
        with patch.object(canopy_view, "ALGORITHM_VERSION", "next-canopy-display"):
            with scene_source.open_view("fixture", "canopy") as changed:
                self.assertNotEqual(revision, changed.revision)
        self.assertLessEqual(sum(item.cache_bytes for item in canopy_view._cache.values()), canopy_view.MAX_CACHE_BYTES)


class ConnectedCanopyGeometryTests(unittest.TestCase):
    def test_shell_interpolation_carriers_preserve_height_above_local_ground(self):
        yy, xx = np.mgrid[:65, :97]
        ground = (100 + 4 * xx + 2 * yy).astype(np.float32)
        valid = (xx >= 30) & (xx <= 50) & (yy >= 20) & (yy <= 40)
        agl = np.where(valid, 4, 0).astype(np.float32)
        original_ground, original_agl = ground.copy(), agl.copy()
        source = SimpleNamespace(surface=ground, width=97, height=65, source={"gsd_m": 0.5})

        upper, lower, patches = canopy_geometry.canopy_shell_field(source, valid, agl)

        self.assertGreater(len(patches), 0)
        np.testing.assert_allclose(upper - ground, 4, atol=1e-5, rtol=0)
        self.assertTrue(np.all(lower >= ground))
        self.assertTrue(np.all(lower <= upper))
        # The same invariant must survive the interpolation used at clipped edges.
        xs = np.array([0.25, 29.5, 39.25, 50.5, 95.75])
        ys = np.array([0.5, 19.5, 30.25, 40.5, 63.75])
        np.testing.assert_allclose(
            scene_source.bilinear(upper, xs, ys) - scene_source.bilinear(ground, xs, ys),
            4, atol=1e-5, rtol=0,
        )
        np.testing.assert_array_equal(ground, original_ground)
        np.testing.assert_array_equal(agl, original_agl)
        self.assertFalse(upper.flags.writeable)
        self.assertFalse(lower.flags.writeable)

    def source(self, size=97, *, centres=((47, 43),), holes=True):
        yy, xx = np.mgrid[:size, :size]
        valid = ((xx > 5) & (xx < size - 6) & (yy > 5) & (yy < size - 6))
        if holes:
            valid[20:60, 63:65] = False
            valid[60:67, 28:35] = False
        mask = valid.astype(np.uint8)
        ground = (100 + xx * 0.08 + yy * 0.04).astype(np.float32)
        agl = np.full((size, size), 8, np.float32)
        for x, y in centres:
            agl += (10 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 80)).astype(np.float32)
        top = (ground + agl).astype(np.float32)
        return SimpleNamespace(
            source={"representation": "canopy", "gsd_m": None}, canopy_mask=mask, canopy_surface=top,
            surface=ground, rgb=np.full((size, size, 3), [62, 111, 45], dtype=np.uint8),
            trees={"crowns": [{"id": f"{i + 1:020x}", "source_pixel": [x, y]} for i, (x, y) in enumerate(centres)],
                   "source_revision": "native-source-hash", "semantic_revision": "saved-mask-hash"},
            width=size, height=size, revision="connected-canopy-revision", row={"id": "isolated-canopy"},
            cache_bytes=0,
        )

    def test_crown_topology_is_connected_and_retains_native_evidence(self):
        source = self.source()
        before = source.canopy_surface.copy()
        packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertEqual(len(packet["crowns"]), 1)
        self.assertEqual(len(packet["trunks"]), 1)
        self.assertEqual(len(packet["trunks"][0]["branch_samples"]), 3)
        for crown in packet["crowns"]:
            adjacency, counts = {}, {}
            used = set()
            for face in crown["triangles"]:
                points = [packet["samples"][i][:2] for i in face]
                yy, xx = canopy_geometry.triangle_pixels(points, source.surface.shape)
                self.assertTrue(np.all(source.canopy_mask[yy, xx] == 1))
                for a, b in zip(face, face[1:] + face[:1]):
                    used.add(a)
                    adjacency.setdefault(a, set()).add(b)
                    edge = tuple(sorted([a, b]))
                    counts[edge] = counts.get(edge, 0) + 1
            visited, pending = set(), [crown["center"]]
            while pending:
                index = pending.pop()
                if index in visited:
                    continue
                visited.add(index)
                pending.extend(adjacency[index])
            self.assertEqual(visited, used)
            self.assertTrue(all(n <= 2 for n in counts.values()))
            self.assertGreater(len(crown["triangles"]), 10)
            self.assertEqual(packet["samples"][crown["center"]][:2], crown["source_pixel"])
        for x, y, ground, height, *rgb in packet["samples"]:
            self.assertEqual(ground, float(source.surface[y, x]))
            self.assertEqual(height, float(source.canopy_surface[y, x]))
            self.assertEqual(rgb, source.rgb[y, x].tolist())
        np.testing.assert_array_equal(source.canopy_surface, before)
        self.assertEqual(packet["source_revision"], "native-source-hash")
        self.assertEqual(packet["semantic_revision"], "saved-mask-hash")

    def test_one_pixel_holes_and_uncertainty_are_not_bridged_by_coarse_triangles(self):
        mask = np.ones((6, 6), bool)
        mask[1, 4] = False
        points = [[0, 0], [4, 0], [0, 4]]
        yy, xx = canopy_geometry.triangle_pixels(points, mask.shape)
        self.assertIn((1, 4), set(zip(yy, xx)), "Triangle edges also touch source pixel squares")
        source = self.source(centres=((47, 43), (75, 74)))
        source.canopy_mask[43, 52] = 0
        source.canopy_mask[74, 75] = 2
        packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertEqual(len(packet["crowns"]), 1)
        self.assertEqual(len(packet["trunks"]), 1)
        for face in packet["cluster_triangles"] + [f for c in packet["crowns"] for f in c["triangles"]]:
            yy, xx = canopy_geometry.triangle_pixels([packet["samples"][i][:2] for i in face], source.surface.shape)
            self.assertTrue(np.all(source.canopy_mask[yy, xx] == 1))

    def test_irregular_integer_spokes_do_not_leave_t_junctions(self):
        source = self.source(centres=((47, 43),))
        source.canopy_surface = source.surface + 12
        source.canopy_mask[:] = 0
        outer = [[51, 43], [51, 45], [50, 47], [47, 48], [44, 48], [35, 50],
                 [40, 43], [43, 41], [44, 39], [47, 39], [49, 40], [50, 41]]
        for i in range(len(outer)):
            yy, xx = canopy_geometry.triangle_pixels([[47, 43], outer[i], outer[(i + 1) % len(outer)]],
                                                     source.surface.shape)
            source.canopy_mask[yy, xx] = 1
        with patch.object(canopy_geometry, "CROWN_DIRECTIONS", 12):
            packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertEqual(len(packet["crowns"]), 1)
        faces = packet["crowns"][0]["triangles"]
        edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in zip(face, face[1:] + face[:1]))
        degrees = Counter(index for edge, count in edges.items() if count == 1 for index in edge)
        self.assertTrue(all(count <= 2 for count in edges.values()))
        self.assertTrue(all(degree == 2 for degree in degrees.values()))
        self.assertAlmostEqual(sum(abs(canopy_geometry._area([packet["samples"][i][:2] for i in face]))
                                   for face in faces),
                               sum(abs(canopy_geometry._area([[47, 43], outer[i], outer[(i + 1) % len(outer)]]))
                                   for i in range(len(outer))))

    def test_dense_unseeded_canopy_is_an_unresolved_bounded_cluster(self):
        source = self.source(size=257, centres=(), holes=False)
        packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertEqual(packet["crowns"], [])
        self.assertEqual(packet["trunks"], [])
        self.assertGreater(packet["unresolved_source_pixels"], 50000)
        self.assertGreater(len(packet["cluster_triangles"]), 1000)
        self.assertLessEqual(len(packet["samples"]), canopy_view.MAX_SAMPLES)
        self.assertLessEqual(len(packet["cluster_triangles"]), canopy_view.MAX_SAMPLES * 2)
        self.assertLess(len(json.dumps(packet).encode()), 2 * 1024 * 1024)
        self.assertEqual(packet["display_counts"]["crown_envelopes"], 0)
        self.assertEqual(packet["display_counts"]["estimated_branches"], 0)
        self.assertEqual(packet["display_counts"]["unresolved_patches"], 1)
        self.assertEqual(packet["display_counts"]["unresolved_top_triangles"], len(packet["cluster_triangles"]))

    def test_surface_support_preserves_every_accepted_pixel_without_inventing_instances(self):
        source = self.source(size=129, centres=(), holes=True)
        source.canopy_mask[80:86, 50:56] = 2
        before = source.canopy_surface.copy()
        for level in range(3):
            reconstructed = np.zeros(source.surface.shape, np.uint8)
            for y in range(1 << level):
                for x in range(1 << level):
                    bounds = scene_stream.tile_bounds(level, x, y)
                    layout = canopy_view.support_layout(source, bounds)
                    mask = canopy_view.support_mask(source, bounds)
                    left, top = layout["origin"]
                    x0, y0, x1, y1 = canopy_view._tile_pixels(source, level, x, y)
                    reconstructed[y0:y1, x0:x1] = mask[y0 - top:y1 - top, x0 - left:x1 - left]
            np.testing.assert_array_equal(reconstructed == 255, source.canopy_mask == 1)
            self.assertFalse(np.any(reconstructed == 128), "No crown may be invented for unseeded canopy")
        np.testing.assert_array_equal(source.canopy_surface, before)
        self.assertEqual(source.trees["crowns"], [])

    def test_source_pixel_support_excludes_low_heights_and_retains_crown_boundaries(self):
        source = self.source(centres=((47, 43),), holes=True)
        source.canopy_surface[80, 80] = source.surface[80, 80] + 1
        mask = canopy_view.support_mask(source, (0, 0, 1, 1))[1:-1, 1:-1]
        self.assertEqual(mask.shape, source.surface.shape)
        accepted = (source.canopy_mask == 1) & (source.canopy_surface - source.surface >= 2)
        np.testing.assert_array_equal(mask > 0, accepted)
        self.assertTrue(np.any(mask == 128))
        self.assertTrue(np.any(mask == 255))
        self.assertEqual(mask[80, 80], 0)
        field = canopy_view._field(source)
        covered = np.zeros(source.surface.shape, bool)
        for crown in field.crowns:
            for face in crown["triangles"]:
                yy, xx = canopy_geometry.triangle_pixels([crown["points"][i] for i in face],
                                                         source.surface.shape, margin=-0.5)
                covered[yy, xx] = True
        interior = canopy_geometry.ndimage.binary_erosion(covered, structure=np.ones((3, 3), bool))
        np.testing.assert_array_equal(mask == 128, accepted & interior)
        self.assertTrue(np.all(mask[accepted & covered & ~interior] == 255))

    def test_unresolved_patch_counts_are_not_tree_counts(self):
        source = self.source(centres=(), holes=False)
        source.canopy_mask[:] = 0
        source.canopy_mask[7:43, 7:40] = 1
        source.canopy_mask[7:43, 57:90] = 1
        source.canopy_mask[20:25, 16:21] = 0
        packet = canopy_view.foliage_for_tile(source, 0, 0, 0)
        self.assertEqual(packet["display_counts"]["unresolved_patches"], 2)
        self.assertEqual(packet["display_counts"]["crown_envelopes"], 0)
        self.assertEqual(packet["display_counts"]["estimated_stems"], 0)
        self.assertEqual(canopy_geometry.triangle_patch_count([[0, 1, 2], [2, 1, 3], [3, 4, 5]]), 2)

    def test_shell_thickness_tapers_with_source_spacing_without_lowering_ground(self):
        source = self.source(size=97, centres=(), holes=False)
        source.source["gsd_m"] = 0.3
        original = source.canopy_surface.copy()
        field = canopy_view._field(source)
        self.assertAlmostEqual(float(field.upper[6, 6] - field.lower[6, 6]), 0.36, places=4)
        self.assertAlmostEqual(float(field.upper[48, 48] - field.lower[48, 48]), 8 * 0.35, places=4)
        np.testing.assert_array_equal(source.canopy_surface, original)
        self.assertFalse(field.upper.flags.writeable)
        self.assertFalse(field.lower.flags.writeable)
        self.assertGreater(len(field.patches), 0)

    def test_packets_are_deterministic_even_if_candidate_input_order_changes(self):
        source = self.source(centres=((30, 30), (69, 63)))
        first = json.dumps(canopy_view.foliage_for_tile(source, 0, 0, 0), sort_keys=True)
        source.trees["crowns"].reverse()
        again = json.dumps(canopy_view.foliage_for_tile(source, 0, 0, 0), sort_keys=True)
        self.assertEqual(first, again)

    def test_native_crown_shape_is_independent_of_display_scale_and_gsd(self):
        source = self.source()
        first = canopy_view.foliage_for_tile(source, 0, 0, 0)
        source.source["gsd_m"] = 0.17
        again = canopy_view.foliage_for_tile(source, 0, 0, 0)
        for key in ("samples", "crowns", "cluster_triangles", "source_revision", "semantic_revision", "display_tops"):
            self.assertEqual(first[key], again[key])
        for a, b in zip(first["trunks"], again["trunks"]):
            self.assertEqual({key: value for key, value in a.items() if key != "display_base_height"},
                             {key: value for key, value in b.items() if key != "display_base_height"})
        self.assertNotEqual(first["display_bases"], again["display_bases"],
                            "Only the estimated underside thickness uses physical horizontal spacing")

    def test_bounds_include_complete_border_crown_and_off_tile_native_extrema(self):
        source = self.source(size=129, centres=((62, 45),), holes=False)
        source.canopy_surface = source.surface + 12
        source.surface[45, 93] += 30
        source.canopy_surface[45, 93] += 30
        root = canopy_view.foliage_for_tile(source, 0, 0, 0)
        left = canopy_view.foliage_for_tile(source, 1, 0, 0)
        right = canopy_view.foliage_for_tile(source, 1, 1, 0)
        self.assertEqual(len(left["crowns"]), 1)
        self.assertEqual(right["crowns"], [])
        self.assertEqual(left["trunks"], root["trunks"])
        self.assertGreater(left["bounds"]["bounds_px"][2], 64)
        self.assertEqual(left["bounds"]["padding_px"], 32)
        crown_samples = [left["samples"][i] for face in left["crowns"][0]["triangles"] for i in face]
        self.assertLessEqual(left["bounds"]["min_height"], min(p[2] for p in crown_samples))
        self.assertGreaterEqual(left["bounds"]["max_height"], max(p[3] for p in crown_samples))
        self.assertGreater(left["bounds"]["max_height"], float(source.canopy_surface[:64, :64].max()))
        self.assertTrue(any(p[0] > 64 for p in crown_samples))


if __name__ == "__main__":
    unittest.main()
