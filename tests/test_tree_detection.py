import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from backend.services import tree_detection
from backend.services.scene_source import SceneSource
from backend.services.semantic_model import CLASS_IDS, SemanticResult


def fixture(surface, labels, *, units="relative", product="DSM", agl=None, confidence=None, tree_class=True, gsd=None):
    source = SceneSource(
        {"id": "fixture"}, {}, "a" * 24, (), np.asarray(surface, np.float32),
        np.zeros((*surface.shape, 3), np.uint8),
        {"units": units, "product": product, "gsd_m": gsd, "calibrated": False}, {}, Path("fixture.tif"), agl=agl,
    )
    mapping = {str(index): name for name, index in CLASS_IDS.items() if tree_class or name != "tree"}
    semantics = SemanticResult(
        np.asarray(labels, np.uint8), np.ones(surface.shape, np.float32) if confidence is None else confidence,
        "b" * 64, 0.65, {"id": "fixture"}, {"class_map": mapping},
    )
    return source, semantics


def peaks_fixture():
    yy, xx = np.mgrid[:97, :129]
    left, right = (xx - 30) ** 2 + (yy - 35) ** 2, (xx - 95) ** 2 + (yy - 65) ** 2
    height = (12 * np.exp(-left / 70) + 9 * np.exp(-right / 60)).astype(np.float32)
    labels = np.where((left < 16 ** 2) | (right < 16 ** 2), CLASS_IDS["tree"], CLASS_IDS["ground"]).astype(np.uint8)
    return height, labels


class TreeDetectionTests(unittest.TestCase):
    def test_tree_class_is_preserved_without_promoting_grass_roads_roofs_or_water(self):
        labels = np.array([[6, 3, 1, 2, 4, 5], [6, 3, 1, 2, 4, 0]], np.uint8)
        source, semantics = fixture(np.ones(labels.shape, np.float32) * 50, labels)
        result = tree_detection.identify_trees(source, semantics)
        np.testing.assert_array_equal(result.mask, (labels == 6).astype(np.uint8))
        self.assertEqual(result.summary["status"], "available")
        self.assertIsNone(result.summary["minimum_height_m"])
        self.assertEqual(result.crowns, [])

    def test_old_unsplit_vegetation_cannot_be_relabelled_as_tree_even_when_tall(self):
        labels = np.full((12, 12), CLASS_IDS["vegetation"], np.uint8)
        height = np.full(labels.shape, 30, np.float32)
        source, semantics = fixture(height, labels, units="m", agl=height, tree_class=False)
        result = tree_detection.identify_trees(source, semantics)
        self.assertEqual(result.summary["status"], "unavailable")
        self.assertIn("cannot be recovered", result.summary["reason"])
        self.assertFalse(result.mask.any())
        self.assertFalse(result.crowns)

    def test_confidence_abstention_and_metric_agl_gate_keep_uncertain_vegetation_distinct(self):
        labels = np.array([[6, 6, 3, 3, 1, 2], [6, 6, 3, 4, 5, 0]], np.uint8)
        agl = np.array([[8, 1, 8, 1, 20, 20], [8, 2, 8, 20, 20, 20]], np.float32)
        confidence = np.ones(labels.shape, np.float32)
        confidence[1, 0] = confidence[1, 2] = 0.64
        source, semantics = fixture(agl + 100, labels, units="m", agl=agl, confidence=confidence)
        result = tree_detection.identify_trees(source, semantics)
        np.testing.assert_array_equal(result.mask, [[1, 0, 2, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
        self.assertEqual(result.summary["counts"]["rejected_low_height_pixels"], 1)
        self.assertEqual(result.summary["counts"]["low_confidence_tree_pixels"], 1)
        self.assertEqual(result.summary["minimum_height_m"], 2)

    def test_dsm_or_relative_agl_never_invents_a_metre_gate(self):
        labels = np.tile(np.array([6, 3], np.uint8), (10, 5))
        heights = np.full(labels.shape, 0.1, np.float32)
        for units, product, agl in (("m", "DSM", None), ("relative", "AGL", heights)):
            source, semantics = fixture(heights, labels, units=units, product=product, agl=agl)
            result = tree_detection.identify_trees(source, semantics)
            np.testing.assert_array_equal(result.mask, (labels == 6).astype(np.uint8))
            self.assertIsNone(result.summary["minimum_height_m"])
        source, semantics = fixture(heights, labels, units="m", product="AGL")
        self.assertFalse(tree_detection.identify_trees(source, semantics).mask.any())

    def test_explicit_joint_low_vegetation_does_not_become_canopy_from_height_alone(self):
        labels = np.tile(np.array([6, 3], np.uint8), (12, 6))
        heights = np.full(labels.shape, 8, np.float32)
        source, semantics = fixture(heights, labels, units="m", product="AGL")
        semantics.provenance["inference"] = {"provider": "joint", "vegetation_semantics": "low-vegetation"}
        result = tree_detection.identify_trees(source, semantics)
        np.testing.assert_array_equal(result.mask, (labels == 6).astype(np.uint8))
        self.assertEqual(result.summary["counts"]["height_supported_pixels"], 0)
        self.assertEqual(result.summary["counts"]["height_semantic_disagreements"], int(np.count_nonzero(labels == 3)))

    def test_two_supported_peaks_have_correct_coordinates_heights_and_stable_ids(self):
        height, labels = peaks_fixture()
        source, semantics = fixture(height, labels)
        snapshot = source.surface.copy(), semantics.labels.copy(), semantics.confidence.copy()
        result = tree_detection.identify_trees(source, semantics)
        self.assertEqual(sorted(c["source_pixel"] for c in result.crowns), [[30, 35], [95, 65]])
        self.assertEqual(result.crowns, tree_detection.identify_trees(source, semantics).crowns)
        self.assertFalse(result.summary["instances_verified"])
        self.assertEqual(result.summary["parameters"]["minimum_spacing_px"], 8)
        self.assertIsNone(result.summary["parameters"]["minimum_spacing_m"])
        for crown in result.crowns:
            x, y = crown["source_pixel"]
            self.assertEqual(crown["native_height"], float(height[y, x]))
            self.assertEqual(crown["evidence"], "tree-class-only")
            self.assertGreater(crown["prominence_native"], 0)
        for original, value in zip(snapshot, (source.surface, semantics.labels, semantics.confidence)):
            np.testing.assert_array_equal(value, original)
        source.revision = "c" * 24
        changed = tree_detection.identify_trees(source, semantics)
        self.assertNotEqual(result.crowns[0]["id"], changed.crowns[0]["id"])

    def test_terrain_slope_does_not_replace_tree_peaks_when_metric_agl_exists(self):
        agl, labels = peaks_fixture()
        yy, xx = np.indices(agl.shape)
        surface = (1000 + 2 * xx + yy + agl).astype(np.float32)
        source, semantics = fixture(surface, labels, units="m", agl=agl)
        original = source.surface.copy()
        result = tree_detection.identify_trees(source, semantics)
        self.assertEqual(sorted(crown["source_pixel"] for crown in result.crowns), [[30, 35], [95, 65]])
        self.assertEqual(result.summary["parameters"]["peak_height_basis"], "metric-agl")
        for crown in result.crowns:
            x, y = crown["source_pixel"]
            self.assertEqual(crown["native_height"], float(surface[y, x]))
        np.testing.assert_array_equal(source.surface, original)

    def test_flat_monotone_and_boundary_roofs_do_not_generate_a_tree_inventory(self):
        yy, xx = np.mgrid[:65, :65]
        labels = np.full(xx.shape, CLASS_IDS["tree"], np.uint8)
        for heights in (np.ones(xx.shape) * 10, xx + yy * 0.3):
            result = tree_detection.identify_trees(*fixture(heights, labels))
            self.assertEqual(result.crowns, [])
            self.assertEqual(result.summary["counts"]["unresolved_components"], 1)
        labels[:, :32] = CLASS_IDS["building"]
        heights = np.where(xx < 32, 100, 4).astype(np.float32)
        self.assertEqual(tree_detection.identify_trees(*fixture(heights, labels)).crowns, [])

    def test_budgets_omit_centres_not_canopy_and_declared_gsd_is_not_invented(self):
        height, labels = peaks_fixture()
        source, semantics = fixture(height, labels, gsd=0.25)
        full = tree_detection.identify_trees(source, semantics)
        with patch.object(tree_detection, "MAX_CROWNS", 1):
            limited = tree_detection.identify_trees(source, semantics)
        np.testing.assert_array_equal(limited.mask, full.mask)
        self.assertEqual(len(limited.crowns), 1)
        self.assertTrue(limited.summary["truncated"])
        self.assertEqual(limited.summary["parameters"]["minimum_spacing_m"], 2)

    def test_invalid_inputs_raise_explicit_errors(self):
        height, labels = peaks_fixture()
        cases = [
            lambda s, r: setattr(r, "confidence", np.ones((2, 2), np.float32)),
            lambda s, r: r.confidence.__setitem__((0, 0), np.nan),
            lambda s, r: s.surface.__setitem__((0, 0), np.inf),
            lambda s, r: r.labels.__setitem__((0, 0), 255),
            lambda s, r: setattr(s, "agl", np.ones((2, 2), np.float32)),
            lambda s, r: setattr(s, "agl", np.full(s.surface.shape, -1, np.float32)),
            lambda s, r: setattr(r, "threshold", 0.4),
            lambda s, r: s.source.update(gsd_m=0),
        ]
        for change in cases:
            source, semantics = fixture(height.copy(), labels.copy())
            change(source, semantics)
            with self.assertRaises(HTTPException):
                tree_detection.identify_trees(source, semantics)


if __name__ == "__main__":
    unittest.main()
