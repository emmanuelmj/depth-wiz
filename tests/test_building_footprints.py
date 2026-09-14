"""Vector display boundaries preserve native masks and explicit topology limits."""
import unittest

import numpy as np

from backend.services.building_footprints import inside_ring, vector_footprint


class VectorFootprintTests(unittest.TestCase):
    def test_rotated_pixel_staircases_become_bounded_straight_edges(self):
        yy, xx = np.mgrid[:120, :140]
        angle = np.deg2rad(21)
        u = (xx - 70) * np.cos(angle) + (yy - 60) * np.sin(angle)
        v = -(xx - 70) * np.sin(angle) + (yy - 60) * np.cos(angle)
        occupied = (np.abs(u) < 36) & (np.abs(v) < 24)
        original = occupied.copy()
        result = vector_footprint(occupied, (slice(0, 120), slice(0, 140)), 140, 120)
        self.assertIsNotNone(result)
        rings, metadata = result
        self.assertLessEqual(len(rings[0]), 12)
        self.assertLessEqual(metadata["max_boundary_shift_px"], 1)
        self.assertGreaterEqual(metadata["source_mask_iou"], 0.98)
        self.assertLess(metadata["display_vertices"], metadata["original_vertices"] / 3)
        np.testing.assert_array_equal(occupied, original)

    def test_courtyard_and_concave_wing_are_preserved(self):
        yy, xx = np.mgrid[:100, :110]
        occupied = ((xx > 10) & (xx < 90) & (yy > 10) & (yy < 50)) | (
            (xx > 10) & (xx < 50) & (yy >= 50) & (yy < 85))
        occupied[25:35, 25:35] = False
        result = vector_footprint(occupied, (slice(0, 100), slice(0, 110)), 110, 100)
        self.assertIsNotNone(result)
        rings, _ = result
        self.assertEqual(len(rings), 2)
        points = np.column_stack((xx.ravel(), yy.ravel()))
        rendered = inside_ring(points, rings[0]) & ~inside_ring(points, rings[1])
        np.testing.assert_array_equal(rendered.reshape(occupied.shape), occupied)

    def test_complexity_limits_retain_the_existing_partition_path(self):
        occupied = np.ones((30, 30), bool)
        occupied[10:20, 10:20] = False
        self.assertIsNone(vector_footprint(occupied, (slice(0, 30), slice(0, 30)), 30, 30, max_rings=1))
        self.assertIsNone(vector_footprint(occupied, (slice(0, 30), slice(0, 30)), 30, 30, max_vertices=3))


if __name__ == "__main__":
    unittest.main()
