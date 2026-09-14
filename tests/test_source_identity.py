"""Only exact reviewed pixel identities can supply missing image resolution."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from backend.services import source_identity


class SourceIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "catalogue.json"
        self.rgb = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        self.entry = {"id": "verified-fixture", "width": 16, "height": 12, "gsd_m": 0.33,
                      "rgb_sha256": hashlib.sha256(self.rgb.tobytes()).hexdigest(),
                      "gsd_source": "reviewed fixture metadata", "reference": "fixture"}
        self.path.write_text(json.dumps({"version": 1, "images": [self.entry]}))
        patched = patch.object(source_identity, "CATALOGUE", self.path)
        patched.start()
        self.addCleanup(patched.stop)
        source_identity._catalogue.cache_clear()
        self.addCleanup(source_identity._catalogue.cache_clear)

    def test_exact_rgb_match_can_supply_metadata_without_height_or_coordinate_data(self):
        result = source_identity.identify_rgb(self.rgb)
        self.assertEqual(result["gsd_m"], 0.33)
        self.assertNotIn("height_raster", result)
        self.assertNotIn("coordinates", result)
        result["gsd_m"] = 1
        self.assertEqual(source_identity.identify_rgb(self.rgb)["gsd_m"], 0.33)

    def test_resized_or_changed_images_do_not_inherit_the_original_resolution(self):
        changed = self.rgb.copy()
        changed[0, 0, 0] ^= 1
        self.assertIsNone(source_identity.identify_rgb(changed))
        self.assertIsNone(source_identity.identify_rgb(self.rgb[::2, ::2]))
        self.assertIsNone(source_identity.identify_hash(self.entry["rgb_sha256"], 8, 6))
        self.assertIsNone(source_identity.identify_hash(None, 16, 12))

    def test_invalid_catalogue_is_not_a_guessed_resolution(self):
        self.entry["gsd_m"] = -1
        self.path.write_text(json.dumps({"version": 1, "images": [self.entry]}))
        with self.assertRaises(ValueError):
            source_identity.identify_rgb(self.rgb)


if __name__ == "__main__":
    unittest.main()
