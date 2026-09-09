"""Isolated upload/export regression tests; no real model, catalogue or network."""
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from backend.services import height_model, semantic_model
from backend.services.inference import run_depth_inference
from backend.services.exporter import export_metric_geotiff


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / "optical.png"
        self.height = np.arange(32 * 40, dtype=np.float32).reshape(32, 40) / 100
        Image.fromarray(np.full((32, 40, 3), 127, np.uint8)).save(self.input)
        for mock in (
            patch.object(semantic_model, "configured_provider", return_value="separate"),
            patch.object(height_model, "info", return_value={
                "model": "fixture", "run": "synthetic", "device": "cpu", "error": "missing fixture model",
            }),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_native_agl_export_has_no_assumed_geography_or_accuracy(self):
        with patch.object(height_model, "predict_agl", return_value=self.height), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            result = run_depth_inference(self.input, self.root / "result", strategy="cpu")
            with rasterio.open(self.root / "result" / result["dsm_file"]) as dataset:
                np.testing.assert_array_equal(dataset.read(1), self.height)
                self.assertIsNone(dataset.crs)
        self.assertTrue(result["surface_is_agl"])
        self.assertFalse(result["georeferenced"])
        self.assertFalse(result["calibrated"])
        self.assertIsNone(result["bounds_wgs84"])
        self.assertIsNone(result["gsd_m"])
        self.assertEqual(result["elevation_stats"]["ground_base_m"], 0)
        for name in ("rmse_m", "mae_m", "pearson_r", "accuracy_pct", "accuracy_percent"):
            self.assertNotIn(name, result)
            self.assertNotIn(name, result["elevation_stats"])

    def test_missing_model_is_an_error_not_a_brightness_prediction(self):
        with patch.object(height_model, "predict_agl", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Height model unavailable"):
                run_depth_inference(self.input, self.root / "missing", strategy="cpu")
        self.assertFalse((self.root / "missing" / "stats.json").exists())

    def test_export_requires_explicit_bounds(self):
        with self.assertRaises(TypeError):
            export_metric_geotiff(str(self.root / "invalid.tif"), self.height)
        self.assertFalse((self.root / "invalid.tif").exists())

    def test_geotiff_preserves_supplied_pixels_and_georeference(self):
        bounds = (-77.04, 38.89, -77.03, 38.90)
        path = export_metric_geotiff(str(self.root / "explicit.tif"), self.height, bounds, "EPSG:4326")
        with rasterio.open(path) as dataset:
            np.testing.assert_array_equal(dataset.read(1), self.height)
            self.assertEqual(dataset.crs.to_epsg(), 4326)
            np.testing.assert_allclose(tuple(dataset.bounds), bounds)


if __name__ == "__main__":
    unittest.main()
