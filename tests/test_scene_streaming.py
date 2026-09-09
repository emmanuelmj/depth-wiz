"""Isolated native-raster/API regressions. Never invokes a model or the live server."""
import io
import asyncio
import json
import math
import shutil
import sqlite3
import threading
import time
import unittest
import uuid
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import httpx
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.errors import NotGeoreferencedWarning

from backend.api import routes
from backend.db import queries
from backend.main import app
from backend.services import inference, render_telemetry, scene_source, scene_stream


def image_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


class BackendSceneStreamingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/.backend-fixtures") / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.data = self.root / "data"
        self.data.mkdir()
        self.db = self.root / "scenes.db"
        connection = sqlite3.connect(self.db)
        connection.executescript("""
            CREATE TABLE scenes (
                id TEXT PRIMARY KEY, name TEXT, landscape_type TEXT, file_format TEXT,
                is_georeferenced INTEGER, crs TEXT,
                bbox_min_x REAL, bbox_min_y REAL, bbox_max_x REAL, bbox_max_y REAL,
                optical_path TEXT, dsm_path TEXT, height_texture TEXT,
                min_elevation_m REAL, max_elevation_m REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE point_inspections (
                id INTEGER PRIMARY KEY, scene_id TEXT, label TEXT, pixel_x INTEGER, pixel_y INTEGER,
                lat REAL, lon REAL, elevation_z_m REAL NOT NULL, height_agl_m REAL NOT NULL
            );
        """)
        connection.close()
        self.patches = [
            patch.object(queries, "get_db_connection", self.connection),
            patch.object(scene_source, "DATA_ROOT", self.data.resolve()),
            patch.object(scene_source, "STATIC_ROOT", (self.root / "static").resolve()),
            patch.object(scene_stream, "CACHE_ROOT", (self.data / "scene-stream").resolve()),
            patch.object(routes, "UPLOAD_ROOT", self.data / "uploads"),
            patch.object(render_telemetry, "LOG_ROOT", self.data / "render-telemetry"),
            patch("backend.services.height_model.predict_agl", side_effect=AssertionError("No inference in regression tests")),
            patch("backend.services.dem.fetch_dtm", side_effect=AssertionError("No remote DEM calls in regression tests")),
        ]
        for item in self.patches:
            item.start()
        scene_source.clear_cache()
        self.warning_context = warnings.catch_warnings()
        self.warning_context.__enter__()
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        scene_source.clear_cache()
        self.warning_context.__exit__(None, None, None)
        for item in reversed(self.patches):
            item.stop()
        shutil.rmtree(self.root)
        if self.root.parent.exists() and not any(self.root.parent.iterdir()):
            self.root.parent.rmdir()

    def connection(self):
        connection = sqlite3.connect(self.db)
        connection.row_factory = sqlite3.Row
        return connection

    def scene(self, scene_id="fixture", surface=None, rgb=None, *, units="m", product="DSM", gsd=0.5,
              png=False, metadata=True, calibrated=True):
        if surface is None:
            yy, xx = np.mgrid[:129, :257]
            surface = (1.123456 + xx * 0.25 + yy * 0.5).astype(np.float32)
        surface = np.asarray(surface, dtype=np.float32)
        height, width = surface.shape
        if rgb is None:
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[:, :, 0] = np.rint(np.linspace(0, 255, width)).astype(np.uint8)
            rgb[:, :, 1] = np.rint(np.linspace(0, 255, height))[:, None].astype(np.uint8)
            rgb[:, :, 2] = 40
        directory = self.data / scene_id
        directory.mkdir()
        Image.fromarray(rgb).save(directory / "optical.png")
        low, high = float(surface.min()), float(surface.max())
        span = high - low
        raw = np.rint((surface - low) / span * 65535).astype(np.uint16) if span else np.zeros(surface.shape, np.uint16)
        Image.fromarray(raw).save(directory / "height.png")
        if not png:
            self.write_tiff(directory / "surface.tif", surface)
        data = {
            "width": width, "height": height, "units": units, "product": product, "calibrated": calibrated,
            "label": "Fixture source", "gsd_m": gsd, "gsd_source": "fixture-declared" if gsd else None,
            "height_encoding": {"encoding": "png16-normalized", "scale": span, "offset": low, "units": units},
            "elevation_stats": {"product": product, "calibrated": calibrated, "min_m": round(low, 1), "max_m": round(high, 1)},
        }
        if metadata:
            (directory / "stats.json").write_text(json.dumps(data))
        queries.insert_scene({
            "id": scene_id, "name": scene_id, "optical_path": f"/data/{scene_id}/optical.png",
            "dsm_path": f"/data/{scene_id}/surface.tif", "height_texture": f"/data/{scene_id}/height.png",
            "min_elevation_m": round(low, 1), "max_elevation_m": round(high, 1),
        })
        return directory

    def write_tiff(self, path, array, **kwargs):
        with rasterio.open(path, "w", driver="GTiff", width=array.shape[1], height=array.shape[0],
                           count=1, dtype="float32", **kwargs) as dataset:
            dataset.write(array.astype(np.float32), 1)

    def manifest(self, scene_id="fixture"):
        response = self.client.get(f"/api/scenes/{scene_id}/stream")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def height_tile(self, tile):
        response = self.client.get(tile["height_url"])
        self.assertEqual(response.status_code, 200, response.text[:100] if response.status_code != 200 else "")
        self.assertEqual(len(response.content), 67 * 67 * 4)
        return np.frombuffer(response.content, dtype="<f4").reshape(67, 67)

    def test_manifest_native_scale_gutters_seams_and_full_detail(self):
        self.scene()
        manifest = self.manifest()
        self.assertEqual((manifest["segments"], manifest["border"], manifest["height_samples"]), (64, 1, 67))
        self.assertEqual(manifest["max_level"], 2)
        self.assertEqual(len(manifest["tiles"]), 21)
        self.assertEqual(manifest["world"]["width"], 100)
        self.assertEqual(manifest["world"]["depth"], 50)
        self.assertEqual(manifest["world"]["height_scale"], 100 / (256 * 0.5))
        self.assertAlmostEqual(manifest["height_range"][0], 1.123456, places=5)
        tiles = {tile["id"]: tile for tile in manifest["tiles"]}
        left, right = self.height_tile(tiles["1/0/0"]), self.height_tile(tiles["1/1/0"])
        np.testing.assert_array_equal(left[:, 65], right[:, 1])
        np.testing.assert_array_equal(left[:, 66], right[:, 2])
        np.testing.assert_array_equal(left[:, 64], right[:, 0])
        above, below = self.height_tile(tiles["1/0/0"]), self.height_tile(tiles["1/0/1"])
        np.testing.assert_array_equal(above[65], below[1])
        np.testing.assert_array_equal(above[66], below[2])
        root = self.height_tile(tiles["0/0/0"])
        np.testing.assert_array_equal(root[0], root[1])
        np.testing.assert_array_equal(root[:, 0], root[:, 1])
        leaf = self.height_tile(tiles["2/0/0"])
        self.assertAlmostEqual(float(leaf[1, 2] - leaf[1, 1]), 0.25, places=5)
        self.assertAlmostEqual(float(leaf[2, 1] - leaf[1, 1]), 0.25, places=5)
        self.assertLess(tiles["2/0/0"]["error"], 0.001)

    def test_geometric_error_catches_unsampled_spike(self):
        surface = np.zeros((257, 257), np.float32)
        surface[1, 1] = 123.456
        self.scene(surface=surface)
        manifest = self.manifest()
        tiles = {tile["id"]: tile for tile in manifest["tiles"]}
        self.assertGreaterEqual(tiles["0/0/0"]["error"], 123.45)
        self.assertLess(tiles["2/0/0"]["error"], tiles["0/0/0"]["error"])
        for tile in tiles.values():
            for child in tile["children"]:
                self.assertGreaterEqual(tile["error"], tiles[child]["error"])

    def test_color_dimensions_orientation_antialias_and_lazy_tiles(self):
        self.scene(surface=np.zeros((513, 1025), np.float32))
        manifest = self.manifest()
        self.assertFalse(scene_stream.CACHE_ROOT.exists(), "Manifest must not bake full pyramids")
        root = manifest["tiles"][0]
        self.assertEqual(root["color_size"], [258, 258])
        response = self.client.get(root["color_url"])
        self.assertEqual(response.status_code, 200)
        image = np.asarray(Image.open(io.BytesIO(response.content)))
        self.assertEqual(image.shape, (258, 258, 3))
        self.assertGreater(int(image[128, -2, 0]) - int(image[128, 1, 0]), 240)
        self.assertGreater(int(image[-2, 128, 1]) - int(image[1, 128, 1]), 240)
        leaf = manifest["tiles"][-1]
        self.assertLess(leaf["color_size"][0], 258)
        self.assertLess(leaf["color_size"][1], 258)
        self.assertNotIn("/optical.png", json.dumps(manifest))
        self.assertEqual(len(list(scene_stream.CACHE_ROOT.rglob("*.jpg"))), 1)
        self.scene("checker", surface=np.zeros((1025, 1025), np.float32),
                   rgb=np.repeat((((np.indices((1025, 1025)).sum(axis=0) % 2) * 255).astype(np.uint8))[:, :, None], 3, axis=2))
        with scene_source.open_source("checker") as source:
            image = np.asarray(scene_stream.color_image(source, (0, 0, 1, 1)))
        self.assertLess(float(image[5:-5, 5:-5].std()), 2)
        self.assertAlmostEqual(float(image[5:-5, 5:-5].mean()), 127.5, delta=1)

    def test_height_png_uses_explicit_encoding_not_pixel_max(self):
        directory = self.scene(surface=np.zeros((17, 17), np.float32), png=True, units="relative", product="rDSM", calibrated=False)
        Image.fromarray(np.full((17, 17), 100, np.uint16)).save(directory / "height.png")
        metadata = json.loads((directory / "stats.json").read_text())
        metadata["height_encoding"].update(scale=37.234567, offset=-5.123456)
        (directory / "stats.json").write_text(json.dumps(metadata))
        value = self.height_tile(self.manifest()["tiles"][0])[1, 1]
        self.assertAlmostEqual(float(value), -5.123456 + 100 / 65535 * 37.234567, places=5)
        (directory / "stats.json").unlink()
        self.assertEqual(self.client.get("/api/scenes/fixture/stream").status_code, 422)

    def test_float_tiff_precedes_rounded_png_and_legacy_units_are_honest(self):
        directory = self.scene(metadata=False)
        manifest = self.manifest()
        self.assertEqual(manifest["source"]["units"], "relative")
        self.assertFalse(manifest["source"]["calibrated"])
        self.assertIsNone(manifest["source"]["gsd_m"])
        self.assertEqual(manifest["world"]["height_scale_mode"], "visual-relative")
        self.assertTrue(manifest["source"]["warnings"])
        value = self.height_tile(manifest["tiles"][0])[1, 1]
        self.assertAlmostEqual(float(value), 1.123456, places=5)
        self.assertNotEqual(float(value), 1.1)
        self.assertTrue((directory / "surface.tif").exists())

    def test_revision_changes_for_both_sources_and_metadata(self):
        directory = self.scene()
        first = self.manifest()
        rgb = np.asarray(Image.open(directory / "optical.png")).copy()
        rgb[10, 10] = (250, 10, 100)
        Image.fromarray(rgb).save(directory / "optical.png")
        second = self.manifest()
        self.assertNotEqual(first["revision"], second["revision"])
        self.assertEqual(self.client.get(first["tiles"][0]["height_url"]).status_code, 409)
        with rasterio.open(directory / "surface.tif") as dataset:
            surface = dataset.read(1)
        surface[2, 2] += 0.25
        self.write_tiff(directory / "surface.tif", surface)
        third = self.manifest()
        self.assertNotEqual(second["revision"], third["revision"])
        metadata = json.loads((directory / "stats.json").read_text())
        metadata["label"] = "Changed provenance"
        (directory / "stats.json").write_text(json.dumps(metadata))
        self.assertNotEqual(third["revision"], self.manifest()["revision"])

    def test_invalid_scene_paths_tiles_and_missing_assets(self):
        directory = self.scene()
        manifest = self.manifest()
        prefix = f"/api/scenes/fixture/stream/{manifest['revision']}"
        for path, expected in (
            ("/api/scenes/missing/stream", 404), ("/api/scenes/fix/stream", 404),
            ("/api/scenes/%25/stream", 400), (prefix + "/99/0/0/height.bin", 404),
            (prefix + "/-1/0/0/height.bin", 404), (prefix + "/1/2/0/height.bin", 404),
            (prefix + "/1/0/-1/height.bin", 404), (prefix + "/0/0/0/unknown.bin", 404),
            ("/api/scenes/fixture/stream/not-a-revision/0/0/0/height.bin", 400),
        ):
            response = self.client.get(path)
            self.assertEqual(response.status_code, expected, path + ": " + response.text)
        (directory / "surface.tif").unlink()
        (directory / "height.png").unlink()
        self.assertEqual(self.client.get("/api/scenes/fixture/stream").status_code, 404)
        self.assertEqual(self.client.get("/api/export/fixture").status_code, 404)
        row = queries.get_scene_by_id("fixture")
        row["height_texture"] = "/data/../../depth.db"
        queries.insert_scene(row)
        self.assertEqual(self.client.get("/api/scenes/fixture/stream").status_code, 422)

    def test_bad_dimensions_nonfinite_and_cache_bounds(self):
        self.scene("one", surface=np.ones((9, 9), np.float32))
        self.scene("two", surface=np.ones((9, 9), np.float32))
        self.scene("three", surface=np.ones((9, 9), np.float32))
        for name in ("one", "two", "three"):
            self.manifest(name)
        self.assertLessEqual(len(scene_source._cache), scene_source.MAX_CACHE_SCENES)
        self.assertLessEqual(sum(value.cache_bytes for value in scene_source._cache.values()), scene_source.MAX_CACHE_BYTES)
        directory = self.data / "three"
        Image.new("RGB", (4097, 2)).save(directory / "optical.png")
        self.assertEqual(self.client.get("/api/scenes/three/stream").status_code, 413)
        surface = np.ones((9, 9), np.float32)
        surface[0, 0] = np.nan
        self.write_tiff(self.data / "two" / "surface.tif", surface)
        self.assertEqual(self.client.get("/api/scenes/two/stream").status_code, 422)
        Image.new("RGB", (9, 10)).save(self.data / "one" / "optical.png")
        self.assertEqual(self.client.get("/api/scenes/one/stream").status_code, 422)

    def test_deterministic_irregular_objects_and_unique_cover(self):
        heights = np.zeros((257, 257), np.float32)
        rgb = np.full((257, 257, 3), 150, np.uint8)
        heights[20:55, 20:31] = 15
        heights[44:55, 20:53] = 15
        heights[160:176, 170:188] = 8
        rgb[160:176, 170:188] = (30, 180, 30)
        self.scene("first", heights, rgb, product="AGL", calibrated=False)
        manifest = self.manifest("first")
        root = self.client.get(manifest["tiles"][0]["objects_url"]).json()
        self.assertEqual(len(root["objects"]), 2)
        building = next(item for item in root["objects"] if item["kind"] == "building")
        self.assertGreater(len(building["polygon"]), 4)
        self.assertEqual(building["base_height"], 0)
        self.assertEqual(building["top_height"], 15)
        self.assertTrue(building["estimated"])
        self.assertNotIn("confidence", building)
        ids = []
        for tile in manifest["tiles"]:
            if tile["z"] == 2 and tile["x"] < 2 and tile["y"] < 2 or tile["z"] == 1 and (tile["x"], tile["y"]) != (0, 0):
                ids.extend(item["id"] for item in self.client.get(tile["objects_url"]).json()["objects"])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {item["id"] for item in root["objects"]})
        scene_source.clear_cache()
        repeated = self.client.get(self.manifest("first")["tiles"][0]["objects_url"]).json()
        self.assertEqual(root["objects"], repeated["objects"])
        heights[20:55, 20:53] = 15
        self.scene("second", heights, rgb, product="AGL", calibrated=False)
        different = self.client.get(self.manifest("second")["tiles"][0]["objects_url"]).json()
        second_building = next(item for item in different["objects"] if item["kind"] == "building")
        self.assertNotEqual(building["polygon"], second_building["polygon"])
        self.assertFalse(scene_stream._simple_polygon(np.array([[0, 0], [2, 2], [2, 0], [0, 2]])))
        scene_source.clear_cache()
        with patch.object(scene_stream, "MAX_OBJECTS", 1), scene_source.open_source("first") as source:
            limited = scene_stream.extract_objects(source)
            self.assertEqual(len(limited["objects"]), 1)
            self.assertTrue(limited["truncated"])

    def test_inspect_transect_units_and_actual_dimensions(self):
        self.scene(units="relative", product="rDSM", gsd=None, calibrated=False)
        point = self.client.get("/api/inspect/fixture?x=256&y=128")
        self.assertEqual(point.status_code, 200)
        metrics = point.json()["metrics"]
        self.assertEqual(metrics["units"], "relative")
        for key in ("absolute_elevation_m", "slope_degrees", "height_above_ground_m"):
            self.assertIsNone(metrics[key])
        self.assertIsNone(point.json()["coordinates"])
        self.assertEqual(self.client.get("/api/inspect/fixture?x=257&y=128").status_code, 400)
        body = {"start_pixel": {"x": 0, "y": 0}, "end_pixel": {"x": 256, "y": 128}, "samples": 3}
        transect = self.client.post("/api/transect/fixture", json=body)
        self.assertEqual(transect.status_code, 200)
        self.assertIsNone(transect.json()["distance_total_m"])
        self.assertIsNone(transect.json()["profile"][0]["elevation_m"])
        self.assertAlmostEqual(transect.json()["distance_total_px"], math.hypot(256, 128))
        body["end_pixel"]["x"] = 257
        self.assertEqual(self.client.post("/api/transect/fixture", json=body).status_code, 400)
        reload = self.client.get("/api/scenes/fixture").json()
        self.assertEqual(reload["source"]["units"], "relative")
        self.assertNotIn("min_m", reload["elevation_stats"])
        self.assertEqual(reload["stream_url"], "/api/scenes/fixture/stream")

    def test_aligned_png_upload_roundtrip_without_inference(self):
        optical = image_bytes(np.full((17, 19, 3), 100, np.uint8))
        height = image_bytes(np.full((17, 19), 100, np.uint16))
        fields = {"height_encoding": "png16-normalized", "height_units": "relative",
                  "height_scale": "37.234567", "height_offset": "-5.123456", "gsd_m": "0.75"}
        with patch.object(routes, "run_depth_inference", side_effect=AssertionError("supplied heights must bypass inference")):
            response = self.client.post("/api/upload", data=fields,
                                        files={"file": ("rgb.png", optical, "image/png"),
                                               "height_file": ("height.png", height, "image/png")})
        self.assertEqual(response.status_code, 201, response.text)
        scene_id = response.json()["id"]
        self.assertEqual(response.json()["units"], "relative")
        self.assertFalse(response.json()["calibrated"])
        scene_source.clear_cache()
        reloaded = self.client.get(f"/api/scenes/{scene_id}").json()
        self.assertEqual(reloaded["source"], response.json()["source"])
        self.assertAlmostEqual(reloaded["native_stats"]["min"], -5.123456 + 100 / 65535 * 37.234567, places=5)
        self.assertEqual(self.manifest(scene_id)["source"]["gsd_m"], 0.75)

    def test_upload_validation_and_explicit_model_failure(self):
        optical = image_bytes(np.zeros((17, 17, 3), np.uint8))
        heights = image_bytes(np.ones((17, 18), np.uint16))
        fields = {"height_encoding": "png16-normalized", "height_units": "m", "height_scale": "10", "height_offset": "0"}
        response = self.client.post("/api/upload", data=fields,
                                    files={"file": ("rgb.png", optical), "height_file": ("height.png", heights)})
        self.assertEqual(response.status_code, 422)
        fields["height_scale"] = "nan"
        response = self.client.post("/api/upload", data=fields,
                                    files={"file": ("rgb.png", optical), "height_file": ("height.png", heights)})
        self.assertEqual(response.status_code, 422)
        with patch.object(routes, "run_depth_inference", side_effect=RuntimeError("fixture model missing")):
            response = self.client.post("/api/upload", files={"file": ("rgb.png", optical)})
        self.assertEqual(response.status_code, 503)
        self.assertIn("fixture model missing", response.text)
        self.assertEqual(queries.get_all_scenes(), [])
        self.assertEqual(list(routes.UPLOAD_ROOT.iterdir()), [])
        response = self.client.post("/api/upload", content=b"x", headers={"Content-Length": str(42 * 1024 * 1024)})
        self.assertEqual(response.status_code, 413)

    def test_float_upload_georeferencing_and_pixel_centers(self):
        from rasterio.transform import from_origin
        from rasterio.warp import transform
        directory = self.root / "float-upload"
        directory.mkdir()
        surface = np.arange(17 * 19, dtype=np.float32).reshape(17, 19) / 10 + 8.123456
        affine = from_origin(500_000, 4_300_000, 2, 2)
        path = directory / "height.tif"
        self.write_tiff(path, surface, transform=affine, crs="EPSG:32618")
        optical = image_bytes(np.full((17, 19, 3), 100, np.uint8))
        fields = {"height_encoding": "float32", "height_units": "m", "height_product": "DSM"}
        response = self.client.post("/api/upload", data=fields,
                                    files={"file": ("rgb.png", optical), "height_file": ("height.tif", path.read_bytes())})
        self.assertEqual(response.status_code, 201, response.text)
        scene_id = response.json()["id"]
        self.assertEqual(response.json()["gsd_m"], 2)
        self.assertFalse(response.json()["calibrated"])
        self.assertTrue(response.json()["is_georeferenced"])
        manifest = self.manifest(scene_id)
        self.assertEqual(manifest["world"]["height_scale"], 100 / (18 * 2))
        point = self.client.get(f"/api/inspect/{scene_id}?x=0&y=0").json()
        lon, lat = transform("EPSG:32618", "EPSG:4326", [500_001], [4_299_999])
        self.assertAlmostEqual(point["coordinates"]["longitude"], lon[0], places=8)
        self.assertAlmostEqual(point["coordinates"]["latitude"], lat[0], places=8)
        self.assertAlmostEqual(point["metrics"]["native_height"], float(surface[0, 0]), places=6)
        self.assertIsNone(point["metrics"]["height_above_ground_m"])
        fields["gsd_m"] = "1"
        response = self.client.post("/api/upload", data=fields,
                                    files={"file": ("rgb.png", optical), "height_file": ("height.tif", path.read_bytes())})
        self.assertEqual(response.status_code, 422)
        with rasterio.open(path, "r+") as dataset:
            dataset.update_tags(UNITS="feet")
        fields.pop("gsd_m")
        response = self.client.post("/api/upload", data=fields,
                                    files={"file": ("rgb.png", optical), "height_file": ("height.tif", path.read_bytes())})
        self.assertEqual(response.status_code, 422)

    def test_mocked_height_pipeline_preserves_exact_native_flat_surface(self):
        optical = image_bytes(np.zeros((17, 17, 3), np.uint8))
        predicted = np.full((17, 17), 3.1415927, np.float32)
        with patch("backend.services.height_model.predict_agl", return_value=predicted), \
                patch("backend.services.height_model.info", return_value={"model": "fixture", "run": "fixture", "device": "mock"}):
            response = self.client.post("/api/upload", files={"file": ("rgb.png", optical)})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(data["units"], "m")
        self.assertEqual(data["product"], "rDSM")
        self.assertFalse(data["calibrated"])
        self.assertIsNone(data["gsd_m"])
        self.assertEqual(data["height_encoding"]["scale"], 0)
        self.assertEqual(data["height_encoding"]["offset"], float(predicted[0, 0]))
        self.assertEqual(data["native_stats"]["min"], data["native_stats"]["max"])
        self.assertEqual(self.manifest(data["id"])["world"]["height_scale"], 100 / 16)
        self.assertIsNone(data["elevation_stats"]["mean_slope_deg"])
        point = self.client.get(f"/api/inspect/{data['id']}?x=0&y=0").json()
        self.assertEqual(point["metrics"]["height_above_ground_m"], float(predicted[0, 0]))
        self.assertFalse(point["metrics"]["absolute"])
        self.assertIsNone(point["metrics"]["absolute_elevation_m"])
        self.assertNotIn("built_up_fraction", data["elevation_stats"])

    def test_metric_unknown_gsd_does_not_amplify_a_small_source_range(self):
        low = np.linspace(0, 0.2, 65 * 65, dtype=np.float32).reshape(65, 65)
        self.scene("small", surface=low, gsd=None, product="AGL", calibrated=False)
        self.scene("tall", surface=low * 100, gsd=None, product="AGL", calibrated=False)
        small = self.manifest("small")
        tall = self.manifest("tall")
        self.assertEqual(small["world"]["height_scale"], tall["world"]["height_scale"])
        self.assertEqual(small["world"]["height_scale"], 100 / 64)
        self.assertEqual(small["world"]["height_scale_mode"], "pixel-relative")
        self.assertIsNone(small["source"]["gsd_m"])
        self.assertIn("not a metric aspect", small["world"]["height_scale_label"])
        self.assertEqual(small["prediction"]["height_range"], [float(low.min()), float(low.max())])
        response = self.client.get(small["tiles"][0]["prediction_url"])
        self.assertEqual(response.status_code, 200)
        np.testing.assert_array_equal(np.frombuffer(response.content, dtype="<f4").reshape(67, 67)[1:-1, 1:-1], low)

    def test_optical_only_upload_accepts_explicit_gsd_without_changing_heights(self):
        optical = image_bytes(np.zeros((17, 17, 3), np.uint8))
        predicted = np.full((17, 17), 12.345, np.float32)
        with patch("backend.services.height_model.predict_agl", return_value=predicted), \
                patch("backend.services.height_model.info", return_value={"model": "fixture"}):
            response = self.client.post("/api/upload", data={"gsd_m": "0.6"}, files={"file": ("rgb.png", optical)})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(data["gsd_m"], 0.6)
        manifest = self.manifest(data["id"])
        self.assertEqual(manifest["world"]["height_scale_mode"], "metric")
        self.assertEqual(manifest["world"]["height_scale"], 100 / (16 * 0.6))
        self.assertEqual(data["native_stats"]["min"], float(predicted[0, 0]))
        self.assertFalse(data["calibrated"])
        for invalid in ("0", "-1", "nan", "100001"):
            response = self.client.post("/api/upload", data={"gsd_m": invalid}, files={"file": ("rgb.png", optical)})
            self.assertEqual(response.status_code, 422)

    def test_agl_prediction_map_is_independent_of_absolute_surface_elevation(self):
        yy, xx = np.mgrid[:65, :65]
        agl = np.zeros((65, 65), np.float32)
        agl[15:30, 15:30] = 12
        surface = (1000 + xx * 2 + yy + agl).astype(np.float32)
        directory = self.scene(surface=surface)
        np.save(directory / "agl.npy", agl, allow_pickle=False)
        path = directory / "stats.json"
        metadata = json.loads(path.read_text())
        metadata["agl_native_file"] = "agl.npy"
        path.write_text(json.dumps(metadata))
        manifest = self.manifest()
        self.assertEqual(manifest["source"]["product"], "DSM")
        self.assertEqual(manifest["prediction"]["product"], "AGL")
        self.assertEqual(manifest["prediction"]["height_range"], [0, 12])
        self.assertEqual(manifest["world"]["height_offset"], 1000)
        self.assertIn("/agl.bin?view=surface", manifest["tiles"][0]["prediction_url"])
        response = self.client.get(manifest["tiles"][0]["prediction_url"])
        self.assertEqual(response.status_code, 200)
        data = np.frombuffer(response.content, dtype="<f4").reshape(67, 67)
        np.testing.assert_array_equal(data[1:-1, 1:-1], agl)
        point = self.client.get("/api/inspect/fixture?x=20&y=20").json()["metrics"]
        self.assertEqual(point["native_height"], float(surface[20, 20]))
        self.assertEqual(point["height_above_ground_m"], 12)

    def test_metric_dem_fusion_is_preserved_with_fixtures(self):
        from rasterio.transform import from_origin
        from scipy.ndimage import gaussian_filter
        directory = self.root / "fusion"
        directory.mkdir()
        path = directory / "rgb.tif"
        self.write_tiff(path, np.ones((17, 17), np.float32), transform=from_origin(500_000, 4_300_000, 2, 2),
                        crs="EPSG:32618")
        agl = np.zeros((17, 17), np.float32)
        agl[4:9, 4:9] = 10.23456
        terrain = np.full((17, 17), 32.34567, np.float32)
        with patch("backend.services.height_model.predict_agl", return_value=agl), \
                patch("backend.services.height_model.info", return_value={"model": "fixture"}), \
                patch("backend.services.dem.fetch_dtm", return_value=(terrain, {"source": "fixture DEM"})):
            result = inference.run_depth_inference(path, directory / "output", strategy="cpu")
        self.assertEqual(result["product"], "DSM")
        self.assertTrue(result["calibrated"])
        self.assertIn("fusion", result["elevation_stats"]["dtm"])
        expected = terrain + agl - gaussian_filter(agl, sigma=7.5)
        with rasterio.open(directory / "output" / result["dsm_file"]) as dataset:
            np.testing.assert_allclose(dataset.read(1), expected, atol=1e-6)
        self.assertEqual(result["height_encoding"]["offset"], float(expected.min()))

    def test_preparation_does_not_block_async_health_requests(self):
        entered, release = threading.Event(), threading.Event()

        def preparation(*args, **kwargs):
            entered.set()
            release.wait(3)
            raise RuntimeError("fixture processing stopped")

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                upload = asyncio.create_task(client.post("/api/upload", files={
                    "file": ("rgb.png", image_bytes(np.zeros((17, 17, 3), np.uint8)))
                }))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    start = time.monotonic()
                    health = await asyncio.wait_for(client.get("/api/health"), 0.5)
                    self.assertEqual(health.status_code, 200)
                    self.assertLess(time.monotonic() - start, 0.5)
                finally:
                    release.set()
                self.assertEqual((await upload).status_code, 503)

        with patch.object(routes, "run_depth_inference", side_effect=preparation):
            asyncio.run(exercise())

    def test_disk_cache_revisions_are_bounded_and_missing_tiles_regenerate(self):
        self.scene("one", surface=np.ones((65, 65), np.float32))
        self.scene("two", surface=np.ones((65, 65), np.float32))
        one, two = self.manifest("one"), self.manifest("two")
        with patch.object(scene_stream, "MAX_DISK_REVISIONS", 1):
            self.height_tile(one["tiles"][0])
            self.height_tile(two["tiles"][0])
            revisions = list(scene_stream.CACHE_ROOT.glob("*/*"))
            self.assertEqual(len(revisions), 1)
            self.height_tile(one["tiles"][0])
            self.assertEqual(len(list(scene_stream.CACHE_ROOT.glob("*/*"))), 1)

    def test_malformed_metadata_is_422_not_a_success_fallback(self):
        directory = self.scene()
        path = directory / "stats.json"
        original = json.loads(path.read_text())
        for key, value in (("units", "feet"), ("height_encoding", [1]), ("warnings", "not a list"),
                           ("elevation_stats", [1]), ("gsd_m", float("inf"))):
            metadata = {**original, key: value}
            path.write_text(json.dumps(metadata))
            self.assertEqual(self.client.get("/api/scenes/fixture/stream").status_code, 422, key)

    def test_model_service_never_synthesizes_missing_model(self):
        directory = self.root / "model-fixture"
        directory.mkdir()
        Image.new("RGB", (17, 17)).save(directory / "rgb.png")
        with patch("backend.services.height_model.predict_agl", return_value=None), \
                patch("backend.services.height_model.info", return_value={"error": "fixture missing checkpoint"}):
            with self.assertRaisesRegex(RuntimeError, "fixture missing checkpoint"):
                inference.run_depth_inference(directory / "rgb.png", directory / "output", strategy="cpu")
        self.assertFalse((directory / "output" / "stats.json").exists())
        self.assertFalse((directory / "output" / "disp_16bit.png").exists())

    def test_telemetry_round_trip_limits_and_privacy(self):
        session_id = str(uuid.uuid4())
        for index, kind in enumerate(("session", "sample", "event", "benchmark")):
            record = {"session_id": session_id, "type": kind, "timestamp": index,
                      "payload": {"backend": "webgpu", "frame_ms": 12.5, "draw_calls": index,
                                  "cache": {"bytes": 1024, "tiles": 2}, "gpu_ms": None}}
            response = self.client.post("/api/render-telemetry", json=record)
            self.assertEqual(response.status_code, 201, response.text)
        response = self.client.get(f"/api/render-telemetry/{session_id}?limit=2")
        self.assertEqual([item["type"] for item in response.json()["records"]], ["event", "benchmark"])
        self.assertEqual(self.client.get(f"/api/render-telemetry/{session_id}?limit=501").status_code, 422)
        self.assertEqual(self.client.get("/api/render-telemetry/not-an-id").status_code, 422)
        for payload in ({"url": "https://example.org"}, {"adapter": "127.0.0.1"},
                        {"userAgent": "browser fingerprint"}, {"value": float("nan")}, {"nested": [1] * 65}):
            record["payload"] = payload
            response = self.client.post("/api/render-telemetry", content=json.dumps(record),
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422, response.text)
        response = self.client.post("/api/render-telemetry", content=b" " * 16385)
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.client.get("/data/render-telemetry/records.ndjson").status_code, 404)
        with patch.object(render_telemetry, "MAX_LOG_BYTES", 1024):
            for index in range(20):
                render_telemetry.append_record({"session_id": session_id, "type": "sample", "timestamp": index,
                                                "payload": {"frame_ms": index}})
        self.assertLessEqual(sum(path.stat().st_size for path in render_telemetry.LOG_ROOT.iterdir()), 2048)

    def test_browser_telemetry_schema_and_chunked_body_limits(self):
        record = {"session_id": str(uuid.uuid4()), "type": "benchmark", "timestamp": 1788599999999,
                  "payload": {"sceneId": "fixture", "sourceSize": {"width": 1024, "height": 1024},
                              "configuration": {"backend": "webgpu", "adapter": {"type": "unknown", "label": "Intel adapter"},
                                                "quality": "balanced", "dpr": 1.5, "footprints": True},
                              "measuredFrames": 240, "warmupFrames": 60, "elapsedMs": 4100,
                              "metrics": {"activity": "active", "frameIntervalMs": {"samples": 240, "mean": 16.2, "p95": 17.5},
                                          "gpuMs": {"samples": 10, "mean": 2.3}},
                              "streamEnd": {"visibleTiles": 16, "residentTiles": 48, "cacheBudgetBytes": 64000000,
                                            "bytesDownloaded": 240000, "pendingRequests": 0}}}
        self.assertEqual(self.client.post("/api/render-telemetry", json=record).status_code, 201)
        record["type"] = "sample"
        record["payload"] = {
            "sceneId": "fixture", "sceneStatus": "ready", "backend": "webgpu",
            "quality": "low", "layer": "optical", "canvas": {"width": 1100, "height": 846, "dpr": 1},
            "activity": "idle", "frames": 6, "fps": None, "statisticsWindowMs": 2500,
            "frameIntervalMs": {"samples": 0, "mean": None, "p50": None, "p95": None, "max": None},
            "cpuSubmitMs": {"samples": 2, "mean": 1.2, "p50": 1.1, "p95": 1.3, "max": 1.3},
            "gpuMs": {"samples": 2, "mean": 4.2, "p50": 4.1, "p95": 4.3, "max": 4.3},
            "gpuSampleFrame": 8, "gpuSamplesTotal": 2, "drawCalls": 17, "triangles": 139265,
            "rendererAllocatedBytes": 20041754,
            "stream": {"residentBytes": 14554848, "cacheBudgetBytes": 33554432,
                       "visibleTiles": 16, "deferredObjectTiles": 0, "renderSlotCount": 21},
            "error": None,
        }
        response = self.client.post("/api/render-telemetry", json=record)
        self.assertEqual(response.status_code, 201, response.text)
        record["type"] = "benchmark"
        record["payload"] = {"benchmark": "deterministic-orbit-v1", "measuredFrames": 24,
                             "metrics": {"fps": 60, "gpuSamplesTotal": 4}}
        self.assertEqual(self.client.post("/api/render-telemetry", json=record).status_code, 201)
        record["type"] = "event"
        record["payload"] = {"event": "error", "scope": "renderer", "message": "x" * 499 + "\n"}
        self.assertEqual(self.client.post("/api/render-telemetry", json=record).status_code, 201)
        record["payload"] = {"password": "must not be stored"}
        self.assertEqual(self.client.post("/api/render-telemetry", json=record).status_code, 422)
        record["payload"] = {"frame_ms": 10 ** 500}
        self.assertEqual(self.client.post("/api/render-telemetry", content=json.dumps(record)).status_code, 422)
        self.assertEqual(self.client.post("/api/render-telemetry", content=b"[" * 2000 + b"]" * 2000).status_code, 422)

        async def chunks():
            for _ in range(17):
                yield b" " * 1024

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                response = await client.post("/api/render-telemetry", content=chunks())
                self.assertEqual(response.status_code, 413)
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
