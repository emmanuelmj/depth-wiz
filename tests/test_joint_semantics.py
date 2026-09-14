"""Joint-provider fixtures use synthetic arrays, never live models or catalogues."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import test_reconstruction as fixtures
from test_scene_streaming import image_bytes
from backend.services import height_model, joint_semantics, reconstruction, semantic_model, scene_source, ground_view

MODEL_SHA = "a" * 64
CONFIG_SHA = "b" * 64


class JointSemanticTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StructuredReconstructionTests()
        self.fixture.setUp()
        self.client = self.fixture.client
        ground_view.clear_cache()
        self.config = self.fixture.root / "joint.json"
        self.metadata = {
            "version": 1, "model": {
                "id": "fixture/joint", "revision": MODEL_SHA, "architecture": "HeightNetJoint",
                "license": "MIT fixture", "license_verified": True, "mapping_source": "Hand-authored GAMUS fixture",
            },
            "class_mapping_verified": True, "class_map": joint_semantics.CLASS_MAP,
            "expected_seg_classes": 7, "checkpoint_sha256": MODEL_SHA, "model_config_sha256": CONFIG_SHA,
            "confidence_threshold": 0.65,
        }
        self.config.write_text(json.dumps(self.metadata))
        self.model_info = {
            "loaded": True, "model": "chmv2", "run": "fixture-joint", "device": "cpu", "params_m": 1,
            "checkpoint_sha256": MODEL_SHA, "model_config_sha256": CONFIG_SHA,
            "seg_classes": 7, "segmentation_trained": True,
        }
        self.patches = [
            patch.dict("os.environ", {
                "DEPTHWIZARD_SEMANTIC_PROVIDER": "joint", "DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE": "1",
                "DEPTHWIZARD_JOINT_SEMANTIC_CONFIG": str(self.config.resolve()),
            }),
            patch.object(height_model, "get_model", return_value=object()),
            patch.object(height_model, "info", return_value=self.model_info),
            patch.object(semantic_model, "_predict", side_effect=AssertionError("Separate U-Net must not run")),
        ]
        for item in self.patches:
            item.start()
        yy, xx = np.mgrid[:97, :129]
        self.rgb = np.full((97, 129, 3), (100, 130, 90), np.uint8)
        self.labels = np.full(xx.shape, 1, np.uint8)
        self.labels[68:76] = 5
        self.labels[20:50, 20:58] = 3
        self.labels[15:38, 86:116] = 2
        self.labels[50:84, 86:120] = 6
        self.labels[2:6, 2:6] = 0
        self.labels[85:92, 10:40] = 4
        self.height = np.zeros(xx.shape, np.float32)
        self.height[self.labels == 3] = 12
        self.height[self.labels == 6] = 8
        self.height[self.labels == 2] = 0.5
        self.confidence = np.full(xx.shape, 0.9, np.float32)

    def tearDown(self):
        ground_view.clear_cache()
        for item in reversed(self.patches):
            item.stop()
        self.fixture.tearDown()

    def upload(self):
        with patch.object(height_model, "predict_agl_and_classes",
                          return_value=(self.height, self.labels, self.confidence)) as predict:
            response = self.client.post("/api/upload", files={"file": ("rgb.png", image_bytes(self.rgb))})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(predict.call_count, 1)
        return response.json()

    def test_one_pass_upload_masks_are_reused_and_taxonomy_is_not_shifted(self):
        uploaded = self.upload()
        scene_id = uploaded["id"]
        with patch.object(height_model, "get_model", side_effect=AssertionError("Cached masks must not load a model")), \
                patch.object(height_model, "predict_agl_and_classes", side_effect=AssertionError("Do not infer twice")):
            response = self.client.get(f"/api/scenes/{scene_id}/stream?view=structured")
            self.assertEqual(response.status_code, 200, response.text)
            metadata = response.json()["source"]["reconstruction"]
            self.assertEqual(metadata["semantic_provenance"]["origin"], "joint-upload-predictions")
            self.assertTrue(metadata["semantic_provenance"]["inference"]["shared_forward"])
            self.assertEqual(metadata["model"]["revision"], MODEL_SHA)
            for raw, canonical in joint_semantics.CLASS_MAP.items():
                if canonical != "unknown":
                    self.assertEqual(metadata["counts"]["class_pixels"][canonical], int(np.count_nonzero(self.labels == int(raw))))
            reconstruction.clear_cache()
            self.assertEqual(self.client.get(f"/api/scenes/{scene_id}/stream?view=terrain").status_code, 200)
        point = self.client.get(f"/api/inspect/{scene_id}?x=100&y=65").json()
        self.assertEqual(point["metrics"]["native_height"], 8)

    def test_original_prediction_tiles_stay_identical_across_geometry_views(self):
        scene_id = self.upload()["id"]
        manifests = [self.client.get(f"/api/scenes/{scene_id}/stream?view={view}").json()
                     for view in ("surface", "structured", "terrain")]
        urls = [item["tiles"][0]["prediction_url"] for item in manifests]
        self.assertEqual(len(set(urls)), 1)
        for item in manifests:
            self.assertEqual(item["prediction"]["height_range"], [float(self.height.min()), float(self.height.max())])
            self.assertEqual(item["prediction"]["source_revision"], manifests[0]["revision"])
        original = self.client.get(urls[0]).content
        np.testing.assert_array_equal(np.frombuffer(original, dtype="<f4"),
                                      np.frombuffer(self.client.get(manifests[0]["tiles"][0]["height_url"]).content, dtype="<f4"))
        ground = self.client.get(manifests[-1]["tiles"][0]["ground_url"]).content
        self.assertTrue(np.any(np.frombuffer(original, dtype="<f4") > 2))
        self.assertTrue(np.all(np.frombuffer(ground, dtype="<f4") == 0))

    def test_agl_only_structured_view_uses_local_foundations_without_replacing_source_heights(self):
        uploaded = self.upload()
        with patch.object(reconstruction, "open_structured", wraps=reconstruction.open_structured) as prepare:
            response = self.client.get(f"/api/scenes/{uploaded['id']}/stream?view=structured")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(prepare.call_args.kwargs["local_ground"])
        self.assertGreater(response.json()["source"]["reconstruction"]["counts"]["meshed_buildings"], 0)
        with scene_source.open_source(uploaded["id"]) as source:
            np.testing.assert_array_equal(source.surface, self.height)

    def test_existing_source_runs_selected_head_once_without_replacing_original_heights(self):
        original = np.full(self.height.shape, 3.25, np.float32)
        self.fixture.fixture.scene("existing", surface=original, rgb=self.rgb, product="AGL")
        with patch.object(height_model, "predict_agl_and_classes",
                          return_value=(self.height, self.labels, self.confidence)) as predict:
            first = self.client.get("/api/scenes/existing/stream?view=structured")
            self.assertEqual(first.status_code, 200, first.text)
            self.assertFalse(first.json()["source"]["reconstruction"]["semantic_provenance"]["inference"]["shared_forward"])
            self.assertEqual(self.client.get("/api/scenes/existing/stream?view=structured").status_code, 200)
        self.assertEqual(predict.call_count, 1)
        with scene_source.open_source("existing") as source:
            np.testing.assert_array_equal(source.surface, original)

    def test_scene_failure_surfaces_the_checkpoint_error_without_switching_provider(self):
        self.fixture.fixture.scene("existing", surface=self.height, rgb=self.rgb, product="AGL")
        with patch.object(height_model, "get_model", return_value=None), \
                patch.object(height_model, "info", return_value={
                    "loaded": False, "error": "DEPTHWIZARD_CKPT does not point to an existing checkpoint file",
                }), patch.object(height_model, "predict_agl_and_classes") as predict:
            response = self.client.get("/api/scenes/existing/stream?view=terrain")
        self.assertEqual(response.status_code, 503)
        self.assertIn("DEPTHWIZARD_CKPT", response.json()["detail"])
        predict.assert_not_called()

    def test_class_probabilities_below_threshold_remain_unknown(self):
        self.confidence[68:76] = 0.64
        uploaded = self.upload()
        result = self.client.get(f"/api/scenes/{uploaded['id']}/stream?view=structured").json()
        self.assertEqual(result["source"]["reconstruction"]["counts"]["class_pixels"]["road"], 0)
        self.assertGreater(result["source"]["reconstruction"]["counts"]["unknown_or_low_confidence_pixels"], 0)

    def test_corrupted_or_misaligned_cached_predictions_fail_without_fallback(self):
        uploaded = self.upload()
        scene_id = uploaded["id"]
        with scene_source.open_source(scene_id) as source:
            directory = source.height_path.parent
        np.save(directory / "joint_labels.npy", np.zeros(self.labels.shape, np.uint8), allow_pickle=False)
        with patch.object(height_model, "predict_agl_and_classes", side_effect=AssertionError("Do not substitute another prediction")):
            self.assertEqual(self.client.get(f"/api/scenes/{scene_id}/stream?view=structured").status_code, 409)

    def test_source_pixel_binding_rejects_changed_optical_image(self):
        from PIL import Image
        uploaded = self.upload()
        with scene_source.open_source(uploaded["id"]) as source:
            directory = source.height_path.parent
        Image.fromarray(np.zeros_like(self.rgb)).save(directory / "optical.png")
        self.assertEqual(self.client.get(f"/api/scenes/{uploaded['id']}/stream?view=structured").status_code, 409)

    def test_checkpoint_mapping_and_trained_head_must_match_explicit_configuration(self):
        for mutation in (
            {"checkpoint_sha256": "c" * 64},
            {"model_config_sha256": "c" * 64},
            {"seg_classes": 0},
            {"segmentation_trained": False},
        ):
            with patch.object(height_model, "info", return_value={**self.model_info, **mutation}), \
                    patch.object(height_model, "predict_agl_and_classes", side_effect=AssertionError("Reject before inference")):
                response = self.client.post("/api/upload", files={"file": ("rgb.png", image_bytes(self.rgb))})
                self.assertEqual(response.status_code, 503, response.text)
        self.config.write_text(json.dumps({**self.metadata, "class_map": {**joint_semantics.CLASS_MAP, "3": "tree"}}))
        response = self.client.post("/api/upload", files={"file": ("rgb.png", image_bytes(self.rgb))})
        self.assertEqual(response.status_code, 503)

    def test_bad_predictions_do_not_create_scene_rows_or_upload_leftovers(self):
        invalid = self.confidence.copy()
        invalid[0, 0] = np.nan
        before = len(self.client.get("/api/scenes").json())
        with patch.object(height_model, "predict_agl_and_classes", return_value=(self.height, self.labels, invalid)):
            response = self.client.post("/api/upload", files={"file": ("rgb.png", image_bytes(self.rgb))})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(len(self.client.get("/api/scenes").json()), before)
        self.assertFalse(any((self.fixture.data / "uploads").iterdir()))

    def test_disabled_inference_can_display_saved_predictions_but_not_compute_new_ones(self):
        uploaded = self.upload()
        with patch.dict("os.environ", {"DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE": "0"}):
            self.assertEqual(self.client.get(f"/api/scenes/{uploaded['id']}/stream?view=structured").status_code, 200)
            response = self.client.post("/api/upload", files={"file": ("rgb.png", image_bytes(self.rgb))})
            self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
