"""Height runtime compatibility without downloads, native models or the live DB."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from backend.ml import infer
from backend.services import height_model


class CheckpointSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fallback = self.root / "other-model.pt"
        self.fallback.touch()
        self.patches = [
            patch.object(height_model, "CKPT_DIR", self.root),
            patch.object(height_model, "_model", None),
            patch.object(height_model, "_info", {"loaded": False}),
            patch.dict("os.environ", {"DEPTHWIZARD_CKPT": "", "DEPTHWIZARD_CKPT_URL": ""}),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_explicit_missing_or_directory_path_never_selects_another_model(self):
        for path in (self.root / "missing.pt", self.root):
            with patch.dict("os.environ", {"DEPTHWIZARD_CKPT": str(path)}), \
                    patch("urllib.request.urlretrieve") as download:
                with self.assertRaisesRegex(FileNotFoundError, "DEPTHWIZARD_CKPT"):
                    height_model.find_checkpoint()
                download.assert_not_called()

    def test_discovery_is_used_only_without_an_explicit_checkpoint(self):
        self.assertEqual(height_model.find_checkpoint(), self.fallback)
        selected = self.root / "selected.pt"
        selected.touch()
        with patch.dict("os.environ", {"DEPTHWIZARD_CKPT": str(selected)}):
            self.assertEqual(height_model.find_checkpoint(), selected)

    def test_bad_selection_is_reported_without_loading_a_fallback(self):
        with patch.dict("os.environ", {"DEPTHWIZARD_CKPT": str(self.root / "missing.pt")}), \
                patch.object(height_model, "torch_status", return_value={"has_pytorch": True, "has_cuda": False}), \
                patch("backend.ml.load_model") as load:
            self.assertIsNone(height_model.get_model())
        load.assert_not_called()
        self.assertFalse(height_model.info()["loaded"])
        self.assertIn("DEPTHWIZARD_CKPT", height_model.info()["error"])


class HeightRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 1)
        self.model.seg_classes = 7
        self.temp = tempfile.TemporaryDirectory()
        self.checkpoint = Path(self.temp.name) / "trained.pt"
        torch.save({"model": self.model.state_dict(), "args": {"model": "chmv2", "run_name": "fixture", "seg_classes": 7}},
                   self.checkpoint)
        self.patches = [
            patch.object(height_model, "_model", None),
            patch.object(height_model, "_info", {"loaded": False}),
            patch.object(height_model, "find_checkpoint", return_value=self.checkpoint),
            patch.object(height_model, "torch_status", return_value={"has_pytorch": True, "has_cuda": False, "device_name": "CPU"}),
            patch.dict("os.environ", {"DEPTHWIZARD_MODEL_CONFIG": "", "DEPTHWIZARD_REQUIRE_HEIGHT_APPROVAL": "0"}),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_joint_head_checkpoint_is_constructed_with_matching_class_count(self):
        with patch.object(infer, "HeightNet", return_value=self.model) as constructor:
            result = infer.load_model(self.checkpoint, torch.device("cpu"))
        self.assertIs(result, self.model)
        self.assertEqual(constructor.call_args.kwargs["seg_classes"], 7)

    def test_legacy_height_only_checkpoint_keeps_default_loading_path(self):
        torch.save({"model": self.model.state_dict(), "args": {"model": "vitb", "height_scale": 3.0}},
                   self.checkpoint)
        with patch.object(infer, "HeightNet", return_value=self.model) as constructor:
            result = infer.load_model(self.checkpoint, torch.device("cpu"))
        self.assertIs(result, self.model)
        constructor.assert_called_once_with("vitb", height_scale=3.0, seg_classes=0)

    def test_runtime_reports_exact_weights_and_keeps_joint_head_inactive_for_height(self):
        with patch("backend.ml.load_model", return_value=self.model):
            self.assertIs(height_model.get_model(), self.model)
        metadata = height_model.info()
        self.assertEqual(metadata["checkpoint_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(metadata["seg_classes"], 7)
        self.assertEqual(metadata["run"], "fixture")
        self.assertTrue(metadata["loaded"])

    def test_metadata_failure_does_not_publish_a_partially_loaded_model(self):
        with patch("backend.ml.load_model", return_value=self.model), patch("torch.load", side_effect=ValueError("bad metadata")):
            self.assertIsNone(height_model.get_model())
        self.assertIsNone(height_model._model)
        self.assertFalse(height_model.info()["loaded"])
        self.assertIn("bad metadata", height_model.info()["error"])

    def test_explicit_local_config_is_bound_and_passed_to_checkpoint_loader(self):
        path = Path(self.temp.name) / "config.json"
        config = {"model_type": "chmv2", "patch_size": 16}
        path.write_text(json.dumps(config))
        with patch("backend.ml.load_model", return_value=self.model) as load, \
                patch.dict("os.environ", {"DEPTHWIZARD_MODEL_CONFIG": str(path)}):
            self.assertIs(height_model.get_model(), self.model)
        self.assertEqual(load.call_args.kwargs["model_config"], config)
        self.assertEqual(height_model.info()["model_config_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_inference_loader_preserves_optional_config_and_strict_tensor_loading(self):
        config = {"model_type": "chmv2"}
        with patch.object(infer, "HeightNet", return_value=self.model) as constructor:
            infer.load_model(self.checkpoint, torch.device("cpu"), model_config=config)
        self.assertEqual(constructor.call_args.kwargs["model_config"], config)
        invalid = {"model": {"not-a-valid-weight": torch.zeros(1)}, "args": {"model": "chmv2", "seg_classes": 7}}
        torch.save(invalid, self.checkpoint)
        with patch.object(infer, "HeightNet", return_value=self.model), self.assertRaises(RuntimeError):
            infer.load_model(self.checkpoint, torch.device("cpu"), model_config=config)

    def test_cpu_thread_budget_is_explicit_and_invalid_values_fail(self):
        expected = np.zeros((2, 3), np.float32)
        with patch.object(height_model, "get_model", return_value=self.model), \
                patch("backend.ml.predict_height", return_value=expected) as predict, \
                patch("torch.set_num_threads") as threads:
            with patch.dict("os.environ", {"DEPTHWIZARD_CPU_THREADS": "4"}):
                result = height_model.predict_agl(np.zeros((2, 3, 3), np.uint8))
            threads.assert_called_with(4)
            self.assertIs(result, expected)
            self.assertFalse(predict.call_args.kwargs["tta"])
            for invalid in ("0", "-1", "257", "four"):
                with patch.dict("os.environ", {"DEPTHWIZARD_CPU_THREADS": invalid}), self.assertRaises(ValueError):
                    height_model.predict_agl(np.zeros((2, 3, 3), np.uint8))

    def test_joint_inference_uses_the_shared_head_and_rejects_untrained_heads(self):
        outputs = (np.zeros((2, 3), np.float32), np.zeros((2, 3), np.uint8), np.ones((2, 3), np.float32))
        with patch.object(height_model, "get_model", return_value=self.model), \
                patch.object(height_model, "_info", {"segmentation_trained": True}), \
                patch("backend.ml.infer.predict_height_and_classes", return_value=outputs) as predict, \
                patch("backend.ml.predict_height", side_effect=AssertionError("Do not run a second height pass")), \
                patch("torch.set_num_threads"):
            self.assertIs(height_model.predict_agl_and_classes(np.zeros((2, 3, 3), np.uint8)), outputs)
            self.assertEqual(predict.call_count, 1)
            with patch.object(height_model, "_info", {"segmentation_trained": False}), self.assertRaises(RuntimeError):
                height_model.predict_agl_and_classes(np.zeros((2, 3, 3), np.uint8))

    def test_concurrent_inference_is_explicitly_busy(self):
        from fastapi import HTTPException
        with patch.object(height_model, "get_model", return_value=self.model):
            height_model._inference_lock.acquire()
            try:
                with self.assertRaises(HTTPException) as raised:
                    height_model.predict_agl(np.zeros((2, 3, 3), np.uint8))
                self.assertEqual(raised.exception.status_code, 503)
            finally:
                height_model._inference_lock.release()


if __name__ == "__main__":
    unittest.main()
