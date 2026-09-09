"""Exact reviewed adapter contract; no remote access or full-image model inference."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from backend.services import semantic_unet


class SemanticUNetTests(unittest.TestCase):
    def test_exact_parameter_profile_and_state_names(self):
        model = semantic_unet.OpenEarthMapUNet()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 7_766_249)
        state = model.state_dict()
        self.assertEqual(tuple(state["encoder1.conv_block.0.weight"].shape), (32, 3, 3, 3))
        self.assertEqual(tuple(state["final_conv.weight"].shape), (9, 32, 1, 1))
        self.assertEqual(len(state), 136)

    def test_known_local_safe_weights_strictly_match_independent_architecture(self):
        path = Path(__file__).resolve().parents[1] / "checkpoints/semantic/openearthmap-unet.safetensors"
        if not path.exists():
            self.skipTest("Pinned semantic weights are not installed; no download performed")
        model = semantic_unet.OpenEarthMapUNet()
        model.load_state_dict(load_file(str(path)), strict=True)
        model.eval()
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with torch.inference_mode():
                output = model(torch.zeros(1, 3, 32, 48))
            self.assertEqual(tuple(output.shape), (1, 9, 32, 48))
            self.assertTrue(torch.isfinite(output).all())
        finally:
            torch.set_num_threads(previous)

    def test_class_indices_are_not_shifted_and_developed_space_is_not_road(self):
        self.assertEqual(semantic_unet.OUTPUT_LABELS["8"], "building")
        self.assertEqual(semantic_unet.CLASS_MAP["8"], "building")
        self.assertEqual(semantic_unet.CLASS_MAP["4"], "road")
        self.assertEqual(semantic_unet.CLASS_MAP["3"], "ground")
        self.assertEqual(semantic_unet.CLASS_MAP["0"], "unknown")
        self.assertEqual(semantic_unet.CLASS_MAP["5"], "tree")
        self.assertEqual(semantic_unet.CLASS_MAP["2"], "vegetation")
        self.assertEqual(semantic_unet.CLASS_MAP["7"], "vegetation")
        path = Path(__file__).resolve().parents[1] / "checkpoints/semantic/semantic_config.json"
        config = json.loads(path.read_text())
        self.assertEqual(config["expected_id2label"], semantic_unet.OUTPUT_LABELS)
        self.assertEqual(config["class_map"], semantic_unet.CLASS_MAP)

    def test_aspect_preserving_rgb_resize_and_center_padding(self):
        image = np.full((32, 64, 3), (255, 100, 10), np.uint8)
        prepared, transform = semantic_unet.prepare_image(image)
        self.assertEqual(prepared.shape, (1024, 1024, 3))
        self.assertEqual(transform["left"], 0)
        self.assertEqual(transform["top"], 256)
        self.assertTrue(np.all(prepared[:256] == 0))
        self.assertTrue(np.all(prepared[256:768, :, 0] == 255))
        self.assertTrue(np.all(prepared[256:768, :, 2] == 10))
        self.assertTrue(np.all(prepared[768:] == 0))

    def test_prediction_undoes_padding_and_preserves_raw_class_confidence(self):
        image = np.zeros((4, 8, 3), np.uint8)
        seen = {}

        class FixtureModel:
            def __call__(self, pixels):
                seen["pixels"] = pixels
                logits = torch.zeros(1, 9, 16, 16)
                logits[:, 8, :, :8] = 10
                logits[:, 4, :, 8:] = 10
                return logits

        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with patch.object(semantic_unet, "INPUT_SIZE", 16):
                labels, confidence, transform = semantic_unet.predict(FixtureModel(), image, "cpu")
            self.assertEqual(labels.shape, image.shape[:2])
            self.assertTrue(np.all(labels[:, :4] == 8))
            self.assertTrue(np.all(labels[:, 4:] == 4))
            self.assertGreater(float(confidence.min()), 0.99)
            self.assertEqual(float(seen["pixels"].max()), 0)
            self.assertEqual(transform["top"], 4)
        finally:
            torch.set_num_threads(previous)


if __name__ == "__main__":
    unittest.main()
