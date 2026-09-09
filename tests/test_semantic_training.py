import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from training.semantic_core import GAMUS_CLASSES, GamusSemantics, SemanticMetrics, consistency_loss, gamus_logits, semantic_loss
from training.semantic_train import training_loss
from training.semantic_evaluate import evaluate


def prepare_fixture(root: Path):
    metadata = {"version": 1, "dataset": "earthflow/GAMUS", "revision": "a" * 40, "taxonomy": "GAMUS-7",
                "classes": {str(i): name for i, name in enumerate(GAMUS_CLASSES)}}
    (root / "dataset.json").write_text(json.dumps(metadata))
    rows = []
    for split in ("train", "val", "test"):
        directory = root / split
        directory.mkdir()
        name = "DC_" + split
        rgb = np.full((64, 64, 3), 180, np.uint8)
        labels = np.zeros((64, 64), np.uint8)
        labels[:32, :32] = 3
        labels[40:48] = 5
        Image.fromarray(rgb).save(directory / f"{name}_rgb.jpg")
        Image.fromarray(labels).save(directory / f"{name}_cls.png")
        rows.append({"name": name, "split": split, "city": "DC"})
    with (root / "index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("name", "split", "city"))
        writer.writeheader()
        writer.writerows(rows)


class SemanticTrainingTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_ground_groups_are_probability_sums_and_class_zero_is_supervised(self):
        logits = torch.zeros(1, 9, 16, 16, requires_grad=True)
        target = torch.zeros(1, 16, 16, dtype=torch.long)
        transformed = gamus_logits(logits)
        self.assertAlmostEqual(float(transformed.detach().softmax(1)[0, 1, 0, 0]), 2 / 9)
        self.assertAlmostEqual(float(transformed.detach().softmax(1)[0, 3, 0, 0]), 1 / 9)
        loss = semantic_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertLess(float(logits.grad[:, 0].mean()), 0)

    def test_shadow_pair_leaves_targets_unchanged_and_teacher_is_detached(self):
        model = torch.nn.Conv2d(3, 9, 1)
        images = torch.full((2, 3, 32, 32), 0.7)
        labels = torch.full((2, 32, 32), 3, dtype=torch.long)
        images_before, labels_before = images.clone(), labels.clone()
        random.seed(7)
        loss, values = training_loss(model, images, labels, shadow_p=1)
        loss.backward()
        self.assertEqual(values["shadowed_images"], 2)
        self.assertTrue(torch.isfinite(model.weight.grad).all())
        torch.testing.assert_close(images, images_before, rtol=0, atol=0)
        torch.testing.assert_close(labels, labels_before, rtol=0, atol=0)
        clean = torch.randn(1, 9, 8, 8, requires_grad=True)
        shaded = torch.randn(1, 9, 8, 8, requires_grad=True)
        consistency_loss(clean, shaded, torch.zeros(1, 8, 8, dtype=torch.long), torch.ones(1, 8, 8)).backward()
        self.assertIsNone(clean.grad)
        self.assertIsNotNone(shaded.grad)

    def test_disabled_shadows_use_only_one_forward(self):
        class CountModel(torch.nn.Conv2d):
            calls = 0
            def forward(self, image):
                self.calls += 1
                return super().forward(image)
        model = CountModel(3, 9, 1)
        training_loss(model, torch.ones(1, 3, 16, 16), torch.zeros(1, 16, 16, dtype=torch.long),
                      shadow_p=0, consistency_weight=0)
        self.assertEqual(model.calls, 1)

    def test_real_cls_required_and_cross_split_tile_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_fixture(root)
            data = GamusSemantics(root, "train", crop=32)
            sample = data[0]
            self.assertEqual(sample["image"].shape, (3, 32, 32))
            self.assertEqual(sample["labels"].shape, (32, 32))
            self.assertTrue(set(torch.unique(sample["labels"]).tolist()) <= {0, 3, 5})
            original = data.fingerprint()
            Image.fromarray(np.ones((64, 64), np.uint8)).save(root / "train/DC_train_cls.png")
            self.assertNotEqual(data.fingerprint(), original)
            with (root / "index.csv").open("a") as stream:
                stream.write("DC_train,test,DC\n")
            with self.assertRaisesRegex(ValueError, "leakage"):
                GamusSemantics(root, "train")

    def test_metrics_score_ground_truth_and_penalize_abstention(self):
        target = torch.zeros(32, 32, dtype=torch.long)
        target[5:20, 5:20] = 3
        target[23:28] = 5
        perfect = SemanticMetrics()
        perfect.add(target, target)
        result = perfect.result()
        self.assertEqual(result["miou"], 1)
        self.assertEqual(result["classes"]["building"]["boundary_f1"], 1)
        abstaining = SemanticMetrics()
        abstaining.add(torch.full_like(target, 7), target)
        self.assertEqual(abstaining.result()["classes"]["building"]["iou"], 0)
        self.assertEqual(abstaining.result()["abstained_pixels"], target.numel())

    def test_evaluation_pairs_are_deterministic_and_report_drift_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_fixture(root)
            dataset = GamusSemantics(root, "test")
            seen = []
            def predict(model, rgb, device):
                seen.append(rgb.copy())
                return np.where(rgb[:, :, 0] > 100, 3, 5).astype(np.uint8)
            with patch("training.semantic_evaluate.predict_labels", predict):
                first = evaluate(torch.nn.Identity(), dataset, model_sha256="a" * 64, device="cpu")
                second = evaluate(torch.nn.Identity(), dataset, model_sha256="b" * 64, device="cpu")
            self.assertEqual(first["dataset_fingerprint"], second["dataset_fingerprint"])
            self.assertEqual(first["protocol"], second["protocol"])
            self.assertEqual(first["metrics"], second["metrics"])
            for left, right in zip(seen[:4], seen[4:]):
                np.testing.assert_array_equal(left, right)
            self.assertIn("not accuracy", first["limitations"][-1])
            self.assertEqual(first["coverage"]["tiles"], 1)


if __name__ == "__main__":
    unittest.main()
