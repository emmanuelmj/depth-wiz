import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from training.tree_evaluate import canopy_metrics, evaluation_rows, rates


class TreeEvaluationTests(unittest.TestCase):
    def test_real_tree_labels_and_abstentions_use_correct_taxonomy(self):
        target = np.array([[6, 6, 2, 3, 0, 255]], np.uint8)
        mask = np.array([[True, False, True, False, True, True]])
        result = rates(canopy_metrics(mask, target))
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["valid_pixels"]), (1, 2, 1, 5))
        self.assertEqual(result["iou"], 0.25)
        self.assertEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["precision"], 1 / 3)
        self.assertEqual(result["false_positive_classes"]["low_vegetation"], 1)
        self.assertEqual(result["false_positive_classes"]["others"], 1)
        self.assertEqual(result["false_positive_classes"]["building"], 0)

    def test_missing_coverage_is_not_perfect_accuracy(self):
        result = rates(canopy_metrics(np.zeros((2, 2), bool), np.full((2, 2), 255, np.uint8)))
        self.assertEqual(result["valid_pixels"], 0)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["iou"])
        with self.assertRaises(ValueError):
            canopy_metrics(np.ones((2, 2), bool), np.full((2, 2), 8, np.uint8))
        with self.assertRaises(ValueError):
            canopy_metrics(np.ones((2, 2), bool), np.zeros((3, 2), np.uint8))

    def test_manifest_requires_real_local_label_pairs_and_nonoverlapping_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (4, 4)).save(root / "rgb.png")
            Image.new("L", (4, 4)).save(root / "labels.png")
            metadata = {"dataset": "earthflow/GAMUS", "revision": "a" * 40, "tree_label": 6,
                        "rows": [{"name": "DC_01", "split": "val", "rgb": "rgb.png", "labels": "labels.png"}]}
            path = root / "manifest.json"
            path.write_text(json.dumps(metadata))
            _, rows = evaluation_rows(path, "val")
            self.assertEqual(len(rows), 1)
            with self.assertRaisesRegex(ValueError, "empty"):
                evaluation_rows(path, "test")
            metadata["rows"].append({**metadata["rows"][0], "split": "test"})
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "unique"):
                evaluation_rows(path, "val")
            metadata["rows"].pop()
            metadata["rows"][0]["labels"] = "../outside.png"
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "bounded"):
                evaluation_rows(path, "val")


if __name__ == "__main__":
    unittest.main()
