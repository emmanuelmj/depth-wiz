"""Metric AGL, frozen provenance and replay without training, downloads or catalogue writes."""
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from training import height_evaluate as evaluation


class HeightMetricTests(unittest.TestCase):
    def test_perfect_predictions_and_known_offsets(self):
        height = np.array([[2, 3, 5], [8, 13, 21]], np.float32)
        valid = np.ones(height.shape, bool)
        classes = np.array([[0, 1, 3], [6, 3, 6]], np.uint8)
        for offset in (0, 2, -2):
            with self.subTest(offset=offset):
                scores = evaluation.score_tile(height + offset, height, valid, classes)
                for name in ("all", "class/others", "class/ground", "class/building", "class/tree"):
                    result = scores[name].result()
                    self.assertEqual(result["mae_m"], abs(offset))
                    self.assertEqual(result["rmse_m"], abs(offset))
                    self.assertEqual(result["bias_m"], offset)
                    self.assertEqual(result["within_1m"], 1 if offset == 0 else 0)
                    self.assertEqual(result["within_3m"], 1)
                self.assertEqual(scores["class/building"].pixels, 2)
                self.assertEqual(scores["class/tree"].pixels, 2)

    def test_known_slope_and_signed_bias(self):
        height = np.array([[1, 2, 3, 4]], np.float32)
        metric = evaluation.HeightMetrics()
        metric.add(height * 2 - 1, height, np.ones_like(height, bool))
        self.assertEqual(metric.result(), {
            "pixels": 4, "sum_absolute_error_m": 6.0, "sum_squared_error_m2": 14.0,
            "sum_signed_error_m": 6.0, "mae_m": 1.5, "rmse_m": math.sqrt(3.5), "bias_m": 1.5,
            "within_1m_pixels": 2, "within_3m_pixels": 4, "within_1m": 0.5, "within_3m": 1.0,
        })
        metric = evaluation.HeightMetrics()
        metric.add(np.array([[1, 3]], np.float32), np.array([[2, 2]], np.float32), np.ones((1, 2), bool))
        self.assertEqual(metric.result()["mae_m"], 1)
        self.assertEqual(metric.result()["bias_m"], 0)

    def test_pooled_rmse_is_not_tile_macro_rmse(self):
        first, second = evaluation.HeightMetrics(), evaluation.HeightMetrics()
        first.add(np.full((1, 1), 10, np.float32), np.zeros((1, 1), np.float32), np.ones((1, 1), bool))
        second.add(np.zeros((1, 9), np.float32), np.zeros((1, 9), np.float32), np.ones((1, 9), bool))
        macro = (first.result()["rmse_m"] + second.result()["rmse_m"]) / 2
        first.merge(second)
        direct = evaluation.HeightMetrics()
        direct.add(np.array([[10] + [0] * 9], np.float32), np.zeros((1, 10), np.float32), np.ones((1, 10), bool))
        self.assertEqual(first.result(), direct.result())
        self.assertEqual(first.result()["mae_m"], 1)
        self.assertEqual(first.result()["rmse_m"], math.sqrt(10))
        self.assertNotEqual(first.result()["rmse_m"], macro)
        self.assertEqual(first.result()["within_1m_pixels"], 9)
        self.assertEqual(first.result()["within_1m"], 0.9)
        self.assertEqual(first.result()["within_3m"], 0.9)

    def test_tolerance_thresholds_are_inclusive_and_use_absolute_error(self):
        heights = np.array([[0, 1, np.nextafter(np.float32(1), np.float32(np.inf)),
                             3, np.nextafter(np.float32(3), np.float32(np.inf))]], np.float32)
        for prediction, target in ((heights, np.zeros_like(heights)), (np.zeros_like(heights), heights)):
            metric = evaluation.HeightMetrics()
            metric.add(prediction, target, np.ones_like(heights, bool))
            self.assertEqual(metric.result()["within_1m_pixels"], 2)
            self.assertEqual(metric.result()["within_3m_pixels"], 4)
            self.assertEqual(metric.result()["within_1m"], 0.4)
            self.assertEqual(metric.result()["within_3m"], 0.8)

    def test_subtraction_and_sums_use_float64_not_float32(self):
        metric = evaluation.HeightMetrics()
        metric.add(np.full((1, 2), 100_000_000, np.float32), np.ones((1, 2), np.float32), np.ones((1, 2), bool))
        self.assertEqual(metric.sum_absolute_error_m, 199_999_998)
        self.assertEqual(metric.sum_squared_error_m2, float(99_999_999 ** 2 * 2))

    def test_gold_zero_is_valid_building_is_three_and_masks_do_not_use_predictions(self):
        height = np.array([[2, 3, 5, 7, 11, 13, np.nan, 17]], np.float32)
        valid = np.array([[True, True, True, True, True, False, True, True]])
        classes = np.array([[0, 1, 3, 6, 255, 3, 6, 2]], np.uint8)
        prediction = np.zeros(height.shape, np.float32)
        scores = evaluation.score_tile(prediction, height, valid, classes)
        self.assertEqual(scores["all"].pixels, 5)
        self.assertEqual(scores["all"].sum_absolute_error_m, 34)
        self.assertEqual(scores["class/others"].result()["mae_m"], 2)
        self.assertEqual(scores["class/ground"].result()["mae_m"], 3)
        self.assertEqual(scores["class/building"].result()["mae_m"], 5)
        self.assertEqual(scores["class/tree"].result()["mae_m"], 7)
        self.assertEqual(scores["class/building"].pixels, 1)
        self.assertEqual(scores["class/tree"].pixels, 1)
        self.assertEqual(scores["all"].result()["within_1m"], 0)
        self.assertEqual(scores["all"].result()["within_3m"], 0.4)
        self.assertFalse(valid[0, 5])
        self.assertTrue(valid[0, 6])

    def test_empty_strata_are_null_not_zero_error(self):
        height = np.zeros((2, 3), np.float32)
        scores = evaluation.report_scores(evaluation.score_tile(
            height, height, np.ones(height.shape, bool), np.full(height.shape, 255, np.uint8)))
        for result in [scores["overall"], *scores["per_class"].values(), *scores["height_bands"].values()]:
            self.assertEqual(result["pixels"], 0)
            self.assertEqual(result["sum_squared_error_m2"], 0)
            for name in ("mae_m", "rmse_m", "bias_m", "within_1m", "within_3m"):
                self.assertIsNone(result[name])
            self.assertEqual(result["within_1m_pixels"], 0)
            self.assertEqual(result["within_3m_pixels"], 0)
        json.dumps(scores, allow_nan=False)

    def test_reference_height_band_edges_cover_every_scored_pixel_once(self):
        height = np.array([[0, 1.999, 2, 9.999, 10, 19.999, 20, 49.999, 50, 90]], np.float32)
        scores = evaluation.score_tile(np.zeros_like(height), height, np.ones_like(height, bool),
                                       np.zeros_like(height, np.uint8))
        for _, _, name in evaluation.HEIGHT_BANDS:
            self.assertEqual(scores[f"height/{name}"].pixels, 2)
        self.assertEqual(sum(value.pixels for key, value in scores.items() if key.startswith("height/")),
                         scores["all"].pixels)

    def test_invalid_predictions_fail_even_outside_the_scoring_mask(self):
        height = np.zeros((2, 3), np.float32)
        valid = np.zeros(height.shape, bool)
        classes = np.full(height.shape, 255, np.uint8)
        bad_arrays = [height.astype(np.float64), height.astype(np.uint8), height[:, :2]]
        for value in (np.nan, np.inf, -np.inf, -1):
            bad = height.copy()
            bad[0, 0] = value
            bad_arrays.append(bad)
        for bad in bad_arrays:
            with self.subTest(dtype=bad.dtype, shape=bad.shape), self.assertRaisesRegex(ValueError, "[Pp]rediction"):
                evaluation.score_tile(bad, height, valid, classes)

    def test_invalid_reference_contracts_fail(self):
        height = np.ones((2, 2), np.float32)
        valid = np.ones(height.shape, bool)
        classes = np.zeros(height.shape, np.uint8)
        cases = [(height.astype(np.float64), valid, classes), (height, valid.astype(np.uint8), classes),
                 (height, valid, classes.astype(np.int64)), (height, valid[:, :1], classes),
                 (height, valid, np.full(height.shape, 7, np.uint8)), (-height, valid, classes)]
        for target, mask, labels in cases:
            with self.subTest(dtype=target.dtype, mask=mask.dtype, labels=labels.dtype), self.assertRaises(ValueError):
                evaluation.score_tile(height, target, mask, labels)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            evaluation.HeightMetrics().add(height, np.full(height.shape, np.nan, np.float32), valid)


class HeightEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.output = self.root / "evaluation"
        self.checkpoint = self.root / "weights.pt"
        self.checkpoint.write_bytes(b"synthetic-checkpoint-identity")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"model_type": "chmv2", "patch_size": 16,
                                           "backbone_config": {"model_type": "dinov3_vit"}}))
        self.manifest_path = self.data / "manifest.json"
        self.manifest = {
            "dataset": "earthflow/GAMUS", "revision": "a" * 40, "split": "test", "seed": 26175,
            "cities": ["DC", "NYC"], "per_city": 1, "excluded_seen_ids": [], "rows": [],
            "classes": {str(i): name for i, name in enumerate(evaluation.GAMUS_CLASSES)},
            "height_encoding": evaluation.HEIGHT_ENCODING, "rgb_encoding": evaluation.RGB_ENCODING,
        }
        for index, city in enumerate(self.manifest["cities"]):
            height = np.full((16, 16), 2, np.float32)
            rgb = np.full((16, 16, 3), 3 + index * 2, np.uint8)
            valid = np.ones(height.shape, bool)
            classes = np.zeros(height.shape, np.uint8)
            classes[:, :4], classes[:, 4:8], classes[:, 8:10] = 3, 6, 1
            valid[0, 0] = False
            classes[0, 4] = 255
            name = f"{city}_fixture"
            path = self.data / (name + ".npz")
            np.savez_compressed(path, rgb=rgb, height=height, valid=valid, classes=classes)
            self.manifest["rows"].append({
                "name": name, "city": city, "file": path.name, "sha256": evaluation.file_digest(path),
                "split": "test", "revision": "a" * 40, "negative_heights_clamped": 0, "valid_pixels": 255,
            })
        self.freeze_manifest()
        self.settings = evaluation.Settings(window=16, stride=8, tile_size=16, threads=2)
        self.calls = []
        self.model_info = {"architecture": "synthetic", "parameters": 1, "seg_classes": 7}
        environment = patch.dict("os.environ", {})
        environment.start()
        self.addCleanup(environment.stop)

    def freeze_manifest(self):
        self.manifest["fingerprint"] = evaluation.manifest_fingerprint(self.manifest)
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.inputs = evaluation.EvaluationInputs(
            checkpoint=self.checkpoint, config=self.config, manifest=self.manifest_path, root=self.data,
            checkpoint_sha256=evaluation.file_digest(self.checkpoint), config_sha256=evaluation.file_digest(self.config),
            manifest_sha256=evaluation.file_digest(self.manifest_path), dataset_fingerprint=self.manifest["fingerprint"])

    def predict(self, rgb):
        self.assertIsInstance(rgb, np.ndarray)
        self.assertEqual(rgb.shape, (16, 16, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.calls.append(rgb.copy())
        return rgb[:, :, 0].astype(np.float32)

    def run_evaluation(self, *, mode="run", inputs=None, settings=None, output=None, **options):
        with patch.object(evaluation, "build_predictor", return_value=(self.predict, self.model_info)) as factory, \
                redirect_stdout(io.StringIO()):
            report = evaluation.run_evaluation(inputs or self.inputs, output or self.output,
                                               settings=settings or self.settings, mode=mode, **options)
        return report, factory

    def test_rgb_only_single_model_all_rows_correct_pooled_class_and_city_results(self):
        report, factory = self.run_evaluation()
        factory.assert_called_once()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(report["coverage"]["completed_tiles"], 2)
        self.assertEqual(report["coverage"]["completion_percent"], 100)
        self.assertEqual(report["overall"]["pixels"], 508)
        self.assertEqual(report["overall"]["mae_m"], 2)
        self.assertEqual(report["overall"]["rmse_m"], math.sqrt(5))
        self.assertEqual(report["overall"]["bias_m"], 2)
        self.assertEqual(report["overall"]["within_1m"], 0.5)
        self.assertEqual(report["overall"]["within_3m"], 1)
        self.assertEqual(report["overall"]["within_1m_pixels"], 254)
        self.assertEqual(report["overall"]["within_3m_pixels"], 508)
        self.assertEqual(report["per_class"]["building"]["pixels"], 126)
        self.assertEqual(report["per_class"]["tree"]["pixels"], 126)
        self.assertEqual(report["per_class"]["ground"]["pixels"], 64)
        self.assertEqual(report["per_city"]["DC"]["overall"]["rmse_m"], 1)
        self.assertEqual(report["per_city"]["NYC"]["overall"]["rmse_m"], 3)
        self.assertEqual([row["name"] for row in report["records"]], [row["name"] for row in self.manifest["rows"]])
        self.assertIsNone(report["run"])
        self.assertFalse(report["promotable"])
        self.assertEqual(report["identity"]["protocol"]["predictor_inputs"], ["rgb"])
        self.assertFalse(report["identity"]["protocol"]["calibration"]["fitted"])
        self.assertEqual(report["identity"]["protocol"]["calibration"]["reference_ids"], [])
        self.assertEqual(report["identity"]["files"]["checkpoint"]["sha256"], self.inputs.checkpoint_sha256)
        self.assertEqual(report["identity"]["dataset"], self.manifest)
        self.assertIn("backend/ml/infer.py", report["identity"]["source"]["files"])
        for row in report["records"]:
            self.assertEqual(evaluation.file_digest(self.output / row["prediction"]), row["prediction_sha256"])
        self.assertEqual(json.loads((self.output / "report.json").read_text())["overall"], report["overall"])

    def test_replay_recomputes_saved_arrays_without_loading_model_or_trusting_report_scores(self):
        original, _ = self.run_evaluation()
        (self.output / "report.json").write_text('{"overall":{"mae_m":999}}')
        replayed, factory = self.run_evaluation(mode="replay")
        factory.assert_not_called()
        self.assertEqual(len(self.calls), 2)
        for key in ("overall", "per_class", "per_city", "height_bands", "evaluation_id"):
            self.assertEqual(original[key], replayed[key])
        for first, second in zip(original["records"], replayed["records"]):
            for key in ("overall", "per_class", "height_bands", "prediction_sha256", "inference_seconds"):
                self.assertEqual(first[key], second[key])
        self.assertEqual(replayed["timing"]["tiles_reused"], 2)
        self.assertEqual(replayed["timing"]["model_load_seconds"], 0)
        self.assertEqual(replayed["timing"]["inference_seconds_this_invocation"], 0)
        self.assertEqual(json.loads((self.output / "report.json").read_text())["overall"]["mae_m"], 999)
        self.assertTrue((self.output / "replay-report.json").is_file())

    def test_rescore_extends_a_pinned_legacy_report_without_running_inference(self):
        original, _ = self.run_evaluation()
        path = self.output / "report.json"
        legacy = json.loads(path.read_text())

        def remove_tolerances(value):
            if isinstance(value, dict):
                for key in ("within_1m", "within_3m", "within_1m_pixels", "within_3m_pixels"):
                    value.pop(key, None)
                for child in value.values():
                    remove_tolerances(child)
            elif isinstance(value, list):
                for child in value:
                    remove_tolerances(child)

        remove_tolerances(legacy)
        evaluation.write_json(path, legacy)
        original_bytes = path.read_bytes()
        original_sha = evaluation.file_digest(path)
        new_source = evaluation.source_identity()
        new_source["files"]["training/height_evaluate.py"] = "a" * 64
        new_source["sha256"] = evaluation.json_digest(new_source["files"])
        destination = self.root / "summary.json"
        with patch.object(evaluation, "source_identity", return_value=new_source):
            rescored, factory = self.run_evaluation(mode="rescore", source_report_sha256=original_sha,
                                                   summary_path=destination)
        factory.assert_not_called()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(rescored["prediction_evaluation_id"], original["evaluation_id"])
        self.assertNotEqual(rescored["evaluation_id"], original["evaluation_id"])
        self.assertEqual(rescored["timing"]["tiles_reused"], 2)
        self.assertEqual(rescored["timing"]["model_load_seconds"], 0)
        self.assertEqual(rescored["timing"]["inference_seconds_this_invocation"], 0)
        self.assertEqual(rescored["overall"], original["overall"])
        summary = evaluation.read_json(destination)
        self.assertEqual(summary["schema"], "depth-wiz.metric-height-summary")
        self.assertEqual(summary["schema_version"], 1)
        self.assertEqual(summary["overall"]["within_1m"], 0.5)
        self.assertEqual(summary["per_class"]["building"]["within_3m"], 1)
        self.assertEqual(summary["per_city"]["NYC"]["overall"]["within_1m"], 0)
        self.assertEqual(summary["per_city"]["DC"]["per_class"]["tree"]["within_1m"], 1)
        self.assertEqual(summary["checkpoint_sha256"], self.inputs.checkpoint_sha256)
        self.assertEqual(summary["model_config_sha256"], self.inputs.config_sha256)
        self.assertEqual(summary["dataset_fingerprint"], self.inputs.dataset_fingerprint)
        self.assertEqual(summary["dataset_manifest_sha256"], self.inputs.manifest_sha256)
        self.assertEqual(summary["source_report"]["sha256"], evaluation.file_digest(self.output / "rescore-report.json"))
        self.assertEqual(summary["prediction_source_report"]["sha256"], original_sha)
        self.assertEqual(summary["prediction_protocol_sha256"], evaluation.json_digest(original["identity"]["protocol"]))
        self.assertTrue(summary["comparison_policy"]["different_protocols_must_not_be_ranked_together"])
        self.assertNotIn("baseline", summary)
        content_sha = summary.pop("content_sha256")
        self.assertEqual(content_sha, evaluation.json_digest(summary))
        summary["overall"]["within_1m"] = 0
        self.assertNotEqual(content_sha, evaluation.json_digest(summary))

    def test_rescore_requires_source_hash_and_preserves_protocol_and_predictor_identity(self):
        self.run_evaluation()
        pin = evaluation.file_digest(self.output / "report.json")
        with self.assertRaisesRegex(ValueError, "requires --source-report-sha256"):
            self.run_evaluation(mode="rescore")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_evaluation(mode="rescore", source_report_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "only valid with --mode rescore"):
            self.run_evaluation(mode="replay", source_report_sha256=pin)
        with self.assertRaisesRegex(ValueError, "unchanged model/config/data/runtime/protocol"):
            self.run_evaluation(mode="rescore", source_report_sha256=pin, settings=replace(self.settings, stride=4))
        for filename in ("backend/ml/infer.py", "training/semantic_core.py"):
            source = evaluation.source_identity()
            source["files"][filename] = "a" * 64
            source["sha256"] = evaluation.json_digest(source["files"])
            with patch.object(evaluation, "source_identity", return_value=source), \
                    self.assertRaisesRegex(ValueError, "evaluation code only"):
                self.run_evaluation(mode="rescore", source_report_sha256=pin)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.output / "rescore-report.json").exists())

    def test_rescore_never_computes_missing_predictions(self):
        original, _ = self.run_evaluation()
        pin = evaluation.file_digest(self.output / "report.json")
        path = self.output / original["records"][0]["prediction"]
        path.unlink()
        path.with_suffix(".json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Rescore requires every bound prediction"):
            self.run_evaluation(mode="rescore", source_report_sha256=pin)
        self.assertEqual(len(self.calls), 2)

    def test_rescore_rejects_changed_finite_predictions_even_with_updated_sidecar_hashes(self):
        original, _ = self.run_evaluation()
        pin = evaluation.file_digest(self.output / "report.json")
        path = self.output / original["records"][0]["prediction"]
        prediction = np.load(path, allow_pickle=False)
        prediction[0, 1] += 1
        with path.open("wb") as stream:
            np.save(stream, prediction, allow_pickle=False)
        sidecar = evaluation.read_json(path.with_suffix(".json"))
        sidecar["prediction_sha256"] = evaluation.file_digest(path)
        sidecar["prediction_array_sha256"] = evaluation.array_digest(prediction)
        evaluation.write_json(path.with_suffix(".json"), sidecar)
        with self.assertRaisesRegex(ValueError, "Source report prediction provenance mismatch"):
            self.run_evaluation(mode="rescore", source_report_sha256=pin)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.output / "rescore-report.json").exists())

    def test_rescore_fails_if_previously_reported_metrics_do_not_reproduce(self):
        self.run_evaluation()
        path = self.output / "report.json"
        original = evaluation.read_json(path)
        original["overall"]["mae_m"] = 999
        evaluation.write_json(path, original)
        with self.assertRaisesRegex(ValueError, "changed existing metrics"):
            self.run_evaluation(mode="rescore", source_report_sha256=evaluation.file_digest(path))
        self.assertFalse((self.output / "rescore-report.json").exists())

    def test_summary_export_cannot_overwrite_inputs_reports_or_unrelated_files(self):
        unrelated = self.root / "unrelated.json"
        unrelated.write_text('{"preserve": true}')
        for path in (self.config, self.manifest_path, self.checkpoint, unrelated,
                     self.output / "report.json", self.output / "predictions" / "DC_fixture.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Summary destination|unrelated"):
                self.run_evaluation(summary_path=path)
        self.assertEqual(unrelated.read_text(), '{"preserve": true}')
        self.assertEqual(len(self.calls), 0)

    def test_resume_infers_only_missing_bound_tiles_with_one_model_copy(self):
        original, _ = self.run_evaluation()
        path = self.output / original["records"][1]["prediction"]
        path.unlink()
        path.with_suffix(".json").unlink()
        resumed, factory = self.run_evaluation(mode="resume")
        factory.assert_called_once()
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(resumed["timing"]["tiles_reused"], 1)
        self.assertEqual(resumed["timing"]["tiles_inferred_this_invocation"], 1)
        self.assertEqual(resumed["overall"], original["overall"])

    def test_same_content_can_be_relocated_without_invalidating_replay(self):
        original, _ = self.run_evaluation()
        relocated = self.root / "relocated"
        shutil.copytree(self.data, relocated)
        checkpoint = self.root / "renamed.pt"
        shutil.copyfile(self.checkpoint, checkpoint)
        inputs = replace(self.inputs, checkpoint=checkpoint, root=relocated, manifest=relocated / "manifest.json")
        replayed, factory = self.run_evaluation(mode="replay", inputs=inputs)
        factory.assert_not_called()
        self.assertEqual(replayed["evaluation_id"], original["evaluation_id"])
        self.assertEqual(replayed["overall"], original["overall"])

    def test_model_config_manifest_and_expected_hash_mismatch_fail_before_inference(self):
        for field in ("checkpoint_sha256", "config_sha256", "manifest_sha256", "dataset_fingerprint"):
            with self.subTest(field=field), patch.object(evaluation, "build_predictor") as factory:
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    evaluation.run_evaluation(replace(self.inputs, **{field: "0" * 64}), self.output, settings=self.settings)
                factory.assert_not_called()
                self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            evaluation.file_identity(self.checkpoint, "not-a-hash")
        with self.assertRaises(FileNotFoundError):
            evaluation.file_identity(self.root / "absent.pt", self.inputs.checkpoint_sha256)

    def test_changed_model_config_data_and_settings_cannot_resume_old_predictions(self):
        self.run_evaluation()
        variants = []
        different_checkpoint = self.root / "different.pt"
        different_checkpoint.write_bytes(b"changed-model-content")
        variants.append(replace(self.inputs, checkpoint=different_checkpoint,
                                checkpoint_sha256=evaluation.file_digest(different_checkpoint)))
        different_config = self.root / "different-config.json"
        different_config.write_text(json.dumps({**json.loads(self.config.read_text()), "max_depth": 96}))
        variants.append(replace(self.inputs, config=different_config,
                                config_sha256=evaluation.file_digest(different_config)))
        for inputs in variants:
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, "Saved evaluation identity mismatch"):
                self.run_evaluation(mode="resume", inputs=inputs)
        with self.assertRaisesRegex(ValueError, "Saved evaluation identity mismatch"):
            self.run_evaluation(mode="resume", settings=replace(self.settings, threads=3))
        self.manifest["seed"] += 1
        self.freeze_manifest()
        with self.assertRaisesRegex(ValueError, "Saved evaluation identity mismatch"):
            self.run_evaluation(mode="resume")
        self.assertEqual(len(self.calls), 2)

    def test_changed_rgb_with_new_valid_hashes_cannot_reuse_old_predictions(self):
        self.run_evaluation()
        row = self.manifest["rows"][0]
        path = self.data / row["file"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["rgb"][0, 0, 0] += 1
        np.savez_compressed(path, **arrays)
        row["sha256"] = evaluation.file_digest(path)
        self.freeze_manifest()
        with self.assertRaisesRegex(ValueError, "Saved evaluation identity mismatch"):
            self.run_evaluation(mode="resume")
        self.assertEqual(len(self.calls), 2)

    def test_changed_inference_code_identity_invalidates_cache(self):
        self.run_evaluation()
        with patch.object(evaluation, "source_identity", return_value={"sha256": "0" * 64, "files": {}}):
            with self.assertRaisesRegex(ValueError, "Saved evaluation identity mismatch"):
                self.run_evaluation(mode="replay")

    def test_missing_later_reference_fails_before_any_inference(self):
        (self.data / self.manifest["rows"][1]["file"]).unlink()
        with patch.object(evaluation, "build_predictor") as factory, self.assertRaises(FileNotFoundError):
            evaluation.run_evaluation(self.inputs, self.output, settings=self.settings)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_corrupt_or_hash_mismatched_npz_fails_before_inference(self):
        row = self.manifest["rows"][0]
        path = self.data / row["file"]
        path.write_bytes(b"not an NPZ")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_evaluation()
        row["sha256"] = evaluation.file_digest(path)
        self.freeze_manifest()
        with self.assertRaisesRegex(ValueError, "Corrupt prepared NPZ"):
            self.run_evaluation()
        self.assertEqual(self.calls, [])

    def test_invalid_prepared_array_and_recorded_counts_fail(self):
        row = self.manifest["rows"][0]
        path = self.data / row["file"]
        with np.load(path, allow_pickle=False) as archive:
            original = {key: archive[key] for key in archive.files}
        changes = [
            {"rgb": original["rgb"].astype(np.float32)}, {"height": -original["height"]},
            {"valid": original["valid"].astype(np.uint8)}, {"classes": np.full((16, 16), 8, np.uint8)},
            {"unexpected": np.zeros((16, 16), np.float32)},
        ]
        for change in changes:
            with self.subTest(array=next(iter(change))):
                np.savez_compressed(path, **{**original, **change})
                row["sha256"] = evaluation.file_digest(path)
                self.freeze_manifest()
                with self.assertRaises(ValueError):
                    self.run_evaluation()
        np.savez_compressed(path, **original)
        row["sha256"], row["valid_pixels"] = evaluation.file_digest(path), 256
        self.freeze_manifest()
        with self.assertRaisesRegex(ValueError, "validity count"):
            self.run_evaluation()
        self.assertEqual(self.calls, [])

    def test_manifest_rejects_duplicates_path_escape_bad_taxonomy_and_selection_changes(self):
        original = json.loads(json.dumps(self.manifest))
        mutations = [
            lambda m: m["rows"].append(m["rows"][0]),
            lambda m: m["rows"][0].update(file="../outside.npz"),
            lambda m: m.update(classes={"0": "ignore", "1": "building"}),
            lambda m: m.update(per_city=2),
            lambda m: m["rows"][0].update(split="train"),
            lambda m: m.update(excluded_seen_ids=[m["rows"][0]["name"]]),
            lambda m: m["rows"][0].update(negative_heights_clamped=1000),
        ]
        for mutate in mutations:
            self.manifest = json.loads(json.dumps(original))
            mutate(self.manifest)
            self.freeze_manifest()
            with self.subTest(manifest=self.manifest), self.assertRaises((ValueError, FileNotFoundError)):
                self.run_evaluation()
        self.assertEqual(self.calls, [])

    def test_corrupt_prediction_and_unbound_or_missing_cache_are_not_recomputed_silently(self):
        report, _ = self.run_evaluation()
        path = self.output / report["records"][0]["prediction"]
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_evaluation(mode="resume")
        path.write_bytes(original)
        sidecar = path.with_suffix(".json")
        saved = json.loads(sidecar.read_text())
        sidecar.write_text(json.dumps({**saved, "binding": {**saved["binding"], "rgb_array_sha256": "0" * 64}}))
        with self.assertRaisesRegex(ValueError, "prediction identity mismatch"):
            self.run_evaluation(mode="replay")
        sidecar.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_evaluation(mode="resume")
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Replay requires"):
            self.run_evaluation(mode="replay")
        self.assertEqual(len(self.calls), 2)

    def test_cached_invalid_output_fails_even_if_record_hashes_are_updated(self):
        report, _ = self.run_evaluation()
        path = self.output / report["records"][0]["prediction"]
        prediction = np.load(path, allow_pickle=False)
        prediction[0, 0] = np.nan
        with path.open("wb") as stream:
            np.save(stream, prediction, allow_pickle=False)
        record = json.loads(path.with_suffix(".json").read_text())
        record["prediction_sha256"] = evaluation.file_digest(path)
        record["prediction_array_sha256"] = evaluation.array_digest(prediction)
        path.with_suffix(".json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Invalid prediction"):
            self.run_evaluation(mode="replay")

    def test_failed_prediction_never_publishes_a_complete_report(self):
        invalid = np.zeros((16, 16), np.float32)
        invalid[0, 0] = np.nan
        with patch.object(evaluation, "build_predictor", return_value=(lambda rgb: invalid, self.model_info)), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Invalid prediction"):
            evaluation.run_evaluation(self.inputs, self.output, settings=self.settings)
        self.assertFalse((self.output / "report.json").exists())
        self.assertFalse(list((self.output / "predictions").glob("*.npy")))

    def test_inputs_modified_during_inference_do_not_get_a_complete_report(self):
        def predict_and_change_checkpoint(rgb):
            self.checkpoint.write_bytes(b"changed-during-inference")
            return self.predict(rgb)

        with patch.object(evaluation, "build_predictor", return_value=(predict_and_change_checkpoint, self.model_info)), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "checkpoint changed"):
            evaluation.run_evaluation(self.inputs, self.output, settings=self.settings)
        self.assertFalse((self.output / "report.json").exists())

    def test_nonempty_output_requires_explicit_resume(self):
        self.output.mkdir()
        keep = self.output / "unrelated.txt"
        keep.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_evaluation()
        self.assertEqual(keep.read_text(), "preserve")

    def test_settings_reject_invalid_budget_native_window_precision_and_types(self):
        for changed in ({"threads": 0}, {"threads": 5}, {"threads": True}, {"window": 17},
                        {"stride": 0}, {"stride": 17}, {"tile_size": 8}, {"precision": "float16"},
                        {"batch_size": 0}, {"tta": "false"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                replace(self.settings, **changed).validate()

    def test_json_hashes_and_array_layout_are_content_bound(self):
        self.assertEqual(evaluation.manifest_fingerprint(self.manifest), self.inputs.dataset_fingerprint)
        self.assertEqual(hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(), self.inputs.manifest_sha256)
        first = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertEqual(evaluation.array_digest(first), evaluation.array_digest(np.asfortranarray(first)))
        self.assertNotEqual(evaluation.array_digest(first), evaluation.array_digest(first.reshape(2, 6)))
        path = self.root / "bad.json"
        for content in ('{"value":NaN}', '{"value":Infinity}', "[]"):
            path.write_text(content)
            with self.assertRaises(ValueError):
                evaluation.read_json(path)


class SharedPredictorTests(unittest.TestCase):
    def test_adapter_uses_serving_loader_and_exact_shared_joint_forward_once(self):
        import torch
        from torch import nn

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fixture.pt"
            model = nn.Linear(1, 1).eval()
            model.name, model.seg_classes = "chmv2", 7
            torch.save({"model": model.state_dict(), "args": {"model": "chmv2", "run_name": "fixture",
                        "seg_classes": 7, "seg_weight": 0.2}}, checkpoint)
            config = {"model_type": "chmv2"}
            settings = evaluation.Settings(threads=2)
            rgb = np.zeros((1024, 1024, 3), np.uint8)
            height = np.ones(rgb.shape[:2], np.float32)
            with patch("backend.ml.load_model", return_value=model) as load, \
                    patch("backend.ml.infer.predict_height_and_classes", return_value=(height, None, None)) as joint, \
                    patch("backend.ml.predict_height", side_effect=AssertionError("Never infer height twice")) as separate, \
                    patch("torch.set_num_threads"), patch("torch.get_num_interop_threads", return_value=1):
                predictor, metadata = evaluation.build_predictor(checkpoint, config, settings)
                self.assertIs(predictor(rgb), height)
                load.assert_called_once_with(checkpoint, torch.device("cpu"), model_config=config)
                self.assertEqual(joint.call_count, 1)
                self.assertIs(joint.call_args.args[1], rgb)
                self.assertEqual(joint.call_args.kwargs, {"window": 512, "stride": 256, "batch_size": 2,
                                                          "tta": False, "amp_dtype": None, "device": torch.device("cpu")})
                separate.assert_not_called()
                self.assertTrue(metadata["strict_state_dict_load"])
                self.assertTrue(metadata["segmentation_trained"])
            torch.save({"model": model.state_dict(), "args": {"model": "chmv2", "seg_classes": 7, "seg_weight": 0}},
                       checkpoint)
            with patch("backend.ml.load_model") as load, patch("torch.set_num_threads"), \
                    patch("torch.get_num_interop_threads", return_value=1), \
                    self.assertRaisesRegex(ValueError, "trained seven-class"):
                evaluation.build_predictor(checkpoint, config, settings)
            load.assert_not_called()

    def test_explicit_height_only_and_cuda_failure_have_no_silent_substitution(self):
        import torch
        from torch import nn

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fixture.pt"
            model = nn.Linear(1, 1).eval()
            model.name, model.seg_classes = "chmv2", 0
            torch.save({"model": model.state_dict(), "args": {"model": "chmv2"}}, checkpoint)
            with patch("backend.ml.load_model", return_value=model), patch("backend.ml.predict_height") as height, \
                    patch("backend.ml.infer.predict_height_and_classes") as joint, \
                    patch("torch.set_num_threads"), patch("torch.get_num_interop_threads", return_value=1):
                predictor, _ = evaluation.build_predictor(checkpoint, {}, evaluation.Settings(head="height"))
                rgb = np.zeros((16, 16, 3), np.uint8)
                predictor(rgb)
                height.assert_called_once()
                joint.assert_not_called()
            with patch("torch.cuda.is_available", return_value=False), patch("backend.ml.load_model") as load, \
                    self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                evaluation.build_predictor(checkpoint, {}, evaluation.Settings(device="cuda"))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
