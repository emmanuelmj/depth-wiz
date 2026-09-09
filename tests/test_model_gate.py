import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from fastapi import HTTPException

from training.model_gate import compare_reports, prepare_semantic_bundle
from backend.services.model_approval import approved_height_checkpoint, validate_approval


def report(task, model):
    base = {"version": 1, "task": task, "model_sha256": model * 64, "dataset_fingerprint": "c" * 64,
            "split": "test", "coverage": {"tiles": 10, "valid_pixels": 10000},
            "protocol": {"id": "cast-shadow-rgb-v1", "seed": 17, "severities": ["mild", "medium", "strong"]}}
    if task == "height":
        base["units"] = "m"
        score = {"mae": 2.0, "rmse": 3.0}
        base["metrics"] = {key: dict(score) for key in ("clean", "shadow", "shadow_region", "untouched_region")}
        base["metrics"]["consistency"] = {"mae": 0.3}
        base["by_severity"] = {severity: {"shadow_region": dict(score)} for severity in base["protocol"]["severities"]}
    else:
        base["protocol"]["taxonomy"] = "openearthmap9-to-gamus7-v1"
        base["protocol"]["confidence_threshold"] = 0.65
        base["protocol"]["inference"] = "RGB255-Lanczos4-longest1024-centerpad"
        score = {"miou": 0.5, "classes": {
            name: {"iou": 0.5, "boundary_f1": 0.6, "target_pixels": 1000} for name in ("building", "road")}}
        base["metrics"] = {key: copy.deepcopy(score) for key in ("clean", "shadow", "shadow_region", "untouched_region")}
        base["metrics"]["consistency"] = {"class_flip_rate": 0.2}
        base["by_severity"] = {severity: {"shadow_region": copy.deepcopy(score)} for severity in base["protocol"]["severities"]}
    return base


def improved(task):
    baseline, candidate = report(task, "a"), report(task, "b")
    if task == "height":
        candidate["metrics"]["shadow_region"]["mae"] = 1.8
    else:
        candidate["metrics"]["shadow_region"]["miou"] = 0.6
        for name in ("building", "road"):
            candidate["metrics"]["shadow_region"]["classes"][name]["iou"] = 0.6
    return baseline, candidate


class ModelGateTests(unittest.TestCase):
    def test_supervised_improvement_without_clean_regression_passes_both_tasks(self):
        for task in ("height", "semantic"):
            self.assertTrue(compare_reports(*improved(task))["approved"])

    def test_clean_regression_or_one_bad_severity_blocks_promotion(self):
        for task in ("height", "semantic"):
            baseline, candidate = improved(task)
            candidate["metrics"]["clean"]["mae" if task == "height" else "miou"] = 2.1 if task == "height" else 0.4
            self.assertFalse(compare_reports(baseline, candidate)["approved"])
            baseline, candidate = improved(task)
            if task == "height":
                candidate["by_severity"]["strong"]["shadow_region"]["mae"] = 3
            else:
                candidate["by_severity"]["strong"]["shadow_region"]["classes"]["road"]["iou"] = 0.1
            self.assertFalse(compare_reports(baseline, candidate)["approved"])

    def test_constant_prediction_consistency_cannot_replace_accuracy(self):
        baseline, candidate = improved("semantic")
        candidate["metrics"]["consistency"]["class_flip_rate"] = 0
        candidate["metrics"]["clean"]["miou"] = 0
        candidate["metrics"]["clean"]["classes"]["building"]["iou"] = 0
        self.assertFalse(compare_reports(baseline, candidate)["approved"])

    def test_mismatched_dataset_protocol_training_split_or_missing_metrics_fail_closed(self):
        for mutation in (
            lambda value: value.update(dataset_fingerprint="d" * 64),
            lambda value: value["protocol"].update(seed=18),
            lambda value: value.update(split="train"),
            lambda value: value["metrics"]["shadow_region"]["classes"].pop("building"),
            lambda value: value["metrics"]["clean"].update(miou=float("nan")),
        ):
            baseline, candidate = improved("semantic")
            mutation(candidate)
            self.assertFalse(compare_reports(baseline, candidate)["approved"])
        baseline, candidate = improved("height")
        candidate["evaluation"] = {"tta": True}
        self.assertFalse(compare_reports(baseline, candidate)["approved"])
        baseline, candidate = improved("height")
        candidate["units"] = "centimetres"
        self.assertFalse(compare_reports(baseline, candidate)["approved"])

    def test_approval_is_bound_to_task_weights_dataset_and_report_hashes(self):
        decision = compare_reports(*improved("semantic"))
        decision.update(baseline_report_sha256="d" * 64, candidate_report_sha256="e" * 64)
        validate_approval(decision, "semantic", "b" * 64)
        for task, model in (("height", "b" * 64), ("semantic", "f" * 64)):
            with self.assertRaises(ValueError):
                validate_approval(decision, task, model)
        decision["approved"] = False
        with self.assertRaises(ValueError):
            validate_approval(decision, "semantic", "b" * 64)

    def test_height_approval_rejects_checkpoint_bytes_changed_after_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.pt"
            path.write_bytes(b"fixture checkpoint bytes; never loaded")
            approval = compare_reports(*improved("height"))
            approval.update(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            baseline_report_sha256="d" * 64, candidate_report_sha256="e" * 64)
            path.with_suffix(".pt.approval.json").write_text(json.dumps(approval))
            approved_height_checkpoint(path)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                approved_height_checkpoint(path)

    def test_semantic_bundle_is_separate_and_runtime_requires_its_matching_gate(self):
        from backend.services import semantic_model
        root = Path(__file__).resolve().parents[1]
        weights = root / "checkpoints/semantic/openearthmap-unet.safetensors"
        baseline_config = root / "checkpoints/semantic/semantic_config.json"
        if not weights.exists():
            self.skipTest("Local baseline weights absent; no downloads performed")
        checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
        approval = compare_reports(*improved("semantic"))
        approval.update(model_sha256=checksum, baseline_report_sha256="d" * 64, candidate_report_sha256="e" * 64)
        before = baseline_config.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "approved-candidate"
            prepare_semantic_bundle(weights, output, baseline_config, approval)
            source = types.SimpleNamespace(height_path=Path(directory) / "source" / "height.tif", revision="c" * 24,
                                           width=32, height=32)
            with patch.object(semantic_model, "PROJECT_ROOT", Path(directory)), \
                    patch.dict(os.environ, {"DEPTHWIZARD_SEMANTIC_MODEL_DIR": str(output)}):
                plan = semantic_model.plan_for(source)
                self.assertEqual(plan.metadata["model"]["id"], "depthwizard/gamus-shadow-unet")
                self.assertTrue(plan.metadata["approval"]["approved"])
                metadata = json.loads((output / "semantic_config.json").read_text())
                metadata["approval"]["model_sha256"] = "f" * 64
                (output / "semantic_config.json").write_text(json.dumps(metadata))
                with self.assertRaisesRegex(HTTPException, "evaluation gate"):
                    semantic_model.plan_for(source)
            with self.assertRaises(ValueError):
                prepare_semantic_bundle(weights, output, baseline_config, approval)
        self.assertEqual(baseline_config.read_bytes(), before)
        self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(), checksum)


if __name__ == "__main__":
    unittest.main()
