"""Recorded benchmark API behavior without model execution or catalogue writes."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from backend.api import routes


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        patched = patch.object(routes, "BENCHMARK_ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.evaluation_root = self.root / "evaluation"
        self.evaluation_root.mkdir()
        patched = patch.object(routes, "HEIGHT_EVALUATION_ROOT", self.evaluation_root)
        patched.start()
        self.addCleanup(patched.stop)

    def report(self, name, **values):
        data = {"split": "test", "overall": {"rmse": 4, "mae": 2, "tiles": 30, "pixels": 1000}, **values}
        (self.root / name).write_text(json.dumps(data))

    def test_different_reference_selections_are_not_ranked_as_one_best_model(self):
        self.report("a-report.json", dataset_fingerprint="a" * 64)
        self.report("z-report.json", dataset_fingerprint="b" * 64,
                    overall={"rmse": 1, "mae": 0.5, "tiles": 1, "pixels": 10})
        data = routes.get_benchmarks()
        self.assertNotIn("best_run", data["summary_metrics"])
        self.assertEqual([run["id"] for run in data["runs"]], ["a-report", "z-report"])
        self.assertIn("not ranked", data["note"])

    def test_missing_values_are_unavailable_not_fabricated_zero_accuracy(self):
        self.report("partial.json", overall={"tiles": 2})
        run = routes.get_benchmarks()["runs"][0]
        for key in ("mae_m", "rmse_m", "pearson_r", "within_1m", "within_3m"):
            self.assertIsNone(run[key])

    def test_identity_city_and_gold_class_strata_are_preserved(self):
        self.report("current.json", run="current-model", checkpoint_sha256="c" * 64,
                    model_config_sha256="d" * 64, dataset_fingerprint="e" * 64,
                    per_city={"DC": {"rmse": 5, "mae": 3}},
                    per_class={"building": {"rmse": 6, "mae": 4}})
        run = routes.get_benchmarks()["runs"][0]
        self.assertEqual(run["checkpoint_sha256"], "c" * 64)
        self.assertEqual([row["landscape_type"] for row in run["stratified_results"]],
                         ["All valid reference pixels", "DC", "Gold building pixels"])
        self.assertEqual(run["stratified_results"][-1]["rmse_m"], 6)

    def test_invalid_reports_fail_explicitly(self):
        for values in ({"overall": {"rmse": -1}}, {"overall": {"mae": float("nan")}},
                       {"overall": {"delta3m": 1.5}}, {"checkpoint_sha256": "not-a-checksum"}):
            with self.subTest(values=values):
                self.report("invalid.json", **values)
                with self.assertRaises(HTTPException) as caught:
                    routes.get_benchmarks()
                self.assertEqual(caught.exception.status_code, 503)

    def test_empty_reports_have_no_summary(self):
        data = routes.get_benchmarks()
        self.assertEqual(data["runs"], [])
        self.assertIsNone(data["summary_metrics"])

    def current_summary(self):
        path = Path(__file__).resolve().parents[1] / "training/evaluation/chmv2-in3-gamus30.json"
        return json.loads(path.read_text())

    def test_current_content_bound_summary_reaches_the_api_with_gold_strata(self):
        summary = self.current_summary()
        (self.evaluation_root / "current.json").write_text(json.dumps(summary))
        run = routes.get_benchmarks()["runs"][0]
        self.assertEqual(run["run"], "CHMv2-in3")
        self.assertEqual(run["tiles"], 30)
        self.assertAlmostEqual(run["rmse_m"], summary["overall"]["rmse_m"], places=6)
        self.assertAlmostEqual(run["within_3m"], summary["overall"]["within_3m"], places=6)
        rows = {row["landscape_type"]: row for row in run["stratified_results"]}
        self.assertAlmostEqual(rows["Gold building pixels"]["rmse_m"],
                               summary["per_class"]["building"]["rmse_m"], places=6)
        self.assertAlmostEqual(rows["DC"]["rmse_m"], summary["per_city"]["DC"]["overall"]["rmse_m"], places=6)
        self.assertEqual(run["content_sha256"], summary["content_sha256"])
        self.assertFalse(run["promotable"])

    def test_tampered_or_incomplete_current_summaries_fail_instead_of_showing_metrics(self):
        for rehash in (False, True):
            summary = self.current_summary()
            summary["coverage"]["completed_tiles"] = 29
            if rehash:
                summary["content_sha256"] = hashlib.sha256(json.dumps(
                    {key: value for key, value in summary.items() if key != "content_sha256"},
                    sort_keys=True, allow_nan=False).encode()).hexdigest()
            (self.evaluation_root / "current.json").write_text(json.dumps(summary))
            with self.assertRaises(HTTPException):
                routes.get_benchmarks()


if __name__ == "__main__":
    unittest.main()
