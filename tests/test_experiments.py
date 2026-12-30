"""Checks focus on metric meaning, split integrity and reproducible exports."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from experiments import LABELS, METRICS, _run, _seed_plan, _write_csv, metrics


class MetricTests(unittest.TestCase):
    def test_known_confusion_and_class_sensitive_rates(self):
        # Rows: [1,0,1], [1,1,0], [0,1,1]. Each class precision/recall is 1/2.
        actual = ["safe", "safe", "caution", "caution", "danger", "danger"]
        predicted = ["safe", "danger", "safe", "caution", "caution", "danger"]
        result = metrics(actual, predicted)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 1], [1, 1, 0], [0, 1, 1]])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["macro_f1"], .5)
        self.assertEqual(result["dangerous_miss_rate"], .5)
        self.assertEqual(result["false_brake_rate"], .5)

    def test_absent_danger_is_undefined_not_zero(self):
        result = metrics(["safe"], ["safe"])
        self.assertIsNone(result["dangerous_miss_rate"])
        self.assertEqual(result["macro_f1"], 1 / 3)
        with self.assertRaises(ValueError):
            metrics([], [])
        with self.assertRaises(ValueError):
            metrics(["safe"], [])

    def test_split_seeds_are_disjoint(self):
        plan = _seed_plan(42)
        seeds = [row[split] for row in plan for split in ("train", "validation", "test")]
        self.assertEqual(len(set(seeds)), 9)

    def test_api_rejects_unbounded_or_nonfinite_inputs(self):
        for n, seed, noise in ((59, 1, .1), (3001, 1, .1), (100, -1, .1),
                               (100, 1, math.nan), (100, 1, 1.0), (True, 1, .1)):
            with self.assertRaises(ValueError):
                _run(n, seed, noise)


class ExperimentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = []
        cls.result, cls.model = _run(60, 12345, .15, cls.raw)

    def test_reported_metrics_reconstruct_from_per_sample_export(self):
        result = self.result
        for run in result["per_seed"]:
            for algorithm, reported in run["methods"].items():
                selected = [r for r in self.raw if r["test_seed"] == run["test_seed"]
                            and r["algorithm"] == algorithm and r["scenario"] == "noise_0.15"]
                recalculated = metrics([r["truth"] for r in selected], [r["prediction"] for r in selected])
                self.assertEqual(len(selected), 60)
                for key in METRICS:
                    self.assertEqual(recalculated[key], reported[key])
                self.assertEqual(recalculated["confusion_matrix"], reported["confusion_matrix"])

    def test_test_labels_remain_paired_across_all_corruptions(self):
        seen = {}
        for row in self.raw:
            key = (row["test_seed"], row["sample_id"])
            if key in seen:
                self.assertEqual(seen[key], row["truth"])
            seen[key] = row["truth"]
        self.assertEqual(len(seen), 180)

    def test_exported_model_uses_training_count_and_json_is_finite(self):
        self.assertEqual(self.model["sample_count"], self.result["meta"]["n_train"])
        json.dumps(self.result, allow_nan=False)
        self.assertEqual({r["split"] for r in self.result["sensitivity"]}, {"validation"})
        self.assertEqual({r["parameter"] for r in self.result["sensitivity"]},
                         {"declared_reliability", "laplace_alpha"})

    def test_rule_optimization_preserves_full_closure(self):
        self.assertEqual([r["clutter_rules"] for r in self.result["rule_optimization"]], [0, 50, 200, 500])
        for row in self.result["rule_optimization"]:
            self.assertTrue(row["equivalent"])
            self.assertGreater(row["agenda_latency_ms"], 0)
            self.assertGreater(row["naive_latency_ms"], 0)
            self.assertLess(row["agenda_rule_checks"], row["naive_rule_checks"])
            self.assertEqual(row["check_reduction"], 1 - row["agenda_fact_checks"] / row["naive_fact_checks"])
            self.assertEqual(row["check_reduction"], row["premise_check_reduction"])

    def test_csv_roundtrip_keeps_identifiers_and_decimals(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix="csv_check_") as directory:
            target = Path(directory) / "predictions.csv"
            _write_csv(target, self.raw[:20])
            with target.open(encoding="utf-8-sig", newline="") as stream:
                restored = list(csv.DictReader(stream))
            self.assertEqual(len(restored), 20)
            self.assertEqual(restored[0]["truth"], self.raw[0]["truth"])
            self.assertEqual(float(restored[0]["confidence"]), self.raw[0]["confidence"])


if __name__ == "__main__":
    unittest.main()
