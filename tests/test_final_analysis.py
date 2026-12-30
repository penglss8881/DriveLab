"""Tests for the final-paper extension analysis (final_analysis.py)."""
from __future__ import annotations

import csv
import math
import unittest
from pathlib import Path

from engine import generate_dataset, infer, train_model
from final_analysis import (
    LABELS,
    confusion,
    hybrid_variant,
    metrics,
    mcnemar,
    softmax_T,
    fit_temperature,
)

ROOT = Path(__file__).resolve().parent.parent


class FinalAnalysisTests(unittest.TestCase):
    def test_hybrid_variant_matches_engine_at_defaults(self):
        training = generate_dataset(300, 12345, noise=0.1, missing=0.03, conflict=0.04)
        model = train_model(training)
        scenes = generate_dataset(40, 54321, noise=0.15, missing=0.03, conflict=0.05)
        for scene, _label in scenes:
            ref = infer(scene, model)["methods"]["hybrid"]
            got = hybrid_variant(scene, model)
            self.assertEqual(ref["label"], got["label"])
            for k in LABELS:
                self.assertAlmostEqual(ref["probabilities"][k], got["probabilities"][k], places=9)

    def test_temperature_scaling_normalises_and_fit_is_positive(self):
        probs = {"safe": 0.1, "caution": 0.2, "danger": 0.7}
        for T in (0.5, 1.0, 2.0, 5.0):
            q = softmax_T(probs, T)
            self.assertAlmostEqual(sum(q.values()), 1.0, places=12)
            self.assertTrue(all(v >= 0 for v in q.values()))
        q1 = softmax_T(probs, 1.0)
        for k in LABELS:
            self.assertAlmostEqual(q1[k], probs[k], places=9)
        training = generate_dataset(120, 777, noise=0.1, missing=0.03, conflict=0.04)
        model = train_model(training)
        val = generate_dataset(80, 888, noise=0.15, missing=0.03, conflict=0.05)
        val_probs = [infer(s, model)["methods"]["hybrid"]["probabilities"] for s, _ in val]
        truth = [y for _, y in val]
        T = fit_temperature(val_probs, truth)
        self.assertGreater(T, 0.0)
        self.assertLess(T, 13.0)

    def test_metrics_and_mcnemar(self):
        truth = ["safe"] * 10 + ["caution"] * 10 + ["danger"] * 10
        pred = list(truth)
        self.assertAlmostEqual(metrics(truth, pred)["accuracy"], 1.0)
        self.assertEqual(mcnemar(truth, pred, pred)["p"], 1.0)
        # one error in danger -> caution: danger miss = 1/10
        bad = list(truth)
        bad[25] = "caution"
        m = metrics(truth, bad)
        self.assertAlmostEqual(m["dangerous_miss_rate"], 0.1)
        res = mcnemar(truth, bad, pred)
        self.assertEqual((res["b01"], res["b10"]), (1, 0))
        cm = confusion(truth, bad)
        self.assertEqual(cm[2][1], 1)

    def test_final_outputs_match_published_summary(self):
        final = ROOT / "results" / "final"
        if not (final / "main_ci.csv").exists():
            self.skipTest("final analysis outputs not generated")
        with open(ROOT / "results" / "summary.csv", encoding="utf-8-sig") as f:
            summary = {r["algorithm"]: r for r in csv.DictReader(f)}
        with open(final / "main_ci.csv", encoding="utf-8-sig") as f:
            rows = {r["algorithm"]: r for r in csv.DictReader(f)}
        for alg in ("rule", "bayes_learned", "ds_discounted", "hybrid"):
            self.assertAlmostEqual(float(rows[alg]["accuracy"]), float(summary[alg]["accuracy"]), places=6)
        self.assertGreater(float(rows["hybrid"]["dangerous_miss_rate"]), 0.0)


if __name__ == "__main__":
    unittest.main()
