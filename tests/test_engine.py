"""Meaningful invariants and boundary cases for the teaching inference engines."""
import math
import unittest

from engine import (normalize_scene, features, oracle, infer, rule_inference,
                    bayes_inference, ds_inference, train_model, generate_dataset)


class EngineTests(unittest.TestCase):
    def test_rule_optimization_preserves_fixed_point_with_clutter(self):
        for scene, expected in generate_dataset(120, 42):
            naive = rule_inference(scene, optimized=False, clutter=200)
            agenda = rule_inference(scene, optimized=True, clutter=200)
            self.assertEqual(naive["label"], expected)
            self.assertEqual(agenda["details"]["facts"], naive["details"]["facts"])
            self.assertEqual(set(agenda["details"]["rule_order"]), set(naive["details"]["rule_order"]))
            self.assertLess(agenda["details"]["rule_checks"], naive["details"]["rule_checks"])

    def test_multi_step_ground_horn_derivation(self):
        scene = {"speed": 40, "distance": 10, "lead_speed": 40, "signal": "red"}
        result = rule_inference(scene)
        self.assertTrue({"Assessed(ego)", "HardStop(ego)", "Danger(ego)"}.issubset(result["details"]["facts"]))
        self.assertEqual(result["action"], "brake")
        self.assertIn("R06", result["details"]["rule_order"])

    def test_ttc_and_stopping_physics_boundaries(self):
        self.assertIsNone(features({"speed": 60, "lead_speed": 60})["ttc"])
        self.assertIsNone(features({"speed": 40, "lead_speed": 60})["ttc"])
        self.assertAlmostEqual(features({"speed": 72, "lead_speed": 0, "distance": 40})["ttc"], 2)
        self.assertFalse(features({"speed": 72, "lead_speed": 0, "distance": 40})["imminent"])
        self.assertTrue(features({"speed": 72, "lead_speed": 0, "distance": 39.99})["imminent"])
        dry = features({"road": "dry"})["stopping_distance"]
        wet = features({"road": "wet"})["stopping_distance"]
        ice = features({"road": "ice"})["stopping_distance"]
        self.assertLess(dry, wet)
        self.assertLess(wet, ice)

    def test_ds_mass_conservation_and_total_ignorance(self):
        for scene, _ in generate_dataset(100, 21, noise=.5, missing=.4, conflict=.3):
            for optimized in (True, False):
                result = ds_inference(scene, optimized)
                self.assertAlmostEqual(sum(result["details"]["mass"].values()), 1)
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
                self.assertTrue(all(0 <= x <= 1 for x in result["details"]["mass"].values()))
        missing = ds_inference({"camera_risk": None, "radar_risk": None})
        self.assertEqual(missing["details"]["ignorance"], 1)
        for value in missing["probabilities"].values():
            self.assertAlmostEqual(value, 1 / 3)

    def test_ds_high_conflict_transfers_mass_to_ignorance(self):
        scene = {"camera_risk": 0, "radar_risk": 1, "reliability": 1, "visibility": "clear"}
        base, corrected = ds_inference(scene, False), ds_inference(scene, True)
        self.assertAlmostEqual(base["details"]["conflict"], .85 ** 2)
        self.assertEqual(corrected["details"]["combination"], "yager")
        self.assertGreater(corrected["details"]["ignorance"], base["details"]["ignorance"])

    def test_single_missing_source_is_vacuous_identity(self):
        result = ds_inference({"camera_risk": .2, "radar_risk": None, "reliability": .8})
        for key, value in result["details"]["sources"]["camera"].items():
            self.assertAlmostEqual(result["details"]["mass"][key], value)

    def test_bayes_matches_direct_posterior_and_cpt_normalization(self):
        model = train_model(generate_dataset(250, 19, noise=.1, missing=.1))
        for distribution in model["cpt"].values():
            for values in distribution.values():
                self.assertAlmostEqual(sum(values.values()), 1)
                self.assertTrue(all(value > 0 for value in values.values()))
        scene = {"camera_risk": None, "radar_risk": .9, "road": "ice"}
        raw = dict(model["priors"])
        for name, state in features(scene)["evidence"].items():
            if state is not None:
                for label in raw:
                    raw[label] *= model["cpt"][name][label][state]
        posterior = bayes_inference(scene, model)["probabilities"]
        for label in raw:
            self.assertAlmostEqual(posterior[label], raw[label] / sum(raw.values()))

    def test_hybrid_applies_only_declared_hard_constraints(self):
        hard = infer({"signal": "red", "distance": 5, "camera_risk": 0, "radar_risk": 0})["methods"]["hybrid"]
        self.assertEqual(hard["label"], "danger")
        self.assertTrue(hard["details"]["hard_constraint"])
        soft = infer({"speed": 90, "lead_speed": 0, "distance": 40, "camera_risk": 0, "radar_risk": 0})
        self.assertEqual(soft["methods"]["rules"]["label"], "danger")
        self.assertFalse(soft["methods"]["hybrid"]["details"]["hard_constraint"])
        self.assertLess(soft["methods"]["hybrid"]["probabilities"]["danger"], 1)

    def test_corruption_does_not_change_latent_labels(self):
        clean = generate_dataset(80, 44)
        noisy = generate_dataset(80, 44, noise=.6, missing=.7, conflict=.8)
        self.assertEqual([label for _, label in clean], [label for _, label in noisy])
        self.assertNotEqual([s for s, _ in clean], [s for s, _ in noisy])
        self.assertEqual(noisy, generate_dataset(80, 44, noise=.6, missing=.7, conflict=.8))
        self.assertTrue(all(oracle(scene) == label for scene, label in clean))

    def test_invalid_values_and_finite_results(self):
        for value in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                normalize_scene({"speed": value})
        with self.assertRaises(ValueError):
            normalize_scene({"road": "unknown"})
        with self.assertRaises(ValueError):
            train_model([])
        for scene, _ in generate_dataset(80, 512, noise=1, missing=.5, conflict=1):
            for result in infer(scene)["methods"].values():
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
                self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in result["probabilities"].values()))


if __name__ == "__main__":
    unittest.main()
