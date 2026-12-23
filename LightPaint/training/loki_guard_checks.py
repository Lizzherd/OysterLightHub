"""Offline checks of grouped fitting, binary changes, tails and study integrity."""

import unittest
from copy import deepcopy

import numpy as np
from loki_fresh_data import read
from loki_guard_collect import EXPECTED, level, shifted
from loki_guard_fit import (
    FIT,
    LOCK,
    choose,
    config,
    decide,
    folds,
    forecast,
    signals,
    supervision,
)
from loki_guard_report import SUMMARY, counts, gates, impact, tails, weighted_percentile


class FoldChecks(unittest.TestCase):
    def test_exclusions(self):
        self.assertEqual(config()["training"], list(FIT))
        d = {"building": np.repeat(FIT, 3), "camera": np.arange(15)}
        grouped = list(folds(d))
        self.assertEqual(len(grouped), 5)
        self.assertTrue((sum(i.astype(int) for _, i in grouped) == 1).all())
        d["camera"][-1] = 0
        with self.assertRaises(ValueError):
            list(folds(d))
        for b in ("main", "kingston", "elm"):
            with self.assertRaises(ValueError):
                shifted(None, b, {})

    def test_mixture_is_stable_and_bounded(self):
        values = [level("camera", str(i), "patch") for i in range(500)]
        self.assertTrue(500 <= min(values) <= max(values) <= 3000)
        self.assertGreater(len(set(values)), 400)
        self.assertEqual(values[2], level("camera", "2", "patch"))

    def test_excludes_ground_truth_and_material_from_features(self):
        rgb = {
            "whole": np.array([[1.0, 2.0, 3.0]]),
            "selected": np.array([[1.0, 4.0, 7.0]]),
            "signals": np.zeros((1, 12)),
        }
        old = np.array([[0.0, 1.0, 2.0]])
        new = old + 2
        before = signals(rgb, old, new)
        self.assertEqual(before.shape, (1, len(config()["features"])))
        after = signals(
            {**rgb, "clean": [8.0, 7.0], "level": [0], "label": ["glass"], "building": ["other"]},
            old,
            new,
        )
        np.testing.assert_array_equal(before, after)

    def test_emphasize_clean_harm_in_fit_only(self):
        y = supervision(np.array([-50.0, -50.0, 1.0, 10.0]), np.array([True, False, False, False]))
        np.testing.assert_array_equal(y[:, 0], [-40, -20, 1, 10])
        np.testing.assert_array_equal(y[:, 1], [0, 0, 0, 1])
        np.testing.assert_array_equal(y[:, 3], [1, 1, 0, 0])


class PolicyChecks(unittest.TestCase):
    def test_no_intermediate_toning(self):
        leaf = {"feature": 0, "cut": 0, "left": [-1.0], "right": [2.0]}
        model = {"trees": [leaf] * 48, "output": 1}
        x = np.array([[0.0], [1.0], [2.0]])
        d = {
            "whole": np.array([[1, 2, 3]] * 3),
            "selected": np.array([[0, 7, 150]] * 3),
            "eligible": np.array([True, True, False]),
        }
        expected = np.array([[1, 2, 3], [0, 7, 150], [1, 2, 3]])
        np.testing.assert_array_equal(decide(d, x, model), expected)
        with self.assertRaises(ValueError):
            forecast({"trees": [leaf], "output": 1}, x)

    def test_severe_risk_and_benefit_test(self):
        q = np.array(
            [
                [0.01, 0.40, 0.30, 0.04],
                [0.01, 0.40, 0.39, 0.04],
                [2, 0.50, 0.30, 0.075],
                [0, 0.60, 0.10, 0.01],
            ]
        )
        np.testing.assert_array_equal(choose(q, np.ones(4, bool)), [True, False, False, False])
        with self.assertRaises(ValueError):
            choose(np.array([[np.nan]]), np.array([True]))


class TailChecks(unittest.TestCase):
    def test_changed_only_and_extreme_case_are_preserved(self):
        x = np.array([0.0, 0.0, 4.0, 80.0])
        w = np.array([0.95, 0.04, 0.008, 0.002])
        report = tails(x, w, x > 0)
        self.assertAlmostEqual(report["mean"], 0.192)
        self.assertAlmostEqual(report["meanWhenChanged"], 19.2)
        self.assertEqual(report["max"], 80)
        self.assertEqual(report["atLeast"], {"4": 2, "8": 1, "16": 1, "32": 1})
        self.assertEqual(weighted_percentile(x, w, 0.99), 0)
        self.assertEqual(counts(np.array([7.99, 8.0]))["8"], 1)
        self.assertIsNone(tails(x, w, np.zeros(4, bool))["meanWhenChanged"])

    def test_benefit_and_harm_use_raw_effects(self):
        n = 4
        d = {"building": np.array(["b"] * n), "camera": np.arange(n), "record": np.arange(n)}
        a = np.zeros((n, 5))
        b = a.copy()
        a[:, 0] = [0, 3, 7, 2]
        b[:, 0] = [92, 0, 0, 2]
        table = {"whole": (np.zeros(n, bool), a), "method": (np.array([True, True, True, False]), b)}
        row = impact(d, table, np.arange(n))["method"]
        self.assertEqual(row["betterBy1_5"], 2)
        self.assertEqual(row["worseBy1_5"], 1)
        self.assertEqual(row["equal"], 1)
        self.assertEqual(row["largestHarm"], 46)


class Packaged(unittest.TestCase):
    def test_registration(self):
        plan = config()
        s = read(SUMMARY)
        self.assertEqual(s["protocol"], LOCK)
        self.assertEqual(s["weightFile"], EXPECTED)
        self.assertEqual(s["screen"], gates(s, plan))
        self.assertEqual(sum(s["trainingRowsByFold"]), 4 * s["original"]["population"]["cases"])
        for k in plan["panels"]:
            panel = s[k]
            self.assertEqual(
                sum(v["cases"] for v in panel["byMixture"].values()), panel["mixed"]["cases"]
            )
            self.assertEqual(panel["clean"]["cases"], panel["population"]["targets"])
            self.assertEqual(
                panel["clean"]["cases"] + panel["mixed"]["cases"], panel["population"]["cases"]
            )
            for name in plan["versions"]:
                effect = panel["mixedImpact"][name]
                self.assertEqual(
                    effect["better"] + effect["equal"] + effect["worse"], panel["mixed"]["cases"]
                )
                tail = panel["cleanRisk"][name]["either"]["atLeast"]
                self.assertEqual(list(tail.values()), sorted(tail.values(), reverse=True))

    def test_one_extreme_loss_does_not_hide_behind_mean(self):
        p = config()
        modified = deepcopy(read(SUMMARY))
        v = p["versions"][-1]
        modified["original"]["cleanRisk"][v]["either"]["max"] = 80.0
        self.assertIn("clean maximum exceeds 24", gates(modified, p)[v]["original"])


if __name__ == "__main__":
    unittest.main()
