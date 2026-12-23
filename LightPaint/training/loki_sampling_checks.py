"""Offline contract tests for mixture selection, fitting, grouping and review."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from loki_fresh_data import read
from loki_sampling_collect import (
    LOCK,
    allowed,
    config,
    mode,
    neighbors,
    select,
    support,
)
from loki_sampling_fit import balanced, optimal, sample
from loki_sampling_report import FIT_SHA, SUMMARY, fingerprint, metrics, screen


class Sources(unittest.TestCase):
    def test_rejects_other_buildings_before_file_access(self):
        p = config()
        with TemporaryDirectory() as d:
            path = Path(d)
            for name in ("main", "elm", "other"):
                with self.assertRaises(ValueError):
                    allowed(path, name, p, [])
                with self.assertRaises(ValueError):
                    select(name, {}, p)
            with self.assertRaises(ValueError):
                mode(path, "review")
            self.assertEqual(mode(path, "fit"), tuple(p["fit"]))

    def test_source_order_and_prior_camera_exclusion(self):
        p = config()
        keys = np.array([str(n).zfill(64) for n in range(11)] + [p["pilot"] + "a" * 48, str(9).zfill(64)])
        source = np.array([2] * 12 + [1])
        chosen = select(p["fit"][0], {"scene": keys, "view": source}, p)
        self.assertEqual(len(chosen), 3)
        self.assertEqual(chosen[str(9).zfill(64)][0], 1)
        self.assertEqual(chosen[str(9).zfill(64)][1].tolist(), [12])

    def test_distinct_class_nearby_stable_raster_order(self):
        p = {**config(), "minArea": 6, "maxArea": 6, "maxDistance": 3}
        a = {
            ("metal", 1): np.arange(6),
            ("metal", 2): np.arange(6, 12),
            ("wood", 1): np.arange(12, 15),
            ("plastic", 1): np.arange(15, 18),
        }
        pairs = list(neighbors(a, 6, 3, p))
        self.assertEqual(len(pairs), 2)
        for k, _, near in pairs:
            self.assertEqual(k[0], "metal")
            self.assertEqual(near.tolist(), [15, 16, 17])

    def test_majority_minimum_and_unsupported_class(self):
        p = config()
        n = 238
        raw = np.full((n, 3), 18, np.uint8)
        s = np.arange(n)
        gray = np.arange(n, dtype=np.uint8)
        mat = np.zeros(n, np.uint8)
        confidence = np.ones(n)

        def calc(count, label=2):
            mat[:] = 0
            mat[:count] = 2
            return support(raw, gray, mat, confidence, s, label, p)

        self.assertFalse(calc(119)["eligible"])
        self.assertFalse(calc(238, -1)["eligible"])
        self.assertTrue(calc(120)["eligible"])
        self.assertEqual(calc(97)["whole"], calc(97)["selected"])
        self.assertNotEqual(calc(120)["whole"], calc(120)["selected"])
        p["minSupport"] = 2
        self.assertFalse(calc(119)["eligible"])


class Fitting(unittest.TestCase):
    def test_clipped_weighted_median(self):
        delta = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        target = np.array([[0.3, 0.3, 0.3], [0.8, 0.3, 0.8]])
        a, _ = optimal(delta, target, np.array([0.6, 0.4]))
        self.assertEqual(a, 0.3)
        b, _ = optimal(delta, target, np.array([0.1, 0.9]))
        self.assertEqual(b, 0.8)
        self.assertEqual(optimal(delta, -target, np.ones(2))[0], 0)
        self.assertEqual(optimal(delta, target * 4, np.ones(2))[0], 1)
        self.assertEqual(optimal(delta * 0, target, np.ones(2))[0], 0)

    def test_balance_all_four_levels(self):
        d = {
            "building": np.array(["a", "a", "a", "a", "b"]),
            "camera": np.array([1, 1, 1, 2, 3]),
            "record": np.array([1, 1, 2, 3, 4]),
        }
        np.testing.assert_allclose(balanced(d, np.arange(5)), [0.0625, 0.0625, 0.125, 0.25, 0.5])
        np.testing.assert_allclose(balanced(d, np.array([0, 1, 3])), [0.25, 0.25, 0.5])

    def test_tree_monotonicity_and_fallback(self):
        d = {
            "whole": np.array([[12, 15, 27]] * 3, dtype=float),
            "selected": np.array([[3, 33, 35]] * 3, dtype=float),
            "eligible": np.array([True, True, False]),
            "signals": np.array([[1.0], [2.0], [3.0]]),
        }
        ans = sample(d, [0, 1.0, 0.0, 1.0])
        self.assertEqual(ans.tolist(), [[12, 15, 27], [3, 33, 35], [12, 15, 27]])
        self.assertTrue((np.diff(sample(d, 0.3)) >= 0).all())
        with self.assertRaises(ValueError):
            sample(d, 1.2)

    def test_distinguish_drift_from_accuracy(self):
        reference = np.array([[0.0, 2.0, 4.0]])
        predicted = np.array([[1.0, 3.0, 5.0]])
        light = np.array([3.0])
        s = metrics(predicted, reference, predicted, reference, light)
        self.assertEqual(s.shape, (1, 5))
        np.testing.assert_allclose(s[0, [0, 1, 2, 4]], [1, 1, 0, 1])


class Screen(unittest.TestCase):
    def test_aggregate_success_does_not_override_clean_error(self):
        p = config()
        proposal = {
            "sourceMAE": 5.0,
            "predictionDrift": 1.0,
            "lightingMAE": 3.0,
            "quantileLoss": 1.0,
            "coverage": 0.55,
        }
        group = {
            "sparse": False,
            "byVersion": {
                "whole": {**proposal, "sourceMAE": 10.0, "predictionDrift": 4.0},
                "1.20.0": proposal,
                "1.21.0": proposal,
            },
        }
        d = {
            "all": group,
            "levels": {"0": deepcopy(group)},
            "byMaterial": {"plastic": group, "metal": {"sparse": True}},
        }
        d["levels"]["0"]["byVersion"]["1.20.0"] = {**proposal, "lightingMAE": 4.0}
        s = screen(d, p)
        self.assertTrue(s["1.20.0"]["concerns"])
        self.assertEqual(s["1.21.0"]["concerns"], [])
        self.assertEqual(s["1.21.0"]["unresolved"], ["metal"])
        self.assertFalse(s["1.21.0"]["clearedForDeployment"])


class Packaged(unittest.TestCase):
    def test_registration_preserved(self):
        p = config()
        s = read(SUMMARY)
        self.assertEqual(s["protocol"], LOCK)
        self.assertEqual(s["lighting"], p["lightingSha256"])
        self.assertEqual(s["sampling"], FIT_SHA)
        self.assertEqual(fingerprint(s["parameters"]), FIT_SHA)
        self.assertEqual(s["screen"], screen(s["review"], p))
        for phase in ("fit", "review"):
            group = s[phase]
            population = group["population"]
            full = group["all"]
            self.assertEqual(full["cases"], population["targets"] * 3)
            self.assertEqual(full["cases"], sum(v["cases"] for v in group["byMaterial"].values()))
            self.assertEqual(full["cases"], sum(v["cases"] for v in group["levels"].values()))
            self.assertEqual(full["activeCases"] + full["unchangedFallbackCases"], full["cases"])
            self.assertEqual(group["levels"]["0"]["byVersion"]["whole"]["sourceMAE"], 0)
            self.assertEqual(group["levels"]["0"]["byVersion"]["whole"]["predictionDrift"], 0)
            self.assertEqual(group["byMaterial"]["sponge"]["activeCases"], 0)
            self.assertEqual(group["byMaterial"]["linoleum"]["activeCases"], 0)


if __name__ == "__main__":
    unittest.main()
