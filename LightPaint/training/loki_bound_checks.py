"""Regression checks on donor localization, full rejection and held-out totals."""

import unittest

import numpy as np
from loki_bound_collect import LOCK, compact, config, intended, third
from loki_bound_report import SUMMARY, approval, avoided, checks
from loki_fresh_data import read
from loki_guard_collect import EXPECTED


class Geometry(unittest.TestCase):
    def test_excludes_other_buildings(self):
        for name in ("kingston", "elm", "main", "new"):
            with self.assertRaises(ValueError):
                third(None, name, {})

    def test_local_hole_and_tie_break(self):
        near = np.array([55, 56, 54, 75, 66, 45, 44])
        self.assertEqual(compact(near, 10, 4).tolist(), [55, 45, 54, 56])
        with self.assertRaises(ValueError):
            compact(near, 10, 8)

    def test_localized_percentages(self):
        v = [intended("sample", "plastic", i) for i in range(250)]
        self.assertTrue(min(v) >= 1500 and max(v) <= 3000)
        self.assertGreater(len(set(v)), 150)
        self.assertEqual(v[11], intended("sample", "plastic", 11))


class Rejection(unittest.TestCase):
    def test_observable_movement(self):
        whole = np.zeros((4, 3))
        q = np.tile([0.0, 24.0, 50.0], (4, 1))
        both = np.array([[0.0, 0.0, 72.0], [0.0, 0.0, 72.3], [0.0, 0.0, 0.0], [24.0, 24.0, 24.0]])
        estimate = np.array([[0.0, 48.0, 50.0], [0.0, 25.0, 50.0], [0.0, 48.1, 50.0], [0.0, 48.0, 50.0]])
        self.assertEqual(approval(whole, both, q, estimate).tolist(), [True, False, False, True])
        both[0, 2] = np.nan
        with self.assertRaises(ValueError):
            approval(whole, both, q, estimate)

    def test_changes_are_only_rejected(self):
        prior = np.array([True, True, True, False])
        retained = np.array([False, False, True, False])
        q = np.array([[1.0, 2.0, 3.0], [6.0, 8.0, 10.0], [5.0, 6.0, 7.0], [3.0, 0.0, 0.0]])
        old = (prior, q[::-1])
        baseline = (np.zeros(4, bool), q)
        ids = np.arange(4)
        actual = avoided(old, (retained, q), baseline, ids)
        self.assertEqual(actual["rejected"], 2)
        self.assertEqual(actual["costLightingBenefit"], 2)
        with self.assertRaises(ValueError):
            avoided((retained, q), old, baseline, ids)


class Summary(unittest.TestCase):
    def test_fingerprint_and_bounds(self):
        plan = config()
        record = read(SUMMARY)
        self.assertEqual(record["protocol"], LOCK)
        self.assertEqual(record["weightFile"], EXPECTED)
        self.assertEqual(record["screen"], checks(record, plan))
        data = record["compact"]
        self.assertEqual(
            data["population"]["sourceFrames"] + data["population"]["missingThirdSource"], 267
        )
        for i, new in enumerate(plan["versions"][-2:]):
            prior = plan["versions"][2 + i]
            self.assertLessEqual(data["cleanRisk"][new]["either"]["max"], 24.0)
            for key in ("clean", "mixed"):
                s = data[key]
                self.assertEqual(s["cases"], data["population"]["targets"])
                old = s["byVersion"][prior]
                now = s["byVersion"][new]
                lost = data["rejections"][new][key]
                self.assertEqual(lost["rejected"], old["changedCases"] - now["changedCases"])
                self.assertGreaterEqual(lost["rejected"], lost["costBeneficial"] + lost["preventedHarm"])


if __name__ == "__main__":
    unittest.main()
