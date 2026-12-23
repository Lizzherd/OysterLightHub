"""Development-only tests. These checks do not load photographs or training weights."""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_occ_cv as study


class MethodTests(unittest.TestCase):
    def test_partition_follows_people_and_not_frame_order(self):
        ids = np.r_[np.arange(15), np.tile(np.arange(12), 2)]
        y = np.r_[np.ones(15), np.zeros(24)]
        tags = study.groups(y, ids)
        np.testing.assert_array_equal(tags[::-1], study.groups(y[::-1], ids[::-1]))
        self.assertEqual(len(set(tags)), 5)
        for k in range(5):
            keep = tags == k
            self.assertEqual(len(set(ids[keep])), 3)
            self.assertFalse(set(ids[keep]) & set(ids[~keep]))
            self.assertIn(len(set(ids[keep & (y == 0)])), (2, 3))
        ids[0] = 1
        with self.assertRaises(ValueError):
            study.groups(y, ids)

    def test_dual_matches_direct_weighted_ridge(self):
        fields = np.random.default_rng(1196).normal(size=(24, 9))
        ids = np.arange(len(fields)) % 5
        y = np.arange(len(fields)) % 2
        w = study.hand.masses(y, ids)
        for lam, (trained, err) in zip(
            study.model.REG, study.regress(fields, y, ids, study.model.REG), strict=True
        ):
            direct = np.linalg.solve(
                fields.T @ (w[:, None] * fields) + lam * np.eye(fields.shape[1]),
                fields.T @ (w * (2 * y - 1)),
            )
            np.testing.assert_allclose(direct, trained, atol=1e-11, rtol=1e-11)
            self.assertLess(err, 1e-8)

    def test_global_average_cannot_hide_bad_group_in_primary(self):
        # One spurious alert among twenty negatives is 5% overall but
        # exceeds the per-fold ceiling in a fold of five negatives.
        neg = np.r_[np.zeros(19), 1.0]
        pos = np.full(20, 1.0)
        y = np.repeat([0, 1], 20)
        people = np.tile(np.arange(20), 2)
        tag = people % 4
        control = np.zeros(12)
        tuned = study.calibrate(np.r_[neg, pos], y, people, tag, control, control)
        self.assertEqual(tuned["pooled"]["utility"], 1)
        self.assertEqual(tuned["conservative"]["utility"], 0)
        self.assertGreater(tuned["conservative"]["cutoff"], 1)
        with self.assertRaises(ValueError):
            study.calibrate(np.r_[neg, pos] * np.nan, y, people, tag, control, control)

    def test_reject_inconsistent_person_assignment(self):
        with self.assertRaises(ValueError):
            study.outer(None, np.array([0, 1]), np.array([1, 1]), np.array([0, 1]), None, None)


class EvidenceTests(unittest.TestCase):
    def test_explicitly_research_only(self):
        result = study.core.read(HERE / "pyrois_occ_cv_validation.json")
        self.assertTrue(result["developmentOnly"])
        self.assertFalse(result["enabled"])
        self.assertEqual(result["source"], study.design())
        self.assertEqual(result["version"], study.VERSION)
        self.assertLess(result["maximumRelativeResidual"], 1e-8)
        self.assertEqual(result["privateCandidate"]["scheme"], "conservative")
        self.assertFalse(result["privateCandidate"]["evaluatedOnFreshData"])
        counts = result["development"]
        self.assertEqual(counts["frames"], 849)
        self.assertEqual(counts["participants"], 15)
        self.assertEqual(counts["negativeParticipants"], 12)
        self.assertEqual(counts["negative"], 82)
        self.assertEqual(set(result["outer"]), set(study.SCHEDULE))
        for group in result["outer"].values():
            self.assertEqual(sum(group["choices"].values()), 5)
            self.assertIn(group["foldsWithinRateBounds"], range(6))
            self.assertEqual(group["checks"], study.hand.gates(group["results"]))
            for name, m in group["results"].items():
                self.assertEqual(m["frames"], counts[name])
                self.assertAlmostEqual(m["frameRate"], m["alerts"] / m["frames"])


if __name__ == "__main__":
    unittest.main()
