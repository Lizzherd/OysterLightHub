"""Checks on research-only Phlegon calibration. No photos or GPU required."""

import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Apollo.training import phlegon_bound as bounded
from Apollo.training import phlegon_region_check as report
from Apollo.training.phlegon_fresh_index import select


class ResearchTests(unittest.TestCase):
    def test_fresh_authors(self):
        rows = [
            {"id": n, "uid": n // 2, "shapes": [{"key": "wood"}]} for n in range(30)
        ]
        actual = select(rows, rows[:5], 10)
        self.assertEqual(len({r["uid"] for r in actual}), 10)
        self.assertTrue(all(r["uid"] > 2 and r["split"] == "fresh" for r in actual))
        self.assertEqual(actual, select(rows[::-1], rows[:5], 10))

    def test_suppress_only_small_negative_adjustments(self):
        self.assertEqual(bounded.correction(0.2, 0.32, 0.32, 0.6, 0.2), 0.32)
        self.assertEqual(bounded.correction(0.2, 0.2, 0.32, 0.6, 0.2), 0.2)
        self.assertGreater(bounded.correction(0.55, 0.50, 0.32, 0.6, 0.2), 0.5)
        self.assertEqual(bounded.correction(0.9, 0.12, 0.32, 0.6, 0.2), 0.58)
        self.assertGreater(bounded.cap(0.6, 0.26, 0.5), bounded.cap(0.9, 0.26, 0.5))

    def test_reject_invalid_scales(self):
        for val in (float("nan"), -0.01, 1.1, 0):
            with self.assertRaises(ValueError):
                bounded.correction(0.2, 0.15, 0.32, 0.3, val)
        with self.assertRaises(ValueError):
            bounded.cap(1.01, 0.3, 0.2)

    def test_cost_weights(self):
        rows = [{"truth": x} for x in (0.0, 0.5, 1.0)]
        original = deepcopy(rows)
        updated, weight = bounded.asymmetric(rows, [0.25, 0.5, 0.25], 1.5)
        self.assertEqual(rows, original)
        np.testing.assert_allclose(weight, [0.2, 0.5, 0.3])
        np.testing.assert_allclose([r["truth"] for r in updated], [0, 0.6, 1])
        for value in (0.7, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                bounded.asymmetric(rows, [1.0, 0.0, 0.0], value)

    def test_prediction_respects_missing_key(self):
        base = {
            "keys": ["wood"],
            "weights": {},
            "mode": "pooled",
            "maxChange": 0.3,
            "format": bounded.fit.FORMAT,
        }
        row = {"key": "paper", "confidence": 0.782, "kind": "scene", "share": 0.6}
        for version, args in [
            ("2.2", {"taper": 0.4}),
            ("2.3", {"scale": 0.1, "blend": 0.5}),
            ("2.4", {"positiveWeight": 1.5}),
        ]:
            model = dict(base=base, version=version + ".0-rc.1", cap=0.32, **args)
            self.assertEqual(bounded.predict([row], model)[0], row["confidence"])

    def test_reflected_near_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = np.arange(16 * 17).reshape(16, 17)
            paths = []
            for i, pixels in enumerate([a, a[:, ::-1]]):
                p = Path(tmp) / (str(i) + ".npz")
                np.savez(p, small=pixels, sha=str(i), edge=704)
                paths.append(p)
            matrix, sha = bounded.thumbnails(paths)
            self.assertEqual(len(sha), 2)
            self.assertAlmostEqual(float(matrix[0] @ matrix[3]), 1.0)

    def test_release(self):
        self.assertTrue(report.verify(report.read(report.REPORT)))

    def test_ineligible_weight_cannot_be_substituted(self):
        bundle = report.read(report.REPORT)
        bundle["v22"]["selected"] = "2.2.0-rc.2"
        with self.assertRaises(ValueError):
            report.verify(bundle)

    def test_tampered_result_rejected(self):
        bundle = report.read(report.REPORT)
        bundle["v21"]["audit"]["main"]["retained"] = 0.8
        with self.assertRaises(ValueError):
            report.verify(bundle)

    def test_no_content(self):
        bundle = report.read(report.REPORT)
        bundle["secret"] = "sensitive.jpg"
        with self.assertRaises(ValueError):
            report.verify(bundle)


if __name__ == "__main__":
    unittest.main()
