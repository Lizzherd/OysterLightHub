"""Offline tests for the projected-mask summary. No Apollo models needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_fresh_data import read
from loki_projected_capture import LOCK, PLAN, config, purity
from loki_projected_report import (
    SUMMARY,
    checks,
    grouped,
    np,
    paired_modes,
    sensitivity,
)


def mask(pixels=210, known=180, share=0.8, value=40):
    return {
        "purity": {
            "pixels": pixels,
            "known": known,
            "share": share,
            "eligible": known >= 120 and known >= 0.5 * pixels,
        },
        "prediction": np.asarray([3, 5, 7, value], float),
        "x": [0] * 7 + [value],
    }


def item():
    return {
        "building": "x",
        "camera": "y",
        "key": "plastic",
        "kind": "surface",
        "median": 40,
        "full": mask(),
        "eroded": mask(value=32),
        "dilated": mask(value=42),
        "matching": mask(130, 120, 0.9, 43),
    }


class Projection(unittest.TestCase):
    def setUp(self):
        self.plan = config()

    def test_changed_prior_not_accepted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            config(path)
            (path / PLAN.name).write_bytes(b"{}")
            with self.assertRaises(ValueError):
                config(path)

    def test_equal_buildings_before_totals(self):
        rows = [
            {"building": b, "camera": c, "v": n}
            for b, c, n in (("b", "a", 2), ("b", "a", 4), ("b", "b", 5), ("c", "x", 8))
        ]
        aggregate = grouped(rows, ["v"], self.plan)
        self.assertEqual(aggregate["v"], 6)
        self.assertEqual(aggregate["cameras"], 3)
        self.assertEqual(aggregate["buildings"], 2)
        self.assertTrue(aggregate["sparse"])

    def test_unknown_pixels_excluded_only_from_purity_denominator(self):
        labels = np.array([0] * 120 + [2] * 75 + [3] * 45)
        result = purity(labels, 2, 240, self.plan)
        self.assertTrue(result["eligible"])
        self.assertAlmostEqual(result["share"], 0.625)
        self.assertFalse(purity(labels, 2, 241, self.plan)["eligible"])
        self.assertFalse(purity(labels[:-1], 2, 120, self.plan)["eligible"])
        self.assertIsNone(purity(np.zeros(120), 2, 120, self.plan)["share"])

    def test_same_regions_only_for_matching_comparison(self):
        a, b = item(), item()
        b["matching"] = mask(110, 99, 0.7, 50)
        b["full"] = mask(250, 200, 0.2, 40)
        report = checks([a, b], self.plan)
        self.assertEqual(report["all"]["evaluable"]["regions"], 2)
        self.assertTrue(report["all"]["concern"])
        self.assertEqual(report["all"]["evaluable"]["atLeast50Pct"], 50)
        self.assertEqual(report["all"]["pairedMatching"]["regions"], 1)
        self.assertEqual(report["all"]["pairedMatching"]["changePoints"], 10)
        self.assertEqual(report["scene"]["observed"], 0)

    def test_shift_on_same_camera(self):
        a = item()
        del a["matching"]["prediction"]
        s = sensitivity([a], self.plan)
        self.assertEqual(s["eroded"]["maskAbove8Pct"], 100)
        self.assertEqual(s["eroded"]["maskShift"], 8)
        self.assertEqual(s["dilated"]["priorShift"], 0)
        self.assertEqual(s["matching"]["omitted"], 1)

    def test_unrelated_regions_not_paired_by_name(self):
        a, b = item(), item()
        b["full"] = mask(value=65)
        data = [
            {
                "header": {"camera": "y", "building": "x"},
                "result": {"quick": {"regions": [a]}, "detailed": {"regions": [b]}, "overlap": {}},
            }
        ]
        s = paired_modes(data, self.plan)
        self.assertEqual(s["commonLabelPairs"], 1)
        self.assertEqual(s["overlap"]["regions"], 0)
        data[0]["result"]["overlap"] = {"plastic": 0.82}
        paired = paired_modes(data, self.plan)
        self.assertEqual(paired["enoughPixels"]["maskShift"], 25)
        self.assertEqual(paired["enoughPixels"]["iou"], 0.82)

    def test_empty_branches_and_missing_materials(self):
        report = checks([], self.plan)
        self.assertFalse(report["all"]["concern"])
        self.assertTrue(report["all"]["evaluable"]["sparse"])
        self.assertEqual(report["all"]["evaluable"]["cameras"], 0)


class Packaged(unittest.TestCase):
    def test_aggregate_counts(self):
        plan = config()
        report = read(SUMMARY)
        self.assertEqual(report["protocol"], LOCK)
        self.assertEqual(report["model"], plan["model"])
        self.assertEqual(report["providers"]["material"], ["CUDA"])
        self.assertLessEqual(report["peakTorchReservedMiB"], 1000)
        self.assertEqual(report["frames"], 64)
        self.assertEqual(report["paired"]["perFrame"]["frames"], 64)
        for key in ("quick", "detailed"):
            mode = report[key]
            total = mode["consistency"]["all"]
            self.assertEqual(total["observed"], mode["conditional"])
            self.assertEqual(
                total["observed"],
                total["evaluable"]["regions"] + total["tooSmall"] + total["limitedLabels"],
            )
            self.assertEqual(mode["conditional"], sum(r["observed"] for r in mode["byMaterial"].values()))
            for shape in mode["sensitivity"].values():
                self.assertEqual(shape["regions"] + shape["omitted"], mode["conditional"])


if __name__ == "__main__":
    unittest.main()
