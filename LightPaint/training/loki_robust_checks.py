"""Offline contracts for scale-support experiments. Needs no dataset or GPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_fresh_data import read
from loki_robust_fit import (
    LABELS,
    LOCK,
    PLAN,
    SUMMARY,
    buildings,
    config,
    fit,
    fractions,
    gates,
    metrics,
    np,
    patches,
    robust_choice,
    scale,
)


def fixture():
    return {
        "scene": np.repeat(["A1", "A1", "A2", "B1"], 2),
        "building": np.repeat(["A", "A", "A", "B"], 2),
        "patch": np.repeat([0, 1, 0, 0], 2),
        "label": np.repeat(["plastic"], 8),
        "view": np.tile([0, 1], 4),
        "y": np.full((8, 5), 5.0),
        "geo": np.repeat([[0] * 6 + [k] for k in [1, 0.5, 10, 10]], 2, axis=0),
    }


class RobustTests(unittest.TestCase):
    def setUp(self):
        self.plan = config()
        self.d = fixture()

    def test_private_plan_cannot_differ(self):
        with TemporaryDirectory() as tmp:
            local = Path(tmp)
            config(local)
            path = local / PLAN.name
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                config(local)

    def test_scale_endpoints(self):
        self.assertEqual(scale(self.d["geo"], self.plan).tolist(), [1, 1, 0, 0, 2, 2, 2, 2])
        for bad in [0, -1, 101, np.nan, np.inf]:
            self.d["geo"][0, 6] = bad
            with self.assertRaises(ValueError):
                scale(self.d["geo"], self.plan)

    def test_duplicate_light(self):
        self.d["view"][0] = 1
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            patches(self.d, self.plan)

    def test_repeat_identity(self):
        for key, col in [("geo", 6), ("y", 2)]:
            d = fixture()
            d[key][1, col] += 1
            with self.assertRaisesRegex(ValueError, "Changed target"):
                patches(d, self.plan)

    def test_camera_cannot_cross_folds(self):
        self.d["building"][2] = "B"
        with self.assertRaisesRegex(ValueError, "crossed"):
            patches(self.d, self.plan)

    def test_repeated_lights_contribute_once_per_patch(self):
        p, ids = patches(self.d, self.plan)
        self.assertEqual(p["lights"].tolist(), [2] * 4)
        rows = np.array([[0], [4], [6], [16]], float)
        homes, count, n = buildings(p, rows, np.ones(4, bool))
        self.assertEqual(ids.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(homes.ravel().tolist(), [4, 16])
        self.assertEqual(count, 3)
        self.assertAlmostEqual(n, 8 / 3)

    def test_reference_repeat_variation(self):
        # P50 errors 2 and 2. P25 and P75 quantile losses average 1 each.
        bands = np.array([[1, 3, 9], [1, 7, 9]], float)
        out = metrics(np.array([5, 5]), bands, np.zeros(2, int))
        np.testing.assert_allclose(out, [[2, 1, 2, 1]])
        other = metrics(np.array([5, 5]), bands[[0, 0]], np.zeros(2, int))
        self.assertEqual(other[0, 2], 0)

    def test_ties_and_sparse_groups_retain_fixed_fraction(self):
        plan = self.plan
        risk = np.ones((4, len(plan["grid"])))
        self.assertEqual(robust_choice(risk, 20, plan), 0.65)
        risk[:, 1] = 0
        self.assertEqual(robust_choice(risk, 19, plan), 0.65)
        self.assertEqual(robust_choice(risk[:3], 20, plan), 0.65)
        self.assertEqual(robust_choice(risk, 20, plan), 0.75)

    def test_uncertainty_penalty(self):
        risk = np.full((4, len(self.plan["grid"])), 10.0)
        risk[:, 1] = [0, 11, 11, 11]
        risk[:, 2] = 9.0
        self.assertLess(risk[:, 1].mean(), risk[:, 2].mean())
        self.assertEqual(robust_choice(risk, 20, self.plan), 0.5)

    def test_multiple_patches_do_not_multiply_camera_support(self):
        self.d["geo"][:, 6] = 1
        pred = np.zeros((8, 5, 3))
        table = fit(self.d, pred, pred, self.plan)
        self.assertEqual(len(table), 1)
        support, weight = table["plastic", 1]
        self.assertAlmostEqual(support, ((8 / 3) / 97) ** 0.5)
        self.assertEqual(weight, 0.65)

    def test_no_matching_cell_and_fraction_endpoints(self):
        table = {("plastic", 0): (1.0, 1.0), ("plastic", 1): (0.5, 0.25)}
        raw = np.array([0, 0.25, 1, 0.5])
        labels = np.array(["plastic", "plastic", "plastic", "clearPlastic"])
        a, b = fractions(table, raw, labels, np.array([0, 1, 2, 0]), self.plan)
        np.testing.assert_allclose(a, [0, 0.45, 0.65, 0.65])
        np.testing.assert_allclose(b, [1, 0.45, 0.65, 0.65])
        with self.assertRaises(ValueError):
            fractions(table, raw + 1, labels, np.zeros(4), self.plan)

    def test_report_consistency(self):
        summary = read(SUMMARY)
        self.assertEqual(summary["versions"], self.plan["versions"])
        self.assertEqual(summary["protocol"], LOCK)
        self.assertEqual(set(summary["byMaterial"]), set(LABELS))
        self.assertEqual(len(summary["byBuilding"]), 8)
        for key in ("rows", "patches", "cameras"):
            self.assertEqual(summary["all"][key], sum(row[key] for row in summary["byBuilding"]))
        for key in ("rows", "patches"):
            cuts = ("under1", "1toUnder10", "atLeast10")
            self.assertEqual(
                summary["ordinaryPlastic"][key], sum(summary["byCoverage"][k][key] for k in cuts)
            )
        self.assertTrue(summary["byCoverage"]["atLeast10"]["sufficient"])
        self.assertFalse(summary["byCoverage"]["atLeast50"]["sufficient"])
        for i in (3, 4):
            screen = gates(summary, i, self.plan)
            self.assertEqual(summary["screens"][summary["versions"][i]], screen)
            self.assertFalse(screen["passed"])
            self.assertFalse(screen["checks"]["largeVs111"])
        self.assertTrue(all(summary["unchangedOthers"]) and all(summary["monotone"]))


if __name__ == "__main__":
    unittest.main()
