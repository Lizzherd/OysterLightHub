"""Offline gradient, provenance and invariance tests for Loki overview corrections."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_anchor import (
    LOCK,
    PLAN,
    SCALE_RESULT,
    SUMMARY,
    config,
    inputs,
    match_controls,
    names,
    np,
    objective,
    read,
    scale_config,
    screen,
    shift,
)


def data():
    x = np.zeros((6, len(names("context"))))
    x[:, :9] = [5, 40, 80, 130, 190, 210, 45, 104, 194]
    x[:, -1] = 1
    return x


class AnchorContracts(unittest.TestCase):
    def test_altered_plan_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            config(path)
            f = path / PLAN.name
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Different"):
                config(path)

    def test_no_geometry_or_local_image_as_predictors(self):
        x = data()
        plan = config()
        first = inputs(x, plan)
        x[:, 27:-19] = np.nan
        np.testing.assert_array_equal(inputs(x, plan), first)
        x[:, 19] += 6
        self.assertFalse(np.array_equal(inputs(x, plan), first))

    def test_invalid_observation(self):
        for col, value in [(0, 189), (8, 500), (6, 200), (-2, 1), (3, np.nan)]:
            x = data()
            x[:, col] = value
            with self.assertRaises(ValueError):
                inputs(x, config())

    def test_analytic_derivative_matches_double_sided_differences(self):
        g = np.random.default_rng(908)
        z = g.normal(size=(14, 8))
        beta = g.normal(size=8)
        ids = np.repeat([0, 1, 2], [4, 5, 5])
        residual = g.normal(size=(len(ids), 3))
        median = g.normal(size=len(ids))
        weights = g.uniform(size=len(ids))
        weights /= weights.sum()
        plan = config()
        for strength in plan["stability"]:
            args = (z, residual, median, weights, ids, np.bincount(ids), strength, plan)
            approx = []
            for e in np.eye(len(beta)) * 1e-5:
                approx.append((objective(beta + e, *args)[0] - objective(beta - e, *args)[0]) / 2e-5)
            np.testing.assert_allclose(objective(beta, *args)[1], approx, rtol=1e-6, atol=1e-9)

    def test_equal_repeat_medians_have_no_extra_cost(self):
        beta = np.zeros(2)
        args = (
            np.ones((5, 2)),
            np.ones((5, 3)),
            np.full(5, 27.0),
            np.full(5, 0.2),
            np.zeros(5, int),
            np.array([5]),
        )
        a = objective(beta, *args, 0, config())
        b = objective(beta, *args, 0.2, config())
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_shift_is_bounded(self):
        x = data()
        plan = config()
        m = inputs(x, plan).shape[1]
        for sign in (-1, 1):
            model = {
                "center": np.zeros(m),
                "scale": np.ones(m),
                "clip": 4,
                "coef": [0.0] * m + [20 * sign],
            }
            result, count = shift(x, model, plan)
            self.assertEqual(count, len(x))
            np.testing.assert_array_equal(result, np.full(len(x), 8 * sign))

    def test_same_reference_comparisons(self):
        current = read(SUMMARY)
        old = read(SCALE_RESULT)
        self.assertEqual(current["protocol"], LOCK)
        self.assertEqual(current["versions"], config()["versions"])
        for key in ["all", "ordinaryPlastic", "byCoverage", "byMaterial"]:
            match_controls(current[key], old[key])
        self.assertEqual(current["coefficients"], 65)
        self.assertEqual(len(current["iterations"]), 8)
        self.assertTrue(all(len(pair) == 2 for pair in current["iterations"]))
        for row in current["framing"]:
            self.assertEqual(row["exactPreservation"], [True, True])
            self.assertEqual(row["meanPreserved"], [0, 0])
        for i in [3, 4]:
            self.assertEqual(
                current["screens"][current["versions"][i]], screen(current, i, config(), scale_config())
            )


if __name__ == "__main__":
    unittest.main()
