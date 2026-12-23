"""Offline checks for the repeated-source consistency experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_anchor import match_controls
from loki_steady import (
    LOCK,
    PLAN,
    PREVIOUS_RESULT,
    SUMMARY,
    config,
    correct,
    gains,
    np,
    previous_config,
    read,
    repeat_target,
    scale_config,
    screen,
)


class RepeatedContracts(unittest.TestCase):
    def test_changed_plan_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config(root)
            path = root / PLAN.name
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Different study"):
                config(root)

    def test_auxiliary_target_excludes_its_own_source(self):
        n = 3
        args = (np.repeat("camera", n), np.repeat("plastic", n), np.zeros(n, int), np.arange(n))
        y = repeat_target(*args, np.array([1.0, 5.0, 7.0]))
        np.testing.assert_array_equal(y, [5.0, -1.0, -4.0])
        changed = repeat_target(*args, np.array([31.0, 5.0, 7.0]))
        self.assertEqual(changed[0] - y[0], -30)

    def test_never_cross_camera_material_or_patch(self):
        scene = np.repeat(["A", "B", "A", "A"], 2)
        label = np.repeat(["plastic", "plastic", "glass", "plastic"], 2)
        patch = np.repeat([0, 0, 0, 1], 2)
        view = np.tile([0, 2], 4)
        median = np.array([10, 11, 20, 23, 41, 46, 93, 100], float)
        y = repeat_target(scene, label, patch, view, median)
        np.testing.assert_array_equal(y, [1, -1, 3, -3, 5, -5, 7, -7])
        order = [0, 4, 2, 5, 6, 1, 3, 7]
        revised = repeat_target(scene[order], label[order], patch[order], view[order], median[order])
        np.testing.assert_array_equal(revised, y[order])

    def test_duplicate_missing_or_invalid_train_lights(self):
        for view in ([0, 0], [1], [3, 5]):
            n = len(view)
            with self.assertRaises(ValueError):
                repeat_target(
                    np.repeat("camera", n),
                    np.repeat("glass", n),
                    np.zeros(n),
                    np.asarray(view),
                    np.ones(n),
                )

    def test_preserved_other_tasks_clipping_and_bounds(self):
        base = np.zeros((3, 5, 3))
        base[:, 2] = [[0, 1, 7], [50, 60, 70], [220, 254, 255]]
        updated, analysis = correct(base, np.array([-90, 6, 100]), config())
        self.assertEqual(analysis["clipped"], 2)
        self.assertEqual(analysis["crossed"], 0)
        np.testing.assert_array_equal(updated[:, 2], [[0, 0, 3], [51, 61, 71], [224, 255, 255]])
        np.testing.assert_array_equal(updated[:, [0, 1, 3, 4]], base[:, [0, 1, 3, 4]])
        self.assertEqual(base[0, 2, 1], 1)

    def test_locked_assessment(self):
        plan = config()
        report = read(SUMMARY)
        previous = read(PREVIOUS_RESULT)
        self.assertEqual(report["protocol"], LOCK)
        self.assertEqual(report["versions"], plan["versions"])
        self.assertTrue(report["matchedReferenceExact"])
        self.assertEqual(report["regressors"], 48)
        self.assertEqual(report["repeatRegressors"], 16)
        for key in ("all", "ordinaryPlastic", "byCoverage", "byMaterial"):
            match_controls(report[key], previous[key])
        for i in [3, 4]:
            self.assertEqual(gains(report, previous, i), report["vsUnadjustedPct"][i - 3])
            status = screen(report, i, plan, scale_config(), previous_config())
            self.assertEqual(report["screens"][plan["versions"][i]], status)
            self.assertTrue(status["passed"])
            self.assertEqual(len(status["checks"]), [32, 39][i - 3])


if __name__ == "__main__":
    unittest.main()
