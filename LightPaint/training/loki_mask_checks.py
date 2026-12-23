"""Source-light mask checks. Synthetic pixels and published numbers only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_mask_fit import (
    SCALE_RESULT,
    SUMMARY,
    compare,
    correction,
    design,
    interval,
    match_controls,
    scale_config,
    screen,
)
from loki_mask_measure import LOCK, PLAN, config, cv, graph, invariance, local, np, read


class MaskContracts(unittest.TestCase):
    def setUp(self):
        self.plan = config()

    def test_changed_private_plan_rejected(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            config(base)
            f = base / PLAN.name
            f.write_bytes(f.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Different"):
                config(base)

    def test_grid_does_not_wrap_rows_or_connect_diagonals(self):
        pixels = np.array([1, 2, 3, 6, 8])
        a, b = graph(pixels, 3, 3)
        self.assertEqual(set(zip(a, b, strict=True)), {(0, 1), (2, 3)})

    def test_reject_duplicate_or_bad_pixels(self):
        for pos in ([1, 1], [1, 0], [0, 4], [-1, 0], [0.5, 1.5], []):
            with self.assertRaises(ValueError):
                graph(np.asarray(pos), 2, 2)

    def test_mask_survives_padding_holes_and_background_replacement(self):
        self.assertTrue(invariance(self.plan))

    def test_uniform_surface(self):
        image = np.full((8, 6, 3), 128, np.uint8)
        selected = np.arange(48)
        gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        p, z = local(image, gray, selected, graph(selected, 6, 8))
        np.testing.assert_array_equal(p, [128] * 3)
        self.assertEqual(len(z), 36)
        np.testing.assert_array_equal(z[:5], [128] * 5)
        np.testing.assert_array_equal(z[5:19], np.zeros(14))
        self.assertEqual(z[19], 1)
        np.testing.assert_array_equal(z[20:31], np.zeros(11))
        self.assertEqual(z[31], 1)
        np.testing.assert_array_equal(z[32:], np.zeros(4))

    def test_inner_gradient_counts_never_sample_holes(self):
        gray = np.array([[5, 15, 255], [0, 55, 0]], np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        pos = np.array([0, 1, 4])
        _, z = local(rgb, gray, pos, graph(pos, 3, 2))
        self.assertEqual(z[26], 25)
        self.assertEqual(z[30], 0.5)
        self.assertEqual(z[31], 0.5)
        self.assertEqual(z[32], 0.5)
        self.assertEqual(z[33], 40)
        self.assertEqual(z[34], 10)

    def test_isolated_pixel_no_edges(self):
        gray = np.array([[99]], np.uint8)
        pos = np.array([0])
        _, z = local(np.repeat(gray[:, :, None], 3, axis=2), gray, pos, graph(pos, 1, 1))
        np.testing.assert_array_equal(z[26:], np.zeros(10))

    def test_reference_and_mask_model_shape(self):
        x = np.ones((3, 88))
        x[:, 27:-19] = np.nan
        tree = np.full((3, 3), 10)
        net = np.full((3, 3), 16)
        mask = np.zeros((3, 36))
        base = design(x, tree, net, None, self.plan)
        extra = design(x, tree, net, mask, self.plan)
        self.assertEqual(base.shape, (3, 52))
        self.assertEqual(extra.shape, (3, 88))
        np.testing.assert_array_equal(base, extra[:, :52])
        with self.assertRaises(ValueError):
            design(x, tree, net, mask[:, :35], self.plan)

    def test_before_sort_crossings_are_counted(self):
        ref = np.ones((2, 5, 3))
        ref[:, 2] = [[10, 15, 20], [230, 240, 250]]
        candidate, record = correction(ref, np.array([[40, 0, -50], [10, 11, 12]]), self.plan)
        self.assertEqual(record["clippedRows"], 1)
        self.assertEqual(record["crossedRows"], 1)
        np.testing.assert_array_equal(candidate[:, 2], [[8, 15, 22], [240, 251, 255]])
        self.assertTrue((candidate[:, [0, 1, 3, 4]] == 1).all())

    def test_packaged_gates_and_controls(self):
        report = read(SUMMARY)
        sp = scale_config()
        self.assertEqual(report["protocol"], LOCK)
        self.assertEqual(report["regressors"], 48)
        self.assertEqual(report["measurements"]["columns"], 36)
        self.assertEqual(report["measurements"]["observations"], 58237)
        self.assertLess(max(report["maxPortableError"]), 1e-5)
        reference = read(SCALE_RESULT)
        for key in ("all", "ordinaryPlastic", "byCoverage", "byMaterial"):
            match_controls(report[key], reference[key])
        self.assertEqual(report["gainOverMatchedPct"]["all"], compare(report["all"]))
        self.assertEqual(
            report["gainOverMatchedPct"]["maeGainCI95Pct"], interval(report["byBuilding"], sp)
        )
        for i in (3, 4):
            self.assertEqual(
                report["screens"][self.plan["versions"][i]], screen(report, i, self.plan, sp)
            )


if __name__ == "__main__":
    unittest.main()
