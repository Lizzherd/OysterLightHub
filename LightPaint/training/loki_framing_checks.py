"""Offline pixel and scene-reference tests using deterministic synthetic images."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_framing import (
    LOCK,
    PLAN,
    REPORT,
    changes,
    compare_views,
    config,
    features,
    frame_terms,
    neighborhood,
    np,
    observed,
    read,
    switch,
    window,
)


def synthetic():
    y, x = np.indices((250, 375))
    a = np.floor((x / 375 * 0.6 + y / 250 * 0.4) * 250).astype(np.uint8)
    return np.stack([a, np.flipud(a), np.fliplr(a)], axis=2)


def rect(left, top, w, h):
    y, x = np.indices((h, w))
    return ((y + top) * 375 + x + left).reshape(-1)


class FrameContracts(unittest.TestCase):
    def test_changed_plan_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config(folder)
            path = folder / PLAN.name
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Different"):
                config(folder)

    def test_complete_window_near_corners(self):
        for left, top in [(0, 0), (360, 0), (0, 240), (360, 240), (137, 109)]:
            pos = rect(left, top, 15, 10)
            for w, h in config()["crops"]:
                a, b, moved = window(pos, 375, 250, (w, h))
                y, x = np.divmod(moved, w)
                np.testing.assert_array_equal((y + b) * 375 + x + a, pos)
                self.assertGreaterEqual(min(a, b), 0)
                self.assertLessEqual(a + w, 375)
                self.assertLessEqual(b + h, 250)

    def test_exact_fit_and_oversize(self):
        pos = rect(3, 9, 96, 64)
        a, b, moved = window(pos, 375, 250, (96, 64))
        self.assertEqual((a, b), (3, 9))
        np.testing.assert_array_equal(moved, np.arange(96 * 64))
        self.assertIsNone(window(np.append(pos, pos[-1] + 1), 375, 250, (96, 64)))

    def test_invalid_indices(self):
        with self.assertRaisesRegex(ValueError, "positions"):
            window(np.array([-1, 3]), 375, 250, (96, 64))
        with self.assertRaisesRegex(ValueError, "crop"):
            window(rect(0, 0, 5, 5), 375, 250, (376, 64))

    def test_scene_swap_refreshes_contrast_terms(self):
        image = synthetic()
        source = observed(image, rect(56, 30, 24, 20), "plastic", frame_terms(image))
        q = frame_terms(image[:126, :189])
        self.assertNotEqual(q[2], source[0][2])
        _, p, key, geo, _ = source
        expected = features(q, p, key, geo, neighborhood(image, geo, p, q))
        np.testing.assert_array_equal(switch(source, q), expected)
        np.testing.assert_array_equal(switch(source, source[0]), features(*source))

    def test_full_and_local_pixels_unchanged(self):
        image = synthetic()
        pos = rect(212, 128, 17, 26)
        original = observed(image, pos, "plastic", frame_terms(image))
        for w, h in config()["crops"]:
            code, area, views = compare_views(image, pos, original, (w, h))
            self.assertEqual(code, 3)
            self.assertAlmostEqual(area, 100 * len(pos) / (w * h), places=4)
            np.testing.assert_array_equal(np.asarray(views)[:, 6:9], np.tile(original[1], (4, 1)))
            np.testing.assert_array_equal(np.asarray(views)[0], features(*original))

    def test_exposure_attrition(self):
        image = synthetic()
        pos = rect(130, 100, 20, 10)
        a, b, _ = window(pos, 375, 250, (96, 64))
        image[b : b + 64, a : a + 96] = 0
        full = observed(image, pos, "plastic", frame_terms(image))
        self.assertEqual(compare_views(image, pos, full, (96, 64)), (2, 0.0, None))

    def test_per_patch_decomposition(self):
        pred = np.zeros((1, 4, 3, 3))
        pred[0, :, 0] = np.asarray([0, 8, 0, 8])[:, None]
        pred[0, :, 1] = np.asarray([10, 18, 5, 12])[:, None]
        movement = changes(pred, 8)
        np.testing.assert_array_equal(movement[0, 0], [8, 8, 8, 100, 8, 0, 0, 8])
        np.testing.assert_array_equal(movement[0, 1], [2, 2, 2, 0, 7.5, 5.5, 5, 8])
        pred[0, 2, 0, 1] += 1
        with self.assertRaisesRegex(ValueError, "Control"):
            changes(pred, 8)

    def test_packaged_counts(self):
        summary = read(REPORT)
        plan = config()
        self.assertEqual(summary["protocol"], LOCK)
        self.assertEqual(summary["versions"], plan["versions"])
        self.assertEqual(summary["inputs"]["observations"], plan["rows"])
        self.assertEqual([s["window"] for s in summary["results"]], plan["crops"])
        for report in summary["results"]:
            self.assertEqual(
                report["tooLarge"] + report["refusedExposure"] + report["allValid"]["observations"],
                plan["rows"],
            )
            for group in ["shared", "allValid", "smallToLarge"]:
                item = report[group]
                self.assertFalse(item["sparse"])
                self.assertLessEqual(item["cameras"], item["patches"])
                self.assertLessEqual(item["patches"], item["observations"])
                self.assertEqual(item["cropWithOriginalScene"][0], 0)
                self.assertEqual(item["localContribution"][0], 0)
                self.assertEqual(item["sceneContribution"][0], item["absoluteShift"][0])
        left, right = summary["results"]
        for key in ["observations", "cameras", "patches", "buildings"]:
            self.assertEqual(left["shared"][key], right["shared"][key])


if __name__ == "__main__":
    unittest.main()
