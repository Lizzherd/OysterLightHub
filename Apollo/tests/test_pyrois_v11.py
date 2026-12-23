"""Pyrois 1.1 offline tests. No model downloads, face photos or GPU access."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "training"))
import pyrois as py
import pyrois_evaluate as metrics
import pyrois_v11_data as inputs
import pyrois_v11_report as report


class Stress(unittest.TestCase):
    def test_primary_and_render_labelling_agree(self):
        np.testing.assert_array_equal(metrics.SYN[inputs.RMAP], metrics.REAL)
        self.assertEqual(int(metrics.SYN[18]), 0)

    def test_polygon_is_opaque_and_annotated(self):
        frames = np.zeros((128, 113, 3), np.uint8)
        seen = set()
        for n in range(27):
            item = {"det": [57, 50, 67, 52, 0.9], "key": str(n)}
            used = inputs.intervention(item) % 3
            seen.add(used)
            a, masked = inputs.cover(frames, item)
            b, other = inputs.cover(frames + 255, item)
            self.assertGreater(masked.sum(), 100)
            np.testing.assert_array_equal(masked, other)
            np.testing.assert_array_equal(masked, a.any(2))
            np.testing.assert_array_equal(a[masked], b[other])
            np.testing.assert_array_equal(b[~other], np.full_like(b[~other], 255))
        self.assertEqual(seen, {0, 1, 2})

    def test_illumination_cue_matches_direction(self):
        gray = np.full((52, 108, 3), 122, np.uint8)
        seen = set()
        for n in range(40):
            item = {"det": [54, 30, 30, 34, 0.9], "key": str(n)}
            mode = inputs.intervention(item) % 4
            seen.add(mode)
            a = inputs.directional(gray, item)
            self.assertEqual(a.shape, gray.shape)
            hot = a[0, -1 if mode & 1 else 0]
            dark = a[0, 0 if mode & 1 else -1]
            self.assertGreater(hot.mean(), dark.mean())
            self.assertEqual(bool(hot[0] > hot[2]), bool(mode & 2))
        self.assertEqual(seen, {0, 1, 2, 3})

    def test_selection_priority(self):
        def scores(a, b, c):
            return {
                "detected": 305,
                "delta": {
                    key: {
                        "meanIoU": gain,
                        "meanBoundaryF1": 0.01,
                        "parts": {"upperLip": 0.01},
                        "skinIoU": 0.0,
                    }
                    for key, gain in zip("abc", [a, b, c], strict=True)
                },
            }

        given = {
            "fit": {"candidates": [{"name": n} for n in "abc"]},
            "dev": scores(0.06, 0.02, 0.015),
            "renderdev": scores(-0.01, 0.012, 0.019),
        }
        self.assertEqual(report.choose(given), ("c", True))
        given["renderdev"]["delta"]["c"]["parts"]["upperLip"] = -0.02
        self.assertEqual(report.choose(given), ("b", True))
        given["dev"]["detected"] = 280
        self.assertEqual(report.choose(given), ("c", False))


class FrozenCheck(unittest.TestCase):
    def test_only_frozen_version_loads(self):
        self.assertIsNone(py.load())
        self.assertIsNotNone(py.load(experiment=inputs.VERSION))
        self.assertIsNone(py.load(experiment="1.1.0"))
        self.assertIsNone(py.load(experiment="latest"))

    def test_metrics_and_backend(self):
        result = json.loads((HERE / "training" / "pyrois_v11_validation.json").read_text("utf-8"))
        report.inspect_public(result)
        self.assertEqual(result["test"]["provider"], "CUDA")
        self.assertFalse(result["realFacewearEvidence"])
        self.assertFalse(result["runtimeDefault"])
        result["test"]["confirmedSha256"] = "changed"
        with self.assertRaises(ValueError):
            report.inspect_public(result)


if __name__ == "__main__":
    unittest.main()
