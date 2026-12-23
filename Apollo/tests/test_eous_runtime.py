"""Synthetic checks for the opt-in Eous runtime. No GPU, model or photographs needed."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

APOLLO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APOLLO))
import eous


class Runtime(unittest.TestCase):
    def setUp(self):
        self.net = SimpleNamespace(adapters=True)
        self.rgb = np.zeros((192, 240, 3), np.uint8)
        self.a = np.ones(self.rgb.shape[:2], np.uint8)
        self.a[99, 6] = 12
        self.p = np.full(self.a.shape, 0.2, np.float32)
        self.base = (self.a, self.p)
        self.flags = patch.dict(os.environ, {"OYSTER_APOLLO_BASELINE": "0", "OYSTER_EOUS_ADAPTER": "1"})
        self.flags.start()
        self.addCleanup(self.flags.stop)

    def test_pinned_asset(self):
        meta = json.loads((APOLLO / "training/eous_validation.json").read_text("utf8"))
        payload = eous.load()
        self.assertTrue(meta["eligibleForReview"])
        self.assertEqual(meta["decision"]["candidateDigest"], eous.RELEASE)
        self.assertEqual(meta["decision"]["planDigest"], payload["planDigest"])
        self.assertEqual(meta["version"], eous.VERSION)
        self.assertEqual(payload["threshold"], 0.65)
        with patch.dict(eous.REGISTRY, {"ade2": {"sha256": "wrong"}}), self.assertRaises(ValueError):
            eous.load()

    def test_inapplicable_frames_are_not_rescaled(self):
        for h, w in [(192, 240), (240, 192), (192, 672), (550, 785), (771, 512)]:
            self.assertTrue(eous.supported(np.zeros((h, w, 3), np.uint8)))
        for h, w in [(190, 320), (192, 673), (551, 785), (550, 786), (1024, 1024)]:
            self.assertFalse(eous.supported(np.zeros((h, w, 3), np.uint8)))
        with patch.object(eous, "alternate") as run:
            for inp in [self.rgb.astype(np.float32), self.rgb[:160], self.rgb[:, :, 0]]:
                self.assertIs(eous.refine(self.net, inp, self.base), self.base)
                self.assertEqual(self.net.eous_report["reason"], "unsupported-input")
            self.assertIs(eous.refine(self.net, self.rgb, self.base, full_frame=False), self.base)
            self.assertEqual(self.net.eous_report["reason"], "tile")
            run.assert_not_called()

    def test_default_off_and_global_override(self):
        with patch.object(eous, "alternate") as run:
            for switch, override, active in [
                (None, "0", True),
                ("yes", "0", True),
                ("1", "1", True),
                ("1", "0", False),
            ]:
                if switch is None:
                    os.environ.pop("OYSTER_EOUS_ADAPTER")
                else:
                    os.environ["OYSTER_EOUS_ADAPTER"] = switch
                os.environ["OYSTER_APOLLO_BASELINE"] = override
                self.net.adapters = active
                self.assertIs(eous.refine(self.net, self.rgb, self.base), self.base)
                self.assertFalse(self.net.eous_report["enabled"])
            run.assert_not_called()

    def test_damaged_and_missing_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "asset.json"
            with patch.object(eous, "ASSET", path), patch.object(eous, "alternate") as run:
                for body in (None, b"{}", b"0" * 20000):
                    if body is not None:
                        path.write_bytes(body)
                    self.assertIs(eous.refine(self.net, self.rgb, self.base), self.base)
                    self.assertEqual(self.net.eous_report["reason"], "asset-unavailable")
                run.assert_not_called()

    def test_inference_failure_or_invalid_arrays(self):
        with patch.object(eous, "alternate", side_effect=RuntimeError("private name")) as run:
            wrong_base = self.a, self.p.astype(np.float64)
            self.assertIs(eous.refine(self.net, self.rgb, wrong_base), wrong_base)
            self.assertEqual(self.net.eous_report["reason"], "invalid-base")
            run.assert_not_called()
            self.assertIs(eous.refine(self.net, self.rgb, self.base), self.base)
            self.assertEqual(self.net.eous_report["reason"], "alternate-failed")
            self.assertNotIn("private name", str(self.net.eous_report))

    def test_class_selection_and_score_protection(self):
        b = np.full_like(self.a, 4)
        b[3, 4] = 12
        b[9, 10] = 1
        q = np.full_like(self.p, 0.97)
        f = np.full((192, 192), 4, np.uint8)
        orig_a, orig_p = self.a.copy(), self.p.copy()
        with patch.object(eous, "alternate", return_value=(b, q, f, f)):
            labels, p = eous.refine(self.net, self.rgb, self.base)
        self.assertTrue(self.net.eous_report["enabled"])
        changed = labels != self.a
        self.assertGreater(changed.sum(), 0)
        self.assertEqual(self.net.eous_report["changedPixels"], int(changed.sum()))
        np.testing.assert_array_equal(labels[changed], b[changed])
        np.testing.assert_array_equal(p[changed], q[changed])
        np.testing.assert_array_equal(p[~changed], self.p[~changed])
        np.testing.assert_array_equal(labels == 12, self.a == 12)
        np.testing.assert_array_equal(self.a, orig_a)
        np.testing.assert_array_equal(self.p, orig_p)
        self.assertFalse(changed[9, 10])

    def test_development_replay(self):
        replay = json.loads((APOLLO / "training/eous_runtime.json").read_text("utf8"))
        self.assertEqual(replay["sourceDigest"], eous.RELEASE)
        self.assertEqual(replay["integration"], "Models.scene")
        self.assertTrue(replay["tileIdentity"])
        self.assertEqual(
            {s["kind"] for s in replay["summary"]},
            {"landscape", "small", "portrait", "square", "panorama"},
        )
        for case in replay["summary"]:
            self.assertEqual(case["mismatchWithCuda"], 0)
            self.assertLess(case["maxScoreGap"], 1e-5)
            self.assertGreater(case["changedPixels"], 0)


if __name__ == "__main__":
    unittest.main()
