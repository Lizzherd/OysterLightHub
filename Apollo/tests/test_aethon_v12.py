"""Public Aethon 1.2 checks. No ATR files, PyTorch or device needed."""

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aethon
import aethon_v12 as release


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(release.ASSET.read_text("utf8"))
        cls.base_params = aethon._decode(json.loads(aethon._ASSET.read_text("utf8")))
        cls.report = json.loads((ROOT / "training" / "aethon_v12-validation.json").read_text("utf8"))

    def setUp(self):
        env = patch.dict(os.environ, {"OYSTER_AETHON_VERSION": ""})
        env.start()
        self.addCleanup(env.stop)
        self.body, self.gear = np.random.default_rng(349).normal(size=(2, 18, 13, 21)).astype(np.float32)

    def frozen(self):
        return aethon._apply(self.body, self.gear, self.base_params)

    def test_default_and_version_override(self):
        self.assertEqual(aethon.active_version(), release.VERSION)
        fresh = aethon.fuse(self.body, self.gear)
        self.assertFalse(np.allclose(fresh, self.frozen()))
        for option in ("1.0.0", "aethon-1.0.0"):
            with (
                patch.dict(os.environ, {"OYSTER_AETHON_VERSION": option}),
                patch.object(release, "load", side_effect=AssertionError("Must skip residual")),
            ):
                self.assertEqual(aethon.active_version(), aethon.VERSION)
                np.testing.assert_array_equal(aethon.fuse(self.body, self.gear), self.frozen())
        self.assertEqual(aethon.active_version(), release.VERSION)

    def test_two_head_equation_over_noncontiguous_strips(self):
        rng = np.random.default_rng(351)
        body, gear = (
            rng.normal(0, 0.25, size=(18, 238, 160)).astype(np.float32)[:, :, ::-1] for _ in range(2)
        )
        untouched = body.copy(), gear.copy()
        original = aethon._apply(body, gear, self.base_params).reshape(15, -1).T
        x = np.vstack([body, gear]).reshape(36, -1).T
        logits = original.copy()
        for params in self.raw["heads"]:
            center, sd, w1, b1, w2, b2 = [
                np.asarray(params[k], np.float32) for k in ("mean", "std", "w1", "b1", "w2", "b2")
            ]
            h = ((x - center) / sd) @ w1 + b1
            h /= 1 + np.exp(-np.clip(h, -85, 85))
            logits += (h @ w2 + b2) * np.float32(0.5)
        logits *= np.float32(self.raw["scale"])
        result = aethon.fuse(body, gear)
        self.assertEqual(result.shape, (15, 238, 160))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result.reshape(15, -1).T, logits, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(body, untouched[0])
        np.testing.assert_array_equal(gear, untouched[1])

    def test_missing_or_changed_residual_falls_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            with patch.object(release, "ASSET", path):
                for contents in (None, b"{}", release.ASSET.name.encode(), b"x" * 1_000_001):
                    if contents:
                        path.write_bytes(contents)
                    self.assertEqual(aethon.active_version(), aethon.VERSION)
                    np.testing.assert_array_equal(aethon.fuse(self.body, self.gear), self.frozen())
        self.assertEqual(aethon.active_version(), release.VERSION)

    def test_changed_compatible_baseline_disables_residual(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "prior.json"
            raw = json.loads(aethon._ASSET.read_text("utf8"))
            raw["logit_scale"] *= 0.5
            tmp.write_text(json.dumps(raw), "utf8")
            with patch.object(aethon, "_ASSET", tmp):
                self.assertEqual(aethon.active_version(), aethon.VERSION)
                np.testing.assert_array_equal(aethon.fuse(self.body, self.gear), self.frozen() * 0.5)
            with patch.object(aethon, "_ASSET", tmp.with_suffix(".missing")):
                self.assertIsNone(aethon.active_version())
                self.assertIsNone(aethon.fuse(self.body, self.gear))

    def test_numeric_error_recovers_to_base_then_default(self):
        with patch.object(release, "project", side_effect=FloatingPointError("numeric")):
            np.testing.assert_array_equal(aethon.fuse(self.body, self.gear), self.frozen())
            self.assertEqual(aethon.active_version(), aethon.VERSION)
        self.assertIsNotNone(aethon.fuse(self.body, self.gear))
        self.assertEqual(aethon.active_version(), release.VERSION)

    def test_decoder_rejects_incompatible_weights_and_invalid_shapes(self):
        for damage in (
            lambda d: d.update(reference="unknown"),
            lambda d: d.update(labels=d["labels"][::-1]),
            lambda d: d.update(version="1.3.0"),
            lambda d: d.update(scale=0),
            lambda d: d["heads"][0]["w2"].pop(),
            lambda d: d["heads"][0]["std"].__setitem__(0, -1),
            lambda d: d["heads"][1]["b2"].__setitem__(0, float("nan")),
            lambda d: d["heads"].reverse(),
        ):
            params = copy.deepcopy(self.raw)
            damage(params)
            with self.assertRaises(ValueError):
                release._decode(params, aethon.INPUTS, aethon.LABELS, aethon.MAPPING)
        for invalid in (self.body.astype(int), self.body[:, :-1], self.body[:0], self.body * np.nan):
            self.assertIsNone(aethon.fuse(invalid, self.gear))

    def test_locked_release_and_diagnostics_match(self):
        r = self.report
        self.assertEqual(sha(release.ASSET), release.RELEASE)
        self.assertEqual(sha(aethon._ASSET), release.REFERENCE)
        self.assertEqual(release.PROTOCOL, sha(ROOT / "training" / "aethon_v12-plan.json"))
        self.assertEqual(r["development"]["selectionDigest"], r["audit"]["selectionDigest"])
        self.assertEqual(r["audit"]["candidate"], release.RELEASE)
        self.assertEqual(r["deployment"]["candidate"], release.RELEASE)
        for split in ("development", "audit"):
            parity = r["deployment"]["checked"][split]
            self.assertEqual(parity["pixels"], 417 * 128 * 176)
            self.assertEqual(parity["changedWinners"], 0)
            self.assertLess(parity["maxLogitDifference"], 1e-4)
        self.assertEqual(r["audit"]["reference"], release.REFERENCE)
        self.assertTrue(r["audit"]["check"]["passed"])
        self.assertTrue(all(r["audit"]["check"]["checks"].values()))
        self.assertGreater(r["audit"]["check"]["bootstrap95"][0], 0.0)
        self.assertEqual(
            r["data"]["selected"], {"fit": 7178, "calibration": 378, "development": 417, "audit": 417}
        )
        self.assertEqual(r["development"]["candidateCount"], 9)
        self.assertEqual(r["audit"]["metrics"]["dense"]["pixels"], 417 * 128 * 176)
        self.assertEqual(r["audit"]["metrics"]["uniform"]["pixels"], 417 * 2048)
        diag = r["audit"]["diagnostic"]
        for k, t in (("baseline", "baseline"), ("candidate", "metrics")):
            for i, (precision, recall) in enumerate(
                zip(diag[k]["precisionByPrediction"], diag[k]["recallByGroundTruth"], strict=True)
            ):
                self.assertAlmostEqual(
                    1 / (1 / precision + 1 / recall - 1), r["audit"][t]["dense"]["classIoU"][i]
                )
        self.assertLess(
            diag["candidate"]["recallByGroundTruth"][3], diag["baseline"]["recallByGroundTruth"][3]
        )
        self.assertNotIn("pixel_values", json.dumps(r))


if __name__ == "__main__":
    unittest.main()
