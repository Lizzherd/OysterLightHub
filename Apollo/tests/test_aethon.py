"""Run from the repository root with Python's standard unittest discovery."""
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

APOLLO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APOLLO))
import aethon
from training import train_aethon as train


class AethonTest(unittest.TestCase):
    def setUp(self):
        # Reproduce the frozen linear adapter and its original validation.
        env = patch.dict(os.environ, {"OYSTER_AETHON_VERSION":"1.0.0"})
        env.start()
        self.addCleanup(env.stop)

    @classmethod
    def setUpClass(cls):
        cls.asset = json.loads(aethon._ASSET.read_text(encoding="utf-8"))
        cls.report = json.loads((APOLLO / "training" / "aethon-validation.json").read_text(encoding="utf-8"))

    def test_raw_logits_match_training_equation(self):
        # Noncontiguous patches with more than one inference strip.
        rng = np.random.default_rng(41)
        body, gear = (rng.normal(size=(18, 263, 131)).astype(np.float32)[:, :, ::-1] for _ in range(2))
        before = body.copy(), gear.copy()
        actual = aethon.fuse(body, gear)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.shape, (15, 263, 131))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        x = np.concatenate((body, gear), axis=0).reshape(36, -1).T
        mean, std, w = (np.asarray(self.asset[k], np.float32) for k in ("mean", "std", "weights"))
        expected = ((x - mean) / std) @ w[:36] + w[36]
        expected *= self.asset["logit_scale"]
        np.testing.assert_allclose(actual.reshape(15, -1).T, expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(body, before[0])
        np.testing.assert_array_equal(gear, before[1])
        np.testing.assert_array_equal(aethon.fuse(body, gear), actual)

    def test_invalid_inputs_fall_back(self):
        ok = np.ones((18, 3, 3), np.float32)
        for bad in (ok[:-1], ok[0], ok[:, :2], ok[:, :0], ok.astype(int), ok * np.nan, ok * np.inf):
            self.assertIsNone(aethon.fuse(bad, ok))
            self.assertIsNone(aethon.fuse(ok, bad))

    def test_unavailable_asset_falls_back(self):
        ok = np.ones((18, 2, 1), np.float32)
        with patch.object(aethon, "_ASSET", APOLLO / "assets" / "missing-aethon-for-test.json"):
            self.assertIsNone(aethon.fuse(ok, ok))

    def test_incompatible_asset_falls_back(self):
        ok = np.zeros((18, 2, 1), dtype=np.float32)
        for key, value in [
            ("format", "unrelated"), ("version", "aethon-0"), ("protocol", "ATR-other"),
            ("mapping", list(reversed(aethon.MAPPING))), ("mean", [0] * 37), ("std", [0] * 36),
            ("weights", self.asset["weights"][:-1]), ("logit_scale", -1.0),
            ("input", {**self.asset["input"], "order": list(reversed(aethon.INPUTS))}),
            ("output", {**self.asset["output"], "labels": list(reversed(aethon.LABELS))}),
        ]:
            with self.subTest(key=key):
                broken = copy.deepcopy(self.asset)
                broken[key] = value
                with patch.object(aethon, "_load", side_effect=lambda *_: aethon._decode(broken)):
                    self.assertIsNone(aethon.fuse(ok, ok))

    def test_release_and_report_match(self):
        report = self.report
        self.assertEqual(self.asset["version"], report["version"])
        self.assertEqual(report["version"], aethon.VERSION)
        self.assertEqual(report["protocol"], aethon.PROTOCOL)
        self.assertEqual(report["labels"], list(aethon.LABELS))
        self.assertEqual(report["mapping"], list(aethon.MAPPING))
        self.assertEqual(report["images"], train.SPLITS)
        self.assertEqual(report["calibration"]["logit_scale"], self.asset["logit_scale"])
        # Normalize line endings for checkouts with Git autocrlf enabled.
        content = aethon._ASSET.read_text(encoding="utf-8").encode("utf-8")
        self.assertEqual(sha256(content).hexdigest(), report["export"]["sha256"])
        self.assertEqual(report["selection_rule"]["split"], "validation")
        self.assertEqual(report["selection_rule"]["betas"], list(train.BETAS))
        self.assertEqual(report["selection_rule"]["alphas"], list(train.ALPHAS))
        winner = max(report["candidate_validation"], key=lambda c: (
            c["validation"]["foreground_mIoU"], c["validation"]["pixel_accuracy"]))
        for key in ("beta", "alpha", "validation"):
            self.assertEqual(report["selection"][key], winner[key])
        gate = train.release_gate(report["baseline"]["validation"], winner["validation"])
        self.assertEqual(report["release_gate"], gate)
        self.assertTrue(gate["accepted"])
        for split in ("validation", "test"):
            self.assertEqual(report["export"][split]["changed_argmax"], 0)
            self.assertLess(report["export"][split]["max_abs_logit_error"], 1e-4)
            for name in ("baseline", "selection"):
                metrics = report[name][split]
                self.assertEqual(metrics["pixels"], train.SPLITS[split] * train.PIXELS)
                self.assertEqual(sum(metrics["support"]), metrics["pixels"])
                self.assertEqual(len(metrics["per_class_IoU"]), 15)
                scores = [v for v in metrics["per_class_IoU"][1:] if v is not None]
                self.assertEqual(len(scores), metrics["foreground_classes_scored"])
                self.assertAlmostEqual(np.mean(scores), metrics["foreground_mIoU"])

    def test_gate_rejects_small_improvement_or_large_accuracy_loss(self):
        base = {"pixel_accuracy": .981, "foreground_mIoU": .80}
        def passes(acc, miou):
            return train.release_gate(base, {"pixel_accuracy": acc, "foreground_mIoU": miou})["accepted"]
        self.assertFalse(passes(.99, .801))
        self.assertFalse(passes(.978, .81))
        self.assertTrue(passes(.980, .803))

    def test_iou_omits_only_empty_unions(self):
        stats = train.metrics(np.array([0, 1, 2, 1]), np.array([0, 1, 1, 1]))
        self.assertEqual(stats["per_class_IoU"][:4], [1., 2 / 3, 0., None])
        self.assertEqual(stats["foreground_classes_scored"], 2)
        self.assertAlmostEqual(stats["foreground_mIoU"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
