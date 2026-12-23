"""Offline invariant tests for Thor 1.4. Do not read training data."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
import thor14_data as data
import thor14_evaluate as metrics
import thor14_review as review
from thor14_index import source_partition
from thor14_train import observations


class Spatial(unittest.TestCase):
    def test_plan_preserves_parent(self):
        spec = data.plan()
        self.assertEqual(spec["baseline"], "1.3.1")
        self.assertEqual(spec["training"]["variants"], ["soft", "guided"])
        self.assertEqual(spec["training"]["blend"], [0.35, 0.65, 1])
        self.assertEqual(spec["training"]["epochs"], 24)
        self.assertEqual(len(data.CLASSES), 24)
        self.assertEqual(source_partition("street"), "development")
        self.assertEqual(source_partition("living_room"), "train")
        self.assertEqual(source_partition("mountain_snowy"), "audit")

    def test_relative_color_and_brightness(self):
        x = np.full((48, 48, 3), 95, np.uint8)
        x[:24, :, 0] = 175
        x[24:, :, 2] = 175
        sample = data.tokens(x).reshape(8, 8, -1)
        self.assertEqual(sample.shape, (8, 8, 18))
        self.assertAlmostEqual(sample[0, 0, 8], 2.5)
        self.assertAlmostEqual(sample[7, 0, 8], -2.5)
        self.assertAlmostEqual(float(sample[:, :, 3].mean()), 0, places=5)
        self.assertTrue(np.isfinite(sample).all())
        self.assertLessEqual(float(np.abs(sample).max()), 4.0)

    def test_require_verified_measurements(self):
        x = np.full((256, 256, 3), 80, np.uint8)
        truth = np.ones((256, 256), np.uint8)
        truth[:, :64] = 0
        y, masks = data.public_targets(x, truth)
        self.assertEqual(list(y), ["wall"])
        self.assertEqual(y["wall"], [0] * 4)
        self.assertFalse(masks["wall"][:, :32].any())
        truth[:, 64:170] = 13
        self.assertIsNone(data.public_targets(x, truth))

    def test_fit_rejects_holdouts(self):
        with self.assertRaises(ValueError):
            observations([SimpleNamespace(part="development", aux=None)])
        with self.assertRaises(ValueError):
            observations([SimpleNamespace(part="audit", aux=np.ones(5))])

    def test_synthetic_transfer_mask(self):
        def features(people):
            return SimpleNamespace(
                part="train",
                use=np.ones(2, bool),
                domain="portrait" if people else "ade",
                aux=np.full((2, 64), 1 / 64, np.float32),
                dim=5 if people else 4,
                group=np.array(["a", "b"]),
                ids=np.array([0, 1]),
                labels=np.array(data.CLASSES[:2]),
                y=np.ones((2, 5 if people else 4)),
                base=np.zeros((2, 5, 3)),
                tokens=np.ones((1, 64, 18), np.float32),
                z=np.zeros((2, 34), np.float32),
                key=np.array([0, 0]),
            )

        (x, z, c, y, s, a, w), stats = observations([features(True), features(False)])
        np.testing.assert_allclose(s[:2], 1)
        np.testing.assert_allclose(s[2:, -1], 0)
        np.testing.assert_allclose(y[2:, -1], 0)
        np.testing.assert_allclose(w, [1, 1, 0.42, 0.42])
        self.assertEqual(stats["ade"]["active"], 2)
        self.assertEqual(x.shape, (4, 64, 18))
        self.assertEqual(z.shape, (4, 34))
        self.assertEqual(c.shape, (4, 24))
        np.testing.assert_allclose(a.sum(1), 1)

    def test_metrics_preserve_fallback_and_intervals(self):
        raw = np.array([[[-5, 1, 5], [4, 5, 6], [5, 7, 9], [-8, 0, 5], [-10, 1, 8]]] * 2, float)
        block = SimpleNamespace(base=raw)
        result = metrics.shift(block, np.array([[30, -70, 10, 15, -10], [0, 0, 0, 0, 0]]), 0.65)
        np.testing.assert_allclose(result[1], raw[1])
        self.assertTrue((result[0, 1] == 0).all())
        self.assertTrue((np.diff(result, axis=-1) >= 0).all())

    def test_public_and_portrait_gates(self):
        ok = dict(
            maeGain=3.0,
            targetGain=[5, 4, 3, 2, 1],
            quantileGain=2.0,
            coverage=[0.5] * 5,
            interval=[0.1, 3.0],
            watch=dict(maeGain=-1.0, regions=68),
        )
        self.assertTrue(all(metrics.assess(ok, ok).values()))
        self.assertFalse(metrics.assess(ok, {**ok, "targetGain": [-1, 2, 3, 4]})["publicLuma"])
        small = {**ok, "watch": {"maeGain": -30, "regions": 15}}
        self.assertTrue(metrics.assess(small, ok, audit=True)["portraitWatch"])
        self.assertFalse(metrics.assess(small, ok)["portraitWatch"])
        self.assertFalse(metrics.assess({**ok, "interval": [0, 1]}, ok)["portraitCI"])

    def test_postlock_consistency_if_published(self):
        path = TRAINING / "thor14_validation.json"
        if not path.exists():
            self.skipTest("No aggregate yet")
        raw = path.read_text("utf8")
        self.assertNotRegex(raw, r"(?i)https?:|\.jpg|\.png|\.npz|bytesHash|ADE_train_")
        report = json.loads(raw)
        result = review.verify(report)
        self.assertEqual(result["candidate"], report["decision"]["name"])
        self.assertEqual(result["audited"], bool(result["passing"]))
        altered = copy.deepcopy(report)
        altered["development"][result["candidate"]]["score"] += 1
        with self.assertRaises(ValueError):
            review.verify(altered)
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "index.json").write_text(json.dumps(report["sources"]))
            with self.assertRaises(ValueError):
                data.access(job, True)


if __name__ == "__main__":
    unittest.main()
