"""Synthetic-only checks for the two-class background study."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
from thor15_data import CLASSES, plan
from thor15_metrics import CONTROLS, Block, compare
from thor15_model import examples, neighbourhood, predict


class Thor15(unittest.TestCase):
    def test_fixed_protocol(self):
        spec = plan()
        self.assertEqual(spec["classes"], list(CLASSES))
        self.assertEqual(spec["source"], "1.4.0")
        self.assertEqual(spec["training"]["models"], ["specialist", "teacher"])
        self.assertEqual(len(CONTROLS), 3)

    def test_features_from_grid_only(self):
        source = np.zeros((2, 64, 18), np.float32)
        source[0, 0, 3] = 9
        output = neighbourhood(source)
        np.testing.assert_equal(output[:, :, :18], source)
        np.testing.assert_equal(output[0, :2, 21], [4, 2])
        self.assertFalse(output[1].any())

    def test_public_contrast_target_missing(self):
        fake = SimpleNamespace(
            part="train",
            aux=np.full((2, 64), 1 / 64, np.float32),
            use=np.ones(2, bool),
            key=np.arange(2),
            tokens=np.zeros((2, 64, 18), np.float32),
            z=np.zeros((2, 34), np.float32),
            labels=np.array(CLASSES),
            group=np.array(["one", "two"]),
            domain="ade",
            dim=4,
            current=np.zeros((2, 5, 3)),
            base=np.zeros((2, 5, 3)),
            info={"digest": "dummy"},
            y=np.ones((2, 4)),
        )
        data, _ = examples([fake], plan()["training"])
        self.assertTrue((data[6][:, :4] == 1).all())
        self.assertTrue((data[6][:, 4] == 0).all())
        self.assertTrue((data[5][:, 4] == 0).all())
        fake.part = "development"
        with self.assertRaises(ValueError):
            examples([fake], plan()["training"])

    def test_fallback_unchanged(self):
        fake = SimpleNamespace(
            key=np.arange(2), use=np.array([True, False]), current=np.zeros((2, 5, 3))
        )
        delta = np.ones((2, 5))
        output = Block.shifted(fake, delta, 0.5)
        np.testing.assert_allclose(output[0], 0.5)
        np.testing.assert_equal(output[1], 0)
        with self.assertRaises(ValueError):
            Block.shifted(fake, delta * np.nan, 1.0)

    def test_no_early_audit_for_sparse_class(self):
        n = 8
        base = np.ones((n, 5, 3))
        fake = SimpleNamespace(
            labels=np.array(["building"] * n),
            group=np.arange(n),
            dim=5,
            domain="portrait",
            use=np.ones(n, bool),
            y=np.zeros((n, 5)),
            controls=(base, base, base),
        )
        result = compare(fake, np.zeros_like(base), "building", audit=True)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["enoughGroups"])
        self.assertFalse(compare(fake, np.zeros_like(base), "tree", audit=False)["passed"])

    def test_three_controls_and_interval(self):
        n = 17
        base = np.ones((n, 5, 3))
        fake = SimpleNamespace(
            labels=np.array(["tree"] * n),
            group=np.arange(n),
            dim=5,
            domain="portrait",
            use=np.ones(n, bool),
            y=np.zeros((n, 5)),
            controls=(base, base, base),
        )
        self.assertTrue(compare(fake, np.zeros_like(base), "tree", audit=True)["passed"])
        fake.controls = (base * 0.1, base, base * 0.55)
        self.assertFalse(compare(fake, base * 0.4, "tree", audit=False)["passed"])

    def test_replay_does_not_consume_masks(self):
        def zero(rows, cols):
            return np.zeros((rows, cols)), np.zeros(rows)

        model = {"local": zero(32, 36), "vote": zero(2, 32), "head": zero(20, 87), "out": zero(5, 20)}
        x = np.zeros((2, 64, 36), np.float32)
        x[1, :, 3] = 1
        result = predict(model, x, np.zeros((2, 34)), np.eye(2), np.zeros((2, 5)), np.zeros((2, 5)))
        self.assertAlmostEqual(result[0, 0], 0)
        self.assertAlmostEqual(result[1, 0], 0.7)


if __name__ == "__main__":
    unittest.main()
