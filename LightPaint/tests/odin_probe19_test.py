"""Self-contained CPU checks. No photographs, training cache or held-out access."""

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))

import odin_probe19_color as color
import odin_probe19_detail as detail
import odin_probe19_distribution as distribution
import odin_probe19_fit as fit
import odin_probe19_model as network
import odin_probe19_review as review
import odin_probe19_rgb as rgb
import odin_probe_data as data
import odin_probe_fit as base


class InputBoundary(unittest.TestCase):
    def test_margin_is_checked_for_both_probes_in_raw_coordinates(self):
        cut = round(4000 * 0.56) + 128
        entry = {key: {"bounding_box": {"y": cut}} for key in ("gray", "chrome")}
        self.assertTrue(data.separated(entry))
        for key in entry:
            edited = copy.deepcopy(entry)
            edited[key]["bounding_box"]["y"] -= 1
            self.assertFalse(data.separated(edited))

    def test_lower_pixels_do_not_change_either_input(self):
        rng = np.random.default_rng(1971)
        frame = rng.integers(0, 256, (500, 750, 3), dtype=np.uint8)
        other = frame.copy()
        other[280:] = 255 - other[280:]
        self.assertTrue(np.array_equal(rgb.crop(frame), rgb.crop(other)))
        self.assertTrue(np.array_equal(detail.crop(frame), detail.crop(other)))

        def luminance(x):
            enlarged = cv.resize(x, (1500, 1000), interpolation=cv.INTER_NEAREST)
            ok, encoded = cv.imencode(".jpg", enlarged)
            self.assertTrue(ok)
            return data.read_input(encoded.tobytes())

        self.assertTrue(np.array_equal(luminance(frame), luminance(other)))
        frame[:220] = 0
        self.assertFalse(np.array_equal(rgb.crop(frame), rgb.crop(other)))

    def test_no_audit_partition_in_rgb_path(self):
        for name in ("audit", "official", "anything"):
            with self.assertRaises(ValueError):
                rgb.dataset(None, None, name)
            with self.assertRaises(ValueError):
                detail.dataset(None, None, name)
            with self.assertRaises(ValueError):
                rgb.decode(None, "ignored", None, name)

    def test_reweighting_applies_only_to_opposed_strong_training_cases(self):
        x = np.full((4, 48, 96), 40, dtype=np.uint8)
        x[:, :, 48:] = 200
        y = np.array([[-0.11, 0, 90], [0.11, 0, 90], [-0.03, 0, 90], [0.0, 0, 90]])
        w = distribution.train_weights(x, y)
        np.testing.assert_array_equal(w, [1.5, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(distribution.train_weights(x[:, :, ::-1], y), [1.0, 1.5, 1.0, 1.0])

    def test_training_pairs_stay_in_the_same_scene(self):
        rng = np.random.default_rng(341)
        p = network.order(rng, 7)
        self.assertEqual(p.shape, (35, 5))
        np.testing.assert_array_equal(np.sort(p.ravel()), np.arange(175))
        self.assertTrue(np.all(np.ptp(p // 25, axis=1) == 0))
        self.assertFalse(np.array_equal(p, network.order(rng, 7)))

    def test_signed_target_and_clipping(self):
        frame = np.full((256, 256), 80, dtype=np.uint8)
        frame[:, 128:] = 180
        x, y, mid = data.response(frame)
        self.assertGreater(x, 0)
        self.assertAlmostEqual(x, -data.response(frame[:, ::-1])[0])
        self.assertAlmostEqual(y, 0)
        self.assertTrue(80 < mid < 180)


class Counts(unittest.TestCase):
    def test_threshold_and_building_rules_remain_unchanged(self):
        self.assertEqual(base.checks(base.POLICY), fit.PARENT)
        self.assertEqual(tuple(base.POLICY["confidence"]), (0.045, 0.06, 0.075, 0.09, 0.105, 0.12, 0.14))
        self.assertEqual(base.POLICY["minFidelity"], 0.80)
        seen = set()
        for buildings in base.POLICY["splits"].values():
            self.assertFalse(seen.intersection(buildings))
            seen.update(buildings)
        for plan in [fit.PLAN, color.PLAN, distribution.PLAN]:
            self.assertEqual(plan["reference"], fit.PARENT)
            self.assertEqual(plan["split"], ["train", "dev"])

    def test_compact_counts_reproduce_the_original_score(self):
        rng = np.random.default_rng(17)
        t = rng.uniform(-0.3, 0.3, 2500)
        p = t + rng.normal(0, 0.09, t.shape)
        ctrl = rng.normal(0, 0.11, (len(t), 3))
        g = np.array(["room"] * 100)
        for margin in base.POLICY["confidence"]:
            actual = base.score(t, p, ctrl, g, margin)
            record = review.pack(actual)
            fixed = review.metrics(
                record,
                {k: actual["mae"][k] for k in base.CONTROL},
                actual["mae"]["candidate"],
                2500,
                actual["sign"]["strong"],
            )
            self.assertEqual(base.qualifies(actual), not review.failures(fixed))
            for k in ("balanced", "accuracy", "recall", "evidence", "share"):
                self.assertAlmostEqual(fixed["sign"][k], actual["sign"][k])
            self.assertAlmostEqual(fixed["matchedSignGain"], actual["matchedSignGain"])
            record[8] = 10000
            with self.assertRaises(ValueError):
                review.metrics(record, {k: 1 for k in base.CONTROL}, 0.1, 2500, 2000)

    def test_public_gates_and_counts_are_consistent(self):
        report = fit.load(review.PUBLIC)
        verdict = review.verify(report)
        self.assertEqual(verdict["1.8.0"]["passed"], 0)
        self.assertEqual(verdict["1.9.0"]["thresholdPairs"], 112)
        self.assertEqual(verdict["1.9.1"]["thresholdPairs"], 112)
        self.assertEqual(verdict["1.9.2"]["thresholdPairs"], 56)
        for edit in ("coverage", "threshold", "component", "identity", "confidence", "epoch"):
            altered = copy.deepcopy(report)
            version = altered["studies"][1]
            point = version["experiments"][0]["rows"][0]
            if edit == "coverage":
                point[1] = 0
            elif edit == "threshold":
                point[0] = 0.099
            elif edit == "component":
                version["summary"]["qualified"] += 1
            elif edit == "identity":
                altered["development"]["buildings"]["kingston"] += 1
            elif edit == "confidence":
                altered["gate"]["minFidelity"] = 0.799
            else:
                version["experiments"].pop()
            with self.assertRaises(ValueError):
                review.verify(altered)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install PyTorch to check model execution")
class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(8657)
        cls.torch = torch

    def test_sibling_shading_is_training_only(self):
        torch = self.torch
        x = torch.randint(0, 255, (25, 48, 96), dtype=torch.uint8)
        targets = network.supervision(torch, x)
        self.assertEqual(tuple(targets.shape), (25, 6, 12))
        rng = np.random.default_rng(105)
        order = rng.permutation(len(x))
        torch.testing.assert_close(
            network.supervision(torch, x[order]), targets[order], atol=1e-5, rtol=1e-4
        )
        for branch in fit.PLAN["candidate"]:
            net = network.graph(torch, branch)
            a = network.predict(torch, net, x[:3])
            b = network.predict(torch, net, x[:3].flip(-1))
            np.testing.assert_allclose(a, -b, atol=1e-6)
            np.testing.assert_allclose(a[:1], network.predict(torch, net, x[:1]), atol=1e-6)
            self.assertIsNone(net(x[:3])[1])
            net.train()
            loss = network.step(torch, net, x, torch.randn(25, 2) * 0.1, targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_distribution_has_eleven_fixed_bins_and_a_single_image_path(self):
        torch = self.torch
        x = np.random.default_rng(992).integers(0, 256, (5, 192, 384, 3), dtype=np.uint8)
        net = distribution.graph(torch)
        expected = [k / 20 for k in range(-5, 6)]
        self.assertEqual(distribution.PLAN["bins"], expected)
        both = distribution.predict(torch, net, x, "cpu")
        flip = distribution.predict(torch, net, x[:, :, ::-1].copy(), "cpu")
        np.testing.assert_allclose(both, -flip, atol=1e-6)
        np.testing.assert_allclose(both[:1], distribution.predict(torch, net, x[:1], "cpu"), atol=1e-6)
        net.train()
        y = torch.zeros((5, 3))
        y[:, 2] = 100.0
        loss = distribution.objective(
            torch, net, color.transfer(torch, x, "cpu"), y, torch.ones(5), torch.tensor(expected)
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_color_inference_does_not_depend_on_the_rest_of_the_batch(self):
        torch = self.torch
        x = np.random.default_rng(105).integers(0, 256, (5, 96, 192, 3), dtype=np.uint8)
        for branch in color.PLAN["candidate"]:
            net = color.graph(torch, branch)
            a = color.predict(torch, net, x, "cpu")
            b = color.predict(torch, net, x[:, :, ::-1].copy(), "cpu")
            np.testing.assert_allclose(a, -b, atol=1e-6)
            np.testing.assert_allclose(a[:1], color.predict(torch, net, x[:1], "cpu"), atol=1e-6)
            net.train()
            y = torch.randn(5, 3) * 0.1
            y[:, 2] = 100
            loss = color.objective(torch, net, color.transfer(torch, x, "cpu"), y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()


if __name__ == "__main__":
    unittest.main()
