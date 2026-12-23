"""Offline deterministic protocol checks. No images or GPU are required."""

import copy
import tempfile
import unittest
from pathlib import Path

import aethon_v12_data as data
import aethon_v12_fit as fit
import aethon_v12_metrics as scores
from aethon_v12_data import np


class Protocol(unittest.TestCase):
    def test_postselection_diagnostics_count_only_label_boundaries(self):
        from aethon_v12_diagnostics import Diagnostics, edges

        y = np.array([[[0, 0, 1, 1], [0, 0, 1, 1]]], dtype=np.uint8)
        self.assertEqual(edges(y).sum(), 4)
        perfect = np.eye(15)[y.ravel()] * 50
        old = perfect.copy()
        old[2] = perfect[0]
        audit = Diagnostics((4, 2))
        audit.add(y.reshape(1, 8), old, perfect)
        r = audit.report()
        self.assertEqual(r["candidate"]["edge"]["accuracy"], 1.0)
        self.assertEqual(r["baseline"]["edge"]["accuracy"], 0.75)
        self.assertEqual(r["baseline"]["interior"]["accuracy"], 1.0)
        self.assertEqual(r["accuracyPerImage"]["better"], 1)
        self.assertEqual(r["previouslyWrongNowCorrectByGroundTruth"][1], 1)
        self.assertLess(r["candidate"]["topLabelECE15"], r["baseline"]["topLabelECE15"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.cfg = data.plan(self.out)

    def test_sealed_protocol(self):
        path = self.out / "plan.json"
        self.assertEqual(data.digest(path), data.LOCK)
        path.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            data.plan(self.out)

    def test_inventory_protects_unopened_holdouts(self):
        self.assertEqual(set(data.SOURCES), {"train", "validation"})
        self.assertNotIn("test", data.GROUPS)
        self.assertNotIn("audit", data.SOURCES)
        with self.assertRaises((FileNotFoundError, ValueError)):
            fit.audit(self.out)

    def test_mirrors_and_close_hashes_do_not_cross(self):
        rgb = np.random.default_rng(64).integers(0, 256, size=(75, 100, 3), dtype=np.uint8)
        x, y = data.perceptual(rgb)
        self.assertEqual(data.perceptual(rgb[:, ::-1]), (y, x))
        index = data.Near()
        index.accept((x, y))
        self.assertTrue(index.seen(x ^ (1 << 3) ^ (1 << 19) ^ (1 << 27) ^ (1 << 54)))
        self.assertTrue(index.seen(y))
        self.assertFalse(index.seen(x ^ 0xFFFFFFFFFFFFFFFF))

    def test_uniform_sample_and_extra_rare_rows(self):
        key = "c3" * 32
        y = np.zeros(fit.PIXELS, dtype=np.uint8)
        for i, c in enumerate(self.cfg["rareIds"]):
            y[i * 100 : i * 100 + 1 + 20 * i] = c
        y[2000:8000] = 2
        raw = np.random.default_rng(int(key[:12], 16)).choice(len(y), 2048, replace=False)
        points, weights = data.locations(y, key, self.cfg["rareIds"])
        np.testing.assert_array_equal(raw, points[:2048])
        self.assertEqual(len(set(points.tolist())), len(points))
        self.assertTrue(2048 < len(points) <= 2304)
        for c in self.cfg["rareIds"]:
            take = y[points] == c
            self.assertGreater(take.sum(), 0)
            self.assertAlmostEqual(
                float(weights[take].sum()), float((y == c).sum()) * 2048 / len(y), places=5
            )
        self.assertTrue((weights[y[points] == 2] == 1).all())

    def test_reference_logits_match_live_adapter(self):
        x = np.random.default_rng(317).normal(size=(176, 128, 36)).astype(np.float32)
        body, gear = np.split(x.transpose(2, 0, 1), 2, axis=0)
        expected = fit.aethon._apply(body, gear, fit.FROZEN)
        actual = fit.base_scores(x.reshape(-1, 36)).reshape(176, 128, 15).transpose(2, 0, 1)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(actual.argmax(0), expected.argmax(0))

    def test_confusion_matches_older_protocol(self):
        rng = np.random.default_rng(113)
        y = rng.integers(0, 15, size=(11, 176 * 128), dtype=np.uint8)
        pred = rng.integers(0, 15, size=y.shape, dtype=np.int64)
        cms = scores.matrix(y, pred)
        self.assertEqual(cms.shape, (11, 15, 15))
        new = scores.metrics(cms, 0.02)
        old = fit.base.metrics(pred.ravel(), y.ravel())
        self.assertAlmostEqual(new["foregroundMIoU"], old["foreground_mIoU"])
        np.testing.assert_allclose(new["classIoU"], old["per_class_IoU"])
        self.assertEqual(new["pixels"], y.size)
        self.assertEqual(new["supportImages"], [11] * 15)
        with self.assertRaises(ValueError):
            scores.matrix(y, pred + 100)

    def test_paired_bootstrap_keeps_images_intact(self):
        cms = np.repeat(np.eye(15, dtype=np.int64)[None, :, :], 45, axis=0) * 10
        good = cms.copy()
        cms[:, 1, 1] -= 4
        cms[:, 1, 3] += 4
        self.assertEqual(scores.bootstrap(good, good, 43, 80), [0, 0])
        lower, upper = scores.bootstrap(cms, good, 43, 80)
        self.assertGreater(lower, 0)
        self.assertAlmostEqual(lower, upper)
        with self.assertRaises(ValueError):
            scores.bootstrap(cms, good + 1, 43, 80)

    def test_arbitrary_nonforeground_rejection(self):
        bad = np.zeros((5, 15, 15), dtype=np.int64)
        bad[:, 0, 0] = 10
        with self.assertRaises(ValueError):
            scores.metrics(bad, None)
        x = np.zeros((20, 36), np.float32)
        with self.assertRaises(ValueError):
            fit.calibration(x, np.zeros(20, int))

    def test_guardrails_reject_one_bad_core_or_rare_class(self):
        cms = np.repeat(np.eye(15, dtype=np.int64)[None, :, :], 40, axis=0) * 50
        old = cms.copy()
        old[:, 4, 4] -= 12
        old[:, 4, 8] += 12

        def package(x):
            return {"dense": scores.metrics(x, 0.1), "uniform": scores.metrics(x, None)}

        before, after = package(old), package(cms)
        self.assertTrue(scores.compare(before, after, self.cfg)["passed"])
        self.assertFalse(scores.compare(before, after, self.cfg, [0, 0.1])["passed"])
        for kind in ["core", "rareMean", "visibleClasses", "nll", "uniformGain", "accuracy"]:
            new = copy.deepcopy(after)
            if kind == "core":
                new["dense"]["classIoU"][2] -= 0.012
            if kind == "rareMean":
                for j in self.cfg["rareIds"]:
                    new["dense"]["classIoU"][j] = 0.2
            if kind == "visibleClasses":
                new["dense"]["classIoU"][13] -= 0.04
            if kind == "nll":
                new["dense"]["nll"] += 0.01
            if kind == "uniformGain":
                new["uniform"]["foregroundMIoU"] = 0.25
            if kind == "accuracy":
                new["dense"]["pixelAccuracy"] = 0.7
            with self.subTest(kind=kind):
                self.assertFalse(scores.compare(before, new, self.cfg)["checks"][kind])

    def test_ineligible_candidate_cannot_be_selected(self):
        def c(v, k, p, ok):
            return {
                "fraction": k,
                "power": p,
                "metrics": {"dense": {"foregroundMIoU": v, "pixelAccuracy": 0.93}},
                "check": {"passed": ok},
            }

        a, b, candidate = c(0.95, 0.5, 0.15, False), c(0.90, 1, 0, True), c(0.90, 0.5, 0.15, True)
        self.assertIsNone(scores.choose([a]))
        self.assertIs(scores.choose([a, b, candidate]), candidate)

    def test_temperature_preserves_rank_and_improves_nll(self):
        rng = np.random.default_rng(131)
        x = rng.normal(size=(5000, 15)).astype("f")
        y = (x + rng.normal(size=x.shape)).argmax(axis=1)
        p = fit.calibration(x, y)
        self.assertGreater(p, 0)
        np.testing.assert_array_equal(x.argmax(axis=1), (x * p).argmax(axis=1))
        self.assertLessEqual(fit.log_losses(x * p, y).mean(), fit.log_losses(x, y).mean())

    def test_model_head_and_cache_shapes(self):
        z = np.zeros
        head = {
            "mean": z(36),
            "std": np.ones(36),
            "w1": z((36, 64)),
            "b1": z(64),
            "w2": z((64, 15)),
            "b2": z(15),
        }
        params = fit.decode(head)
        x = np.random.default_rng(124).normal(size=(16, 36)).astype(np.float32)
        np.testing.assert_array_equal(
            fit.candidate_scores(x, ([params, params], 0.75, 1)), fit.base_scores(x)
        )
        head["std"][1] = 0
        with self.assertRaises(ValueError):
            fit.decode(head)
        invalid = data.cache_name(self.out, "fit", "missing")
        invalid.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            invalid,
            key="missing",
            lock=data.LOCK,
            group="fit",
            x=x,
            y=z(16, dtype=np.uint8),
            weight=np.ones(16),
        )
        with self.assertRaises(ValueError):
            data.get(self.out, "fit", "missing")


if __name__ == "__main__":
    unittest.main()
