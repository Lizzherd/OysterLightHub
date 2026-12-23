"""Offline Pyrois checks with synthetic tensors and aggregate reports only."""

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
import pyrois as py
import pyrois_audit as audit
import pyrois_data as data
import pyrois_evaluate as metrics


def state(hidden=0):
    weights = {"W": np.zeros((hidden or 7, py.WIDTH)).tolist(), "b": [0.0] * (hidden or 7)}
    if hidden:
        weights.update(V=np.zeros((7, hidden)).tolist(), c=[0.0] * 7)
    return {
        "schema": py.SCHEMA,
        "version": "1.0.0-rc.1",
        "base": py.BASE,
        "accepted": False,
        "fraction": 0.5,
        "hidden": hidden,
        "outputs": list(py.NAMES),
        "features": list(py.FEATURES),
        "weights": weights,
    }


class Geometry(unittest.TestCase):
    def test_source_keys(self):
        self.assertEqual(data.source_key("train/HELEN_123456_2_1"), data.source_key("val/123456_3"))
        self.assertEqual(data.source_key("train/AFW_123456_1_3"), data.source_key("test/123456_0"))
        self.assertNotEqual(
            data.source_key("train/LFPW_image_train_0217_1"),
            data.source_key("train/LFPW_image_test_0217_1"),
        )
        self.assertEqual(
            data.source_key("train/IBUG_image_123_2_0"), data.source_key("train/IBUG_image_123_0")
        )
        with self.assertRaises(ValueError):
            data.source_key("train/unknown")

    def test_mirrored_duplicates(self):
        import cv2 as cv

        pixels = np.random.default_rng(87).integers(0, 255, (64, 64), dtype=np.uint8)
        raw = cv.imencode(".png", pixels)[1].tobytes()
        inventory = data.DuplicateCheck()
        self.assertIsNone(inventory.apply(raw)[1])
        self.assertEqual(inventory.apply(raw)[1], "duplicate")
        mirrored = cv.imencode(".png", pixels[:, ::-1])[1].tobytes()
        self.assertEqual(inventory.apply(mirrored)[1], "perceptual")

    def test_grouped_ties_and_untouched_protected_fields(self):
        z = np.zeros((19, 512, 512), np.float32)
        z[1] = 10
        z[2, 50:125] = 7
        z[3, 50:125] = 8
        z[4, 120:160] = 7
        z[5, 120:160] = 8
        z[6, :, 170:220] = 7
        z[6, :, 220:250] = 11
        z[17, :, 250:300] = 12
        z[0, :, 300:320] = 9.5
        original = z.copy()
        image = np.zeros((512, 512, 3), np.uint8)
        pos, relative, x = py.sparse(z, image)
        self.assertEqual(x.shape[1], 18)
        delta = np.zeros_like(relative)
        delta[:, 0] = -py.SLOPE
        delta[:, 1:3] = py.SLOPE
        y = py.apply(z, pos, relative, delta)
        np.testing.assert_array_equal(z, original)
        np.testing.assert_array_equal(y[:, 0:40], z[:, 0:40])
        np.testing.assert_array_equal(y[:, :, 170:320], z[:, :, 170:320])
        np.testing.assert_array_equal(y[list(py.OUTSIDE)], z[list(py.OUTSIDE)])
        np.testing.assert_array_equal(y.max(0), z.max(0))
        for j in (2, 4):
            np.testing.assert_array_equal(y[j + 1] - y[j], z[j + 1] - z[j])
        self.assertEqual(y[:, 60, 10].argmax(), 3)
        self.assertEqual(y[:, 150, 10].argmax(), 5)

    def test_zero_residual_is_identity(self):
        for width in [0, 32]:
            weights = state(width)
            self.assertIsNone(py.compile_model(weights))
            calc = py.compile_model(weights, experimental=True)
            x = np.random.default_rng(70).normal(size=(128, py.WIDTH)).astype(np.float32)
            np.testing.assert_array_equal(calc(x), np.zeros((128, 7)))

    def test_verified_weight_and_fallback(self):
        candidate = {**state(32), "version": "1.0.0", "accepted": True}
        payload = (json.dumps(candidate) + "\n").encode("utf8")
        expected = hashlib.sha256(payload).hexdigest()
        file = Mock()
        file.read_bytes.return_value = payload.replace(b"\n", b"\r\n")
        z = np.zeros((19, 512, 512), np.float32)
        z[1] = 9
        z[2, 100:125] = 7
        square = np.full((233, 233, 3), 220, np.uint8)
        with patch.object(py, "FILE", file), patch.object(py, "WEIGHT_SHA", expected):
            corrected = py.refine(z, square)
            np.testing.assert_array_equal(corrected, z)
            file.read_bytes.return_value = payload + b" "
            self.assertIsNone(py.refine(z, square))
            file.read_bytes.side_effect = FileNotFoundError()
            self.assertIsNone(py.refine(z, square))

    def test_untrusted_metadata_or_shapes(self):
        good = state(32)
        for patchval in (
            {"schema": None},
            {"hidden": 31},
            {"fraction": 4},
            {"base": "changed"},
            {"outputs": []},
        ):
            self.assertIsNone(py.compile_model({**good, **patchval}, experimental=True))
        for bad in [None, 1e9, float("nan"), float("inf")]:
            s = copy.deepcopy(good)
            s["weights"]["W"][0][0] = bad
            self.assertIsNone(py.compile_model(s, experimental=True))
        with patch.object(py, "WEIGHT_SHA", None):
            z = np.zeros((19, 512, 512), np.float32)
            self.assertIsNone(py.refine(z, np.zeros((22, 22, 3), np.uint8)))
            self.assertIsNone(py.refine(z[:6], np.zeros((512, 512, 3), np.uint8)))
        self.assertIsNone(py.refine(None, None))


class Scoring(unittest.TestCase):
    def test_native_projection_and_ties(self):
        import cv2 as cv

        full = np.random.default_rng(43).standard_normal((19, 71, 71), dtype=np.float32)
        full[4] = full[3]
        full[7] = -10
        for size in (33, 115):
            picks, confidence = metrics.replay(full.copy(), size)
            active = np.unique(full.argmax(0))
            scaled = np.stack([cv.resize(full[k], (size, size)) for k in active])
            expected = active[scaled.argmax(0)]
            probability = 1 / np.exp(full - full.max(0)).sum(0)
            np.testing.assert_array_equal(picks, expected)
            np.testing.assert_array_equal(confidence, cv.resize(probability, (size, size)))

    def test_equal_photo_diagnostic(self):
        truth = np.full((15, 15), 3, np.uint8)
        valid = np.ones_like(truth, bool)
        blocked = np.zeros_like(truth, bool)
        right = metrics.score(truth, truth, valid, blocked, 1)
        wrong = metrics.score(truth, truth * 0, valid, blocked, 1)
        first = np.stack([right, right, wrong])
        second = np.stack([wrong, wrong, right])
        stats = audit.per_photo(first, second, ["a", "a", "b"])
        self.assertEqual(stats["scorable"], 2)
        self.assertEqual(stats["improved"], 1)
        self.assertEqual(stats["dropOverTwoPoints"], 1)
        self.assertEqual(stats["quantiles5_50_95"][1], 0)

    def test_palette_maps_match_semantics(self):
        self.assertEqual(
            metrics.REAL[[1, 2, 3, 4, 5, 6, 7, 8, 9]].tolist(), [1, 2, 2, 3, 3, 4, 6, 5, 7]
        )
        self.assertEqual(
            metrics.SYN[[1, 3, 4, 5, 6, 2, 10, 9, 11, 16, 18, 255]].tolist(),
            [1, 3, 3, 2, 2, 4, 6, 5, 7, 8, 0, 0],
        )
        self.assertEqual(
            metrics.MODEL[[1, 2, 3, 4, 5, 10, 11, 12, 13, 6]].tolist(),
            [1, 2, 2, 3, 3, 4, 5, 6, 7, 8],
        )

    def test_ignore_and_boundary(self):
        t = np.tile((np.arange(90) // 10).astype(np.uint8), (45, 1))
        p = t.copy()
        p[:2] = 0
        valid = np.ones_like(t, bool)
        valid[:2] = False
        truth = metrics.score(t, p, valid, np.zeros_like(valid), 2)
        s = metrics.aggregate(truth)
        self.assertAlmostEqual(s["meanIoU"], 1.0)
        self.assertAlmostEqual(s["meanBoundaryF1"], 1.0)
        self.assertEqual(truth[:81].sum(), int(valid.sum()))
        off = metrics.score(t, np.roll(p, 4, axis=1), valid, np.zeros_like(valid), 2)
        self.assertLess(metrics.aggregate(off)["meanBoundaryF1"], 1.0)
        sample = np.stack([truth, off, truth])
        self.assertEqual(metrics.interval(sample, sample, ["a", "a", "b"]), [0.0, 0.0])

    def test_occluder_spill_and_decision(self):
        t = np.zeros((32, 32), np.uint8)
        v = np.ones_like(t, bool)
        p = np.zeros_like(t)
        p[:8] = 1
        p[8:16] = 8
        score = metrics.aggregate(metrics.score(t, p, v, v, 1))
        self.assertEqual(score["facewearSpill"], 0.25)
        missing = metrics.aggregate(metrics.score(t, p, v, ~v, 1))
        self.assertIsNone(missing["facewearSpill"])
        self.assertIsNone(metrics.compare(missing, missing)["facewearSpill"])
        delta = {"meanIoU": 0.01, "meanBoundaryF1": 0.02, "parts": {"eye": -0.011}, "skinIoU": 0.0}
        self.assertFalse(metrics.real_gate(delta, 2000, test=True))
        delta["parts"]["eye"] = 0.0
        self.assertTrue(metrics.real_gate(delta, 2000, test=True))
        self.assertFalse(metrics.real_gate(delta, 400, test=True))


class Report(unittest.TestCase):
    def test_explicit_experiment_only(self):
        version = "1.0.0-rc.1"
        self.assertIsNone(py.load())
        for bad in [True, 1, [], {}, "yes", "auto", "1.0.0", "../1.0.0-rc.1"]:
            self.assertIsNone(py.load(experiment=bad))
        z = np.zeros((19, 512, 512), np.float32)
        z[1] = 10
        z[2, 100:125] = 9
        rgb = np.full((150, 150, 3), 180, np.uint8)
        self.assertIsNone(py.refine(z, rgb))
        corrected = py.refine(z, rgb, experiment=version)
        self.assertIsNotNone(corrected)
        self.assertGreater(abs(corrected - z).max(), 0.0)
        np.testing.assert_array_equal(corrected[list(py.OUTSIDE)], z[list(py.OUTSIDE)])
        self.assertIsNone(py.refine(z, rgb))

    def test_locked_report(self):
        report = data.read(data.HERE / "pyrois_validation.json")
        checked = audit.audit_public(report)
        self.assertFalse(checked["runtimeDefault"])
        self.assertEqual(checked["qualified"], all(report["gates"].values()))

    def test_altered_selection_rejected(self):
        report = data.read(data.HERE / "pyrois_validation.json")
        for field, value in [
            ("frozenSha256", "0" * 64),
            ("qualified", not report["qualified"]),
            ("choice", "tuned"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.audit_public({**report, field: value})


if __name__ == "__main__":
    unittest.main()
