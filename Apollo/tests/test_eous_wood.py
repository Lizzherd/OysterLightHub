"""RELLIS-3D head and label invariants without external media."""

import base64
import sys
import unittest
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
from eous_hd_metrics import Frame
from eous_wood_data import key, mask, resized, spec
from eous_wood_fit import MAP, TERMS, apply, decide, eligible, input_matrix, score
from eous_wood_review import read, sensitivity, verify


class EousWood(unittest.TestCase):
    def test_protocol_partitions_recordings(self):
        p = spec()
        sequences = [n for k in p["partitions"].values() for n in k["keys"]]
        self.assertEqual(len(set(sequences)), len(sequences))
        self.assertFalse(p["deployment"])
        self.assertEqual(key("train/img/frame000002-1581797150_609.jpg"), ("train", 1581797150, 2))
        with self.assertRaises(ValueError):
            key("../../frame000002-1581797150_609.jpg")

    def test_void_and_boundary_alignment(self):
        data = np.zeros((1200, 1920), np.int8)
        data[:300] = -1
        data[300:600] = -2
        data[600:800] = 2
        data[850:] = 3
        out = resized(data, 1800)
        self.assertEqual(out.shape, (1125, 1800))
        np.testing.assert_equal(np.unique(out), [-2, -1, 0, 2, 3])
        self.assertIs(resized(data, 1920), data)

    def test_binary_palette(self):
        image = Image.new("P", (8, 5))
        image.putpixel((3, 3), 1)
        stream = BytesIO()
        image.save(stream, format="PNG", transparency=0)
        rgb = {"data": base64.b64encode(zlib.compress(stream.getvalue())).decode()}
        out = mask(rgb)
        self.assertEqual(out.sum(), 1)
        self.assertTrue(out[3, 3])

    def test_grass_tree_support_and_guards(self):
        self.assertNotEqual(MAP[9], MAP[4])
        self.assertEqual(MAP[4], MAP[72])
        a = np.array([[12, 1, 2, 4, 4, 9, 4]], np.uint8)
        b = np.array([[1, 12, 4, 9, 72, 29, 20]], np.uint8)
        v = dict(
            a=a,
            b=b,
            p=np.full(a.shape, 0.7, np.float32),
            q=np.full(a.shape, 0.65, np.float32),
            f=np.zeros((192, 192), np.uint8),
            l=np.ones((192, 192), np.uint8),
        )
        loc = eligible(v)
        np.testing.assert_equal(loc, [2, 3])
        ids, certainty = apply(v, loc)
        np.testing.assert_equal(ids, [[12, 1, 4, 9, 4, 9, 4]])
        np.testing.assert_allclose(certainty[0, loc], 0.65)
        x = input_matrix(np.zeros((1, 7, 3), np.uint8), v, loc)
        self.assertEqual(x.shape, (2, len(TERMS)))
        with self.assertRaises(ValueError):
            apply(v, np.array([0]))

    def test_cpu_sensitivity_never_replaces_the_cuda_run(self):
        summary = read(TRAINING / "eous_wood_validation.json")
        comparison = read(TRAINING / "eous_wood_sensitivity.json")
        self.assertLess(sensitivity(summary, comparison), 0.02)
        comparison["cpu"]["provider"] = "cuda"
        with self.assertRaises(ValueError):
            sensitivity(summary, comparison)

    def test_failed_head_does_not_open_holdout(self):
        report = read(TRAINING / "eous_wood_validation.json")
        verdict = verify(report)
        self.assertFalse(verdict["development"])
        self.assertFalse(verdict["audited"])
        self.assertFalse(verdict["enabled"])
        self.assertNotIn("confirmation", report)
        self.assertEqual(report["index"]["counts"], dict(train=59, development=20, audit=29))
        self.assertEqual(report["training"]["samples"], 181248)
        report["lock"]["passed"] = True
        with self.assertRaises(ValueError):
            verify(report)

    def test_individual_audit_group_drop_vetoes(self):
        y, x = np.indices((72, 112))
        a = np.where(y < 24, 2, np.where(x < 44, 4, 9)).astype(np.uint8)
        b = np.where(y < 28, 2, np.where(x < 65, 4, 9)).astype(np.uint8)
        p = np.full_like(a, 0.8, np.float32)
        baseline = []
        changed = []
        for i in range(20):
            reference = Frame(MAP[b], a, str(i // 10), mapping=MAP)
            baseline.append(reference.evaluate(a, p))
            changed.append(reference.evaluate(b, p))
        fixed = score(baseline, baseline)
        out = score(baseline, changed)
        self.assertTrue(decide(out, fixed, audit=True)["passed"])
        out["sequences"][1]["meanIoU"] = -0.001
        self.assertFalse(decide(out, fixed, audit=True)["passed"])


if __name__ == "__main__":
    unittest.main()
