"""Synthetic tests. No downloads, no private cache and no GPU required."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
from eous_hd_data import plan, resize, write
from eous_hd_metrics import Frame, compare, decide
from eous_hd_model import MAP, TERMS, eligible, reference, remap, scores
from eous_hd_review import read, verify


class EousHD(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((90, 160))
        self.a = np.where(y < 45, 2, np.where(x < 80, 1, 4)).astype(np.uint8)
        self.b = np.where(y < 49, 2, np.where(x < 87, 1, 4)).astype(np.uint8)
        self.rgb = np.stack([x, y, y + x], axis=-1).astype(np.uint8)
        self.views = dict(
            a=self.a,
            b=self.b,
            p=np.full(self.a.shape, 0.85, np.float32),
            q=np.full(self.a.shape, 0.8, np.float32),
            f=np.full((192, 192), 1, np.uint8),
            l=np.full((192, 192), 2, np.uint8),
        )

    def test_dates_disjoint(self):
        src = plan()["source"]
        dates = [d for key in ("train", "development", "audit") for d in src[key]]
        self.assertEqual(len(dates), len(set(dates)))
        self.assertEqual(len(dates), 8)

    def test_annotation_alignment(self):
        x = np.zeros((1208, 1920, 3), np.uint8)
        x[500:, :, 0] = 255
        out = resize(x, 1800, label=True)
        self.assertEqual(out.shape, (1132, 1800, 3))
        self.assertEqual(np.unique(out).tolist(), [0, 255])
        with self.assertRaises(ValueError):
            resize(x, 1801)

    def test_colours_and_ignore(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            colors = ["#48d1cc", "#87ceff", "#93fdc2", "#f1e6ff", "#ff0000"]
            write(job / "classes.json", {k: "name" for k in colors})
            rgb = np.array([[list(bytes.fromhex(k[1:])) for k in colors + ["#123456"]]], np.uint8)
            np.testing.assert_equal(reference(job, rgb), [[-1, 2, 3, 1, 0, -1]])
        self.assertEqual(MAP[4], MAP[9])
        self.assertEqual(MAP[8], MAP[1])

    def test_foreground_and_same_coarse_group_protected(self):
        self.a[0, :5] = [12, 1, 4, 20, 1]
        self.b[0, :5] = [1, 12, 9, 4, 4]
        loc = eligible(self.views)
        self.assertEqual(loc[0], 4)
        labels, confidence = remap(self.views, loc)
        np.testing.assert_equal(labels[0, :4], self.a[0, :4])
        self.assertEqual(labels[0, 4], 4)
        np.testing.assert_equal(confidence[0, :4], self.views["p"][0, :4])
        with self.assertRaises(ValueError):
            remap(self.views, np.array([0]))

    def test_prediction_without_annotations(self):
        n = len(TERMS)
        weights = dict(
            terms=TERMS,
            center=[0] * n,
            scale=[1] * n,
            layers=[dict(weight=[[0] * n], bias=[0], silu=False)],
        )
        loc, score = scores(self.rgb, self.views, {"candidate": weights})
        self.assertGreater(len(loc), 0)
        np.testing.assert_equal(score["candidate"], 0.5)
        self.assertTrue(np.all((score["linear100"] >= 0) & (score["linear100"] <= 1)))

    def test_decision_uses_sequences(self):
        base = []
        candidate = []
        for i in range(8):
            item = Frame(MAP[self.b], self.a, f"2018010{1 + i // 4}_{i}")
            base.append(item.evaluate(self.a, self.views["p"]))
            candidate.append(item.evaluate(self.b, self.views["q"]))
        control = compare(base, base)
        diff = decide(compare(base, candidate), control, audit=True)
        self.assertTrue(diff["passed"])
        self.assertEqual(diff["dates"], 2)
        self.assertEqual(diff["groups"], 8)
        self.assertEqual(diff["proposed"]["meanIoU"], 1)
        self.assertFalse(decide(control, control, audit=True)["passed"])
        diff["counts"]["person"] = 1
        self.assertFalse(decide(diff, control, audit=True)["passed"])

    def test_transfer_requires_each_class_and_each_sequence(self):
        from eous_hd_external import gates, qualify

        proof = qualify()
        self.assertFalse(proof["enabled"])
        d = dict(iou=[0.01, 0.02, 0.03], meanIoU=0.02, f1=0.03, edgeAccuracy=0.02, accuracy=0.01)
        candidate = dict(
            delta=d, groups=2, images=29, counts=dict(person=0), sequences=[d.copy(), d.copy()]
        )
        control = dict(delta=dict(meanIoU=0, f1=0))
        self.assertTrue(gates(candidate, control, independent=True)["passed"])
        candidate["sequences"][1]["f1"] = -0.0001
        self.assertFalse(gates(candidate, control, independent=True)["passed"])
        candidate["sequences"][1]["f1"] = 0.01
        candidate["delta"]["iou"] = [-0.0001, 0.03, 0.03]
        self.assertFalse(gates(candidate, control, independent=True)["passed"])

    def test_independent_transfer_uses_two_recordings_and_never_the_failed_local_head(self):
        from eous_hd_external import verify as transfer_review

        d = read(TRAINING / "eous_hd_external_validation.json")
        verdict = transfer_review(d)
        self.assertTrue(verdict["passed"])
        self.assertFalse(verdict["enabled"])
        urban = read(TRAINING / "eous_hd_validation.json")
        woodland = read(TRAINING / "eous_wood_validation.json")
        self.assertEqual(d["lock"]["selected"], urban["lock"]["selected"])
        self.assertNotEqual(d["lock"]["selected"], woodland["lock"]["weights"])
        near = d["results"]["1800"]["candidate"]
        self.assertGreater(near["delta"]["accuracy"], 0)
        self.assertLess(near["counts"]["fixed"], near["counts"]["broken"])
        near["sequences"][0]["meanIoU"] = -0.0001
        with self.assertRaises(ValueError):
            transfer_review(d)

    def test_different_canvas_geometry_has_separate_evidence(self):
        report = read(TRAINING / "eous_hd_canvas_validation.json")
        self.assertFalse(report["enabled"])
        self.assertEqual(
            report["selected"], read(TRAINING / "eous_hd_validation.json")["lock"]["selected"]
        )
        self.assertEqual(report["geometry"], [1800, 1133])
        self.assertEqual(round(1800 * 1208 / 1920), 1132)
        row = report["effects"]
        self.assertEqual(row["images"], 4)
        self.assertEqual(row["groups"], 4)
        for k in row["delta"]:
            np.testing.assert_allclose(
                np.asarray(row["proposed"][k]) - row["reference"][k], row["delta"][k]
            )

    def test_recompute_sealed_summary(self):
        summary = read(TRAINING / "eous_hd_validation.json")
        result = verify(summary)
        self.assertTrue(result["confirmed"])
        self.assertFalse(result["enabled"])
        self.assertEqual(summary["index"]["counts"], dict(train=83, development=29, audit=57))
        for row in summary["confirmation"]["resolutions"].values():
            self.assertEqual((row["groups"], row["dates"], row["images"]), (8, 2, 57))
            self.assertGreater(row["interval"]["meanIoU"][0], 0)
            self.assertGreater(row["interval"]["f1"][0], 0)
        summary["confirmation"]["resolutions"]["1800"]["delta"]["f1"] = 0.35
        with self.assertRaises(ValueError):
            verify(summary)

    def test_invalid_regions_unscored(self):
        truth = MAP[self.a].astype(np.int8)
        truth[self.a != self.b] = -1
        item = Frame(truth, self.a, "20180101_01")
        result = item.evaluate(self.b, self.views["q"])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["changed"], 0)
        with self.assertRaises(ValueError):
            Frame(np.full_like(truth, -1), self.a, "example")


if __name__ == "__main__":
    unittest.main()
