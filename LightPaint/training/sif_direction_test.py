"""Run with «python LightPaint/training/sif_direction_test.py»; no GPU or photos required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sif_direction as side


class SideChecks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(743).integers(0, 256, (209, 193, 3), dtype=np.uint8)
        self.face = {
            "w": 100.0,
            "h": 130.0,
            "width": 193,
            "height": 209,
            "points": [[70.25, 80], [120.25, 80], [98.25, 95], [81.25, 125], [110.25, 125]],
        }

    def test_screened_targets(self):
        geo = side.geometry(self.face)
        expected = side.features(self.rgb, geo)
        self.assertEqual(len(expected), len(side.MIRROR))
        before = side.target(self.rgb, geo)
        self.assertEqual(len(geo[6]), 14)
        for i, (point, radius) in enumerate(geo[6]):
            self.rgb[side.disk(self.rgb.shape, point, radius)] = 255 if i % 2 else 0
        self.assertNotEqual(side.target(self.rgb, geo), before)
        self.assertAlmostEqual(side.target(self.rgb, geo), 255.0)
        np.testing.assert_array_equal(side.features(self.rgb, geo), expected)

    def test_horizontal_flip(self):
        geo = side.geometry(self.face)
        img = self.rgb[:, ::-1]
        f = dict(self.face)
        f["points"] = [
            [f["width"] - self.face["points"][i][0], self.face["points"][i][1]]
            for i in (1, 0, 2, 4, 3)
        ]
        mirrored = side.geometry(f)
        self.assertAlmostEqual(side.target(self.rgb, geo), -side.target(img, mirrored))
        np.testing.assert_allclose(
            side.features(self.rgb, geo) * side.MIRROR, side.features(img, mirrored), atol=0.00001
        )

    def test_reject_unknown_holdout(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "sample.json"
            p.write_text(json.dumps({"split": "test", "author": "example"}), encoding="utf8")
            with self.assertRaises(ValueError):
                side.load_rows(p, ["train"])

    def test_precision_does_not_reward_weak_or_inverted_triggers(self):
        rows = [
            {"author": name, "delta": v}
            for name, v in zip("aaabc", (12, 2, -12, -3, 15), strict=True)
        ]
        m = side.quantify(rows, np.array([1, 1, 1, 0, 1]), 0.9)
        self.assertEqual((m["triggered"], m["weakTriggers"], m["strongWrong"]), (4, 1, 1))
        self.assertEqual(m["rightSign"], 0.75)
        self.assertEqual(m["strongCorrect"], 0.50)
        self.assertAlmostEqual(m["strongCorrectAuthorMean"], (1 / 3 + 1) / 2)
        self.assertAlmostEqual(m["strongRecall"], 2 / 3)

    def test_author_bootstrap_preserves_pairing(self):
        rows = [{"author": key, "delta": 12} for key in ("a", "a", "b", "c")]
        scores = {
            "sameA": np.array([1.0, -1.0, 0.0, 1.0]),
            "sameB": np.array([1.0, -1.0, 0.0, 1.0]),
        }
        effect = side.paired_effect(rows, scores, {"sameA": 0.5, "sameB": 0.5}, "sameA", "sameB")
        for result in effect.values():
            self.assertEqual(result["delta"], 0.0)
            self.assertEqual(result["authorBootstrap95"], [0.0, 0.0])

    def test_report_respects_training_choice_and_validation_gate(self):
        saved = json.loads(
            Path(__file__).with_name("sif-direction.json").read_text(encoding="utf8")
        )
        self.assertEqual(saved["version"], side.SIDE_VERSION)
        self.assertFalse(saved["production"])
        self.assertEqual(saved["limits"], {"training": side.SCREEN, "validation": side.POLICY})
        training = saved["candidate"]["trainOOF"]
        chosen = max(
            (k for k, v in training.items() if v["accepted"]),
            key=lambda k: training[k]["metrics"]["strongRecall"],
        )
        self.assertEqual(chosen, saved["candidate"]["name"])
        for name, m in saved["validation"].items():
            self.assertIn(name, side.CANDIDATES)
            self.assertEqual(m["triggered"], m["left"]["count"] + m["right"]["count"])
            useful = m["triggered"] - m["strongWrong"] - m["weakTriggers"]
            self.assertAlmostEqual(m["strongCorrect"], useful / m["triggered"])
            self.assertAlmostEqual(m["strongRecall"], useful / m["strongImages"])
            self.assertEqual(
                m["accepted"], side.passes(m, side.POLICY) and m["flippedTriggerMismatch"] == 0
            )
        self.assertEqual(saved["status"] == "rejected", not saved["validation"][chosen]["accepted"])
        for phase in ("fit", "validate"):
            self.assertLess(saved["performance"][phase]["reservedPeakMiB"], 400.0)

    def test_prospective_report_and_signal_ranges(self):
        from hashlib import sha256

        from sif_direction_review import PLAN, load
        from sif_samples import hash_file

        plan = load(PLAN)
        parent = PLAN.parent
        confirm = parent / "sif-direction-confirmation.json"
        result = load(confirm)
        summary = load(parent / "sif-ranges.json")
        self.assertEqual(hash_file(PLAN), result["protocolSha256"])
        self.assertEqual(hash_file(confirm), summary["sourceSha256"])
        self.assertEqual(result["candidate"], plan["candidate"])
        self.assertEqual(result["version"], plan["version"])
        self.assertEqual(summary["version"], result["version"])
        self.assertEqual(result["threshold"], plan["cutoff"])
        self.assertFalse(result["production"])
        self.assertFalse(result["fittedOnThesePictures"])
        self.assertEqual(
            plan["sourceSha256"],
            sha256((parent / "sif_direction.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        )
        release = parent.parent / "assets/sif-model.json"
        self.assertEqual(hash_file(release), result["release"]["sha256"])
        self.assertEqual(load(release)["version"], summary["release"])
        metrics = result["metrics"]
        self.assertGreaterEqual(metrics["images"], plan["minimumFaces"])
        self.assertEqual(summary["images"], metrics["images"])
        self.assertEqual(summary["authors"], metrics["availableAuthors"])
        self.assertEqual(
            result["passedPointCriteria"],
            side.passes(metrics, plan["protocol"]) and metrics["flippedTriggerMismatch"] == 0,
        )
        self.assertEqual(result["faceDetails"]["targetExclusionChecks"], metrics["images"])
        a = result["audit"]
        n = a["reviewed"] - sum(a["manualOmissions"].values())
        self.assertEqual(n, a["decodedCandidates"])
        self.assertEqual(
            n
            - sum(a["detectorOrLayoutOmissions"].values())
            - a["byteOrHashOmissions"]
            - a["geometryOmissions"],
            a["global"]["images"],
        )
        targets = result["release"]["comparison"]["targets"]
        self.assertEqual(set(targets), set(summary["signals"]))
        for name, row in summary["signals"].items():
            self.assertEqual(row["medianBand"], sorted(row["medianBand"]))
            self.assertAlmostEqual(
                row["belowBand"] + row["aboveBand"] + targets[name]["coverage"], 1.0, delta=0.00002
            )


if __name__ == "__main__":
    unittest.main()
