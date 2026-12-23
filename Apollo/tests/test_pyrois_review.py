"""Offline synthetic and aggregate checks for the text-only review alert."""

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_review_alert as alert
import pyrois_review_inspect as tool


def fixture():
    category = np.zeros((150, 150), np.uint8)
    category[14:136, 14:136] = 1
    category[60:66, 48:65] = 2
    rgb = np.full((150, 150, 3), 127, np.uint8)
    v = {
        "body": category.clip(0, 1),
        "gear": np.where(category > 0, 11, 0).astype(np.uint8),
        "merged": category.copy(),
        "face": category,
        "window": np.array([0, 0, 150, 150]),
        "det": np.array([75.0, 75.0, 100.0, 108.0, 0.95]),
        "points": np.array([[53.0, 60.0], [97.0, 60.0], [77.0, 75.0], [55.0, 96.0], [95.0, 96.0]]),
        "matched": True,
        "aethon": "aethon-1.2.0",
        "devices": alert.DEVICES,
        "samePerson": np.ones_like(category, bool),
        "fingers": np.zeros_like(category, bool),
    }
    for k in ("body", "gear", "face"):
        v[k + "Confidence"] = np.full_like(category, 0.93, np.float32)
    return rgb, v


def review(rgb, v, mode="contact"):
    return alert.reminder(rgb, v, mode=mode, experiment=alert.VERSION)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def report(name):
    return json.loads((HERE / f"pyrois_review_{name}.json").read_text("utf8"))


class ReviewTests(unittest.TestCase):
    def test_explicit_standalone_only(self):
        rgb, v = fixture()
        v["body"][70:79, :75] = 13
        v["gear"][70:79, :75] = 14
        self.assertIsNone(alert.reminder(rgb, v))
        self.assertIsNone(alert.reminder(rgb, v, experiment=alert.VERSION))
        self.assertIsNone(alert.reminder(rgb, v, mode="contact"))
        self.assertIsNone(alert.reminder(rgb, v, mode="hand", experiment="unknown"))
        self.assertIsNone(tool.run(None, None))
        answer = review(rgb, v)
        self.assertEqual({"note", "version", "state", "researchOnly"}, set(answer))
        self.assertEqual(answer["note"], alert.NOTE)
        self.assertTrue(answer["researchOnly"])
        self.assertEqual(answer["state"], "review")
        self.assertEqual(answer["version"], alert.VERSION)

    def test_no_case_for_hair_bright_colors_or_clear_lenses_alone(self):
        for b, g in ((2, 2), (11, 3), (1, 11)):
            rgb, v = fixture()
            rgb[67:94, :80] = 255
            rgb[68:70, :80] = 0
            v["body"][67:94, :80] = b
            v["gear"][67:94, :80] = g
            self.assertFalse(any(alert.decisions(rgb, v).values()))

    def test_contact_requires_evidence_and_does_not_touch_masks(self):
        rgb, v = fixture()
        v["body"][69:80, :74] = 3
        self.assertIsNone(review(rgb, v))
        v["gear"][69:80, :74] = 4
        before = copy.deepcopy(v)
        frame = rgb.copy()
        self.assertIsNotNone(review(rgb, v))
        self.assertIsNone(review(rgb, v, "hand"))
        for k, val in before.items():
            np.testing.assert_array_equal(v[k], val)
        np.testing.assert_array_equal(rgb, frame)
        # The detector's fallback ellipse is independent of landmark failure.
        self.assertIsNotNone(review(rgb, {**v, "points": np.array([])}))

    def test_nearby_hand_and_skin_overlap_are_distinct(self):
        rgb, v = fixture()
        v["body"][68:76, :23] = 13
        v["gear"][68:76, :23] = 15
        v["fingers"][68:76, :23] = True
        self.assertFalse(any(alert.decisions(rgb, v).values()))
        v["fingers"][68:76, 58:76] = True
        self.assertIsNone(review(rgb, v, "hand"))
        self.assertIsNotNone(review(rgb, v, "convergent"))
        v["body"][68:76, 58:66] = 12
        self.assertIsNotNone(review(rgb, v, "hand"))

    def test_unknown_geometry_and_unmatched_abstain(self):
        rgb, v = fixture()
        v["body"][68:76, :80] = 13
        self.assertIsNotNone(review(rgb, v))
        for k, value in {
            "det": np.full(5, np.nan),
            "window": np.array([-3, 2, 147, 152]),
            "aethon": "unknown",
            "matched": False,
            "devices": "face",
            "gearConfidence": np.array([]),
            "samePerson": np.zeros_like(v["samePerson"]),
            "fingers": np.ones_like(v["merged"]),
            "body": np.ones((2, 2), np.uint8),
        }.items():
            self.assertIsNone(review(rgb, {**v, k: value}), k)
        self.assertIsNone(review(rgb.astype(np.float32), v))
        self.assertIsNone(review(rgb, None))
        self.assertIsNone(review(None, v))


class ReportTests(unittest.TestCase):
    def test_source_and_freeze(self):
        dev = report("development")
        final = report("confirmation")
        audit = report("disjoint")
        self.assertFalse(final["enabled"] or dev["enabled"])
        for d in (dev, final, audit, report("plan")):
            self.assertEqual(d["version"], alert.VERSION)
        self.assertEqual(tool.selected(), dev["chosen"])
        self.assertEqual(alert.VERSION, "1.2.0-review.dev.3")
        self.assertEqual(audit["script"], digest(HERE / "pyrois_review_disjoint.py"))
        self.assertEqual(final["overlapCheck"], digest(HERE / "pyrois_review_disjoint.json"))
        self.assertEqual(
            audit["matcher"], digest(HERE.parents[1] / "LightPaint/training/near_duplicates.py")
        )
        for src in [dev["input"], dev["input"]["prior"]]:
            for name, value in src["sourceCode"].items():
                self.assertEqual(value, digest(HERE / name))
        self.assertEqual(audit["plan"], digest(HERE / "pyrois_review_plan.json"))
        self.assertEqual(dev["input"]["plan"], audit["plan"])
        self.assertEqual(final["seal"]["report"], digest(HERE / "pyrois_review_development.json"))
        self.assertEqual(set(dev["tieOrder"]), set(alert.MODES))

    def test_disjointness_and_case_control_sizes(self):
        d = report("disjoint")
        self.assertEqual(d["accountOverlap"] + d["workOverlap"], 0)
        self.assertEqual(d["overlap"]["crossHits"] + d["overlap"]["withinHits"], 0)
        self.assertEqual(d["remaining"], 627)
        self.assertEqual(d["oldScreened"], 3052)
        self.assertEqual(d["remaining"], d["eligible"] + sum(d["excluded"].values()))
        self.assertEqual(d["eligible"], d["visualTargets"] + d["visualControls"] + d["ambiguous"])
        self.assertEqual(
            (d["selectedPhotos"], d["selectedAccounts"], d["selectedWorks"]), (136, 136, 136)
        )
        final = report("confirmation")["outcomes"]
        self.assertEqual(d["visualTargets"], final["positive"]["scheduled"])
        self.assertEqual(d["visualTargets"] * 3, final["negative"]["scheduled"])
        for field in ("scheduled", "matched", "missing", "alerts", "silent", "accounts"):
            self.assertEqual(
                final["positive"][field],
                sum(final[k][field] for k in ("held", "worn", "hand", "multiple")),
            )

    def test_rank_uses_only_older_groups(self):
        dev = report("development")
        table = dev["development"]
        groups = ("former56", "former59", "former64")
        self.assertEqual(set(table), {*groups, "photo", "render"})
        self.assertEqual(tuple(dev["positiveSupport"][k]["screened"] for k in groups), (56, 59, 64))
        for k, n in (("photo", 36), ("render", 24)):
            self.assertTrue(all(r["scheduled"] == n for r in table[k].values()))
        for dropped in (None, *groups):
            score = {}
            for mode in alert.MODES:
                recall = mean(table[g][mode]["accountRate"] for g in groups if g != dropped)
                worst = max(table[g][mode]["frameRate"] for g in ("photo", "render"))
                score[mode] = recall - 2 * worst
                if dropped is None:
                    self.assertAlmostEqual(score[mode], dev["scores"][mode]["objective"])
            winner = max(alert.MODES, key=lambda k: score[k])
            if dropped is None:
                self.assertEqual(dev["chosen"], winner)
            else:
                row = dev["leaveOneCOSGroupOut"][dropped]
                self.assertEqual(row["chosen"], winner)
                self.assertEqual(row["heldOut"], table[dropped][winner])

    def test_denominators_and_prespecified_gates(self):
        check = report("confirmation")
        for row in check["outcomes"].values():
            self.assertEqual(row["scheduled"], row["matched"] + row["missing"])
            self.assertEqual(row["matched"], row["alerts"] + row["silent"])
            self.assertEqual(row["matched"], row["accounts"])
            if row["matched"]:
                self.assertAlmostEqual(row["alerts"] / row["matched"], row["frameRate"])
                self.assertAlmostEqual(row["frameRate"], row["accountRate"])
                low, high = row["frameWilson95"]
                self.assertTrue(0 <= low <= row["frameRate"] + 1e-12)
                self.assertTrue(row["frameRate"] - 1e-12 <= high <= 1)
            else:
                self.assertIsNone(row["frameRate"])
                self.assertIsNone(row["frameWilson95"])
        a, b = [check["outcomes"][k] for k in ("positive", "negative")]
        gates = {
            "targetSupport": a["matched"] >= 18 and a["accounts"] >= 15,
            "controlSupport": b["matched"] >= 45 and b["accounts"] >= 30,
            "targetCoverage": a["missing"] <= 0.05 * a["scheduled"],
            "controlCoverage": b["missing"] <= 0.05 * b["scheduled"],
            "frameSensitivity": a["frameRate"] >= 0.50,
            "accountSensitivity": a["accountRate"] >= 0.50,
            "frameFalseAlert": b["frameRate"] <= 0.15,
            "accountFalseAlert": b["accountRate"] <= 0.15,
        }
        self.assertEqual(check["gateChecks"], gates)
        self.assertEqual(check["promising"], all(gates.values()))


if __name__ == "__main__":
    unittest.main()
