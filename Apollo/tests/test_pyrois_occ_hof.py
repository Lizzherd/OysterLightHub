"""Data-free hand-contact checks and verified aggregate calculations."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_occ_hof_audit as audit
import pyrois_occ_hof_distance as distance
import pyrois_occ_hof_fit as hand


def report(stem):
    return json.loads((HERE / f"pyrois_occ_hof_{stem}.json").read_text("utf8"))


class BehaviourTests(unittest.TestCase):
    def test_equal_volunteer_mass_within_class(self):
        y = np.array([0] * 7 + [1] * 5)
        person = np.array([0] * 6 + [1] + [0, 0] + [1] * 3)
        w = hand.masses(y, person)
        for i in (0, 1):
            for j in (0, 1):
                self.assertAlmostEqual(w[(y == i) & (person == j)].sum(), len(y) / 4)
        with self.assertRaises(ValueError):
            hand.masses(np.zeros(12), person)

    def test_rate_preserves_distinct_group_counts(self):
        r = hand.rates(np.array([1, 1, 0, 0, 0]), np.array([1, 1, 2, 2, 2]))
        self.assertEqual(r["people"], 2)
        self.assertEqual(r["alerts"], 2)
        self.assertAlmostEqual(r["frameRate"], 0.4)
        self.assertAlmostEqual(r["personRate"], 0.5)
        missing = hand.rates(np.array([]), np.array([]))
        self.assertIsNone(missing["frameRate"])
        self.assertFalse(any(hand.gates({"negative": missing, "positive": missing}).values()))

    def test_pick_restrains_spurious_mask_and_control_alerts(self):
        y = np.array([0] * 10 + [1] * 10)
        people = np.tile([1, 2], 10)
        scores = np.arange(20)
        good = hand.select(scores, y, people, np.zeros(16), np.zeros(16))
        self.assertEqual(good["selection"], 1)
        self.assertEqual(good["cutoff"], 10)
        bad = hand.select(scores, y, people, np.zeros(16), np.full(16, 21))
        self.assertEqual(bad["selection"], 0)
        self.assertEqual(bad["maskDistractors"]["alerts"], 0)

    def test_volunteer_and_frame_restrictions_are_both_enforced(self):
        y = np.array([0] * 40 + [1] * 40)
        people = np.array([1] * 35 + [2, 2, 3, 4, 4] + [5, 6, 7, 8] * 10)
        # Five false alerts are below 15% overall, but three volunteers
        # have no correct negative decisions at all.
        alert = np.array([False] * 35 + [True] * 45)
        result = hand.describe(alert, y, people)
        checks = hand.gates(result)
        self.assertTrue(checks["frameFalseRate"])
        self.assertFalse(checks["personFalseRate"])
        self.assertTrue(checks["positiveSupport"] and checks["negativeSupport"])
        self.assertFalse(hand.gates(hand.describe(alert, y, np.zeros(80)))["positiveSupport"])

    def test_expanded_ellipse_rejects_invalid_annotations(self):
        mask = np.zeros((1080, 1920), np.uint8)
        face = (512, 288, 96, 100, 0.95)
        with self.assertRaises(ValueError):
            distance.close(mask, face)
        mask[:10, :10] = 1
        self.assertFalse(distance.close(mask, face))
        mask[542:550, 1040:1045] = 1
        self.assertTrue(distance.close(mask, face))
        with self.assertRaises(ValueError):
            distance.close(mask[0], face)
        with self.assertRaises(ValueError):
            distance.group_summary(np.array([True, False]), np.arange(2), np.array([False, True]))

    def test_mask_bands_and_paired_counts(self):
        fractions = [0, 0.004, 0.05, 0.10, 0.20, 0.40, 1.0]
        rows = [
            {"label": int(p >= 0.05), "fraction": p, "person": n, "session": 1 + n % 2}
            for p in fractions
            for n in range(4)
        ]
        prior = np.arange(len(rows)) % 2 == 0
        changed = np.arange(len(rows)) % 4 == 0
        summary = audit.diagnostics(rows, prior, changed)
        self.assertEqual(
            [v["frames"] for v in summary["coveragePercent"].values()], [8, 4, 4, 4, 8]
        )
        self.assertEqual(
            summary["sameFrames"]["negative"]["cross"],
            {"priorOnly": 2, "handOnly": 0, "both": 2, "neither": 4},
        )
        self.assertTrue(summary["recording"]["1"]["positive"]["suppressed"])
        rows[0]["fraction"] = 0.005
        with self.assertRaises(ValueError):
            audit.diagnostics(rows, prior, changed)
        with self.assertRaises(ValueError):
            audit.diagnostics(rows, prior[1:], changed)

    def test_hand_version_guard(self):
        inputs = np.zeros((2, 2, hand.model.WIDTH))
        with self.assertRaises(ValueError):
            hand.logits(inputs, {"version": hand.model.VERSION})
        w = {
            "version": hand.VERSION,
            "scale": "context",
            "mean": np.zeros(hand.model.WIDTH),
            "std": np.ones(hand.model.WIDTH),
            "weight": np.ones(hand.model.WIDTH),
        }
        np.testing.assert_array_equal(hand.logits(inputs, w), np.zeros(2))
        with self.assertRaises(ValueError):
            hand.logits(inputs, {**w, "weight": np.ones(2)})


class HandReportTests(unittest.TestCase):
    def test_split_frozen_on_complete_volunteer_groups(self):
        train = report("development")
        c = report("confirm")
        self.assertFalse(train["enabled"] or c["enabled"])
        self.assertEqual(hand.EXPECTED, hand.core.digest(HERE / "pyrois_occ_hof_plan.json"))
        self.assertEqual(train["code"], hand.signature())
        self.assertEqual(c["code"], hand.signature())
        self.assertEqual(hand.CFG["prior"], hand.core.digest(HERE / "pyrois_occ_development.json"))
        self.assertEqual(c["lock"]["head"], train["head"])
        self.assertEqual(c["lock"]["candidate"], train["selected"])
        self.assertEqual(
            c["lock"]["development"], hand.core.digest(HERE / "pyrois_occ_hof_development.json")
        )
        split = train["extraction"]["split"]
        self.assertEqual(c["features"]["split"], split)
        self.assertEqual(
            [split[k]["participants"] for k in ("train", "validation", "test")], [11, 4, 5]
        )
        for desc in split.values():
            self.assertEqual(desc["images"], sum(desc["counts"].values()))
            self.assertEqual(desc["sessions"], 2 * desc["participants"])
        for row in train["parity"].values():
            self.assertLess(row["relativeResidual"], 1e-6)
            if row["maxParameterDifferenceCPU"] is not None:
                self.assertLess(row["maxParameterDifferenceCPU"], 1e-6)

    def test_validation_only_comparison(self):
        train = report("development")
        self.assertEqual(len(train["candidates"]), 9)
        for row in train["candidates"].values():
            controls = row["oldControls"]
            medical = row["maskDistractors"]
            self.assertEqual(controls["total"], 102)
            self.assertEqual(medical["total"], 131)
            fpr = [row["negative"][k] for k in ("personRate", "frameRate")]
            fpr.extend(d["alerts"] / d["total"] for d in (controls, medical))
            self.assertLessEqual(max(fpr), 0.1)
            self.assertAlmostEqual(sum(fpr), row["penalty"])
            self.assertAlmostEqual(
                (row["positive"]["frameRate"] + row["positive"]["personRate"]) / 2, row["selection"]
            )
        order = train["candidates"]
        chosen = max(order, key=lambda k: (order[k]["selection"], -order[k]["penalty"]))
        self.assertEqual(chosen, train["selected"])

    def test_post_hoc_replay_stays_on_original_controls(self):
        r = report("distance_validation")
        self.assertTrue(r["postHoc"])
        self.assertFalse(r["enabled"])
        self.assertEqual(r["primary"], hand.core.digest(HERE / "pyrois_occ_hof_confirm.json"))
        self.assertEqual(r["program"], hand.core.digest(HERE / "pyrois_occ_hof_distance.py"))
        original = report("confirm")["handAlert"]["negative"]
        rows = r["groups"].values()
        for field in ("frames", "alerts"):
            self.assertEqual(sum(v[field] for v in rows), original[field])
        for v in rows:
            self.assertGreaterEqual(v["people"], 3)
            self.assertAlmostEqual(v["frameRate"], v["alerts"] / v["frames"])

    def test_replicate_paired_rates(self):
        for phase in ("confirm", "extension"):
            if phase == "extension" and not (HERE / "pyrois_occ_hof_extension.json").exists():
                continue
            r = report("audit_" + phase)
            ref = report(phase)
            self.assertEqual(r["device"], "cpu")
            self.assertTrue(r["checkedAggregate"])
            self.assertEqual(r["procedure"], hand.core.digest(HERE / "pyrois_occ_hof_audit.py"))
            self.assertEqual(
                r["confirmation"], hand.core.digest(HERE / f"pyrois_occ_hof_{phase}.json")
            )
            self.assertEqual(r["lock"], ref["lock"])
            for key, entry in r["sameFrames"].items():
                k = entry["cross"]
                old = ref["priorAlert"][key]
                new = ref["handAlert"][key]
                self.assertEqual(sum(k.values()), new["frames"])
                self.assertEqual(k["priorOnly"] + k["both"], old["alerts"])
                self.assertEqual(k["handOnly"] + k["both"], new["alerts"])
                self.assertAlmostEqual(
                    entry["frameRateDifference"], new["frameRate"] - old["frameRate"]
                )
                self.assertEqual(
                    sum(v[key]["frames"] for v in r["recording"].values()), new["frames"]
                )
            for g in list(r["coveragePercent"].values()) + [
                v for d in r["recording"].values() for v in d.values()
            ]:
                self.assertEqual(g["suppressed"], g["people"] < 3)
                if g["suppressed"]:
                    self.assertFalse("hand" in g or "prior" in g)
            self.assertEqual(
                sum(v["frames"] for v in r["coveragePercent"].values()),
                sum(v["frames"] for v in ref["handAlert"].values()),
            )

    def test_evaluation_uses_same_pairs(self):
        for stage in ["confirm", "extension"]:
            if stage == "extension" and not (HERE / "pyrois_occ_hof_extension.json").exists():
                continue
            c = report(stage)
            self.assertEqual(c["version"], hand.VERSION)
            self.assertFalse(c["enabled"])
            self.assertEqual(c["previous"], report("confirm")["previous"])
            self.assertEqual(c["lock"], report("confirm")["lock"])
            for m in (c["features"], report("development")["extraction"]):
                if m["device"]["device"] == "cuda:0":
                    self.assertLessEqual(m["device"]["peakReservedMiB"], hand.core.CAP)
                    self.assertLessEqual(m["parityMaximum"], 0.005)
                    self.assertEqual(m["parityRows"], 15)
            if stage == "extension":
                self.assertEqual(c["features"]["split"]["extension"]["participants"], 22)
                self.assertEqual(c["features"]["split"]["extension"]["sessions"], 44)

            self.assertEqual(c["code"], hand.signature())
            self.assertEqual(c["stage"], stage)
            self.assertEqual(c["checks"], hand.gates(c["handAlert"]))
            self.assertEqual(c["promising"], all(c["checks"].values()))
            split = c["features"]["split"]["test" if stage == "confirm" else "extension"]
            for key in ("positive", "negative"):
                prior = c["priorAlert"][key]
                new = c["handAlert"][key]
                self.assertEqual(new["frames"], prior["frames"])
                self.assertEqual(new["people"], prior["people"])
                self.assertEqual(new["frames"], split["counts"].get(key, 0))
                for row in (new, prior):
                    if row["frames"]:
                        self.assertAlmostEqual(row["frameRate"], row["alerts"] / row["frames"])


if __name__ == "__main__":
    unittest.main()
