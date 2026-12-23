"""No raw images or local weights are needed to verify the prop selector."""

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_prop as p


def fixture():
    size = 162
    frame = np.full((size, size, 3), 127, np.uint8)
    category = np.zeros((size, size), np.uint8)
    category[24:138, 24:138] = 1
    category[70:75, 46:64] = 2
    view = {
        "face": category.copy(),
        "merged": category,
        "samePerson": np.ones_like(category, bool),
        "gear": np.where(category > 0, 11, 0).astype(np.uint8),
        "body": np.where(category > 0, 1, 0).astype(np.uint8),
        "det": np.array([81.0, 81.0, 100.0, 108.0, 0.98]),
        "window": np.array([0, 0, size, size]),
        "points": np.array([[57, 66], [103, 66], [82, 85], [65, 107], [98, 107]], float),
    }
    for key in ("face", "body", "gear"):
        view[key + "Confidence"] = np.full_like(category, 0.94, np.float32)
    return frame, view


def run(rgb, view, mode="linked"):
    return p.propose(p.evidence(view, rgb), None, mode=mode, experiment=p.VERSION)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class PropTests(unittest.TestCase):
    def test_opt_in_only(self):
        rgb, v = fixture()
        frame = p.evidence(v, rgb)
        self.assertIsNone(p.propose(frame, None, mode="linked"))
        self.assertIsNone(p.propose(frame, None, experiment=p.VERSION))
        self.assertIsNone(p.propose(None, None, mode="linked", experiment=p.VERSION))
        self.assertFalse(run(rgb, v).any())
        self.assertEqual(len(p.NAMES), 23)
        self.assertEqual(len(set(p.NAMES)), len(p.NAMES))

    def test_geometric_eye_protection_independent_of_semantic_labels(self):
        rgb, v = fixture()
        v["body"][:82, 40:57] = 3
        v["gear"][:82, 40:57] = 4
        result = run(rgb, v)
        self.assertFalse(result[56:80, 40:57].any())
        self.assertTrue(result[25:46, 40:57].all())
        v["points"] = np.array([])
        self.assertFalse(run(rgb, v).any())

    def test_lips_guard_works_with_and_without_confident_landmarks(self):
        rgb, v = fixture()
        v["body"][92:, 72:88] = 3
        v["gear"][92:, 72:88] = 4
        self.assertFalse(run(rgb, v)[103:112, 72:88].any())
        v["points"] = np.array([])
        self.assertFalse(run(rgb, v)[103:112, 72:88].any())

    def test_anchoring_tissue_scope_and_read_only_arrays(self):
        rgb, v = fixture()
        v["body"][91:108, 26:42] = 3
        v["gear"][91:108, 26:42] = 4
        self.assertFalse(run(rgb, v).any())
        self.assertTrue(run(rgb, v, "agreement").any())
        v["body"][91:108, 12:42] = 3
        # One parser can establish continuity to the outside, but each
        # proposed facial pixel must still have support from both parsers.
        attached = run(rgb, v)
        self.assertFalse(attached[:, :26].any())
        self.assertTrue(attached[91:108, 26:42].all())
        v["gear"][91:108, 26:42] = 11
        self.assertFalse(run(rgb, v).any())
        v["gear"][91:108, 12:42] = 4
        before = copy.deepcopy(v)
        result = run(rgb, v)
        self.assertTrue(result[91:108, 24:42].all())
        self.assertFalse(result[:, 0:24].any())
        for k, item in before.items():
            np.testing.assert_array_equal(v[k], item)
        v["samePerson"][:, :42] = False
        self.assertFalse(run(rgb, v).any())
        v["samePerson"][:, :42] = True
        v["gear"][:] = 4
        v["body"][:] = 3
        self.assertFalse(run(rgb, v).any())

    def test_bad_geometry_bad_scores_and_nonfinite_weights(self):
        rgb, v = fixture()
        with self.assertRaises(ValueError):
            p.evidence({**v, "window": np.array([0, 0, 161, 158])}, rgb)
        bad = copy.deepcopy(v)
        bad["gearConfidence"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            p.evidence(bad, rgb)
        X = p.evidence(v, rgb)
        for bad in ({"coef": [0], "intercept": 0}, {"coef": [1] * 23, "intercept": np.inf}):
            with self.assertRaises(ValueError):
                p.propose(X, bad, mode="score60", experiment=p.VERSION)


def report(name):
    return json.loads((HERE / f"pyrois_prop_{name}.json").read_text("utf8"))


class ReportTests(unittest.TestCase):
    def test_linked_preview_research_tool(self):
        import pyrois_prop_inspect as ui

        self.assertEqual(ui.MODE, report("confirmation")["seal"]["choice"])
        rgb, v = fixture()
        v.update(
            matched=True,
            devices="ade2,clothes,face,human,locator,material,objects",
            aethon="aethon-1.2.0",
        )
        self.assertIsNone(ui.run(None))
        self.assertIsNone(ui.preview(rgb, v))
        self.assertIsNone(ui.preview(rgb, v, experiment=p.VERSION))
        v["body"][91:108, 12:42] = 3
        v["gear"][91:108, 12:42] = 4
        result = ui.preview(rgb, v, experiment=p.VERSION)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result, run(rgb, v))
        self.assertIsNone(ui.preview(rgb, {**v, "matched": False}, experiment=p.VERSION))
        self.assertIsNone(
            ui.preview(rgb, {**v, "window": np.array([-1, 0, 161, 162])}, experiment=p.VERSION)
        )
        self.assertIsNone(ui.preview(rgb, {**v, "devices": "face"}, experiment=p.VERSION))

    def test_protocol_and_disjointness(self):
        disjoint = report("disjoint")
        self.assertEqual(disjoint["selectedPhotos"], 64)
        self.assertEqual(disjoint["selectedAuthors"], 63)
        self.assertEqual(disjoint["authorsOverlap"] + disjoint["worksOverlap"], 0)
        self.assertEqual(disjoint["overlap"]["crossHits"] + disjoint["overlap"]["withinHits"], 0)
        self.assertEqual(disjoint["plan"], digest(HERE / "pyrois_prop_plan.json"))
        self.assertEqual(disjoint["script"], digest(HERE / "pyrois_prop_disjoint.py"))
        self.assertEqual(
            disjoint["matcher"],
            digest(HERE.parents[1] / "LightPaint" / "training" / "near_duplicates.py"),
        )
        dev = report("development")
        confirm = report("confirmation")
        self.assertEqual(dev["fit"]["provenance"]["plan"], disjoint["plan"])
        for name, sha in dev["fit"]["provenance"]["sourceCode"].items():
            self.assertEqual(sha, digest(HERE / name))
        self.assertEqual(confirm["seal"]["report"], digest(HERE / "pyrois_prop_development.json"))
        self.assertEqual(dev["version"], p.VERSION)
        self.assertEqual(confirm["version"], p.VERSION)
        self.assertFalse(dev["enabled"] or confirm["enabled"])

    def test_selection_and_separation(self):
        dev = report("development")
        check = report("confirmation")
        fit = dev["fit"]["rows"]
        self.assertEqual(fit["cosFrames"], 56)
        self.assertEqual(fit["labelFrames"], 24)
        self.assertEqual(dev["sparse"]["support"]["frames"], 59)
        self.assertEqual(check["sparse"]["support"]["frames"], 64)
        self.assertEqual(check["sparse"]["support"]["authors"], 63)
        self.assertEqual(set(dev["scores"]), set(p.MODES))
        self.assertEqual(len(dev["experiment"]["coef"]), p.W)
        self.assertLess(dev["experiment"]["objectiveEnd"], dev["experiment"]["objectiveStart"])
        drift = dev["experiment"]["cpuParameterDelta"]
        if drift is not None:
            self.assertLess(drift, 1e-6)
        for t in dev["scores"].values():
            self.assertAlmostEqual(
                t["objective"], t["points"] - 5 * t["controlLoss"] - 3 * t["maxDenseLoss"]
            )
        winner = max(p.MODES, key=lambda k: dev["scores"][k]["objective"])
        self.assertEqual(winner, dev["chosen"])
        self.assertEqual(winner, check["seal"]["choice"])
        self.assertEqual(set(check["sparse"]["summary"]), {winner, "guard1", "merged"})
        self.assertEqual(check["full"]["counts"]["photo"]["frames"], 24)
        self.assertEqual(check["full"]["counts"]["render"]["frames"], 12)

    def test_support_and_effect_sizes(self):
        check = report("confirmation")
        mode = check["seal"]["choice"]
        summary = check["sparse"]["summary"]
        baseline = summary["merged"]
        gates = check["gateChecks"]
        self.assertEqual(check["positiveEvidence"], all(gates.values()))
        for label, value in summary[mode].items():
            base = baseline[label]
            self.assertEqual(value["frames"], base["frames"])
            self.assertEqual(value["authors"], base["authors"])
            if not value["frames"]:
                continue
            self.assertEqual(value["total"], base["total"])
            self.assertLessEqual(value["count"], base["count"])
            delta = 100 * (base["accountRate"] - value["accountRate"])
            self.assertAlmostEqual(delta, check["sparse"]["paired"][mode][label]["points"])
            if label in ("cheek", "eye", "lip"):
                self.assertEqual(gates[label], value["frames"] >= 10 and delta <= 1)
        reduced = summary[mode]["object"]["accountRate"]
        self.assertEqual(
            gates["overMerged"], 100 * (baseline["object"]["accountRate"] - reduced) >= 10
        )
        self.assertEqual(
            gates["overPrevious"], 100 * (summary["guard1"]["object"]["accountRate"] - reduced) >= 5
        )
        for source, views in check["full"]["impact"].items():
            for part in ("facial", "eye"):
                n = views[mode][part + "Total"]
                lost = views[mode][part + "Held"]
                self.assertGreater(n, 0)
                self.assertEqual(gates[source + "_" + part], lost <= n * 0.005)
                self.assertEqual(views["guard1"][part + "Total"], n)

    def test_no_source_data_in_aggregates(self):
        def visit(o):
            if isinstance(o, dict):
                self.assertTrue(
                    {
                        "author",
                        "id",
                        "file",
                        "path",
                        "coordinates",
                        "det",
                        "landmark",
                        "pointsRaw",
                        "rgb",
                        "box",
                        "pixels",
                        "window",
                        "url",
                        "work",
                    }.isdisjoint(o)
                )
                for value in o.values():
                    visit(value)
            elif isinstance(o, list):
                self.assertIn(len(o), (2, p.W))
                self.assertTrue(all(isinstance(v, (int, float)) for v in o))
            elif isinstance(o, str):
                self.assertNotRegex(o, r"(?i)[a-z]:[\\/]|\.png|\.jpe?g|https?://")

        for k in ("development", "confirmation", "disjoint"):
            visit(report(k))


if __name__ == "__main__":
    unittest.main()
