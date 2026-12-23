"""Offline behaviour and aggregate checks. No research data, GPU or PyTorch required."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_occ_fit as fit
import pyrois_occ_inspect as ui
import pyrois_occ_model as model


def report(name):
    return json.loads((HERE / f"pyrois_occ_{name}.json").read_text("utf8"))


def fixture(scale="close", kind="binary"):
    width = model.WIDTH * (2 if scale == "both" else 1)
    p = {
        "kind": kind,
        "scale": scale,
        "version": model.VERSION,
        "weight": np.zeros((width, 3)),
        "mean": np.zeros(width),
        "std": np.ones(width),
        "cutoff": 0.1,
    }
    p["weight"][0, 0] = 1
    p["weight"][0, 2] = 2
    x = np.zeros((1, 2, model.WIDTH), np.float32)
    x[:, :, 0] = 1.0
    return x, p


class HeadTests(unittest.TestCase):
    def test_requires_explicit_selection_and_no_file_writes(self):
        x, p = fixture()
        self.assertIsNone(ui.predict(None, None))
        self.assertIsNone(ui.run(None, None))
        self.assertIsNone(model.reminder(x, p))
        self.assertIsNone(model.reminder(x, p, experiment="other"))
        ans = model.reminder(x, p, experiment=model.VERSION)
        self.assertEqual(set(ans), {"version", "state", "researchOnly", "note"})
        self.assertEqual(ans["state"], "review")
        self.assertTrue(ans["researchOnly"])
        self.assertIsNone(model.reminder(-x, p, experiment=model.VERSION))
        np.testing.assert_array_equal(x, fixture()[0])

    def test_silence_on_invalid_head_or_input(self):
        x, p = fixture()
        for k, v in {
            "weight": np.full((960, 3), np.nan),
            "mean": np.ones(16),
            "cutoff": np.inf,
            "scale": "wide",
            "kind": "any",
            "std": np.zeros(960),
            "version": "other",
        }.items():
            self.assertIsNone(model.reminder(x, {**p, k: v}, experiment=model.VERSION), k)
        self.assertIsNone(model.reminder(x[0], p, experiment=model.VERSION))
        self.assertIsNone(model.reminder(x * np.nan, p, experiment=model.VERSION))
        self.assertIsNone(model.reminder(None, p, experiment=model.VERSION))

    def test_scales_outputs_and_reflections(self):
        rng = np.random.default_rng(6142)
        rgb = rng.integers(0, 256, (192, 192, 3), np.uint8)
        views = list(model.views(rgb))
        self.assertEqual(len(views), 4)
        self.assertEqual(views[0].shape, (224, 224, 3))
        for k in (0, 2):
            np.testing.assert_array_equal(views[k][:, ::-1], views[k + 1])
        with self.assertRaises(ValueError):
            list(model.views(rgb.astype(float)))
        for scale in model.SCALES:
            x, p = fixture(scale)
            binary = model.apply(x, p)
            split = model.apply(x, {**p, "kind": "maxTypes"})
            self.assertAlmostEqual(split[0], 2 * binary[0])
            self.assertTrue(model.decision(x, p)[0])

    def test_balanced_fit_and_no_positive_validation_class_leak(self):
        classes = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        weights, out = fit.targets(classes)
        for i in range(4):
            self.assertAlmostEqual(sum(weights[classes == i]), len(classes) / 4)
        np.testing.assert_allclose(weights @ out, np.zeros(3), atol=1e-12)
        y = np.array([0, 1, 2, 3, 0, 1])
        scores = np.array([0.2, 0.4, 0.3, 0.8, 0.7, 0.9])
        field = np.array(["validation"] * 4 + ["calibration"] * 2)
        best = fit.choose(scores, field, y)
        self.assertAlmostEqual(best["cutoff"], 0.8)
        self.assertAlmostEqual(best["selection"], 2 / 3)
        with self.assertRaises(ValueError):
            fit.choose(scores, np.full(6, "validation"), y)


class OccReportTests(unittest.TestCase):
    def test_sources_and_version_lock(self):
        dev = report("development")
        check = report("confirmation")
        self.assertFalse(dev["enabled"] or check["enabled"])
        self.assertEqual(dev["source"], fit.code())
        self.assertEqual(check["features"]["source"], fit.code())
        self.assertEqual(check["script"], fit.digest(HERE / "pyrois_occ_audit.py"))
        self.assertEqual(check["metrics"], fit.digest(HERE / "pyrois_review_audit.py"))
        self.assertEqual(check["lock"]["head"], dev["readoutHash"])
        self.assertEqual(
            check["lock"]["development"], fit.digest(HERE / "pyrois_occ_development.json")
        )
        self.assertEqual(dev["features"]["weight"], model.WEIGHT)
        self.assertEqual(report("plan")["prior"], fit.digest(HERE / "pyrois_review_plan.json"))
        self.assertEqual(fit.GROUPS, check["lock"]["groups"])
        self.assertEqual(fit.GROUPS, dev["features"]["groups"])
        self.assertEqual(model.VERSION, check["version"])
        for stats in [check["features"], dev["features"]]:
            if stats["backend"]["device"] == "cuda:0":
                self.assertLessEqual(stats["backend"]["peakReservedMiB"], fit.CAP)
                self.assertLessEqual(stats["maxDescriptorDifference"], 0.005)
        for eq in dev["parity"].values():
            self.assertLess(eq["residual"], 1e-6)
            if eq["maxParameterDifferenceCPU"] is not None:
                self.assertLess(eq["maxParameterDifferenceCPU"], 1e-6)

    def test_group_totals_and_selection(self):
        dev = report("development")
        pre = dev["cohorts"]
        sizes = pre["selection"]
        self.assertEqual(sum(sizes[k]["count"] for k in fit.DEV), dev["features"]["rows"])
        check = report("confirmation")
        self.assertEqual(sum(sizes[k]["count"] for k in fit.TEST), check["features"]["rows"])
        for key, row in pre["input"]["counts"].items():
            kept = (
                sum(sizes[p]["count"] for p in ("train", "validation", "provider_test"))
                if key == "provider"
                else sizes[key]["count"]
            )
            rejected = sum(n for k, n in row.items() if k != "source") + pre["duplicates"].get(
                key, 0
            )
            self.assertEqual(kept + rejected, row["source"])
        self.assertEqual(len(dev["candidates"]), 18)
        for row in dev["candidates"].values():
            vals = [d["alerts"] / d["total"] for d in row["gates"]]
            self.assertLessEqual(max(vals[-2:]), 0.10)
            self.assertAlmostEqual(row["selection"], sum(vals[:3]) / 3)
            self.assertAlmostEqual(row["penalty"], sum(vals[3:]))
        modes = dev["candidates"]
        choice = max(modes, key=lambda k: (modes[k]["selection"], -modes[k]["penalty"]))
        self.assertEqual(choice, dev["selected"])
        self.assertEqual(choice, check["lock"]["choice"])
        self.assertEqual(dev["features"]["groups"], check["features"]["groups"])

    def test_cos_denominators_and_gate(self):
        report_data = report("confirmation")
        summary = report_data["outcomes"]
        gates = report_data["gates"]
        self.assertEqual(report_data["promising"], all(gates.values()))
        self.assertEqual(gates["maskSupport"], summary["mask"]["matched"] >= 25)
        self.assertEqual(gates["maskSensitivity"], summary["mask"]["frameRate"] >= 0.5)
        source = report_data["sourceCounts"]
        self.assertEqual(source["cards"], sum(source["visual"].values()))
        self.assertEqual(source["afterFilter"], sum(source["detection"].values()))
        by = summary["cos"]
        a, b = by["positive"], by["negative"]
        self.assertEqual(a["scheduled"], 53)
        self.assertEqual(a["accounts"], 43)
        self.assertEqual(b["matched"], 162)
        self.assertEqual(b["accounts"], 162)
        self.assertEqual(gates["frameSensitivity"], a["frameRate"] >= 0.5)
        self.assertEqual(gates["accountSensitivity"], a["accountRate"] >= 0.5)
        self.assertEqual(gates["frameFalseAlert"], b["frameRate"] <= 0.15)
        self.assertEqual(gates["accountFalseAlert"], b["accountRate"] <= 0.15)
        for k in ("matched", "silent", "alerts"):
            self.assertEqual(a[k], sum(by[v][k] for v in ("hand", "held", "worn", "multiple")))
            for category in ("positive", "negative"):
                self.assertEqual(
                    by[category][k], sum(s[category][k] for s in report_data["platforms"].values())
                )
        for series in (summary["provider_test"], by, {"mask": summary["mask"]}):
            for row in series.values():
                self.assertEqual(row["alerts"] + row["silent"], row["matched"])
                self.assertEqual(row["matched"] + row["missing"], row["scheduled"])
                self.assertAlmostEqual(row["alerts"] / row["matched"], row["frameRate"])
                lo, hi = row["frameWilson95"]
                self.assertTrue(0 <= lo <= row["frameRate"] + 1e-12)
                self.assertTrue(row["frameRate"] - 1e-12 <= hi <= 1)

    def test_previous_baseline_pairing(self):
        pair = report("paired")
        self.assertEqual(pair["confirmation"], fit.digest(HERE / "pyrois_occ_confirmation.json"))
        self.assertEqual(pair["script"], fit.digest(HERE / "pyrois_occ_audit.py"))
        self.assertEqual(pair["priorCode"], fit.digest(HERE / "pyrois_review_alert.py"))
        self.assertEqual(
            pair["priorRule"], fit.read(HERE / "pyrois_review_confirmation.json")["seal"]["choice"]
        )
        self.assertFalse(pair["enabled"])
        for key, counts in pair["paired"].items():
            for name, column in [("old", "onlyPrior"), ("new", "onlyNew")]:
                rate = pair[name][key]
                self.assertEqual(rate["scheduled"], sum(counts.values()))
                self.assertEqual(rate["missing"], counts.get("missing", 0))
                self.assertEqual(rate["alerts"], counts.get("both", 0) + counts.get(column, 0))


if __name__ == "__main__":
    unittest.main()
