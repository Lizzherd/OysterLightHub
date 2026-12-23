"""Public, data-free integrity checks for the two published guard summaries."""

import hashlib
import json
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "training"


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def report(group):
    path = HERE / f"pyrois_guard_{group}.json"
    return json.loads(path.read_text("utf8"))


class Audit(unittest.TestCase):
    def test_lock(self):
        train = report("development")
        independent = report("confirmation")
        self.assertEqual(train["selection"], independent["selection"])
        self.assertEqual(train["signature"], independent["signature"])
        self.assertFalse(train["runtimeDefault"])
        self.assertFalse(independent["runtimeDefault"])
        lock = train["signature"]
        self.assertEqual(sha(HERE / "pyrois_guard_plan.json"), lock["protocol"])
        for name, digest in lock["hashes"].items():
            self.assertEqual(sha(HERE / name), digest)
        self.assertEqual(set(independent["result"]["metrics"]), {train["selection"]})
        self.assertEqual(train["result"]["capture"]["images"], 56)
        self.assertEqual(independent["result"]["capture"]["images"], 59)
        self.assertTrue(
            set(train["result"]["sources"]).isdisjoint(independent["result"]["sources"])
        )

    def test_control_guard_and_facial_denominator(self):
        for group in ("development", "confirmation"):
            data = report(group)["result"]
            for k, stats in data["metrics"].items():
                self.assertTrue(stats["pass"] == all(stats["gates"].values()))
                impact = data["impact"][k]
                self.assertEqual(impact["eyesHeld"], 0)
                self.assertLessEqual(impact["held"], impact["face"])
                self.assertEqual(
                    sum(
                        impact.get(n, 0)
                        for n in ("hand", "glasses", "headpiece", "accessory", "fingers", "arm")
                    ),
                    impact["held"],
                )
                for label, reading in data["summary"][k].items():
                    if not reading["frames"]:
                        continue
                    self.assertEqual(sum(reading["counts"].values()), reading["total"])
                    self.assertEqual(reading["pixelRate"], reading["count"] / reading["total"])
                    self.assertEqual(
                        sum(v[k][label]["frames"] for v in data["sources"].values()),
                        reading["frames"],
                    )
                    self.assertEqual(
                        sum(v[k][label]["authors"] for v in data["sources"].values()),
                        reading["authors"],
                    )
                    ref = data["summary"]["merged"][label]
                    self.assertEqual(reading["total"], ref["total"])
                    self.assertLessEqual(reading["count"], ref["count"])
                    interval = data["authorResampling"][k][label]
                    self.assertEqual(interval["authors"], reading["authors"])
                    self.assertTrue(
                        math.isclose(
                            100 * (ref["groupRate"] - reading["groupRate"]),
                            interval["meanPoints"],
                            abs_tol=1e-9,
                        )
                    )

    def test_shifted_samples_and_author_deletion(self):
        supplementary = report("sensitivity")
        self.assertEqual(sha(HERE / "pyrois_guard_sensitivity.py"), supplementary["scriptDigest"])
        self.assertEqual(
            sha(HERE / "pyrois_guard_development.json"), supplementary["developmentDigest"]
        )
        for group in ("development", "confirmation"):
            primary = report(group)
            self.assertEqual(supplementary["mode"], primary["selection"])
            self.assertEqual(supplementary["protocol"], primary["signature"]["protocol"])
            mode = primary["selection"]
            for label, metric in supplementary[group].items():
                ref = primary["result"]["authorResampling"][mode][label]
                self.assertEqual(metric["authors"], ref["authors"])
                self.assertAlmostEqual(metric["meanPoints"]["centre"], ref["meanPoints"])
                self.assertEqual(
                    set(metric["meanPoints"]), {"centre", "left", "right", "above", "below"}
                )
                self.assertLessEqual(metric["oneAccountRemoved"]["min"], ref["meanPoints"] + 1e-8)
                self.assertGreaterEqual(
                    metric["oneAccountRemoved"]["max"], ref["meanPoints"] - 1e-8
                )

    def test_residual_reconciliation(self):
        result = report("residuals")
        self.assertTrue(result["postHoc"])
        self.assertEqual(sha(HERE / "pyrois_guard_residuals.py"), result["scriptDigest"])
        for part in ("development", "confirmation"):
            source = report(part)
            self.assertEqual(result["mode"], source["selection"])
            for k, row in result[part].items():
                base = source["result"]["summary"]["merged"][k]
                candidate = source["result"]["summary"][result["mode"]][k]
                self.assertEqual(row["stillFacial"], candidate["count"])
                self.assertEqual(row["held"] + row["stillFacial"], base["count"])
                self.assertLessEqual(row["allThreeFacial"], row["originalFacial"])
                self.assertLessEqual(row["allThreeFacial"], row["bodyFace"])
                self.assertLessEqual(row["allThreeFacial"], row["fusedFace"])
                self.assertLessEqual(row["bodyAndGearBackground"], row["gearBackground"])
                self.assertLessEqual(row["bodyAndGearBackground"], row["bodyBackground"])

    def test_full_label_controls(self):
        report_data = report("controls")
        lock = report_data["lock"]
        self.assertEqual(lock["version"], report("confirmation")["version"])
        self.assertEqual(lock["guard"], report("confirmation")["signature"]["protocol"])
        self.assertEqual(lock["skipPerSource"], 128)
        self.assertEqual(lock["groups"], {"photo": 12, "render": 6, "renderGlasses": 6})
        for file, digest in lock["scripts"].items():
            self.assertEqual(sha(HERE / file), digest)
        for k, target in lock["groups"].items():
            row = report_data["results"][k]
            self.assertEqual(row["frames"], target)
            self.assertLessEqual(row.get("advice", 0), row.get("covered", 0))
            for key in ("Pixels", "Held"):
                self.assertEqual(
                    row.get("facial" + key, 0),
                    sum(row.get(part + key, 0) for part in ("skin", "eyes", "brows", "otherFace")),
                )
            for part in ("skin", "eyes", "brows", "otherFace", "nonFacial", "glasses"):
                self.assertLessEqual(row.get(part + "Held", 0), row.get(part + "Pixels", 0))
            self.assertLessEqual(row.get("glassesHeld", 0), row.get("nonFacialHeld", 0))

    def test_only_aggregate_results(self):
        def audit(value):
            if isinstance(value, dict):
                self.assertTrue(
                    {
                        "file",
                        "author",
                        "url",
                        "probes",
                        "det",
                        "coordinates",
                        "points",
                        "landmarks",
                        "rgb",
                    }.isdisjoint(value)
                )
                if "photo" in value:
                    self.assertEqual(set(value), {"photo", "render", "renderGlasses"})
                    self.assertTrue(
                        value["photo"] == 12
                        or isinstance(value["photo"], dict)
                        and value["photo"].get("frames") == 12
                    )
                for v in value.values():
                    audit(v)
            elif isinstance(value, str):
                self.assertNotRegex(value, r"(?i)[a-z]:[\\/]|\.png|\.jpe?g|https?://")
            elif isinstance(value, list):
                self.assertEqual(len(value), 2)
                self.assertTrue(all(isinstance(x, (int, float)) for x in value))

        for group in ("development", "confirmation", "sensitivity", "controls", "residuals"):
            audit(report(group))


if __name__ == "__main__":
    unittest.main()
