"""Check only the public COS review. Public tests need no images or detector."""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class PublishedReview(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((ROOT / "training" / "pyrois_cos_review.json").read_text("utf8"))

    def test_locked_source_and_no_automatic_switch(self):
        r = self.report
        self.assertEqual(digest(ROOT / "training" / "pyrois_cos_plan.json"), r["protocol"])
        self.assertEqual(
            digest(ROOT / "assets" / f"pyrois-{r['candidate']}.json"), r["candidateSha256"]
        )
        self.assertFalse(r["runtimeDefault"])
        self.assertFalse(r["weightsChanged"])
        self.assertEqual(r["screened"], r["detected"] + sum(r["excluded"].values()))
        self.assertEqual(r["reviewedCrops"], r["detected"])
        self.assertEqual(r["markedPhotos"], 56)
        self.assertEqual(r["emptyDisks"], 0)

    def test_aggregate_class_counts_and_unassigned_samples(self):
        r = self.report
        for key, groups in r["summary"].items():
            all_parts = groups["allOcclusions"]
            self.assertEqual(all_parts["images"], r["markedPhotos"])
            self.assertEqual(all_parts["authors"], 45)
            names = set(groups) - {"allOcclusions", "cheekControl"}
            for name, v in groups.items():
                parts = [p[key][name] for p in r["withinSource"].values()]
                for field in ("images", "authors"):
                    self.assertEqual(v[field], sum(q[field] for q in parts))
                p = v["pixels"]
                self.assertGreaterEqual(p["face"], p["skin"])
                self.assertLessEqual(p["face"] + p["unknown"], p["total"])
                self.assertAlmostEqual(v["facePixelShare"], p["face"] / p["total"])
                self.assertAlmostEqual(v["unknownShare"], p["unknown"] / p["total"])
                for field, total in p.items():
                    self.assertEqual(total, sum(q.get("pixels", {}).get(field, 0) for q in parts))
                    if name == "allOcclusions":
                        self.assertEqual(total, sum(groups[k]["pixels"][field] for k in names))
            self.assertEqual(groups["cheekControl"]["matchedClass"], "skin")
            self.assertGreater(groups["heldObject"]["unknownShare"], 0.40)

    def test_no_per_photo_content(self):
        forbidden = {
            "id",
            "file",
            "url",
            "author",
            "work",
            "det",
            "marks",
            "row",
            "coordinates",
            "landmarks",
            "paths",
            "frames",
            "points",
        }

        def visit(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden & set(value))
                for child in value.values():
                    visit(child)
            elif isinstance(value, str):
                self.assertNotRegex(value.lower(), r"(?i)[a-z]:[\\/]|\.png|\.jpe?g|https?://")

        visit(self.report)


if __name__ == "__main__":
    unittest.main()
