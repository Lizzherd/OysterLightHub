"""A region is one observation, even if it contains thousands of pixels."""

import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Apollo import phlegon_region as model
from Apollo.training import phlegon_fit_regions as train


def sample(**update):
    base = {
        "key": "wood",
        "confidence": 0.8,
        "kind": "instance",
        "score": 0.69,
        "label": "桌子",
        "share": 0.53,
        "luma": [42.0, 84.0, 177.0],
        "coverage": 0.94,
        "hits": 100,
        "n": 200,
        "claim": 380,
        "area": 716,
        "author": "a",
        "photo": "x",
        "truth": 0.5,
    }
    return {**base, **update}


def params(**update):
    return {
        "format": model.FORMAT,
        "maxChange": 0.32,
        "mode": "context",
        "keys": ["wood"],
        "weights": {"bias": -10.0, **update},
    }


class RegionStudy(unittest.TestCase):
    def test_ignores_unseen_objects_person_and_conflicts(self):
        m = params()
        self.assertEqual(model.score(sample(), m), 0.48)
        for opts in [{"kind": k} for k in ("person", "part", "surface")] + [
            {"conflict": True},
            {"key": "painted"},
            {"share": 0.069},
        ]:
            self.assertEqual(model.score(sample(**opts), m), 0.8)
        self.assertLessEqual(model.score(sample(confidence=0.94), params(bias=20)), 1.0)

    def test_targets_and_label_coverage_are_invisible_to_the_model(self):
        a = sample()
        b = sample(
            hits=7, n=300, truth=0.02, author="b", photo="y", area=11000, claim=5500
        )
        for mode in model.MODES:
            self.assertEqual(model.features(a, mode), model.features(b, mode))
        self.assertEqual(model.score(a, params()), model.score(b, params()))

    def test_weights_keep_author_photo_region_order(self):
        actual = train.weights(
            [sample(), sample(), sample(photo="y"), sample(author="b", photo="z")]
        )
        np.testing.assert_allclose(actual, [0.125, 0.125, 0.25, 0.5])
        m = train.metrics([sample()], [0.8])
        self.assertAlmostEqual(m["brier"], 0.5 * 0.2**2 + 0.5 * 0.8**2)
        self.assertAlmostEqual(m["ece"], 0.3)
        self.assertEqual(m["trusted"]["precision"], 0.5)
        self.assertEqual(m["strong"]["mass"], 1.0)

    def test_shared_author_aborts_before_any_audit_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "claims").mkdir()
            (root / "claims" / "2.json").write_text("deliberately invalid")

            def create(uid):
                (root / "sources.ndjson").write_text(
                    "\n".join(
                        json.dumps(r)
                        for r in [
                            {"id": 1, "uid": 3, "split": "train"},
                            {"id": 2, "uid": uid, "split": "audit"},
                        ]
                    )
                )

            x = {
                "sourceHash": "c" * 64,
                "split": "train",
                "group": sha256(b"3").hexdigest(),
                "claims": [sample()],
            }
            (root / "claims" / "1.json").write_text(json.dumps(x))
            create(4)
            splits, counts = train.read(root, ["train"])
            self.assertEqual(list(splits), ["train"])
            self.assertEqual(counts, {"train": 1})
            create(3)
            with self.assertRaisesRegex(ValueError, "shared author"):
                train.read(root, ["train"])

    def test_unsupported_and_malformed_claims(self):
        self.assertNotIn("painted", train.CROSSWALK.values())
        with self.assertRaises(ValueError):
            train.metrics([sample()], [float("nan")])
        with self.assertRaises(ValueError):
            model.score(sample(), {**params(), "format": "bad"})

    def test_locked_model_digest_and_export(self):
        path = Path(__file__).resolve().parents[1] / "training"
        bundle = json.loads(
            (path / "phlegon_region_validation.json").read_text(encoding="utf8")
        )
        r = bundle["v20"]
        self.assertEqual(r["sha"], bundle["transfer"]["candidateSha"])
        self.assertEqual(r["sha"], bundle["v21"]["fixedSha"])
        self.assertEqual(r["policy"], train.RULE)
        if "audit" in r:
            self.assertTrue(r["selected"])
            self.assertIn(
                r["selected"],
                [z["version"] for z in r["candidates"] if z["dev"]["passed"]],
            )
            self.assertGreaterEqual(
                r["audit"]["n"]["authors"], r["policy"]["minAuditAuthors"]
            )
            self.assertTrue(r["audit"]["passed"] == (r["decision"] == "transfer-check"))


if __name__ == "__main__":
    unittest.main()
