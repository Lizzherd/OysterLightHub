"""Independence and promotion rules for the two-source Phlegon study."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Apollo.training import phlegon_cross as study


def materials(count, label, confidence=0.9):
    return [
        {
            "key": "metal",
            "kind": "instance",
            "confidence": confidence,
            "share": 0.62,
            "score": 0.8,
            "n": 1000,
            "truth": 0.78,
            "luma": [40, 68, 113],
            "label": "金属",
            "coverage": 0.48,
            "author": f"{label}{j}",
            "photo": f"data/{label}/{j}",
        }
        for j in range(count)
    ]


def model(bias=0.0):
    return {
        "format": study.fit.FORMAT,
        "keys": ["metal"],
        "mode": "pooled",
        "maxChange": 0.32,
        "weights": {"bias": bias},
    }


class CrossCheck(unittest.TestCase):
    def test_mix_prioritizes_each_source_equally(self):
        a = materials(1, "a")
        a.extend([dict(a[0])] * 3)
        b = materials(9, "b")
        weights = study.mixture(a, b)
        self.assertAlmostEqual(weights[:4].sum(), weights[4:].sum())
        self.assertAlmostEqual(weights[0], 0.125)
        self.assertAlmostEqual(weights[4], 0.5 / 9)
        with self.assertRaises(ValueError):
            study.mixture(a, [dict(b[0], photo=a[0]["photo"])])
        with self.assertRaises(ValueError):
            study.separate(a, [dict(b[0], author=a[0]["author"])])

    def test_gates_do_not_trade_coverage_for_a_better_score(self):
        rows = [dict(item, truth=0.4) for item in materials(80, "a", 0.70)]
        ref = study.baselines(rows, model(), model())
        limits = study.read(study.PLAN)["gates"]
        losing = study.check(ref, model(-1.1), limits)
        self.assertGreater(losing["gainVsRaw"], 4)
        self.assertIn("coverage", losing["failed"])
        self.assertIsNone(study.rank([losing]))
        winning = study.check(ref, model(-0.4), limits)
        self.assertEqual(winning["failed"], [])
        self.assertIsNotNone(study.rank([winning, winning]))
        self.assertIsNone(study.rank([winning, losing]))

    def test_equal_building_weight_and_paired_resampling(self):
        ref = [
            study.baselines(materials(n, label, p), model(), model())
            for n, label, p in [(2, "a", 0.87), (87, "b", 0.94)]
        ]
        r = study.balanced_test(ref, model(-0.5), n=300)
        self.assertAlmostEqual(r["raw"], sum(x[-1]["raw"]["brier"] for x in ref) / 2)
        self.assertAlmostEqual(r["gainVsRaw"], r["gainVsPooledCI95"][0])
        self.assertAlmostEqual(r["gainVsRaw"], r["gainVsRawCI95"][1])
        self.assertGreater(r["gainVsRaw"], 0)

    def test_predeclared_buildings_disjoint(self):
        plan = study.read(study.PLAN)
        split = study.verify_split(plan)
        self.assertEqual(split["audit"], ["main", "elm"])
        split["train"][0] = "main"
        with self.assertRaises(ValueError):
            study.verify_split(plan)

    def test_no_label_leaks_through_features(self):
        r = materials(1, "a")[0]
        changed = dict(
            r, photo="other", author="other", truth=0, hits=1, n=42, building="test"
        )
        for mode in ["pooled", "context", "interactions"]:
            self.assertEqual(
                study.fit.features(r, mode), study.fit.features(changed, mode)
            )

    def test_both_supervised_baselines_survive_evaluation(self):
        a = materials(73, "a", 0.93)
        ref = study.baselines(a, model(-0.05), model(-0.11))
        stats = study.check(
            ref, model(-0.8), study.read(study.PLAN)["gates"], intervals=True
        )
        self.assertEqual(stats["materials"]["metal"]["groups"], 73)
        self.assertNotEqual(stats["pooled"]["brier"], stats["fixed"]["brier"])
        self.assertTrue(np.all(np.isfinite(stats["gainVsRawCI95"])))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            study.fit.dump(path, stats)
            self.assertNotIn("data/a/", path.read_text(encoding="utf8"))
