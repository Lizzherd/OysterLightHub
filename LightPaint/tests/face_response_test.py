"""Small synthetic invariants. No identity, photo, network or GPU required."""
from pathlib import Path
from collections import Counter
import json
import sys
import tempfile
import unittest
import numpy as np

HERE = Path(__file__).resolve().parents[1] / 'training'
sys.path.insert(0, str(HERE))
import face_response as f


class ResponseTests(unittest.TestCase):
    def test_front_basis_and_geometry(self):
        zeros = np.zeros(5)
        for name, size in (("quadratic", 8), ("cubic", 14), ("local", 29)):
            m = f.basis(name, zeros, zeros)
            self.assertEqual(m.shape, (5, size))
            np.testing.assert_allclose(m, 0, atol=1e-12)
        plate = np.arange(168, dtype=float)[None, :] + np.zeros((192, 168))
        values = f.sample(plate)
        self.assertEqual(len(values), 21)
        self.assertTrue(np.isfinite(values).all())
        for i, j in f.PAIRS:
            self.assertGreater(values[j], values[i])
        flipped = f.sample(plate[:, ::-1])
        for i, j in f.PAIRS:
            self.assertAlmostEqual(flipped[i], values[j])

    def test_scale_and_missing_information(self):
        v = np.linspace(14., 125., 21)
        np.testing.assert_allclose(f.normalize(v), f.normalize(v * 2.), atol=1e-11)
        self.assertIsNone(f.normalize(np.zeros(21)))
        v[8] = np.nan
        self.assertIsNone(f.normalize(v))

    def test_angle_split_reserves_mirror_pairs_and_subjects(self):
        people = [i for i in range(1, 40) if i != 14]
        self.assertEqual(Counter(map(f.split, people)), {"test": 10, "train": 20, "dev": 8})
        ref = np.full(21, 81.)
        lamps = {(20, 10): ref, (0, 0): ref, (-20, 10): ref, (15, 0): ref,
                 (-15, 0): np.zeros_like(ref)}
        samples = f.differences(ref, lamps, 2, 'P00')
        self.assertEqual([s["novel"] for s in samples], [True, True, False])
        self.assertTrue(np.all(np.array([p["change"] for p in samples]) == 0))
        self.assertFalse(f.differences(np.zeros_like(ref), lamps, 2, "P00"))

    def test_people_are_equal_and_control_is_training_only(self):
        def row(k, a, y):
            return dict(group=k, az=a, el=0, change=np.full(21, y).tolist())
        rows = [row(1, 35, .2), row(2, -35, -.1), row(2, -35, -.1)]
        np.testing.assert_allclose(f.arrays(rows)[-1], [.5, .25, .25])
        _, result = f.control([row(3, 35, 99.)], rows)
        np.testing.assert_allclose(result, .2, atol=1e-8)
        with self.assertRaises(ValueError):
            f.arrays([])

    def test_integrity_before_audit(self):
        with tempfile.TemporaryDirectory() as source:
            root = Path(source)
            f.save(root / "locked.json", {"selected": "bad", "policy": {}})
            with self.assertRaisesRegex(ValueError, "changed"):
                f.audit(root / "missing.json", root, None)
            with self.assertRaisesRegex(ValueError, "changed"):
                f.yale(root / "locked.json")

    def test_public_report_contains_aggregates_only(self):
        report = json.loads((HERE / "face-response-validation.json").read_text("utf8"))
        self.assertEqual(report['format'], f.PROTOCOL)
        self.assertEqual(report['policy'], f.POLICY)
        self.assertEqual(report['decision'], 'qualitative-review')
        self.assertLess(report['heldOut']['knownAngles']['gainVsNearest'], 0)
        self.assertEqual(report['transfer']['groups'], 4)
        self.assertEqual(report['train']['groups'], 20)
        self.assertEqual(len(report['choices']), len(f.CANDIDATES))
        def walk(obj):
            if isinstance(obj, dict):
                for key, val in obj.items():
                    self.assertNotIn(key, {"rows", "change", "terms", "photo", "landmarks", "group"})
                    walk(val)
            if isinstance(obj, list):
                for row in obj:
                    walk(row)
        walk(report)
