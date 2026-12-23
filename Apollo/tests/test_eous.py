"""CPU synthetic invariants for the offline Eous study. No photos or downloads."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
import eous_data as data
from eous_diagnostics import bands
from eous_features import TERMS, positions, sparse
from eous_fit import candidate, gate
from eous_metrics import Reference, compare, contour, per_class
from eous_portability import apply
from eous_review import verify
from eous_views import alternate, approved


class EousStudy(unittest.TestCase):
    def setUp(self):
        self.plan = data.read(data.PLAN_FILE)
        y, x = np.indices((64, 96))
        self.rgb = np.stack([x * 2, y * 3, x + y], -1).astype(np.uint8)
        a = (x > 36).astype(np.uint8)
        b = (x > 40).astype(np.uint8)
        a[0, 1] = 12
        b[0, 2] = 12
        self.v = dict(
            a=a,
            b=b,
            p=np.full(a.shape, 0.8, np.float32),
            q=np.full(a.shape, 0.7, np.float32),
            f=np.zeros((192, 192), np.uint8),
            l=np.ones((192, 192), np.uint8),
        )

    def test_plan_is_pinned_and_audit_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            p = data.verified_plan(job)
            self.assertEqual(p["order"], [["train", 900], ["development", 300], ["audit", 300]])
            self.assertEqual(len(p["excludedValidationIds"]), 34)
            self.assertIn(1157, p["excludedValidationIds"])
            data.write(job / "lock.json", dict(stage="rejected"))
            with self.assertRaises(ValueError):
                approved(job)
            data.write(job / "plan.json", {})
            with self.assertRaises(ValueError):
                data.verified_plan(job)

    def test_split_index_detects_mirrors_and_byte_duplicates(self):
        d = data.Index()
        d.add(("sha", "rgb", 0, 2**64 - 1))
        self.assertEqual(d.contains(("sha", "fresh", 555, 999)), "exact")
        self.assertEqual(d.contains(("xx", "rgb", 555, 999)), "exact")
        self.assertEqual(d.contains(("xx", "yy", 0b1111, 345)), "dhash")
        self.assertEqual(d.contains(("xx", "yy", 327, 2**64 - 4)), "dhash")
        self.assertIsNone(d.contains(("aa", "bb", 31, 2**64 - 32)))

    def test_person_or_consensus_never_moves(self):
        pos = positions(self.v)
        expected = self.v["a"] != self.v["b"]
        expected[0, 1:3] = False
        np.testing.assert_array_equal(np.flatnonzero(expected), pos)
        features = sparse(self.rgb, self.v, pos)
        self.assertEqual(features.shape, (len(pos), len(TERMS)))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(features[:, :3], np.tile([0.8, 0.7, -0.1], (len(pos), 1)), atol=1e-6)
        split = sparse(self.rgb, self.v, pos[1::4])
        np.testing.assert_allclose(split, features[1::4])
        same = {**self.v, "b": self.v["a"]}
        self.assertEqual(sparse(self.rgb, same, positions(same)).shape, (0, len(TERMS)))

    def test_alternate_crops_and_weights(self):
        calls = []

        def predict(key, tile, target):
            calls.append(tile.shape)
            self.assertEqual((key, target), ("ade2", (512, 512)))
            logits = np.zeros((150, 128, 128), np.float32)
            logits[0] = 1
            logits[1] = 2 if len(calls) == 1 else 4
            logits[2] = np.arange(128, dtype=np.float32) / 128 if len(calls) == 1 else 0
            return [logits]

        def paste(z, w, h):
            self.assertEqual((w, h), (96, 64))
            np.testing.assert_allclose(z[0], 1, rtol=1e-6)
            np.testing.assert_allclose(z[1], 3, rtol=1e-6)
            # Undo the horizontal flip before mixing the logits.
            self.assertGreater(float(z[2, 0, 0]), float(z[2, 0, -1]))
            return None, None

        with patch.dict(sys.modules, {"inference": SimpleNamespace(paste_scores=paste)}):
            _, _, flip, local = alternate(SimpleNamespace(run=predict), self.rgb)
        self.assertEqual(calls, [(64, 96, 3)] + [(43, 64, 3)] * 4)
        self.assertEqual(flip.shape, (192, 192))
        self.assertTrue((local == 1).all() and (flip == 1).all())

    def test_diagnostic_bands_partition(self):
        a, b, p, q = (self.v[k] for k in ("a", "b", "p", "q"))
        truth = b.astype(np.int16)
        truth[-1] = -1
        values = dict(bands(truth, a, b, p, q))
        self.assertEqual(sum(v["pixels"] for v in values.values()), int((truth >= 0).sum()))
        self.assertEqual(sum(v["broken"] for v in values.values()), 0)
        self.assertEqual(sum(v["fixed"] for v in values.values()), int(((truth >= 0) & (a != b)).sum()))
        self.assertEqual(
            sum(v["fixedHighConfidence"] for v in values.values()), int(((truth >= 0) & (a != b)).sum())
        )

    def test_diagnostic_report(self):
        diag = data.read(TRAINING / "eous_diagnostics.json")
        self.assertEqual(diag["stage"], "development-after-lock")
        self.assertEqual(diag["images"], 300)
        for key in ("pixels", "fixed", "broken", "changed"):
            self.assertEqual(
                sum(d[key] for d in diag["bands"].values()),
                sum(d[key] for d in diag["predictedBands"].values()),
            )
        for row in [*diag["bands"].values(), *diag["predictedBands"].values()]:
            self.assertEqual(row["meanNewCorrectOnChanged"], row["fixed"] / max(1, row["changed"]))
            self.assertTrue(0 <= row["meanNewScoreOnChanged"] <= 1)
            self.assertEqual(row["fixed"] - row["broken"], row["newCorrect"] - row["rawCorrect"])
            self.assertLessEqual(row["fixed"] + row["broken"], row["changed"])
            self.assertLessEqual(row["changed"], row["pixels"])
            self.assertLessEqual(row["brokenHighConfidence"], row["broken"])
        if (TRAINING / "eous_validation.json").is_file():
            report = data.read(TRAINING / "eous_validation.json")
            self.assertEqual(report["decision"]["candidateDigest"], diag["sourceDigest"])
            self.assertEqual(report["decision"]["name"], diag["candidate"])
            for key in ("pixels", "fixed", "broken", "changed"):
                self.assertEqual(
                    sum(v[key] for v in diag["bands"].values()),
                    report["development"][diag["candidate"]][key],
                )

    def test_portability_report(self):
        summary = data.read(TRAINING / "eous_portability.json")
        self.assertEqual(summary["stage"], "development-portability-after-lock")
        self.assertEqual(summary["provider"], "CPU")
        self.assertEqual(summary["images"], 30)
        self.assertEqual(
            summary["sourceDigest"], data.read(TRAINING / "eous_diagnostics.json")["sourceDigest"]
        )
        for key, n in summary["mismatched"].items():
            self.assertEqual(n / summary["pixels"], summary["absoluteMismatchRate"][key])
        self.assertEqual(
            summary["selectedExactImages"] == summary["images"], summary["mismatched"]["selected"] == 0
        )
        self.assertGreater(summary["medianSeconds"]["total"], summary["medianSeconds"]["scene"])

    def test_numpy_gate_contract(self):
        x = sparse(self.rgb, self.v, positions(self.v))
        weights = np.zeros((1, len(TERMS)), np.float32)
        weights[0, :2] = [2.0, -2.0]
        m = dict(
            terms=TERMS,
            center=np.zeros(len(TERMS)),
            scale=np.ones(len(TERMS)),
            weights=[dict(weight=weights, bias=[0.0], silu=False)],
        )
        np.testing.assert_allclose(gate(m, x), 1 / (1 + np.exp(-0.2)), rtol=1e-6)
        with self.assertRaises(ValueError):
            gate({**m, "terms": ["wrong"]}, x)
        self.assertEqual(gate(m, x[:0]).size, 0)
        expected = self.v["a"].copy()
        where = positions(self.v)
        expected.flat[where] = self.v["b"].flat[where]
        np.testing.assert_array_equal(apply({**m, "threshold": 0.5}, self.rgb, self.v), expected)
        np.testing.assert_array_equal(apply({**m, "threshold": 0.65}, self.rgb, self.v), self.v["a"])

    def test_boundaries_exclude_unlabelled_pixels(self):
        labels = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], np.int16)
        valid = labels == 0
        self.assertEqual(contour(labels, valid).sum(), 0)
        self.assertEqual(contour(labels, np.ones_like(valid)).sum(), 6)
        truth = labels.copy()
        truth[~valid] = -1
        r = Reference(truth, labels)
        m = r.evaluate(labels, np.ones_like(labels, dtype=np.float32))
        self.assertEqual(m["size"], 6)
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["brier"], 0.0)
        self.assertEqual(m["union"][1], 0)

    def test_native_improvement_gates_and_subgroups(self):
        _, x = np.indices((40, 60))
        a = (x > 25).astype(np.uint8)
        b = (x > 35).astype(np.uint8)
        p = np.full(a.shape, 0.8, np.float32)
        ref = Reference(b.astype(np.int16), a)
        orig = ref.evaluate(a, p)
        after = ref.evaluate(b, p)
        self.assertEqual(after["fixed"], 400)
        self.assertEqual(after["broken"], 0)
        out = compare([orig] * 30, [after] * 30, self.plan, audit=True)
        self.assertTrue(out["passed"])
        self.assertEqual(out["candidate"]["mIoU"], 1.0)
        self.assertEqual(out["candidate"]["f1"], 1.0)
        self.assertEqual(out["personChanges"], 0)
        self.assertEqual(len(per_class([orig], [after])), 150)
        neutral = compare([orig] * 30, [orig] * 30, self.plan, audit=True)
        self.assertFalse(neutral["passed"])
        self.assertFalse(neutral["checks"]["auditCI"])
        self.assertGreater(
            candidate({**out, "threshold": 0.5}), candidate({**neutral, "threshold": 0.6})
        )

    def test_report_if_present(self):
        path = TRAINING / "eous_validation.json"
        if not path.is_file():
            self.skipTest("No published evaluation yet")
        report = json.loads(path.read_text("utf8"))
        locked = report["decision"]
        self.assertEqual(verify(report, self.plan)["decision"], locked["name"])
        self.assertEqual(bool(verify(report, self.plan)["passing"]), locked["pass"])
        with self.assertRaises(ValueError):
            verify({**report, "enabled": True}, self.plan)
        with self.assertRaises(ValueError):
            verify({**report, "decision": {**locked, "name": "fixed"}}, self.plan)
        self.assertEqual(locked["planDigest"], data.stamp(self.plan))
        self.assertEqual(locked["splitDigest"], data.stamp(report["source"]))
        self.assertEqual(report["source"]["content"], data.SPLIT_DIGESTS)
        self.assertFalse(report["enabled"])
        self.assertNotEqual(locked["name"], "fixed")
        self.assertEqual(report["audited"], locked["pass"])
        self.assertEqual(len(report["development"]), 11)
        for rec in report["development"].values():
            self.assertEqual(rec["images"], 300)
            self.assertEqual(rec["personChanges"], 0)
            self.assertEqual(rec["passed"], all(rec["checks"].values()))
        self.assertEqual(report["development"][locked["name"]]["passed"], locked["pass"])
        if locked["pass"]:
            self.assertEqual(report["audit"]["images"], 300)
            self.assertEqual(report["audit"]["passed"], report["eligibleForReview"])
        else:
            self.assertNotIn("audit", report)
        self.assertNotRegex(path.read_text("utf8"), r"(?i)\.jpg|\.png|\.npz|https?://|ADE_val_[0-9]+")


if __name__ == "__main__":
    unittest.main()
