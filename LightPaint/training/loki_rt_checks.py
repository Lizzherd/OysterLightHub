"""Offline tests of the registered silicone study. No research images needed."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from loki_fresh_data import read
from loki_rt_acquire import (
    LOCK,
    META,
    PLAN,
    TOTAL,
    body,
    config,
    objects,
    parts,
    sources,
)
from loki_rt_score import SUMMARY, contrast, detail, gate, report


def packet(data, status=206):
    r = io.BytesIO(data)
    r.headers = {"Content-Range": f"bytes 2-4/{TOTAL}"}
    r.status = status
    return r


class SourceChecks(unittest.TestCase):
    def test_rejects_full_truncated_and_extra(self):
        self.assertEqual(body(packet(b"abc"), 2, 4), b"abc")
        for p in [packet(b"abc", 200), packet(b"a"), packet(b"abcd")]:
            with self.assertRaises(ValueError):
                body(p, 2, 4)
        with self.assertRaises(ValueError):
            body(packet(b"abc"), 3, 5)

    def test_freezes_left_out_group_and_lamps(self):
        p = config()
        grid = objects(p)
        self.assertEqual(len({n for _, _, n in grid}), 9)
        self.assertNotIn(p["pilot"], [n for _, _, n in grid])
        p["translucencyCodes"] = [1, 16, 64]
        p["gritCodes"] = [20, 100, 3000]
        with self.assertRaises(ValueError):
            objects(p)
        p = config()
        lamps, inp, out = sources(p)
        self.assertEqual((len(lamps), len(inp), len(out)), (25, 5, 20))
        self.assertFalse(set(inp) & set(out))
        self.assertEqual(
            [name for block in parts(p) for name in block], [f"{i:03d}.png" for i in lamps] + META
        )
        self.assertEqual([k + 2 for k in p["starts"]], inp)

    def test_no_overwriting_changed_design(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            config(base)
            (base / PLAN.name).write_text("{}")
            with self.assertRaises(ValueError):
                config(base)


class Grid(unittest.TestCase):
    def setUp(self):
        self.p = config()
        self.v = self.p["versions"]
        self.cells = {}
        for t, r, n in objects(self.p):
            target = 7 + self.p["translucencyCodes"].index(t) * 4 + self.p["gritCodes"].index(r) * 5
            self.cells[n] = self.data(t, r, target)

    def data(self, t, r, target, n=5):
        offsets = np.asarray([2, 1, 0, 0])
        levels = np.asarray([-4, 0, 4])
        values = target + offsets[:, None] + levels
        return detail(t, r, target, np.stack([values] * n) if n else [], self.p)

    def test_equal_cells_and_no_cross_group_leakage(self):
        initial = report(self.cells, self.p)
        self.assertEqual(initial["overall"]["validInputs"], 45)
        self.assertEqual(initial["overall"]["byVersion"][self.v[0]]["mae"], 2)
        self.assertEqual(initial["endpointContrasts"]["T8"]["targetDifference"], 10)
        self.assertEqual(initial["endpointContrasts"]["R20"]["targetDifference"], 8)
        self.assertFalse(gate(initial, self.p)[self.v[-1]]["transferConcern"])
        self.cells["T1R20"]["byVersion"][self.v[-1]]["mae"] = 9
        changed = report(self.cells, self.p)
        self.assertEqual(changed["overall"]["byVersion"][self.v[-1]]["mae"], 1)
        self.assertEqual(changed["margins"]["T1"]["byVersion"][self.v[-1]]["mae"], 3)
        flags = gate(changed, self.p)
        self.assertTrue(flags[self.v[-1]]["transferConcern"])
        self.assertFalse(flags[self.v[2]]["transferConcern"])
        self.assertTrue(any("T1R20" in f for f in flags[self.v[-1]]["failures"]))

    def test_missing_inputs_preserved(self):
        self.cells["T1R20"] = self.data(1, 20, 7, 0)
        self.cells["T8R20"] = self.data(8, 20, 11, 1)
        s = report(self.cells, self.p)
        self.assertEqual(s["overall"]["usable"], 8)
        self.assertEqual(s["overall"]["repeatable"], 7)
        self.assertEqual(s["overall"]["validInputs"], 36)
        self.assertIsNone(s["cells"]["T8R20"]["byVersion"][self.v[0]]["repeatSD"])
        self.assertEqual(s["endpointContrasts"]["T1"]["versions"], {})
        self.assertTrue(gate(s, self.p)[self.v[-1]]["transferConcern"])

    def test_tie_unresolved_and_reversed(self):
        a = self.data(1, 20, 7)
        b = self.data(1, 3000, 8)
        self.assertFalse(contrast(a, b, self.p)["resolved"])
        for target in [7, 6]:
            b = self.data(1, 3000, 9)
            b["byVersion"][self.v[-1]]["meanPrediction"] = target
            self.assertFalse(contrast(a, b, self.p)["versions"][self.v[-1]]["directionAgrees"])
            self.cells["T1R3000"] = b
            self.assertTrue(gate(report(self.cells, self.p), self.p)[self.v[-1]]["transferConcern"])

    def test_support_coverage_quantiles_and_spread(self):
        for field, x in [("coverage", 0.5), ("repeatSD", 0.2), ("quantileLoss", 3)]:
            item = self.cells["T8R180"]["byVersion"][self.v[2]]
            old = item[field]
            item[field] = x
            flags = gate(report(self.cells, self.p), self.p)
            self.assertTrue(any(field in s for s in flags[self.v[2]]["failures"]))
            self.assertFalse(flags[self.v[-1]]["transferConcern"])
            item[field] = old

    def test_invalid_incomplete_grid(self):
        self.cells.pop("T1R20")
        with self.assertRaises(ValueError):
            report(self.cells, self.p)


class Packaged(unittest.TestCase):
    def test_sealed_review(self):
        plan = config()
        s = read(SUMMARY)
        self.assertEqual(s["protocol"], LOCK)
        self.assertEqual(s["model"], plan["fixedModelSha256"])
        self.assertEqual(s["photos"], 225)
        self.assertEqual(s["geometryCount"], 1)
        derived = report(s["cells"], plan)
        for k, v in derived.items():
            self.assertEqual(s[k], v)
        self.assertEqual(s["screen"], gate(derived, plan))


if __name__ == "__main__":
    unittest.main()
