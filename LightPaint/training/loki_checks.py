"""Reproducible Loki protocol checks. No MIT or Bonn downloads are necessary."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import loki
import numpy as np
from loki_bonn import packets
from loki_hybrid import LOCK, PLAN, blend, choose, expected_bounds, fingerprint
from loki_samples import PROTOCOL, directions, source, stats


def sample(split, number):
    key = sha256(f"{split}/{number}".encode()).hexdigest()
    x, y = directions(key)
    return {
        "key": key,
        "split": split,
        "protocol": PROTOCOL,
        "building": split,
        "sources": x,
        "responses": y,
        "hashes": [sha256((key + str(i)).encode()).hexdigest() for i in x + y],
        "input": [{"q": [10, 30, 50, 70, 90, 110], "luma": {"wood": [20.0, 45.0, 60.0]}} for _ in x],
        "target": {"wood": [31.1, 47.2, 53.4, 30.0, 125.0]},
    }


class ProtocolTest(unittest.TestCase):
    def test_hybrid_intervals_and_unchanged_targets(self):
        base = np.array([[[0, 80, 470], [30, 160, 510], [1, 2, 3], [2, 3, 5], [4, 5, 6]]], dtype=float)
        for target in [[0, 0], [1, 1], [350, 380], [510, 510]]:
            for alpha in [0.5, 0.75, 1]:
                result = blend(base, np.array([target]), alpha)
                self.assertTrue(expected_bounds(result))
                np.testing.assert_array_equal(result[:, 2:], base[:, 2:])

    def test_hybrid_lock_and_tie_break(self):
        self.assertEqual(fingerprint(PLAN), LOCK)
        rows = [{"passed": False, "meanActiveGainPct": 99, "weight": 1.0}]
        self.assertEqual(choose(rows), 0)
        rows.extend(
            [
                {"passed": True, "meanActiveGainPct": 4.5, "weight": 0.75},
                {"passed": True, "meanActiveGainPct": 4.35, "weight": 0.5},
            ]
        )
        self.assertEqual(choose(rows), 0.5)
        rows[2]["meanActiveGainPct"] = 4.15
        self.assertEqual(choose(rows), 0.75)

    def test_every_scene_assigns_each_light_exactly_once(self):
        for i in range(55):
            key = "unit/" + str(i)
            x, y = directions(key)
            self.assertEqual((len(x), len(y)), (5, 20))
            self.assertEqual(sorted(x + y), list(range(25)))
            self.assertEqual(directions(key), (x, y))
        self.assertNotEqual(directions("scene-A"), directions("scene-B"))
        for i in range(30):
            partitions = packets(f"view{i}")
            ids = [n for a, b in partitions for n in a + b]
            self.assertEqual(len(set(ids)), 75)
            self.assertEqual(len(ids), 75)
            self.assertTrue(all(0 <= i < 81 for i in ids))

    def test_duplicate_and_swapped_data_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)

            def write(row):
                (dest / (row["split"] + ".ndjson")).write_text(json.dumps(row) + "\n", "utf8")

            with (
                patch.object(loki, "SIZES", {"train": 1, "validation": 1}),
                patch.object(loki, "SPLITS", {"train": {"train"}, "validation": {"validation"}}),
            ):
                train = sample("train", 0)
                write(train)
                val = sample("validation", 0)
                write(val)
                self.assertEqual(len(loki.load(dest)[0]), 2)
                for defect in ("directions", "samePhoto", "reusedScene", "building", "badInput"):
                    row = sample("validation", 0)
                    if defect == "directions":
                        row["responses"][0] = row["sources"][0]
                    if defect == "samePhoto":
                        row["hashes"][0] = train["hashes"][3]
                    if defect == "reusedScene":
                        row["key"] = train["key"]
                    if defect == "building":
                        row["building"] = "train"
                    if defect == "badInput":
                        row["input"][1]["luma"]["wood"] = [98, 70, 20]
                    write(row)
                    with self.subTest(defect=defect), self.assertRaises(ValueError):
                        loki.load(dest)

    def test_targets_do_not_change_input(self):
        r = sample("train", 1)
        first = loki.matrix([r], {})
        r["target"]["wood"] = [10.0, 20.0, 80.0, 11.0, 200.0]
        second = loki.matrix([r], {})
        self.assertTrue(np.array_equal(first["x"], second["x"]))
        self.assertFalse(np.array_equal(first["y"], second["y"]))

    def test_uniform_exposure_change_does_not_invent_reflection(self):
        mask = {"glass": np.arange(64 * 64)}
        v = [np.full((64, 64), i, np.uint8) for i in range(40, 140, 5)]
        measured = stats(v, mask)["glass"]
        self.assertEqual(measured[:4], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(measured[4], 87.5)
        rgb = np.repeat(v[3][:, :, None], 3, axis=2)
        self.assertEqual(source(rgb, mask), {"q": [55] * 6, "luma": {"glass": [55.0, 55.0, 55.0]}})
        with self.assertRaises(ValueError):
            stats(v[:19], mask)

    def test_equal_weight_by_building_not_by_frame_count(self):
        area_data = {"building": np.array(["a"] * 50 + ["b"]), "y": np.zeros((51, 5))}
        pred = np.zeros((51, 5, 3))
        pred[-1] = 30
        stats = loki.metrics(area_data, pred)
        np.testing.assert_array_equal(stats["mae"], np.full(5, 15.0))

    def test_reject_adverse_validation_even_if_average_is_good(self):
        def record(avg, each):
            return {
                "mae": np.array(avg, dtype=float),
                "pinball": np.array(avg, dtype=float) * 0.4,
                "each": {i: np.array([[v] * 5]) for i, v in enumerate(each)},
            }

        base = record([10] * 5, [10, 10, 10])
        good = record([7] * 5, [7, 8, 7])
        self.assertTrue(all(loki.gates(good, base, base).values()))
        for score in [
            record([1, 1, 1, 12, 1], [1, 2, 3]),
            record([3] * 5, [1, 2, 12]),
            record([9.95] * 5, [8, 9, 8]),
        ]:
            self.assertFalse(all(loki.gates(score, base, base).values()))


if __name__ == "__main__":
    unittest.main()
