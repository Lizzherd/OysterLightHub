"""Synthetic transport, geometry, grouping and report checks. No photos needed."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from loki_fresh_data import read
from loki_pi_acquire import LOCK, PLAN, TOTAL, Span, body, config, objects, sources
from loki_pi_score import SUMMARY, errors, gates, geometry, lut, np, patch, summary


class Packet(io.BytesIO):
    def __init__(self, data, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes 11-12/{TOTAL}"}


class Transport(unittest.TestCase):
    def test_rejects_whole_archive_and_wrong_offsets(self):
        self.assertEqual(body(Packet(b"ab"), 11, 12), b"ab")
        for data, status, start, end in ((b"ab", 200, 11, 12), (b"ab", 206, 10, 11), (b"a", 206, 11, 12)):
            with self.assertRaises(ValueError):
                body(Packet(data, status), start, end)

    def test_absolute_block_position(self):
        obj = Span(b"012345", 1006)
        self.assertEqual(obj.tell(), 1000)
        self.assertEqual(obj.seek(1002), 1002)
        self.assertEqual(obj.read(1), b"2")
        self.assertEqual(obj.seek(-2, 2), 1004)
        self.assertEqual(obj.read(), b"45")

    def test_changed_protocol_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            config(p)
            (p / PLAN.name).write_bytes(b"{}")
            with self.assertRaises(ValueError):
                config(p)


class Sampling(unittest.TestCase):
    def test_disjoint_light_indices(self):
        shots, inputs, targets = sources(config())
        self.assertEqual(len(shots), 25)
        self.assertEqual(len(targets), 20)
        self.assertEqual(len(inputs), 5)
        self.assertFalse(set(targets) & set(inputs))
        for start in config()["starts"]:
            self.assertEqual(len(set(range(start, start + 5)) & set(inputs)), 1)
        names = [name for _, name in objects(config())]
        self.assertEqual(len(names), 20)
        self.assertNotIn("Astro", names)
        self.assertEqual(len(set(map(geometry, names))), 15)

    def test_16bit_exposure_scale(self):
        transfer = lut()
        self.assertEqual(len(transfer), 65536)
        self.assertEqual(transfer.dtype, np.uint8)
        np.testing.assert_array_equal(transfer[[0, 32768, 65535]], [0, 188, 255])
        self.assertTrue((np.diff(transfer.astype(int)) >= 0).all())

    def test_mask_aspect_ratio_and_hole(self):
        mask = np.zeros((360, 500), np.uint8)
        mask[60:260, 50:450] = 255
        mask[135:185, 200:300] = 0
        bounds, shape, idx = patch(mask)
        self.assertEqual(shape, (320, 160))
        self.assertEqual(mask[bounds].shape, (220, 440))
        self.assertNotIn(80 * 320 + 160, idx)
        with self.assertRaises(ValueError):
            patch(mask // 255)

    def test_signed_error_and_repeat_units(self):
        pred = np.array([[[4.0, 5, 8]] * 4, [[2.0, 3, 7]] * 4])
        m = errors(5, pred)
        np.testing.assert_array_equal(m[:, 0], np.ones(4))
        np.testing.assert_array_equal(m[:, 2], np.ones(4))
        np.testing.assert_array_equal(m[:, 3], np.ones(4))

    def test_two_finishes_do_not_double_weight_a_shape(self):
        rows = [
            {"shape": name, "metrics": np.full((4, 4), v, float), "n": n}
            for name, v, n in (("common", 4, 1), ("common", 8, 5), ("other", 12, 2))
        ]
        m = summary(rows, config(), True)
        self.assertEqual(m["eligibleShapes"], 2)
        self.assertEqual(m["repeatedObjects"], 2)
        self.assertEqual(m["mae"], [9] * 4)
        self.assertEqual(m["repeatSD"], [10] * 4)

    def test_missing_support_cannot_pass(self):
        plan = config()
        empty = summary([], plan)
        s = {
            "overall": empty,
            "byGroup": {k: empty for k in plan["groups"]},
            "checkedBoundsAndOtherTasks": False,
        }
        self.assertFalse(gates(s, plan)["passed"])


class Sealed(unittest.TestCase):
    def test_public_report(self):
        plan = config()
        record = read(SUMMARY)
        self.assertEqual(record["model"], plan["fixedModelSha256"])
        self.assertEqual(record["versions"], plan["versions"])
        self.assertEqual(record["protocol"], LOCK)
        self.assertEqual(record["photos"], 500)
        self.assertEqual(record["screen"], gates(record, plan))
        for group, rows in record["byGroup"].items():
            self.assertEqual(rows["objects"], len(plan["groups"][group]))
            self.assertEqual(rows["eligibleInputs"], sum(rows["inputsPerObject"]))
        self.assertEqual(
            record["overall"]["eligibleInputs"],
            sum(t["eligibleInputs"] for t in record["byGroup"].values()),
        )


if __name__ == "__main__":
    unittest.main()
