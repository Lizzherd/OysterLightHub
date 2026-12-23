"""Synthetic geometry and aggregate-only checks for independent ATR controls."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(HERE))
import pyrois_occ_hof_atr as atr


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.det = (96, 100, 76, 102, 0.95)
        self.scene = np.zeros((200, 200), np.uint8)
        self.scene[48:161, 56:135] = 11

    def test_exclusive_accessory_counts(self):
        for i, key in enumerate(atr.GROUPS):
            mask = self.scene.copy()
            if i & 1:
                mask[77:84, 69:120] = 3
            if i & 2:
                mask[29:48, 51:150] = 1
            self.assertEqual(atr.group(mask, self.det), key)

    def test_drop_arms_scarves_bags_and_weak_accessories(self):
        for category in [14, 15, 16, 17]:
            mask = self.scene.copy()
            mask[64, 96] = category
            self.assertEqual(atr.group(mask, self.det), "armBagScarf")
        for category in [1, 3]:
            mask = self.scene.copy()
            mask[1, 1] = category
            self.assertEqual(atr.group(mask, self.det), "weakAccessory")
        self.assertEqual(atr.group(np.zeros_like(self.scene), self.det), "lowCoverage")
        with self.assertRaises(ValueError):
            atr.group(np.full_like(self.scene, 22), self.det)

    def test_warning_is_descriptive_and_has_a_minimum_count(self):
        self.assertTrue(atr.summary(np.ones(35, bool))["warning"])
        self.assertIsNone(atr.summary(np.ones(34, bool))["warning"])
        self.assertIsNone(atr.summary(np.zeros(0, bool))["alertRate"])
        self.assertFalse(atr.summary(np.array([1] * 6 + [0] * 34, bool))["warning"])


class ControlsTests(unittest.TestCase):
    def test_fixed_weights_and_verified_fit_partition(self):
        stats = atr.core.read(HERE / "pyrois_occ_hof_atr_validation.json")
        locks = atr.core.read(HERE / "pyrois_occ_hof_confirm.json")
        meta = atr.core.read(HERE / "aethon_v12-validation.json")["data"]
        self.assertEqual(meta["partitions"]["fit"], atr.CFG["fit"])
        self.assertEqual(meta["manifest"], atr.CFG["manifest"])
        self.assertEqual(stats["screening"]["code"], atr.signature())
        self.assertEqual(stats["lock"], locks["lock"])
        self.assertEqual(stats["version"], locks["version"])
        self.assertFalse(stats["enabled"] or atr.CFG["enabled"])
        self.assertNotIn("rows", stats["screening"])
        self.assertNotRegex(json.dumps(stats), r"(?i)\.(jpg|png|jpeg)|https?://|[A-Z]:[\\/]")

    def test_account_for_dropped_and_repeated_frames(self):
        diag = atr.core.read(HERE / "pyrois_occ_hof_atr_validation.json")
        screen = diag["screening"]
        self.assertEqual(sum(screen["scanned"].values()), 7178)
        initial = sum(screen["scanned"].get(k, 0) for k in atr.GROUPS)
        cards = sum(screen["screen"].values())
        self.assertEqual(cards + sum(screen["exclusions"].values()), initial)
        self.assertTrue(all(0 <= x <= atr.LIMIT for x in screen["screen"].values()))
        self.assertEqual(cards - sum(screen["excludedAfterScreen"].values()), diag["all"]["frames"])
        categories = diag["groups"]
        self.assertEqual(set(categories), set(atr.GROUPS))
        for field in ("frames", "alerts"):
            self.assertEqual(
                diag["accessories"][field],
                sum(v[field] for k, v in categories.items() if k != "plain"),
            )
            self.assertEqual(diag["all"][field], sum(v[field] for v in categories.values()))
        for row in [*categories.values(), diag["accessories"], diag["all"]]:
            n = row["frames"]
            k = row["alerts"]
            self.assertEqual(row, atr.summary(np.array([1] * k + [0] * (n - k), bool)))


if __name__ == "__main__":
    unittest.main()
