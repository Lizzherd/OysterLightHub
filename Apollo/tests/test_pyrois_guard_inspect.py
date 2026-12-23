"""No files from the private experiment are needed to verify the review API."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "training"))
import pyrois_guard_inspect as tool


class Inspect(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((180, 220, 3), np.uint8)
        self.where = np.s_[30:130, 64:164]
        labels = np.zeros((100, 100), np.uint8)
        labels[20:80, 20:80] = 1
        labels[40:45, 27:48] = 2
        body = labels.copy()
        body[39:57, :46] = 13
        self.fingers = np.zeros_like(labels, dtype=bool)
        self.capture = {
            "devices": tool.DEVICES,
            "matched": True,
            "aethon": "aethon-1.2.0",
            "body": body,
            "gear": labels.copy(),
            "face": labels.copy(),
            "merged": labels,
            "samePerson": np.ones_like(labels, dtype=bool),
        }
        for n in ("face", "body", "gear"):
            self.capture[n + "Confidence"] = np.full(labels.shape, 0.97, np.float32)

    def result(self):
        return tool.proposals(
            self.rgb, self.where, self.capture, self.fingers, experiment=tool.guard.VERSION
        )

    def test_rejects_invalid_views_before_export(self):
        self.assertIsNone(tool.run(None, None))
        self.assertIsNone(tool.run(None, None, experiment="auto"))
        self.assertIsNone(tool.proposals(self.rgb, self.where, self.capture, self.fingers))
        self.assertIsNone(
            tool.proposals(
                self.rgb,
                np.s_[0:10, 0:10],
                self.capture,
                self.fingers,
                experiment=tool.guard.VERSION,
            )
        )
        for key, value in (("aethon", "unknown"), ("matched", False), ("devices", "face")):
            good = self.capture[key]
            self.capture[key] = value
            self.assertIsNone(self.result())
            self.capture[key] = good
        self.assertEqual(tool.summarize(None)["state"], "abstained")

    def test_review_maps_to_preview_without_eye_or_source_pixels(self):
        original = self.rgb.copy()
        result = self.result()
        self.assertEqual(result.shape, self.rgb.shape[:2])
        self.assertTrue(np.all(result[81:87, 84:110] == tool.guard.REASONS["hand"]))
        self.assertFalse(np.any(result[69:76, 90:113]))
        self.assertFalse(np.any(result[:30]))
        self.assertFalse(np.any(result[:, :64]))
        np.testing.assert_array_equal(self.rgb, original)
        summary = tool.summarize(result)
        self.assertEqual(summary["reviewPixels"], sum(summary["reasons"].values()))
        self.assertNotRegex(json.dumps(summary), r"rgb|image|filename|coordinates|landmark")

    def test_control_tallies_use_only_known_pixels_of_the_same_person(self):
        from pyrois_guard_controls import impact

        valid = np.array([[1, 1, 1, 1, 1, 1, 0]], bool)
        merged = np.array([[1, 1, 1, 2, 3, 0, 1]], np.uint8)
        labels = np.array([[1, 255, 16, 4, 6, 0, 1]], np.uint8)
        truth = np.array([[1, 0, 8, 3, 2, 0, 1]], np.uint8)
        flags = np.array([[1, 1, 2, 0, 0, 0, 0]], np.uint8)
        view = {"merged": merged, "samePerson": valid}
        counts = impact(labels, truth, view, flags)
        self.assertEqual(counts["covered"], 1)
        self.assertEqual(counts["advice"], 1)
        self.assertEqual(counts["unknown"], 1)
        self.assertEqual(counts["skinHeld"], 1)
        self.assertEqual(counts["facialPixels"], 3)
        self.assertEqual(counts["facialHeld"], 1)
        self.assertEqual(counts["eyesPixels"], 1)
        self.assertEqual(counts["glassesHeld"], 1)
        self.assertEqual(counts["nonFacialPixels"], 1)
        self.assertEqual(impact(labels, truth, view, None)["advice"], 0)
        flags[0, -1] = 1
        with self.assertRaises(ValueError):
            impact(labels, truth, view, flags)

    def test_optional_mask_is_binary_and_never_overwrites(self):
        result = self.result()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "review.png"
            self.assertFalse(tool.write_mask(dest, None))
            self.assertFalse(dest.exists())
            with self.assertRaises(ValueError):
                tool.write_mask(dest.with_suffix(".jpg"), result)
            self.assertTrue(tool.write_mask(dest, result))
            data = dest.read_bytes()
            mask = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(mask, (result > 0).astype(np.uint8) * 255)
            with self.assertRaises(FileExistsError):
                tool.write_mask(dest, np.zeros_like(result))
            self.assertEqual(dest.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
