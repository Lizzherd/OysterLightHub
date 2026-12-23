"""Deterministic probes of the opt-in overlap guard, no portraits or ONNX."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "training"))
import pyrois_guard as guard
import pyrois_guard_hands as hands


def sample(size=120):
    labels = np.zeros((size, size), np.uint8)
    labels[24:96, 28:94] = 1
    labels[45:51, 42:58] = 2
    labels[40:43, 40:58] = 3
    output = {
        "merged": labels,
        "face": labels.copy(),
        "samePerson": np.ones_like(labels, dtype=bool),
    }
    output["body"] = (labels > 0).astype(np.uint8)
    output["gear"] = output["body"] * 11
    for k in ("face", "body", "gear"):
        output[k + "Confidence"] = np.full_like(labels, 0.97, dtype=np.float32)
    return output


def run(view, mode="contact", fingers=None):
    return guard.propose(view, mode=mode, experiment=guard.VERSION, fingers=fingers)


class Safety(unittest.TestCase):
    def test_explicit_only_and_bad_inputs(self):
        frame = sample()
        self.assertIsNone(guard.propose(frame))
        self.assertIsNone(guard.propose(frame, mode="hands"))
        self.assertIsNone(guard.propose(frame, mode="unknown", experiment=guard.VERSION))
        self.assertIsNone(run(frame, "corroborated"))
        for key, bad in [
            ("merged", np.zeros((120, 121), np.uint8)),
            ("faceConfidence", np.full((120, 120), np.nan, np.float32)),
            ("body", np.full((120, 120), 19, np.uint8)),
            ("gear", None),
            ("samePerson", np.full((120, 120), 1, np.uint8)),
        ]:
            self.assertIsNone(run({**frame, key: bad}))
        self.assertIsNone(run({}))

    def test_hand_conflict_requires_coherence_preserves_eyes_and_input(self):
        frame = sample()
        frame["body"][44:67, 10:64] = 13
        frame["gear"][44:67, 10:64] = 14
        original = copy.deepcopy(frame)
        result = run(frame, "hands")
        self.assertGreater(np.count_nonzero(result), 120)
        self.assertFalse(result[44:52, 41:59].any())
        self.assertFalse(result[frame["merged"] == 0].any())
        for k, v in frame.items():
            np.testing.assert_array_equal(v, original[k])
        frame["samePerson"][:, 0:65] = False
        self.assertFalse(run(frame, "hands").any())

    def test_isolated_or_huge_hand_mask_rejected(self):
        for region in (np.s_[75:85, 42:48], np.s_[:, :]):
            frame = sample()
            frame["body"][region] = 13
            frame["gear"][region] = 14
            self.assertFalse(run(frame).any())

    def test_arm_extension_needs_fused_support(self):
        frame = sample()
        frame["body"][82:114, 65:76] = 12
        self.assertFalse(run(frame).any())
        frame["gear"][82:114, 65:76] = 15
        self.assertFalse(run(frame, "hands").any())
        result = run(frame)
        self.assertTrue((result[82:96, 65:76] == guard.REASONS["arm"]).all())
        self.assertFalse(result[96:].any())

    def test_spectacles_need_two_semantic_labels(self):
        frame = sample()
        frame["body"][48:53, 10:61] = 11
        self.assertFalse(run(frame).any())
        frame["gear"][48:53, 10:61] = 3
        result = run(frame)
        self.assertTrue((result[48:53, 29:40] == guard.REASONS["glasses"]).all())
        self.assertFalse(result[45:52, 42:58].any())
        frame["gearConfidence"][:] = 0.5
        self.assertFalse(run(frame).any())

    def test_additional_hand_hint_requires_semantic_support(self):
        frame = sample()
        hint = np.zeros_like(frame["merged"], dtype=bool)
        hint[68:80, 42:48] = True
        self.assertFalse(run(frame, "corroborated", hint).any())
        frame["body"][68:80, 42:48] = 12
        result = run(frame, "corroborated", hint)
        self.assertTrue((result[hint] == guard.REASONS["fingers"]).all())
        self.assertFalse(result[~hint].any())

    def test_affine_transport_and_projection(self):
        grid = hands.grid()
        self.assertEqual(grid.shape, (2016, 2))
        np.testing.assert_array_equal(grid[:2], [[4, 4], [4, 4]])
        np.testing.assert_array_equal(grid[-1], [184, 184])
        patch, affine = hands.view(
            np.zeros((260, 270, 3), np.uint8), np.array([181, 125]), 140, 224
        )
        self.assertEqual(patch.shape, (224, 224, 3))
        np.testing.assert_allclose(hands.map_grid(np.array([112, 112]), affine), [181, 125])
        where = np.s_[14:134, 16:140]
        self.assertFalse(hands.projected_fingers([], where).any())
        points = np.repeat([[70.0, 62.0]], 21, axis=0)
        points[0] = [70.0, 120.0]
        points[8] = [70.0, 31.0]
        mask = hands.projected_fingers([points], where)
        self.assertTrue(mask[25, 54])
        self.assertFalse(mask[25, 34])


if __name__ == "__main__":
    unittest.main()
