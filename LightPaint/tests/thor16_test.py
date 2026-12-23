"""No downloads or GPU needed. Tests use synthetic owners, grids and scores."""

import base64
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))
from thor16_data import CLASSES, approximation, grid, plan, report_grid
from thor16_model import FEATURES, Block, predict, proxies, quantiles, training
from thor16_panel import checked_grid, selection
from thor16_release import fold, review
from thor16_review import check
from thor16_train import diagnostics, panel_metrics, score


def sample():
    ids = np.zeros((48, 96, 3), np.uint8)
    ids[:, :24, 2] = 1
    ids[:, 24:48, 2] = 2
    ids[:, 48:72, 2] = 3
    ids[:, 72:, 2] = 4
    ids[:, :, 1] = 4
    ids[:, :, 0] = 1
    ok, encoded = cv.imencode(".png", ids)
    if not ok:
        raise RuntimeError("PNG failed")
    nodes = [
        dict(id=i + 1, kind=kind, parent=parent, label=label)
        for i, (kind, parent, label) in enumerate(
            [("scene", 0, "树木"), ("scene", 0, "高楼"), ("scene", 2, "棕榈树"), ("object", 0, "房屋")]
        )
    ]
    return dict(
        format="OysterLightLab/Apollo/1",
        channels=["object", "part", "material"],
        height=48,
        width=96,
        mask=base64.b64encode(encoded).decode(),
        nodes=nodes,
    )


def block(n):
    b = Block.__new__(Block)
    b.domain = "portrait"
    b.part = "train"
    b.dim = 5
    b.group = np.array([str(i) for i in range(n)])
    b.current = np.zeros((n, 5, 3))
    b.base = np.zeros_like(b.current)
    b.controls = (b.base, b.current, (b.base + b.current) / 2)
    b.y = np.ones((n, 5))
    b.use = np.ones(n, bool)
    b.key = np.arange(n)
    b.index = np.arange(n)
    b.tokens = np.zeros((n, 64, 18), np.float32)
    b.labels = np.array(["tree"] * n)
    b.info = dict(images=n, support="test")
    b.set_counts(np.ones((n, 64), np.uint8))
    return b


class Thor16(unittest.TestCase):
    def test_public_tree_parameters(self):
        check = review()
        self.assertEqual(check["treeParameters"], 180)
        self.assertFalse(check["enabled"])
        self.assertFalse(check["rebuilt"])
        with self.assertRaises(ValueError):
            review(export=True)

    def test_fixed_tree_projection_removes_class_selector(self):
        weights = np.arange(50).reshape(5, 10) / 20
        bias = np.arange(5) - 2
        reduced, offset = fold([weights.tolist(), bias.tolist()])
        x = np.linspace(0.1, 0.9, 8)
        np.testing.assert_allclose(np.array(reduced) @ x + offset, weights @ np.r_[x, 1, 0] + bias)
        self.assertEqual(np.shape(reduced), (5, 8))
        with self.assertRaises(ValueError):
            fold([reduced, offset])
        weights[0, 0] = np.inf
        with self.assertRaises(ValueError):
            fold([weights.tolist(), bias.tolist()])

    def test_sealed_independent_decision_and_drift(self):
        from thor16_data import old
        from thor16_review import verify

        report = old.load(TRAINING / "thor16_validation.json")
        decision = verify(report)
        self.assertTrue(decision["audited"])
        self.assertEqual(decision["accepted"], ["tree"])
        self.assertFalse(decision["enabled"])
        self.assertEqual(sum(x["checkedOwnerFrames"] for x in report["panelSummary"].values()), 60)
        self.assertEqual(report["auditInputs"]["ade"]["providerCounts"], dict(cpu=78, cuda=376))
        human = report["confirmation"]["building"]["panel"]["portrait"]["owner"]
        self.assertEqual(human["covered"], 8)
        self.assertFalse(human["checks"]["support"])
        self.assertLess(human["controls"]["1.4.0"]["meanGain"], 0)
        report["confirmation"]["building"]["passed"] = True
        with self.assertRaises(ValueError):
            verify(report)

    def test_declining_the_held_out_apollo_channel_is_not_allowed(self):
        from thor16_data import old
        from thor16_review import verify

        report = old.load(TRAINING / "thor16_validation.json")
        report["panelSummary"]["portrait"]["checkedOwnerFrames"] -= 1
        with self.assertRaises(ValueError):
            verify(report)

    def test_protocol(self):
        spec = plan()
        self.assertEqual(spec["input"]["labels"], list(CLASSES))
        self.assertEqual(spec["gates"]["panelPerClass"], 16)
        self.assertEqual(spec["gates"]["minimumGroups"], 12)

    def test_owner_channel_only(self):
        report = sample()
        actual = report_grid(report).reshape(2, 8, 8)
        np.testing.assert_array_equal(actual[0, :, :2], 36)
        np.testing.assert_array_equal(actual[1, :, 2:4], 36)
        self.assertEqual(actual.sum(), 1152)
        report["nodes"].pop()
        with self.assertRaises(ValueError):
            report_grid(report)

    def test_panel_ownership_can_mask_a_valid_scene_target(self):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"OYSTER_APOLLO_DEVICE": "cpu"}):
            try:
                from regions import scan
            except ModuleNotFoundError as exc:
                if exc.name == "onnxruntime":
                    self.skipTest("Optional Apollo runtime not installed")
                raise
        raw = np.zeros((72, 144), np.uint8)
        raw[:, :48] = 4
        raw[:, 48:96] = 25
        raw[:, 96:] = 2
        certainty = np.full_like(raw, 0.87, np.float32)

        class Fake:
            adapters = False
            occluder = False

            def scene(self, rgb):
                return raw, certainty

            def instances(self, rgb):
                return [(3, 0.93, raw == 4)] if self.occluder else []

            def material(self, rgb):
                return np.zeros_like(raw), np.zeros_like(certainty)

            def faces(self, rgb):
                return []

        fake = Fake()
        rgb = np.zeros((*raw.shape, 3), np.uint8)
        proxy = approximation(raw, certainty)
        np.testing.assert_equal(report_grid(scan(fake, rgb)), proxy)
        fake.occluder = True
        actual = report_grid(scan(fake, rgb))
        self.assertTrue(proxy[0].any())
        self.assertFalse(actual[0].any())
        np.testing.assert_equal(actual[1], proxy[1])

    def test_real_owner_decoder_matches_javascript(self):
        self.assertEqual(checked_grid(sample()), report_grid(sample()).tolist())

    def test_malformed_owner(self):
        with self.assertRaises(ValueError):
            report_grid(dict(sample(), width=5))
        with self.assertRaises(ValueError):
            report_grid(dict(sample(), channels=["part", "object", "material"]))
        with self.assertRaises(ValueError):
            grid(np.ones((10, 10), np.float32))

    def test_proxy_filters_small_components_people_and_confidence(self):
        labels = np.zeros((48, 48), np.uint8)
        labels[:, :12] = 4
        labels[:, 12:24] = 25
        labels[:, 24:36] = 12
        labels[:, 36:] = 72
        confidence = np.ones(labels.shape, np.float32)
        confidence[:, 36:] = 0.28
        labels[1:3, 31:33] = 1
        result = approximation(labels, confidence)
        np.testing.assert_equal(result.sum(1), [576, 576])
        confidence[:] = np.nan
        with self.assertRaises(ValueError):
            approximation(labels, confidence)

    def test_threshold_and_frozen_fallback(self):
        b = block(3)
        x = np.zeros((3, 64), np.uint8)
        x[:, 0] = [22, 23, 24]
        b.use[-1] = False
        b.set_counts(x)
        np.testing.assert_equal(b.enabled, [False, True, False])
        out = b.shifted(np.ones((3, 5)), 1)
        np.testing.assert_equal(out[[0, 2]], b.current[[0, 2]])
        self.assertGreater(out[1, 0, 1], 0)
        self.assertFalse(b.proxy[0].any())

    def test_votes_are_spatial(self):
        x = np.zeros((2, 64, 18), np.float32)
        x[:, 0, 3] = 0.5
        x[:, 1, 3] = -0.5
        w = np.zeros((2, 64), np.uint8)
        w[0, 0] = w[1, 1] = 36
        p, q = proxies(x, w, np.zeros((2, 5)), np.asarray(CLASSES))
        np.testing.assert_equal(p[:, 0], [1, -1])
        np.testing.assert_equal(q[:, -2:], np.eye(2))
        np.testing.assert_equal(
            quantiles(np.array([[5.0, 1.0, 3.0]]), np.array([[2.0, 1.0, 1.0]])), [[1.0, 3.0, 5.0]]
        )
        w[0, 0] = 37
        with self.assertRaises(ValueError):
            proxies(x, w, np.zeros((2, 5)), np.asarray(CLASSES))

    def test_shared_training_frames_do_not_break_the_class_cap(self):
        from hashlib import sha256

        from thor16_cache import portrait_assignments

        rows = [
            dict(digest=sha256(str(i).encode()).hexdigest(), labels=["tree", "building"])
            for i in range(360)
        ]
        selected = set()
        for k in CLASSES:
            ranked = sorted(
                (r["digest"] for r in rows),
                key=lambda value: sha256(("thor16/" + k + "/" + value).encode()).hexdigest(),
            )
            selected.update(ranked[:320])
        by_key = portrait_assignments([r for r in rows if r["digest"] in selected])
        self.assertEqual(len(by_key["tree"]), 320)
        self.assertEqual(len(by_key["building"]), 320)
        self.assertEqual(set.union(*by_key.values()), selected)
        self.assertGreater(len(selected), 320)

    def test_domain_weight_and_missing_portrait_target(self):
        a, b = block(2), block(4)
        b.domain = "ade"
        b.dim = 4
        b.y = b.y[:, :4]
        (_, _, y, mask, weight), _ = training([a, b])
        self.assertFalse(y[2:, 4].any())
        self.assertFalse(mask[2:, 4].any())
        self.assertAlmostEqual(float(weight[:2].sum()), float(weight[2:].sum()))
        a.part = "audit"
        with self.assertRaises(ValueError):
            training([a])

    def test_both_heads(self):
        for width in (2, 10):
            params = [np.zeros((5, width)), np.zeros(5)]
            head = dict(terms=FEATURES[-width:], slope=params, bias=params)
            np.testing.assert_equal(predict(head, np.ones((2, 5)), np.ones((2, 10))), 0.5)
            head["terms"] = ["wrong"]
            with self.assertRaises(ValueError):
                predict(head, np.ones((2, 5)), np.ones((2, 10)))

    def test_panel_selection_does_not_use_targets(self):
        b = block(35)
        rows = [dict(digest=str(i)) for i in range(35)]
        original = selection(b, "tree", rows, 16)
        b.y[:] = -50
        b.current[:] = 200
        self.assertEqual(len(original), 16)
        self.assertEqual(original, selection(b, "tree", rows, 16))

    def test_strata_and_panel_drift_use_exact_fallback(self):
        b = block(16)
        b.use[0] = False
        b.set_counts(b.counts)
        before = b.counts.copy()
        out = b.shifted(np.ones_like(b.y), 0.5)
        extra = diagnostics(b, "tree", out)
        self.assertEqual(extra["all"]["rows"], 16)
        self.assertEqual(extra["byArea"]["referenceUnavailable"], dict(rows=1, groups=1))
        bad = out.copy()
        bad[0, 0, 1] = 10
        with self.assertRaises(ValueError):
            diagnostics(b, "tree", bad)
        support = before.copy()
        support[4:7] = 0
        values = {"tree": dict(indices=list(range(16)), counts=support.tolist())}
        pair = [np.zeros((5, 2)), np.zeros(5)]
        head = dict(terms=["tree", "building"], slope=pair, bias=pair)
        result = panel_metrics(b, values, "tree", [head, head], 1)
        self.assertEqual(result["lostSupport"], 3)
        self.assertEqual(result["gainedSupport"], 0)
        np.testing.assert_array_equal(before, b.counts)

    def test_controls_and_cutoffs(self):
        b = block(16)
        better = np.full_like(b.base, 0.25)
        stats = score(b, better, "tree", audit=True)
        self.assertTrue(stats["passed"])
        check(stats, "portrait", audit=True)
        stats["controls"]["1.4.0"]["targetGain"][0] = 0
        with self.assertRaises(ValueError):
            check(stats, "portrait", audit=True)
        b.enabled[8:] = False
        panel = score(b, better, "tree", audit=True, panel=True)
        self.assertFalse(panel["passed"])
        check(panel, "portrait", audit=True, panel=True)


if __name__ == "__main__":
    unittest.main()
