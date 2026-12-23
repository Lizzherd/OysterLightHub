"""In-memory examples and synthetic masks. Does not require local study photographs."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from thor17_data import PLAN, SPEC, data, office, old, screen
from thor17_diagnostic import CATEGORIES, aggregate, assigned, size_effect
from thor17_evaluate import (
    ORDER,
    by_group,
    change,
    criteria,
    decide,
    score,
    verify_score,
)
from thor17_manual import label_masks, target
from thor17_model import FEATURES, Cohort, Inputs, design, estimate, numeric, predict
from thor17_review import (
    OUTPUT,
    development,
    digest,
    evaluation,
    public_fields,
    read,
    verify,
)
from thor17_source import available_fragment, eligible, get_masks
from thor17_stream import CONFIG, LICENSE, TRANSFER, completed, license_rows, positives


def observation(active=True, value=15.0):
    prior = [
        [-3.0, 1.0, 7.0],
        [25.0, 30.0, 35.0],
        [10.0, 20.0, 30.0],
        [-7.0, -1.0, 9.0],
        [2.0, 10.0, 20.0],
    ]
    feature = dict(
        reason="active" if active else "buildingAbsent",
        previous=prior,
        older=(np.array(prior) * 0.9).tolist(),
        actual=active,
        eligibleOwner=active,
        hasPeople=True,
    )
    if active:
        feature.update(
            suggested="1.4.0",
            counts=dict(building=46, interior=23, person=92),
            direct=[value, 36.0, 25.0, 4.0, 16.0],
            interior=[8.0, 33.0, 22.5, 1.5, 13.0],
            quality=[0.25] * 8,
        )
    return dict(seconds=2.0, features=feature)


def fixture(n=80, enabled=40, groups=None):
    frames = [observation(i < enabled) for i in range(n)]
    truth = np.tile([17.0, 37.0, 27.0, 5.0, 17.0], (n, 1))
    return Cohort.create(frames, truth, list(range(n)) if groups is None else groups)


class FitChecks(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(old.sha(SPEC), PLAN)
        self.assertEqual(old.sha(CONFIG), TRANSFER)
        self.assertRegex(SPEC["control"]["worker"], r"^[0-9a-f]{64}$")

    def test_no_author_or_targets_in_panel(self):
        record = {
            "image": {
                "file": "sample.jpg",
                "source": "synthetic",
                "crop": [0, 0, 1, 1],
                "author": "mock",
                "work": "fixture",
                "quarterTurns": 1,
            },
            "digest": "mock",
            "truth": [1, 2],
        }
        view = screen(record)
        self.assertEqual(set(view), {"digest", "image"})
        self.assertEqual(set(view["image"]), {"file", "crop", "quarterTurns"})

    def test_inactive_is_identical_for_all_comparisons(self):
        block = fixture()
        inputs = block.features
        self.assertTrue(np.array_equal(inputs.previous[40:], inputs.older[40:]))
        self.assertTrue(np.array_equal(inputs.previous[40:], inputs.controls()["midpoint"][40:]))
        for name in ("direct", "interior"):
            predicted = predict(inputs, name)
            np.testing.assert_array_equal(predicted[40:], inputs.previous[40:])
            np.testing.assert_array_equal(
                np.diff(predicted[:40], axis=2), np.diff(inputs.previous[:40], axis=2)
            )
            predicted[41, 0] += 1
            with self.assertRaises(ValueError):
                score(block, predicted, "dev")

    def test_estimates_clip_bounds_without_reversing(self):
        x = Inputs.create([observation(value=255)["features"]])
        y = predict(x, "direct")[0, 0]
        np.testing.assert_array_equal(y, [251.0, 255.0, 255.0])
        x.interior[0, 1] = -0.5
        self.assertTrue(np.all(predict(x, "interior") >= np.array([-255, 0, 0, -510, -255])[:, None]))

    def test_invalid_summaries_are_rejected(self):
        for key, bad in (
            ("actual", False),
            ("hasPeople", False),
            ("suggested", "1.3.1"),
            ("quality", [np.nan] * 8),
            ("direct", [np.inf] * 5),
            ("counts", dict(building=46, interior=22, person=92)),
        ):
            values = observation()["features"]
            values[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                Inputs.create([values])

    def test_weights_and_standardization_are_per_publisher(self):
        sample = fixture(42, 40, [0] * 30 + [1] * 10 + [2] * 2)
        sample.features.quality[:30, 0] = 0.1
        sample.features.quality[30:40, 0] = 0.9
        sample.features.quality[40:, 0] = 1.0
        arrays = numeric(sample)
        self.assertEqual(set(arrays), {"w", "x", "y", "z", "center", "scale"})
        self.assertEqual(len(arrays["w"]), 40)
        self.assertAlmostEqual(arrays["w"][:30].sum(), 0.5)
        self.assertAlmostEqual(arrays["w"][30:].sum(), 0.5)
        self.assertAlmostEqual(arrays["center"][0], 0.5)
        self.assertAlmostEqual(arrays["scale"][0], 0.4)
        self.assertEqual(arrays["scale"][1], 0.025)
        with self.assertRaises(ValueError):
            numeric(fixture(42, 39))

    def test_inference_only_requires_calibration_terms(self):
        sample = fixture()
        x = sample.features
        data = numeric(sample)
        for mode, n in (("adaptive", 9), ("constant", 1)):
            self.assertEqual(design(mode, data["z"], data["center"], data["scale"]).shape, (40, n))
            model = dict(
                plan=PLAN,
                terms=FEATURES,
                mode=mode,
                center=data["center"].tolist(),
                scale=data["scale"].tolist(),
                theta=np.zeros((2, 5, n)).tolist(),
            )
            np.testing.assert_allclose(estimate(model, x.quality, x.local()), 0.5 * x.local())
            result = predict(x, mode, model)
            np.testing.assert_array_equal(result[40:], x.previous[40:])
            model["plan"] = "obsolete"
            with self.assertRaises(ValueError):
                predict(x, mode, model)

    def test_already_perfect_predictions_have_no_gain(self):
        np.testing.assert_array_equal(change([0.0, 0.0, 2.0], [0.0, 2.0, 1.0]), [0.0, 1.0, -1.0])

    def test_group_mean_and_inactive_coverage(self):
        np.testing.assert_array_equal(by_group(np.array([[4], [7], [2]]), ["a", "b", "a"]), [[3], [7]])
        dev = fixture()
        result = score(dev, predict(dev.features, "direct"), "dev")
        self.assertTrue(result["passed"])
        self.assertEqual(
            result["controls"]["previous"]["lumaCases"], {"better": 40, "worse": 0, "tied": 40}
        )
        verify_score(dev.support, result, "dev")
        evaluation(result, dev.support, SPEC, "dev")
        result["controls"]["previous"]["meanGain"] += 0.001
        with self.assertRaises(ValueError):
            verify_score(dev.support, result, "dev")
        with self.assertRaises(ValueError):
            evaluation(result, dev.support, SPEC, "dev")

    def test_fallback_population_counts_even_when_active_is_perfect(self):
        block = fixture(160, 17)
        result = score(block, predict(block.features, "direct"), "dev")
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["activeGroups"])
        self.assertFalse(result["checks"]["coverage"])
        self.assertEqual(result["controls"]["previous"]["lumaCases"]["tied"], 143)
        fake = copy.deepcopy(result)
        fake["passed"] = True
        with self.assertRaises(ValueError):
            verify_score(block.support, fake, "dev")

    def test_gate_equality_and_ci(self):
        block = fixture()
        controls = score(block, predict(block.features, "direct"), "dev")["controls"]
        s = {"groups": 60, "activeGroups": 18, "coverage": 0.18}
        self.assertTrue(all(criteria(s, controls, "dev").values()))
        self.assertFalse(criteria(s, controls, "audit")["coverage"])
        controls["previous"]["paired95"][0] = 0.0
        self.assertFalse(criteria(s, controls, "dev")["positiveLower"])
        controls["older"]["targetGain"][2] = -0.06001
        self.assertFalse(criteria(s, controls, "dev")["olderIndividual"])
        controls["midpoint"]["pinballGain"] = -1e-5
        self.assertFalse(criteria(s, controls, "dev")["midpointPinball"])

    def test_fixed_simplicity_rule(self):
        outcomes = {
            k: dict(passed=True, controls={"previous": {"meanGain": v}})
            for k, v in zip(ORDER, (0.2, 0.203, 0.199, 0.205), strict=True)
        }
        self.assertEqual(decide(outcomes), "direct")
        outcomes["adaptive"]["controls"]["previous"]["meanGain"] = 0.207
        self.assertEqual(decide(outcomes), "interior")
        for row in outcomes.values():
            row["passed"] = False
        self.assertIsNone(decide(outcomes))
        outcomes.pop("direct")
        with self.assertRaises(ValueError):
            decide(outcomes)

    def test_no_confirmation_without_signed_choice(self):
        root = Path.home() / "thor17-fake-root"
        records = {
            "selection.json": {"plan": PLAN, "selected": "direct", "development": "0" * 64},
            "development.json": {"plan": PLAN},
        }
        with (
            patch.object(old, "load", side_effect=lambda path: records[path.name]),
            patch("thor17_source.transfer_masks") as network,
        ):
            with self.assertRaises(ValueError):
                data(root, "audit")
            with self.assertRaises(ValueError):
                get_masks(root)
            network.assert_not_called()
        with self.assertRaises(ValueError):
            office(Path(__file__).resolve().parents[2])


class LabelChecks(unittest.TestCase):
    def test_resumed_zip_reads_only_remaining_bytes(self):
        start = 21 * 2**20
        with TemporaryDirectory() as temp:
            home = Path(temp)
            tail = home / "masks.tail"
            tail.write_bytes(b"abcde")
            self.assertIsNone(available_fragment(home, start, start + 6))
            self.assertIsNone(available_fragment(home, start - 1, start + 5))
            self.assertEqual(available_fragment(home, start + 2, start + 5), b"cde")
            self.assertIsNone(available_fragment(home, start + 5, start + 5))

    def test_owner_diagnostic_weights_photos_equally(self):
        ref = np.zeros((128, 128), dtype=bool)
        ref[:8] = True
        owner = np.ones(ref.shape, dtype=np.uint8)
        owner[:4] = 2
        owner[:2] = 0
        nodes = [dict(id=1, label="房屋", kind="scene"), dict(id=2, label="人物", kind="person")]
        first = assigned(owner, ref, nodes)
        self.assertEqual(first[CATEGORIES.index("building")], 0.5)
        self.assertEqual(first[CATEGORIES.index("person")], 0.25)
        self.assertEqual(first[CATEGORIES.index("unowned")], 0.25)
        ref[:] = True
        owner[:] = 2
        second = assigned(owner, ref, nodes)
        rec = aggregate([("medium", True, first), ("large", True, second)])
        self.assertEqual(rec["byStatus"]["active"]["fraction"]["building"], 0.25)
        self.assertIsNone(rec["byStatus"]["inactive"])

    def test_five_percent_diagnostic_is_active_only(self):
        rows = [observation(), observation(), observation(False)]
        rows[0]["features"]["counts"]["building"] = 460
        rows[1]["features"]["counts"]["building"] = 461
        source = [
            dict(image=dict(author="test"), truth=dict(building=[10.0, 50.0, 25.0, 2.0, -13.0]))
        ] * 3
        summary = size_effect(rows, source, {})
        self.assertEqual(summary["underFive"]["images"], 1)
        self.assertEqual(summary["atLeastFive"]["images"], 1)
        self.assertEqual(summary["underFive"]["luma"], dict(previous=9.0, direct=5.0, interior=2.0))

    def test_coco_eligibility_uses_single_person_without_crowd(self):
        image = dict(width=100, height=100, license=4)
        segments = [
            dict(category_id=1, iscrowd=0, area=180),
            dict(category_id=128, iscrowd=0, area=75),
            dict(category_id=197, iscrowd=0, area=105),
            dict(category_id=1, iscrowd=1, area=1499),
        ]
        self.assertIsNotNone(eligible(image, segments))
        self.assertIsNone(eligible({**image, "license": 3}, segments))
        self.assertIsNone(eligible(image, segments[:-1] + [{**segments[-1], "area": 1500}]))
        segments[0]["area"] = 179
        self.assertIsNone(eligible(image, segments + [segments[0]]))

    def test_rgb_to_id_erosion_crowd_and_guard(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:] = (3, 2, 1)
        frame[44:84, 44:84] = (0, 0, 1)
        frame[12:20, 15:30] = (0, 1, 0)
        seg = [
            dict(category_id=197, id=1 + 512 + 3 * 65536, area=128 * 128 - 1600 - 120, iscrowd=0),
            dict(category_id=1, id=1, area=1600, iscrowd=0),
            dict(category_id=1, id=256, area=120, iscrowd=1),
        ]
        b, p = label_masks(frame, seg)
        self.assertTrue(b[41, 50] and not b[42, 50] and b[42, 16])
        self.assertFalse(b[10, 20] or p[14, 18])
        self.assertEqual(int(p.sum()), 38 * 38)
        self.assertFalse(np.any(b & p))
        rgb = np.full_like(frame, 120)
        rgb[b] = 80
        rgb[p] = 140
        self.assertEqual(target(rgb, b, p), [0.0, 0.0, 0.0, 0.0, -60.0])
        self.assertIsNone(target(rgb, np.zeros_like(b), p))
        self.assertIsNone(target(rgb, b, p & (np.indices(p.shape)[0] < 47)))
        with self.assertRaises(ValueError):
            target(rgb, b, b)
        seg[1]["area"] = 1599
        with self.assertRaises(ValueError):
            label_masks(frame, seg)

    def test_open_images_chunk_boundary_and_negative_labels(self):
        def group(prefix, adult="1.0", extra=""):
            rows = [("/m/014ht3", "1.0"), ("/m/016c68", adult), ("/m/01g317", "1"), ("/m/0cgh4", "1.0")]
            if extra:
                rows.append((extra, "1.0"))
            return "".join(
                f"{prefix * 16},verification,{label},{flag}\r\n" for label, flag in rows
            ).encode()

        body = group("1") + group("2", "0.0") + group("3", extra="/m/0ytgt") + group("a")
        for size in (17, 180, 256, len(body)):
            hits = {}
            carry = b""
            for start in range(0, len(body), size):
                head, carry = completed(carry + body[start : start + size], start + size >= len(body))
                hits.update(positives(head))
            self.assertEqual(hits, {"1" * 16: 1, "a" * 16: 1})
            self.assertEqual(carry, b"")

    def test_open_images_attribution_and_rotation(self):
        key = "b" * 16
        approved = {key.encode(): 1}
        page = "https://www.flickr.com/photos/mock"
        row = f"{key},train,https://example.com/,{page}/1,{LICENSE},{page},Example,Event,0,1,0,0"
        self.assertIn(key, license_rows(row.encode(), approved))
        self.assertFalse(license_rows(row.encode(), {}))
        for test in (
            row.replace("Event", "kids"),
            row.replace(LICENSE, ""),
            row.replace(",Example,", ",,"),
            row[:-1] + "1",
        ):
            self.assertFalse(license_rows(test.encode(), approved))


class PublicChecks(unittest.TestCase):
    def test_public_fields_reject_records_and_identifiers(self):
        public_fields({"version": "Yggdrasil/Thor/1.7.0-building", "processor": "NVIDIA Example GPU"})
        for obj in (
            {"images": [{"filename": "private"}]},
            {"mask": "no"},
            {"digest": "not-a-hash"},
            {"selected": "private"},
            {"mae": [1] * 30},
        ):
            with self.assertRaises(ValueError):
                public_fields(obj)

    def test_unsupported_training_skips_both_learned_heads(self):
        train = fixture(315, 39, [i % 234 for i in range(315)])
        dev = fixture(136, 16, [i % 79 for i in range(136)])
        sweep = {name: score(dev, predict(dev.features, name), "dev") for name in ("direct", "interior")}
        for name in ("constant", "adaptive"):
            sweep[name] = dict(skipped="insufficient-active-training", passed=False)
        result = dict(
            plan=PLAN,
            worker=SPEC["control"]["worker"],
            implementation="1" * 64,
            population="2" * 64,
            membership=dict(planned=84, eligible=84, largerPerson=32, excluded={}, licenses={"4": 84}),
            training=train.support,
            development=dev.support,
            compute=None,
            fitted={},
            candidates=sweep,
            selected=None,
            enabled=False,
        )
        public_fields(result)
        development(result, SPEC)
        result["training"]["active"] = 40
        with self.assertRaises(ValueError):
            development(result, SPEC)

    def test_public_report(self):
        result = read(OUTPUT)
        verify(result)
        broken = copy.deepcopy(result)
        broken["development"]["selected"] = "unknown"
        with self.assertRaises(ValueError):
            development(broken["development"], SPEC)
        self.assertEqual(digest(result), old.sha(result))
        self.assertEqual("constant", result["development"]["selected"])
        self.assertEqual(result["parity"]["compared"], 2040)
        self.assertFalse(result["enabled"])
        self.assertFalse(result["audit"]["enabled"])
        self.assertTrue(result["audit"]["passed"])
        self.assertEqual(result["audit"]["main"]["support"]["images"], 84)
        self.assertEqual(result["audit"]["main"]["support"]["active"], 63)
        for key in ("previous", "older", "midpoint"):
            damaged = copy.deepcopy(result)
            damaged["audit"]["main"]["score"]["controls"][key]["reference"]["mae"][0] += 0.01
            with self.assertRaises(ValueError):
                verify(damaged)


if __name__ == "__main__":
    unittest.main()
