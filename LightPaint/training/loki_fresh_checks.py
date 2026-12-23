"""CPU tests for connected regions, sealed protocols and external aggregates.

No network, source photograph, CUDA device or private cache required.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from loki import FEATURES, LABELS
from loki_fresh_data import complete, packets
from loki_fresh_external import annotations, pair_targets, room_errors
from loki_fresh_fit import design, folds, short, weights
from loki_fresh_samples import (
    HEIGHT,
    WIDTH,
    components,
    config,
    features,
    frame_terms,
    names,
    neighborhood,
    region,
)
from loki_highlight import (
    external_scores,
    group,
    highlight_only,
    mean_family,
    mobile_names,
    zones,
)
from loki_highlight_data import config as highlight_plan
from loki_highlight_data import jobs


class Audit(unittest.TestCase):
    def test_camera_support_never_counts_extra_lights_or_patches(self):
        from loki_highlight_calibration import (
            adjust_fraction,
            camera_table,
            config,
            effective,
        )

        with TemporaryDirectory() as directory:
            plan = config(Path(directory))
        self.assertEqual(effective([10, 10]), 20)
        self.assertAlmostEqual(effective([1, 9]), 3.6)
        self.assertEqual(effective([]), 0)
        table = camera_table(["glass"] * 4, ["one", "one", "one", "two"], ["A", "A", "A", "B"], plan)
        self.assertEqual(table["glass"]["cameras"], 2)
        self.assertEqual(table["glass"]["effectiveCameras"], 2)
        self.assertEqual(table["metal"]["support"], 0.0)
        raw = np.array([0.1, 0.3, 0.7, 0.9])
        table["paper"]["support"] = 1.0
        corrected = adjust_fraction(raw, ["glass", "metal", "paper", "unknown"], table, 0.65)
        self.assertTrue(raw[0] < corrected[0] < 0.65)
        np.testing.assert_equal(corrected[1:], [0.65, 0.7, 0.65])
        with self.assertRaises(ValueError):
            camera_table(["metal", "paper"], ["one", "one"], ["A", "B"], plan)

    def test_shared_device_limits_checked_before_fitting(self):
        from unittest.mock import patch

        from loki_highlight_pairs import resource_guard

        with (
            patch("loki_highlight_pairs.available_mib") as memory,
            patch("loki_highlight_pairs.check_vram") as vram,
        ):
            memory.return_value = 4812
            with self.assertRaises(SystemExit):
                resource_guard(start=True)
            vram.assert_not_called()
            memory.return_value = 4813
            resource_guard(start=True)
            vram.assert_called_once_with(1851)
            resource_guard()
            vram.assert_called_with(1440)
            resource_guard(start=True, reserve_mib=1024)
            vram.assert_called_with(1435)
            with self.assertRaises(ValueError):
                resource_guard(start=True, reserve_mib=1023)
            memory.return_value = 3583
            with self.assertRaises(SystemExit):
                resource_guard()

    def test_material_diagnostics_use_the_same_frozen_models(self):
        from loki import MODELS, TREE
        from loki_fresh_data import digest, read
        from loki_highlight_industrial import LOCK as INDUSTRIAL
        from loki_highlight_pairs import LOCK as PAIRS
        from loki_highlight_support import LOCK as SUPPORT

        folder = Path(__file__).parent
        previous = read(folder / "loki-fresh.json")
        evidence = read(folder / "loki-materials.json")
        self.assertEqual(evidence["release"], TREE)
        self.assertEqual(evidence["networkSHA256"], previous["refit"]["candidate"])
        self.assertEqual(evidence["releaseSHA256"], digest(MODELS / "loki.json"))
        self.assertFalse(evidence["automaticDeployment"])
        area = evidence["trainingArea"]
        self.assertEqual(set(area), set(LABELS))
        self.assertEqual(sum(row["observations"] for row in area.values()), 58237)
        self.assertTrue(all(0 <= r["medianAreaPct"] <= r["p90AreaPct"] <= 80 for r in area.values()))
        bench = evidence["syntheticRuntime"]
        self.assertEqual(bench["network"], evidence["networkSHA256"])
        self.assertEqual(bench["labels"] * bench["images"], bench["processed"])
        self.assertEqual(bench["sceneDrift"], 0)
        self.assertLess(bench["outputDrift"], 1e-5)
        current = evidence["development"]
        self.assertEqual(set(current), {"1.9.0", "1.10.0", "1.11.0"})
        self.assertEqual(current["1.9.0"]["protocol"], SUPPORT)
        self.assertFalse(current["1.9.0"]["gates"]["lowSupportNoWorseThan18"])
        for version, row in current.items():
            self.assertEqual(row["version"], version)
            self.assertEqual(row["passed"], all(row["gates"].values()))
            self.assertEqual(row["network"], evidence["networkSHA256"])
            self.assertEqual(row["all"]["rows"], 58237)
            self.assertEqual(len(row["byBuilding"]), 8)
            self.assertEqual(len(row["byMaterial"]), 19)
        if "1.10.0" in current:
            record = current["1.10.0"]
            self.assertEqual(record["protocol"], PAIRS)
            self.assertEqual(record["refits"]["networkFits"], 28)
            self.assertEqual(record["refits"]["treeFits"], 28)
            self.assertEqual(sum(f["checkRows"] for f in record["fits"].values()), 58237)
            self.assertTrue(all(f["rows"] + f["checkRows"] == 58237 for f in record["fits"].values()))
        coverage = evidence["industrialCoverage"]
        from loki_highlight_industrial import RELEASE

        self.assertEqual(coverage["archiveSHA256"], RELEASE)
        self.assertEqual(coverage["measuredPhotos"], 9000)
        self.assertEqual(coverage["validInputs"] + coverage["invalidInputs"], 1800)
        self.assertEqual(coverage["targetPhotos"], 7200)
        self.assertEqual(len(coverage["validInputsBySpecimen"]), 90)
        for k in ("byClass", "byMaterial", "byShape", "bySourceAngle", "validInputsBySpecimen"):
            self.assertEqual(sum(coverage[k].values()), coverage["validInputs"])
        external = evidence["industrial"]
        self.assertIsNotNone(external)
        if external is not None:
            self.assertEqual(external["manifestSHA256"], coverage["manifestSHA256"])
            self.assertEqual(external["validInputs"], coverage["validInputs"])
            self.assertFalse(external["deployment"])
            self.assertEqual(external["protocol"], INDUSTRIAL)
            self.assertEqual(external["measuredPhotos"], 9000)
            self.assertEqual(external["validInputs"] + external["invalidInputs"], 1800)
            self.assertEqual(set(external["decisions"]), set(external["versions"][1:]))
            for row in external["decisions"].values():
                self.assertEqual(row["diagnosticPassed"], all(row["gates"].values()))

    def test_nested_and_calibrated_decisions_do_not_override_failed_transfer(self):
        from loki_fresh_data import read
        from loki_highlight_calibration import LOCK
        from loki_highlight_industrial import registered_versions
        from loki_highlight_report import validate_external

        evidence = read(Path(__file__).with_name("loki-materials.json"))
        earlier = evidence["development"]["1.10.0"]
        calibrated = evidence["development"]["1.11.0"]
        self.assertEqual(earlier["refits"]["totalSteps"], 88272)
        self.assertFalse(earlier["gates"]["materialFloor"])
        self.assertEqual(calibrated["protocol"], LOCK)
        self.assertTrue(calibrated["passed"])
        self.assertEqual(calibrated["mixer"], earlier["profile"])
        self.assertGreater(calibrated["matchedControl"]["maeGainVsMatchedPct"], 0)
        self.assertEqual(
            sum(v["changedRows"] for v in calibrated["byOuterFold"].values()), calibrated["changedRows"]
        )
        for k in ["plastic", "metal", "clearPlastic"]:
            self.assertEqual(calibrated["fullTrainingSupport"][k]["support"], 1.0)
        scores = evidence["industrial"]
        self.assertTrue(scores["identicalMixAndCalibration"])
        for row in [scores["all"], *scores["byClass"].values(), *scores["byMaterial"].values()]:
            self.assertEqual(row["mae"][-1], row["mae"][-2])
            self.assertEqual(row["pinball"][-1], row["pinball"][-2])
        with TemporaryDirectory() as folder:
            plan = registered_versions(Path(folder))
        validate_external(plan, scores)
        self.assertTrue(scores["decisions"]["1.8.0"]["diagnosticPassed"])
        self.assertFalse(scores["decisions"]["1.11.0"]["diagnosticPassed"])
        scores["decisions"]["1.11.0"]["diagnosticPassed"] = True
        with self.assertRaises(ValueError):
            validate_external(plan, scores)

    def test_registered_sources_and_digest_counts(self):
        from loki_fresh_data import read
        from loki_fresh_provenance import inside
        from loki_samples import training_keys

        report = read(Path(__file__).with_name("loki-sources.json"))
        sources = report["datasets"]
        self.assertEqual(
            set(sources), {"MITTrain", "Middlebury", "SyncLight", "DiLiGenT102", "OpenIllumination"}
        )
        self.assertEqual(sources["MITTrain"]["uniquePhotos"], len(training_keys()) * 25)
        self.assertEqual(
            sources["OpenIllumination"]["uniquePhotos"] + report["olatMasks"] + report["olatMissing"],
            1326,
        )
        self.assertEqual(report["completePhotos"], sum(item["uniquePhotos"] for item in sources.values()))
        self.assertEqual(report["byteIdenticalRepeats"], 0)
        with TemporaryDirectory() as folder:
            base = Path(folder)
            self.assertEqual(inside(base, base / "registered"), (base / "registered").resolve())
            with self.assertRaises(ValueError):
                inside(base, base / ".." / "different-study")

    def test_industrial_lights_masks_and_display_encoding(self):
        from loki_highlight_industrial import config, lighting, srgb_lut, surface

        with TemporaryDirectory() as directory:
            plan = config(Path(directory))
        packets = lighting(plan)
        sources = [i for group, _ in packets for i in group]
        target = [i for _, group in packets for i in group]
        self.assertEqual(len(set(sources)), 20)
        self.assertEqual(len(set(target)), 80)
        self.assertEqual(set(sources + target), set(range(1, 101)))
        self.assertNotIn(plan["pilot"], plan["expectedShapes"])
        self.assertEqual(len(plan["expectedShapes"]) * len(plan["materials"]), 90)
        self.assertNotIn("glass", plan["materials"].values())
        np.testing.assert_equal(srgb_lut()[[0, 1, 128, 255]], [0, 13, 188, 255])
        mask = np.zeros((1001, 1001), np.uint8)
        mask[200:800, 200:800] = 255
        mask[350:650, 350:650] = 0
        box, idx = surface(mask)
        self.assertEqual(mask[box].shape, (660, 660))
        self.assertNotIn(320 * 160 + 160, idx)
        mask[0, 0] = 9
        with self.assertRaises(ValueError):
            surface(mask)

    def test_industrial_macro_means_and_insufficient_evidence(self):
        from loki_highlight_industrial import config, evaluate

        with TemporaryDirectory() as directory:
            plan = config(Path(directory))
        # Two samples of the same alloy do not override a second specimen or a separate shape.
        rows = {
            "shape": np.array(["GOLF", "GOLF", "GOLF", "NUT"]),
            "specimen": np.array(["GOLF_AL", "GOLF_AL", "GOLF_CU", "NUT_AL"]),
            "material": np.array(["AL", "AL", "CU", "AL"]),
            "class": np.repeat("metal", 4),
            "response": np.array([2.0, 2.0, 6.0, 10.0]),
            "source": np.repeat("front", 4),
        }
        result = evaluate(rows, np.zeros((4, 3, 3)), np.zeros((4, 3)), plan)
        self.assertEqual(result["all"]["mae"], [7.0, 7.0, 7.0])
        self.assertEqual(result["byClass"]["plastic"]["inputs"], 0)
        self.assertEqual(result["all"]["specimens"], 3)
        self.assertEqual(result["all"]["shapes"], 2)
        self.assertFalse(result["decisions"]["1.8.0"]["diagnosticPassed"])

    def test_nested_indices_exclude_both_buildings_and_all_shared_views(self):
        from loki_highlight_pairs import config as plan
        from loki_highlight_pairs import pair_indices

        with TemporaryDirectory() as directory:
            self.assertEqual(plan(Path(directory))["version"], "1.10.0")
        d = {"building": np.repeat(list("abcdefgh"), 2), "scene": np.arange(16)}
        train, val = pair_indices(d, ("a", "c"))
        np.testing.assert_equal(val, [0, 1, 4, 5])
        self.assertFalse(set(d["building"][val]) & set(d["building"][train]))
        d["scene"][2] = 0
        with self.assertRaises(ValueError):
            pair_indices(d, ("a", "c"))

    def test_mixture_gradient_and_constant_only_control(self):
        from loki_highlight_mix import learn, mix_weight, omega
        from loki_highlight_pairs import config as plan

        with TemporaryDirectory() as directory:
            cfg = plan(Path(directory))
        rng = np.random.default_rng(8801)
        z = rng.uniform(-1, 1, (60, 4))
        differences = rng.normal(size=(60, 3))
        betas = rng.normal(size=4)
        residual = rng.normal(size=(60, 3))

        def objective(v):
            return omega(v, z, residual, differences, np.ones_like(residual) / 180, cfg)

        _, analytic = objective(betas)
        d = 1e-6
        numeric = np.array(
            [(objective(betas + b * d)[0] - objective(betas - b * d)[0]) / (2 * d) for b in np.eye(4)]
        )
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
        x = rng.normal(size=(60, len(names("context"))))
        data = {
            "x": x,
            "y": np.full((60, 5), 10.0),
            "label": np.repeat("glass", 60),
            "building": np.repeat(list("abcdef"), 10),
            "scene": np.arange(60),
            "patch": np.arange(60),
        }
        old = np.tile([1.0, 2.0, 3.0], (60, 5, 1))
        new = old + 8.0
        constant = learn(data, old, new, cfg, constant=True)
        a = mix_weight(x, old, new, constant, cfg)
        self.assertTrue((a == a[0]).all() and 0.9 < a[0] <= 1)

    def test_similarity_does_not_need_responses_and_rejects_unseen_material(self):
        from loki_highlight_support import choose, config, support_fit, trust

        rng = np.random.default_rng(663)
        features = names("context")
        x = rng.normal(size=(60, len(features)))
        x[:, -len(LABELS) :] = 0
        x[:, -len(LABELS)] = 1
        data = {
            "x": x,
            "scene": np.arange(len(x)),
            "patch": np.arange(len(x)),
            "label": np.repeat(LABELS[0], len(x)),
            "building": np.repeat(["aa", "bb"], len(x) // 2),
        }
        with TemporaryDirectory() as folder:
            plan = config(Path(folder))
        profile = support_fit(data, plan)
        sample = np.repeat(x.mean(axis=0)[None, :], 3, axis=0)
        sample[1, features.index("q95")] = 1e5
        sample[2, -len(LABELS)] = 0
        sample[2, -1] = 1
        np.testing.assert_equal(trust(sample, profile), [1, 0, 0])
        sample[0, -1] = 1
        with self.assertRaises(ValueError):
            choose(sample, plan["features"])

    def test_similarity_preserves_other_targets_and_interval_order(self):
        from loki_highlight_support import adjust

        old = np.tile(np.array([0.0, 1.0, 2.0]), (3, 5, 1))
        new = old + 10
        result = adjust(old, new, np.array([0.0, 0.5, 1.0]))
        np.testing.assert_equal(result[:, [0, 1, 3, 4]], old[:, [0, 1, 3, 4]])
        np.testing.assert_equal(result[:, 2, 1], [1.0, 6.0, 11.0])
        with self.assertRaises(ValueError):
            adjust(old, new, np.array([-1.0, 0.0, 1.0]))

    def test_saved_report_is_consistent_with_frozen_gates(self):
        from loki import MODELS, TREE
        from loki_fresh_data import digest, read
        from loki_fresh_samples import LOCK
        from loki_highlight import OUTLINES
        from loki_highlight_data import LOCK as TRANSFER_LOCK

        evidence = read(Path(__file__).with_name("loki-fresh.json"))
        acquisition = evidence["objectAcquisition"]
        self.assertEqual(acquisition["scoreIncluded"], "objects" in evidence["external"])
        self.assertEqual(
            acquisition["expectedAssets"],
            acquisition["photosWithFooter"]
            + acquisition["masksWithFooter"]
            + sum(acquisition["missingByObject"].values()),
        )
        self.assertEqual(acquisition["allFilesPresent"], not acquisition["missingByObject"])
        self.assertEqual(evidence["selection"]["protocol"], LOCK)
        self.assertEqual(evidence["baseline"], TREE)
        self.assertEqual(evidence["selection"]["baselineDigest"], digest(MODELS / "loki.json"))
        self.assertEqual(evidence["highlightProtocol"], TRANSFER_LOCK)
        self.assertEqual(evidence["highlightOnly"]["outlines"], OUTLINES)
        self.assertEqual(evidence["highlightOnly"]["model"], evidence["refit"]["candidate"])
        self.assertTrue(evidence["highlightOnly"]["heldOut"]["passed"])
        self.assertFalse(evidence["externalPassed"])
        self.assertFalse(evidence["external"]["rooms"]["passed"])
        results = evidence["selection"]["results"]
        picked = evidence["selection"]["chosen"]
        self.assertEqual(len(results), 4)
        self.assertEqual(
            sum(t["passed"] and all(t[k] == v for k, v in picked.items()) for t in results), 1
        )
        for record in [*results, *evidence["external"].values(), evidence["highlightOnly"]["heldOut"]]:
            self.assertEqual(record["passed"], all(record["gates"].values()))
        if "objects" not in evidence["external"]:
            self.assertFalse(evidence["highlightOnly"]["eligibleForApollo"])
        else:
            obj = evidence["highlightOnly"]["objects"]
            self.assertEqual(
                evidence["highlightOnly"]["eligibleForApollo"],
                evidence["highlightOnly"]["heldOut"]["passed"] and obj["passed"],
            )

    def test_controls_reproduce_the_locked_selection(self):
        from loki import TARGETS
        from loki_fresh_data import read

        audit = read(Path(__file__).with_name("loki-fresh.json"))
        controls = audit["developmentAblation"]
        study = audit["selection"]
        self.assertEqual(controls["targets"], TARGETS)
        self.assertEqual(controls["protocol"], study["protocol"])
        self.assertEqual(controls["decisionSHA256"], audit["refit"]["selection"])
        best = next(t for t in study["results"] if all(t[k] == v for k, v in study["chosen"].items()))
        records = {(r["reference"], r["candidate"]): r for r in controls["comparisons"]}
        self.assertEqual(len(records), 6)
        original = records["pooled38", "selected"]
        self.assertEqual(original["meanGainPct"], best["meanGainPct"])
        self.assertEqual(original["maeGainPct"], best["gainPct"])
        self.assertEqual(original["byBuildingMeanGainPct"], best["byBuildingPct"])
        for item in records.values():
            self.assertEqual(set(item["byBuildingMeanGainPct"]), set(best["byBuildingPct"]))
            self.assertAlmostEqual(np.mean(item["maeGainPct"]), item["meanGainPct"], delta=1e-6)

    def test_border_perturbations_never_wrap(self):
        from loki_highlight_sensitivity import perturb

        positions = np.arange(WIDTH * 10).reshape(10, WIDTH)[:, :18].ravel()
        changed = dict(perturb(positions))
        self.assertEqual(len(changed), 6)
        self.assertEqual(len(changed["left"]), 170)
        self.assertEqual(len(changed["up"]), 162)
        self.assertEqual(len(changed["eroded"]), 8 * 16)
        self.assertEqual(len(changed["dilated"]), 11 * 19)
        self.assertTrue((changed["left"] % WIDTH < 17).all())
        self.assertTrue((changed["up"] // WIDTH < 9).all())

    def test_training_allowlist(self):
        from loki_samples import find_scenes, training_keys

        self.assertEqual(len(training_keys()), 822)
        with self.assertRaises(ValueError):
            find_scenes(None, "test", train_only=True)

    def test_stereo_annotation_coverage(self):
        from loki_highlight import labels

        with TemporaryDirectory() as folder:
            annotations = labels(highlight_plan(Path(folder)))
        self.assertEqual(len(annotations), 63)
        self.assertEqual(len({group(scene) for scene in annotations}), 52)
        material = [k for records in annotations.values() for k, _ in zones(records)]
        self.assertEqual(len(material), 180)
        self.assertEqual(len(set(material)), 13)

    def test_protocol_locks(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            plan = config(p)
            self.assertEqual([r["version"] for r in plan["models"]], ["1.6.0", "1.7.0"])
            self.assertEqual(plan["blend"], [0.65, 1])
            collection = highlight_plan(p)
            self.assertEqual(collection["version"], "1.8.0")
            all_jobs = list(jobs(collection))
            self.assertEqual(len(all_jobs), 86)
            self.assertNotIn("Aloe", {t[1] for t in all_jobs})
            self.assertEqual(len({t[2][0] for t in all_jobs}), 86)
            for fn, test in [("study-plan.json", config), ("highlight-protocol.json", highlight_plan)]:
                (p / fn).write_text("{}")
                with self.assertRaises(ValueError):
                    test(p)

    def test_component_and_mask_interior(self):
        raster = np.zeros((HEIGHT, WIDTH), np.uint8)
        # Diagonally touching patches connect under 8-connectivity.
        raster[1:11, 2:12] = 1
        raster[11:21, 12:22] = 1
        raster[51:75, 59:90] = 1
        raster[130:132, 180:188] = 1
        m = components({"wood": np.flatnonzero(raster), "unknown": np.arange(830)})
        self.assertEqual(sorted(len(a) for a in m.values()), [200, 24 * 31])
        for pos in m.values():
            a, b, c, d, x, y, p = region(pos)
            self.assertTrue(a < x < c and b < y < d and 0 < p < 80)
            self.assertEqual(raster[int(y * HEIGHT / 1000), int(x * WIDTH / 1000)], 1)

    def test_scene_and_context(self):
        rgb = np.full((HEIGHT, WIDTH, 3), 115, np.uint8)
        p = [115.0, 115.0, 115.0]
        geo = region(np.arange(0, WIDTH * 10))
        q = frame_terms(rgb)
        self.assertEqual(q, [115] * 8 + [0] * 6)
        near = neighborhood(rgb, geo, p, q)
        self.assertEqual(near, [0] * 30)
        x = np.array([features(q, p, "wood", geo, near)])
        self.assertEqual(x.shape[1], len(names("context")))
        self.assertEqual(design(x, "geometry").shape[1], len(names("geometry")))
        self.assertEqual(short(x).shape[1], len(FEATURES))
        self.assertEqual(short(x)[0, -len(LABELS) :].sum(), 1)
        self.assertEqual(short(x)[0, -1], 1)
        with self.assertRaises(ValueError):
            names("target")

    def test_leave_building_out(self):
        d = {
            "building": np.arange(8).repeat(3),
            "scene": np.arange(8).repeat(3),
            "label": np.array(["metal"] * 24),
            "patch": np.ones(24),
        }
        self.assertEqual(len(list(folds(d))), 8)
        self.assertTrue(np.allclose(weights(d), 1.0))
        d["scene"][1] = 2
        with self.assertRaises(ValueError):
            list(folds(d))

    def test_olat_and_photo_integrity(self):
        slots = packets()
        self.assertEqual([(len(s), len(t)) for s, t in slots], [(5, 20)] * 2)
        self.assertEqual(len({k for s, t in slots for k in s + t}), 50)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "part"
            path.write_bytes(b"abc")
            self.assertFalse(complete(path, "photo.jpg"))
            self.assertFalse(complete(path, "photo.png"))
            path.write_bytes(b"\xff\xd8\xff\xd9")
            self.assertTrue(complete(path, "photo.jpg"))
            path.write_bytes(b"IEND\xaeB\x60\x82")
            self.assertTrue(complete(path, "photo.png"))

    def test_incomplete_object_has_no_score(self):
        from loki_fresh_external import prepare_object

        with TemporaryDirectory() as folder:
            base = Path(folder)
            sample = {"id": 4, "data_name": "obj_04_dolphin"}
            self.assertIsNone(prepare_object(base, sample))
            self.assertFalse((base / "measurements").exists())
            with self.assertRaises(ValueError):
                prepare_object(base, sample, {})

    def test_real_rooms_and_target(self):
        boxes = annotations()
        self.assertEqual(len(boxes), 34)
        self.assertEqual(len({v[0] for v in boxes.values()}), 22)
        self.assertEqual(sum(len(v) - 1 for v in boxes.values()), 69)
        y = pair_targets(np.arange(101), np.arange(101))
        self.assertEqual(y, [45, 50])
        # Scene one contributes one observation, scene two contributes two.
        locations = [("room", "one"), ("room", "two"), ("room", "two"), ("other", "three")]
        result = room_errors(
            np.zeros((4, 5, 3)), np.array([[4, 4], [2, 2], [2, 2], [7, 8]]), np.arange(4), locations
        )
        np.testing.assert_allclose(result["room"], [3, 3])
        np.testing.assert_allclose(result["other"], [7, 8])

    def test_shared_exposure(self):
        names = [
            f"data/item1/ambient/{light}/im0e{index}.png"
            for light in ("L0", "L1", "F0")
            for index in (0, 1, 2)
        ]
        names.extend(["data/item2/ambient/T2/im0e0.png", "data/item1/ambient/T1/im1e3.png"])
        selected = mobile_names(names, "item")
        self.assertEqual(sorted(selected), ["F0", "L0", "L1"])
        self.assertTrue(all(s.endswith("im0e2.png") for s in selected.values()))
        one = ["data/sample1/ambient/F0/im0e0.png", "data/sample1/ambient/L0/im0e3.png"]
        with self.assertRaises(ValueError):
            mobile_names(one, "sample")

    def test_grouped_labels(self):
        self.assertEqual(group("Cloth1"), group("Cloth4"))
        data = mean_family(np.array([3, 1, 1, 1, 7]), np.array(["A1", "A2", "A2", "A2", "B"]))
        self.assertEqual(data, {"a": 2.0, "b": 7.0})
        a = ["fabric", "woven", 0, 0, 12, 10]
        b = ["metal", "pot", [15, 15], [55, 15], [55, 54], [20, 45]]
        self.assertEqual(len(list(zones([a, b]))), 2)
        for case in [[a, a], [["paper", "tiny", 1, 1, 5, 5]], [["wood", "area", 0, 0, 400, 300]]]:
            with self.assertRaises(ValueError):
                list(zones(case))

    def test_protected_outputs(self):
        x = np.ones((10, 5, 3))
        y = np.full_like(x, 4.0)
        out = highlight_only(x, y)
        self.assertTrue(np.all(out[:, 2] == 4))
        self.assertTrue(np.all(out[:, [0, 1, 3, 4]] == 1))
        self.assertTrue(np.all(x == 1))
        y[0, 2, 0] = 15
        with self.assertRaises(ValueError):
            highlight_only(x, y)

    def test_external_statistics(self):
        with TemporaryDirectory() as folder:
            plan = highlight_plan(Path(folder))
        n = 30
        series = np.array([2006, 2014, 2021] * 10)
        ids = np.asarray([chr(0x400 + j) for j in range(n)])
        labels = np.asarray(["wood"] * n)
        bands = np.ones((n, 3, 2)) * 50
        bands[:, :, 0] = 40
        result = external_scores(bands, np.ones(n) * 50, ids, labels, series, 100, plan)
        self.assertTrue(result["passed"])
        self.assertEqual(result["maeGainPct"], 100)
        self.assertEqual(result["families"], 30)
        bands[:, :, 1] = 15
        revised = external_scores(bands, np.ones(n) * 50, ids, labels, series, 100, plan)
        self.assertFalse(revised["passed"])


if __name__ == "__main__":
    unittest.main()
