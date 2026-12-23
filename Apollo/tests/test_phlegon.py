"""Phlegon deployment and protocol invariants. No downloaded weights or images needed."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Apollo import phlegon as ph
from Apollo.training import train_phlegon as fit


class TestPhlegon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(ph.ASSET.read_text('utf8'))
        cls.report = json.loads((fit.HERE / 'phlegon-validation.json').read_text('utf8'))

    def test_published_adapter_matches_validation_decision(self):
        r = self.report
        self.assertTrue(ph.available())
        self.assertEqual(sha256(ph.ASSET.read_bytes()).hexdigest(), r['candidateSha256'])
        self.assertEqual(self.record['trainingContentSha256'], r['audit']['contentSha256']['train'])
        self.assertEqual(r['policy'], fit.POLICY)
        self.assertTrue(r['adopted'])
        self.assertTrue(fit.decide(r['validation']['accepted']))
        self.assertEqual({v['key'] for v in self.record['classes']},
                         {k for k, row in r['training']['classes'].items() if row['fitted']})
        self.assertEqual(len(self.record['classes']), r['training']['fittedClasses'])

    def test_splits_and_observation_counts(self):
        audit = self.report['audit']
        self.assertEqual(audit['buildingScenes'], fit.BUILDINGS)
        groups = audit['buildingScenes']
        all_buildings = [b for s in groups.values() for b in s]
        self.assertEqual(len(set(all_buildings)), len(all_buildings))
        self.assertEqual([sum(groups[s].values()) for s in ('train', 'validation', 'test')],
                         [822, 163, 30])
        self.assertEqual(audit['uniqueAllFrameSizeCrcPairs'], 25*1015)
        self.assertEqual(audit['uniqueCachedViewSha256'], 2030)
        self.assertEqual(audit['uniqueSampledFrameSha256'], 2030)
        self.assertEqual(audit['uniqueMaskSha256'], 1015)
        self.assertTrue(audit['allTargetsReplayed'])
        for split in ('validation', 'test'):
            row = self.report[split]
            self.assertEqual(row['allMappedPixels']['pixels'], sum(groups[split].values())*3072)
            self.assertEqual(sum(v['pixels'] for v in row['buildings'].values()),
                             row['accepted']['pixels'])
            self.assertEqual(sum(v['pixels'] for v in row['classes'].values()),
                             row['calibratedPixels'])
            self.assertEqual(row['postHocMatchedCoverage']['pixels'],
                             row['accepted']['candidate']['trustedPixels'])

    def test_untouched_ids_fallback_and_noncontiguous_inputs(self):
        ids = np.arange(47, dtype=np.uint8)[::-1]
        raw = np.linspace(.76, .98, 47, dtype=np.float32)[::-1]
        a, b = ids.copy(), raw.copy()
        calibrated = ph.calibrate(ids, raw)
        np.testing.assert_array_equal(ids, a)
        np.testing.assert_array_equal(raw, b)
        self.assertFalse(np.shares_memory(raw, calibrated))
        inactive = ~np.isin(ids, [v['id'] for v in self.record['classes']])
        np.testing.assert_array_equal(calibrated[inactive], raw[inactive])
        self.assertTrue(np.any(calibrated[~inactive] != raw[~inactive]))
        self.assertTrue(ph.PROTECTED.issubset(set(map(int, ids[inactive]))))

    def test_background_only_call_preserves_person_and_unknown(self):
        ids = np.array([[13, 13, 13], [20, 32, 0]], dtype=np.uint8)
        indoor = np.array([[False, True, False], [True, True, True]])
        raw = np.full(ids.shape, .90, dtype=np.float32)
        result = ph.calibrate(np.where(indoor, ids, 0), raw)
        changed = np.array([[False, True, False], [False, False, False]])
        np.testing.assert_array_equal(result != raw, changed)

    def test_each_fitted_curve_is_monotone_and_matches_alternative_formula(self):
        scores = np.linspace(.35, 1, 250, dtype=np.float64)
        for term in self.record['classes']:
            ids = np.full(scores.shape, term['id'], dtype=np.int16)
            out = ph.calibrate(ids, scores)
            odds = np.minimum(scores, 1-ph.EPS)
            odds = np.exp(term['intercept'])*(odds/(1-odds))**term['slope']
            np.testing.assert_allclose(out, odds/(1+odds), atol=1e-14, rtol=0)
            self.assertTrue((np.diff(out) >= 0).all())
            self.assertTrue((out >= 0).all() and (out <= 1).all())

    def test_scene_gate_preserves_original_map_and_people(self):
        # Use the real region assembler with synthetic logits/regions. No weights
        # or image files are used. The optional Apollo runtime provides ORT.
        with patch.object(sys, 'path', [str(ph.HERE), *sys.path]):
            try:
                from regions import indoor_background, scan
            except ModuleNotFoundError as exc:
                if exc.name == 'onnxruntime':
                    self.skipTest('Install the Apollo runtime to run the scene integration test')
                raise
            h, w = 120, 164
            rgb = np.zeros((h, w, 3), np.uint8)
            confidence = np.full((h, w), .93, np.float32)
            confidence[90:108, 15:29] = .42
            sem = np.zeros((h, w), np.uint8)
            sem[:14] = 5
            sem[65:, :21] = 10
            sem[:64, 124:162] = 8
            sem[10:85, 62:96] = 12
            people = sem == 12
            owner = np.zeros_like(sem)
            owner[75:108, 114:135] = 1
            mask = indoor_background(sem, confidence, owner, people)
            self.assertTrue(mask is not None and mask.any())
            avoid = people | (owner != 0) | (sem == 8) | (confidence < .56)
            self.assertFalse((mask & avoid).any())
            self.assertFalse(mask[9:86, 61:97].any())
            outside = sem.copy()
            outside[:30] = 2
            self.assertIsNone(indoor_background(outside, confidence, owner, people))
            self.assertIsNone(indoor_background(np.zeros_like(sem), confidence, owner, people))

            class Example:
                def __init__(self, active, types):
                    self.adapters, self.types = active, types

                def material(self, img):
                    dims = img.shape[:2]
                    return np.full(dims, 19, np.uint8), np.full(dims, .76, np.float32)

                def scene(self, img):
                    return self.types, confidence

                def instances(self, img):
                    return [(1, .95, people.copy()), (62, .88, owner == 1)]

                def faces(self, img):
                    return []

                def person(self, img):
                    dims = img.shape[:2]
                    return (np.zeros(dims, np.uint8), np.full(dims, .99, np.float32))*2

            for scene in (sem, outside):
                with patch.dict(os.environ, {'OYSTER_PHLEGON_ADAPTER': '0'}):
                    standard = scan(Example(True, scene), rgb)
                with patch.dict(os.environ, {'OYSTER_PHLEGON_ADAPTER': '1'}):
                    raw, adapted = [scan(Example(flag, scene), rgb) for flag in (False, True)]
                self.assertEqual(standard['adapters']['phlegonPixels'], 0)
                self.assertEqual(raw['nodes'], standard['nodes'])
                self.assertEqual(raw['signature'], adapted['signature'])
                self.assertEqual(raw['mask'], adapted['mask'])
                self.assertEqual(raw['adapters']['phlegonPixels'], 0)
                if scene is outside:
                    self.assertEqual(adapted['adapters']['phlegonPixels'], 0)
                    self.assertEqual(raw['nodes'], adapted['nodes'])
                else:
                    self.assertGreater(adapted['adapters']['phlegonPixels'], 0)
                    self.assertNotEqual(raw['nodes'], adapted['nodes'])
                    for before, after in zip(raw['nodes'], adapted['nodes'], strict=True):
                        if before['kind'] in ('person', 'instance', 'part') or before['label'] == '窗户':
                            self.assertEqual(before, after)

    def test_shapes_floor_limits_and_dtype(self):
        for dtype in (np.float16, np.float32, np.float64):
            raw = np.array([[0., .12], [.349, 1.]], dtype=dtype)
            ids = np.full_like(raw, 23, dtype=np.int32)
            out = ph.calibrate(ids, raw)
            self.assertEqual(out.dtype, raw.dtype)
            np.testing.assert_array_equal(raw[raw < .35], out[raw < .35])
            self.assertTrue(np.isfinite(out).all())
        for shape in [(), (0,), (3, 0), (2, 3, 5)]:
            out = ph.calibrate(np.full(shape, 23, np.uint8), np.full(shape, .87, np.float32))
            self.assertEqual(out.shape, shape)

    def test_reject_invalid_arrays(self):
        with self.assertRaises(ValueError):
            ph.calibrate(np.ones(1, np.int32), np.ones((1, 1), np.float32))
        for index, p in [(-1, .5), (47, .8), (0, np.nan), (5, -1.), (9, 1.001), (44, np.inf)]:
            with self.assertRaises(ValueError):
                ph.calibrate(np.array([index]), np.array([p]))
        with self.assertRaises(TypeError):
            ph.calibrate(np.ones(2, np.float64), np.ones(2))

    def test_degraded_adapter_never_changes_scores(self):
        ids = np.array([13, 23], dtype=np.uint8)
        raw = np.array([.8, .87])
        ph._deployed.cache_clear()
        try:
            with patch.object(ph, 'ASSET', ph.HERE / '__no_phlegon_asset__.json'):
                self.assertFalse(ph.available())
                np.testing.assert_array_equal(ph.calibrate(ids, raw), raw)
        finally:
            ph._deployed.cache_clear()
        for field, value in [('scope', 'person'), ('labelSha256', 'bad'),
                             ('classes', []), ('rawFloor', .05)]:
            with self.assertRaises(ValueError):
                ph.compile_adapter({**self.record, field: value})
        for field, value in [('id', 32), ('key', 'skin'), ('slope', -.2), ('intercept', np.nan)]:
            broken = deepcopy(self.record)
            broken['classes'][0][field] = value
            with self.assertRaises(ValueError):
                ph.compile_adapter(broken)

    def test_validation_boundary_and_ties(self):
        self.assertTrue(fit.decide(dict(relativeBrierGain=.02, eceChange=0)))
        self.assertFalse(fit.decide(dict(relativeBrierGain=.0199, eceChange=0)))
        self.assertFalse(fit.decide(dict(relativeBrierGain=.03, eceChange=.0001)))
        self.assertFalse(fit.decide(dict(relativeBrierGain=None, eceChange=-.1)))
        row = fit.metrics(np.array([0., .8, 1.]), np.array([False, False, True]), True)
        self.assertAlmostEqual(row['brier'], .64/3)
        self.assertAlmostEqual(row['ece'], .8/3)
        self.assertEqual(row['trustedPixels'], 2)
        self.assertEqual(row['trustedAccuracy'], .5)
        self.assertEqual(row['reliability'][-1]['n'], 1)
        self.assertIsNone(fit.metrics(np.array([.6]), np.array([True]))['trustedAccuracy'])
        ids, p = fit.top_scores(np.zeros((2, 46), dtype=np.float16))
        np.testing.assert_array_equal(ids, [1, 1])
        self.assertFalse(fit.accepted(ids, p).any())

    def test_sparse_categories_do_not_learn_and_fit_is_deterministic(self):
        ids = np.r_[np.full(8192, 23), np.full(5000, 13), np.full(24, 44)]
        scores = np.full(len(ids), .85, dtype=np.float32)
        correct = np.arange(len(ids)) % 2 == 0
        correct[ids == 13] = False
        data = ids, scores, correct, np.arange(len(ids)) % 20, np.array(list('abcde')*4)
        one, stats = fit.train(data, 'synthetic')
        two, _ = fit.train(data, 'synthetic')
        self.assertEqual(fit.encode(one), fit.encode(two))
        self.assertEqual(stats['fittedClasses'], 1)
        self.assertEqual(one['classes'][0]['id'], 23)
        out = ph.apply_table(ids, scores, ph.compile_adapter(one))
        self.assertTrue(np.all(out[ids == 23] < .85))
        np.testing.assert_array_equal(out[ids != 23], scores[ids != 23])


if __name__ == '__main__':
    unittest.main()
