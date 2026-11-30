"""Synthetic shift, pairing, provenance and write-protection tests. No user weights."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import ast
import json
from pathlib import Path
import unittest
import numpy as np
import readonly_utils as u
import registration_ops as ops
from selftest_shared import EvidenceTests, NullDeviceRegressionTests


class ShiftTests(unittest.TestCase):
    def sample(self):
        x = np.arange(2*14*9*10, dtype=np.float32).reshape(2, 14, 9, 10)
        x[:, 13] = x[:, 12]*2+17
        return x

    def test_exactly_thirteen_fixed_conditions(self):
        c = ops.conditions()
        self.assertEqual(len(c), 13); self.assertEqual(len({r['condition'] for r in c}), 13)
        self.assertEqual({r['magnitude_px'] for r in c}, {0, 1, 2, 4})
        for k in (1, 2, 4):
            self.assertEqual(len([r for r in c if r['magnitude_px'] == k]), 4)

    def test_baseline_is_exact_copy(self):
        x = self.sample(); y = ops.shift_terrain(x, 0, 0)
        self.assertTrue(np.array_equal(x, y)); self.assertFalse(np.shares_memory(x, y))

    def test_down_moves_content_down(self):
        x = self.sample(); y = ops.shift_terrain(x, 2, 0)
        self.assertTrue(np.array_equal(y[:, 12:, 2:], x[:, 12:, :-2]))

    def test_up_moves_content_up(self):
        x = self.sample(); y = ops.shift_terrain(x, -2, 0)
        self.assertTrue(np.array_equal(y[:, 12:, :-2], x[:, 12:, 2:]))

    def test_right_moves_content_right(self):
        x = self.sample(); y = ops.shift_terrain(x, 0, 4)
        self.assertTrue(np.array_equal(y[:, 12:, :, 4:], x[:, 12:, :, :-4]))

    def test_left_moves_content_left(self):
        x = self.sample(); y = ops.shift_terrain(x, 0, -4)
        self.assertTrue(np.array_equal(y[:, 12:, :, :-4], x[:, 12:, :, 4:]))

    def test_reflect_top_border_does_not_wrap(self):
        x = self.sample(); y = ops.shift_terrain(x, 1, 0)
        self.assertTrue(np.array_equal(y[:, 12:, 0], x[:, 12:, 1]))
        self.assertFalse(np.array_equal(y[:, 12:, 0], x[:, 12:, -1]))

    def test_reflect_bottom_border(self):
        x = self.sample(); y = ops.shift_terrain(x, -1, 0)
        self.assertTrue(np.array_equal(y[:, 12:, -1], x[:, 12:, -2]))

    def test_slope_dem_shift_together(self):
        x = self.sample()
        for c in ops.conditions():
            y = ops.shift_terrain(x, c['dy'], c['dx'])
            self.assertTrue(np.array_equal(y[:, 13], y[:, 12]*2+17))

    def test_all_optical_channels_bit_identical(self):
        x = self.sample()
        for c in ops.conditions():
            y = ops.shift_terrain(x, c['dy'], c['dx'])
            self.assertEqual(x[:, :12].tobytes(), y[:, :12].tobytes())

    def test_source_never_mutated_and_no_shared_storage(self):
        x = self.sample(); saved = x.tobytes(); x.setflags(write=False)
        for c in ops.conditions():
            y = ops.shift_terrain(x, c['dy'], c['dx'])
            self.assertFalse(np.shares_memory(x, y)); y[0, 12, 0, 0] = -123
            self.assertEqual(x.tobytes(), saved)

    def test_dtype_and_dimensions_unchanged(self):
        for dtype in (np.float32, np.float64):
            x = self.sample().astype(dtype); y = ops.shift_terrain(x, 4, 0)
            self.assertEqual(x.dtype, y.dtype); self.assertEqual(x.shape, y.shape)

    def test_no_renormalization(self):
        x = self.sample(); y = ops.shift_terrain(x, 0, 1)
        self.assertGreater(y[:, 12:].min(), 1)
        self.assertTrue(np.array_equal(y[:, 12:, :, 1:], x[:, 12:, :, :-1]))

    def test_invalid_offsets_rejected(self):
        for dy, dx in [(1, 1), (3, 0), (0, 8), (1.0, 0), (True, 0)]:
            with self.assertRaises(u.AnalysisError): ops.shift_terrain(self.sample(), dy, dx)

    def test_invalid_arrays_rejected(self):
        x = self.sample(); x[0, 0, 0, 0] = np.nan
        for arr in [x, np.zeros((2, 12, 9, 10), np.float32), np.zeros((14, 9, 10), np.float32),
                    np.zeros((0, 14, 9, 10), np.float32), self.sample().astype(np.int64)]:
            with self.assertRaises(u.AnalysisError): ops.shift_terrain(arr, 1, 0)

    def test_shift_at_or_beyond_size_rejected(self):
        with self.assertRaises(u.AnalysisError): ops.shift_terrain(np.zeros((1, 14, 4, 4), np.float32), 4, 0)


class SummaryTests(unittest.TestCase):
    def setup_data(self):
        coverage = [0, .02, .05, .08, .15, .35]
        rows = [{'filename': f'image_{i}.h5', 'mask_positive_ratio': v, 'true_label': int(v > .05)}
                for i, v in enumerate(coverage)]
        base = np.array([.1, .6, .2, .4, .7, .8])
        scores = {c['condition']: base.copy() for c in ops.conditions()}
        scores['shift_1px_up'] = np.array([.8, .2, .2, .7, .4, .8])
        return rows, scores

    def test_known_confusion_matrix_and_auc(self):
        r = ops.metrics([0, 0, 1, 1], [.1, .6, .7, .8], .5)
        self.assertEqual((r['TP'], r['FN'], r['TN'], r['FP']), (2, 0, 1, 1))
        self.assertEqual(r['ROC_AUC'], 1); self.assertEqual(r['BA'], .75)

    def test_threshold_equality_is_positive(self):
        r = ops.metrics([0, 1], [.5, .5], .5)
        self.assertEqual(r['TP'], 1); self.assertEqual(r['FP'], 1)

    def test_paired_corrections_and_new_errors(self):
        p = ops.paired_counts([0, 0, 1, 1], [.2, .8, .2, .8], [.8, .2, .8, .2], .5)
        self.assertEqual(p['corrected'], 2); self.assertEqual(p['new_errors'], 2)
        self.assertEqual(p['prediction_flips'], 4); self.assertEqual(p['delta_error_rate'], 0)

    def test_thirteen_conditions_and_sixty_five_strata(self):
        rows, scores = self.setup_data(); a, p, s = ops.summarize(rows, scores, .5)
        self.assertEqual(len(a), 13); self.assertEqual(len(p), 12*8); self.assertEqual(len(s), 13*5)
        self.assertTrue(all(r['n'] == 6 for r in a))

    def test_stratified_recall_and_fpr(self):
        rows, scores = self.setup_data(); _, _, s = ops.summarize(rows, scores, .5)
        base = {r['group']: r for r in s if r['condition'] == 'baseline'}
        self.assertEqual(base['zero_mask']['rate'], 0)
        self.assertEqual(base['positive_mask_up_to_5pct']['rate'], .5)
        self.assertEqual(base['(5%,10%]']['rate'], 0)
        self.assertEqual(base['(10%,20%]']['rate'], 1)

    def test_summary_deltas_and_pairing_consistency(self):
        rows, scores = self.setup_data(); overall, _, _ = ops.summarize(rows, scores, .5)
        b = overall[0]
        for r in overall:
            self.assertEqual(r['corrected']+r['new_errors'], r['prediction_flips'])
            self.assertEqual(r['TP']+r['FN'], 3); self.assertEqual(r['TN']+r['FP'], 3)
            self.assertEqual(r['delta_BA'], r['BA']-b['BA'])

    def test_missing_or_extra_condition_rejected(self):
        rows, scores = self.setup_data(); scores.pop('shift_4px_up')
        with self.assertRaises(u.AnalysisError): ops.summarize(rows, scores, .5)

    def test_no_sample_pooling_across_directions(self):
        rows, scores = self.setup_data(); a, _, _ = ops.summarize(rows, scores, .5)
        ranges = ops.direction_ranges(a)
        self.assertEqual(len(ranges), 3)
        self.assertTrue(all(r['direction_count'] == 4 and r['n_per_direction'] == 6 for r in ranges))

    def test_invalid_score_or_label_rejected(self):
        for y, s in [([0, 2], [.1, .4]), ([0, 1], [.1]), ([0, 1], [.1, np.inf])]:
            with self.assertRaises(u.AnalysisError): ops.metrics(y, s, .5)

    def test_unchanged_inputs_produce_zero_deltas(self):
        rows, scores = self.setup_data()
        for k in scores: scores[k] = scores['baseline'].copy()
        a, _, _ = ops.summarize(rows, scores, .5)
        self.assertTrue(all(r['prediction_flips'] == 0 and r['delta_ROC_AUC'] == 0 for r in a))

    def test_full_provenance_source_is_exact(self):
        self.assertEqual(u.verify_reference()['verified_definitions'], 24)
        e = u.read_json(u.ROOT/'evidence'/'project1_full_verified.json')
        self.assertEqual(e['threshold'], 0.3573892116546631)
        self.assertEqual(e['strict_load']['parameter_count'], 10199314)

    def test_analysis_entry_contains_no_training_or_checkpoint_save_calls(self):
        for name in ('run_project2.py', 'registration_ops.py', 'analysis_prepare.py', 'model_reader.py'):
            tree = ast.parse((u.ROOT/name).read_text())
            forbidden = {'backward', 'optimizer', 'init_center', 'save', 'train'}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden, name)


def main():
    # Tests use only private analysis temp files; keep their writes guarded too.
    import analysis_prepare as prep
    prep.setup_writes()
    suite = unittest.TestSuite()
    for cls in (ShiftTests, SummaryTests, EvidenceTests, NullDeviceRegressionTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise u.AnalysisError('合成自检失败；没有加载用户权重。')
    print(json.dumps({'synthetic_tests': result.testsRun, 'passed': True,
                      'scope': 'array shifts, fixed-threshold statistics, source identity and file guards',
                      'torch_real_checkpoint_inference': 'NOT RUN by synthetic selftest',
                      'user_checkpoint_or_HDF5_used': False}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
