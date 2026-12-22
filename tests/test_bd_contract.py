import unittest
import numpy as np
from tests.evaluation.test_validate import make_bundle
from tests.evaluation.test_statistics import _result
from tests.test_training_interface import synthetic, MODEL_CFG, INPUT_CFG, FAST
from src.training.trainer import train_source, predict_proba, extract_features
from src.training.baseline import train_fbcsp
from src.evaluation.validate import validate_bundle
from src.evaluation.statistics import aggregate_seeds, paired_comparison_table


class Contracts(unittest.TestCase):
    def setUp(self):
        x, y = synthetic()
        self.x = (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
        self.args = dict(X=self.x, y=y, train_idx=np.arange(36), val_idx=np.arange(36, 48),
                         subject=np.repeat([1, 2], [36, 12]), model_cfg=MODEL_CFG,
                         train_cfg=FAST, input_cfg=dict(INPUT_CFG, normalize=True))

    def test_source(self):
        result = train_source(**self.args)
        self.assertEqual(result['meta']['source_subjects'], ['1', '2'])
        self.assertEqual(result['meta']['val_subjects'], ['2'])
        for fn in (predict_proba, extract_features):
            with self.assertRaises(ValueError):
                fn(result['model'], self.x[:2] + 4)

    def test_leak(self):
        self.args['subject'][37] = 1
        with self.assertRaises(ValueError):
            train_source(**self.args)

    def test_val(self):
        self.x[37] += 10
        with self.assertRaises(ValueError):
            train_source(**self.args)

    def test_npz_contract(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.training.train import _load_npz
        with TemporaryDirectory() as d:
            path = Path(d) / 'data.npz'
            for flag in (True, False):
                np.savez(path, dataset='OpenBMI', X=self.x, y=self.args['y'], fs=128,
                         subject_id=self.args['subject'], normalize=flag)
                data = _load_npz(path, normalized=flag)
                np.testing.assert_array_equal(data['subject'], self.args['subject'])
                with self.assertRaises(ValueError):
                    _load_npz(path, normalized=not flag)

    def test_fbcsp(self):
        for flag in (True, None):
            with self.assertRaises(ValueError):
                train_fbcsp(X=self.x, y=self.args['y'], train_idx=np.arange(36),
                            cfg={'input': dict(INPUT_CFG, normalize=False)}, data_normalized=flag)

    def test_prediction_identity(self):
        for key, value in [('dataset','BNCI'), ('subject','h1'), ('session','sess01'),
                           ('run_id','wrong'), ('trial_id','unknown')]:
            b = make_bundle()
            for row in b['predictions']:
                row[key] = value
            with self.subTest(key=key):
                self.assertFalse(validate_bundle(b).ok)

    def test_complete(self):
        for key in ('predictions', 'records'):
            b = make_bundle()
            b[key].pop()
            with self.subTest(key=key):
                self.assertFalse(validate_bundle(b).ok)
        b = make_bundle()
        b['budget_table']['split_id'] = 'other'
        self.assertFalse(validate_bundle(b).ok)

    def test_seed_match(self):
        for data in [([0], [1]), ([0, 1], [0, 1])]:
            rows = [_result('a', m, i, 0.6) for m, ids in zip('AB', data) for i in ids]
            if len(rows) == 4:
                rows[0]['bacc'] = None
            with self.assertRaises(ValueError):
                paired_comparison_table(aggregate_seeds(rows), [('A', 'B')], n_resamples=100)
