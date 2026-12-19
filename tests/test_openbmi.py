"""Synthetic OpenBMI contract tests, no participant data."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from src.models import EEGNet
from src.openbmi import load_session


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate config key')
    return dict(pairs)


class OpenBMI(unittest.TestCase):
    def test_model_contract(self):
        for name in ('eegnet_source', 'eegnet_candidates', 'fbcsp_lda'):
            path = Path(__file__).resolve().parents[1] / 'configs/models' / (name + '.json')
            cfg = json.loads(path.read_text(encoding='utf8'), object_pairs_hook=unique)
            inp = cfg['input']
            self.assertEqual([inp[k] for k in ('n_channels','fs','tmin','tmax')], [62,128,0,4])
            if name.startswith('eegnet'):
                m = EEGNet(n_channels=62, n_samples=512, n_classes=2, **cfg['model']['params'])
                with torch.no_grad():
                    self.assertEqual(tuple(m.eval()(torch.zeros(2,1,62,512)).shape), (2,2))

    @patch('src.openbmi.loadmat')
    def test_offline_labels(self, load):
        d = dict(x=np.broadcast_to(np.arange(400000, dtype='f')[:,None] % 91, (400000,62)),
                 fs=1000, t=np.arange(100)*4000, y_dec=np.tile([2,1],50), chan=np.arange(62))
        d['class'] = [['1','right'],['2','left']]
        load.return_value = {'EEG_MI_train': d}
        x,y,_,_ = load_session('synthetic')
        load.assert_called_once_with('synthetic',variable_names=['EEG_MI_train'],simplify_cells=True)
        self.assertEqual(x.shape, (100,62,512))
        np.testing.assert_array_equal(y, np.tile([0,1],50))
        np.testing.assert_allclose(x.std(-1), 1, atol=1e-5)
        d['class'] = [['1','left'],['2','right']]
        with self.assertRaises(ValueError):
            load_session('synthetic')
