"""Synthetic only. No EEG performance claims."""
import unittest
from dataclasses import replace
import numpy as np


def first(subject):
    from src.selection import Calibration
    y = np.tile([0, 1], 5)
    p = np.eye(2)[y]
    return Calibration(subject, 'fold1', 'sha', ('src',), y, np.stack([p, p, p, p]))


class SelectorTests(unittest.TestCase):
    def test_gain_and_fallback(self):
        from src.selection import fit
        rows = [first('a'), first('b')]
        model = fit(rows, [[.5, .4, .8, .4]] * 2, held_out={'t'})
        self.assertEqual(model.select(first('t'))['candidate'], 'C2')
        self.assertEqual(model.select(first('t'), threshold=.4)['candidate'], 'C0')

    def test_isolation(self):
        from src.selection import fit
        a, b = first('a'), first('b')
        scores = [[.5]*4]*2
        for bad in [first('t'), a, replace(b, sources=('t',)), replace(b, sources=('b',)),
                    replace(b, split='different'), replace(b, oof=b.oof * 2)]:
            with self.assertRaises(ValueError):
                fit([a, bad], scores, held_out={'t'})
        model = fit([a, b], scores, held_out={'t'})
        with self.assertRaises(ValueError):
            model.select(a)
        self.assertEqual(model.select(first('t'))['candidate'], 'C0')

    def test_ablation(self):
        from src.selection import fit
        rows = [first('a'), first('b')]
        for sup in ['same_day', 'shuffle']:
            for drop in ['score', 'disagreement']:
                m = fit(rows, [[.5,.7,.4,.4]]*2, held_out={'t'}, supervision=sup, drop=drop)
                self.assertEqual(m.select(first('t'), penalty=0)['candidate'],
                                 'C0' if sup == 'same_day' else 'C1')

    def test_b_interface(self):
        import tempfile
        from pathlib import Path
        from tests.test_training_interface import synthetic, MODEL_CFG, INPUT_CFG, FAST
        from src.training import train_source
        from src.selection import from_checkpoint, fit
        X, y = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/'source.pt')
            train_source(X=X[:24], y=y[:24], train_idx=np.arange(16), val_idx=np.arange(16,24),
                         model_cfg=MODEL_CFG, input_cfg=INPUT_CFG, train_cfg=FAST,
                         source_subjects=['src'], split_id='fold1', checkpoint_path=path)
            target = from_checkpoint('t', X[24:44], y[24:44], np.repeat([0,1],10), path, FAST)
            self.assertEqual(target.oof.shape, (4,20,2))
            self.assertTrue(np.isfinite(target.separation))
            self.assertEqual(len(target.drift), 3)
            self.assertTrue(np.all(np.asarray(target.drift) > 0))
            self.assertEqual(target.features(None).shape, (11,))
            self.assertEqual(target.features('drift').shape, (8,))
            self.assertEqual(target.features('separation').shape, (10,))
            rows = [replace(target, subject=s) for s in 'ab']
            m = fit(rows, [[.5,.6,.3,.2]]*2, held_out={'t'})
            self.assertEqual(m.select(target)['candidate'], 'C1')
            with self.assertRaises(ValueError):
                from_checkpoint('src', X[24:44], y[24:44], np.repeat([0,1],10), path, FAST)
