"""Synthetic fold tests."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from tests.test_selection import first


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'selection_log.csv'
        self.records = [dict(subject=s, split_id='fold1', checkpoint_id='sha',
                             budget_per_class=5, candidate=f'C{k}', bacc=val)
                        for s in 'ab' for k, val in enumerate([.5,.4,.7,.2])]

    def batch(self, data):
        from src.selection.batch import run_fold
        return run_fold([first('b'), first('a')], [first('t')], data,
                        held_out={'t'}, run_id='synthetic', output=self.path)

    def test_saved(self):
        self.batch(self.records[::-1])
        with self.path.open(encoding='utf8') as f:
            row, = csv.DictReader(f)
        self.assertEqual(row['candidate'], 'C2')
        self.assertAlmostEqual(float(row['gain_C2']), .2)
        with self.assertRaises(FileExistsError):
            self.batch(self.records)

    def test_corrupt(self):
        for key, value in [('subject','t'), ('checkpoint_id','wrong'), ('split_id','other'),
                           ('candidate','C1'), ('budget_per_class',10), ('bacc',float('nan'))]:
            with self.assertRaises(ValueError):
                self.batch([dict(self.records[0], **{key:value}), *self.records[1:]])
        with self.assertRaises(ValueError):
            self.batch(self.records[:-1])
        self.assertFalse(self.path.exists())

    def test_alignment(self):
        from src.selection.batch import align
        self.records[0]['bacc'] = .9
        aligned = align([first('b'), first('a')], self.records[::-1])
        self.assertEqual([r[0] for r in aligned], [.5, .9])
