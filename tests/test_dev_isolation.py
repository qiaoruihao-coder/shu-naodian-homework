import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.data import manifest as m
from src.data.export_npz import export_dev


class DevIsolation(TestCase):
    def test_direct_entrypoints_reject_before_any_read(self):
        root = Path('.')
        with patch.object(m, 'loadmat') as mat, patch('src.data.export_npz.load_session') as npz:
            for fn, args in [(m.build_session, (3, 1)), (m.build_subject_manifest, (3,)),
                             (m.build_batch_manifest, ([1, 3],)), (export_dev, ([1, 3], root))]:
                with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                    fn(root, *args)
            mat.assert_not_called()
            npz.assert_not_called()

    def test_invalid_requests(self):
        for ids in ([], [1, 1], [1, '01'], [True], [1.5]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                m.enforce_holdout_isolation(ids, m.DEFAULT_CONFIG)

    def test_invalid_config(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'cfg.json'
            with self.assertRaises((FileNotFoundError, ValueError)):
                m.enforce_holdout_isolation([3], path)
            for dev, hold in [([], [3]), ([1], []), ([1, 1], [3]), ([1], [3, 3]),
                              ([1, 2], [2]), ([1, 3], [4]), ([1, 55], [3])]:
                path.write_text(json.dumps(dict(dev_subjects=dev, holdout_subjects=hold)))
                with self.subTest(dev=dev, hold=hold), self.assertRaises(ValueError):
                    m.enforce_holdout_isolation([1], path)

    def test_custom_config_can_narrow_dev(self):
        with TemporaryDirectory() as d, patch.object(m, 'loadmat') as mat:
            path = Path(d) / 'cfg.json'
            path.write_text(json.dumps(dict(dev_subjects=[1], holdout_subjects=[3])))
            with self.assertRaises(ValueError):
                m.build_batch_manifest(Path(d), [2], config_path=path)
            mat.assert_not_called()
