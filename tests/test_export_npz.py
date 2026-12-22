# -*- coding: utf-8 -*-
"""export_npz 合成合同测试：隔离、长度一致性、normalize 字段与分文件名。

不含真实被试数据；load_session 由 mock 替换为固定形状的合成片段。
"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.data import export_npz

CHANNELS = [f"E{i + 1:02d}" for i in range(62)]


def _fake_load_session(path, *, normalize=True):
    # 固定 100 试次 × 62 通道 × 512 点；标签各 50。
    X = np.random.default_rng(0).normal(size=(100, 62, 512)).astype(np.float32)
    y = np.tile([0, 1], 50).astype(np.int64)
    return X, y, tuple(CHANNELS), np.arange(100) * 4000


class ExportNpzTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

        cfg = {"dev_subjects": [1], "holdout_subjects": [3, 4, 5]}
        self.cfg_path = self.root / "config.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    def _run(self, subjects, out, normalize=True, **kwargs):
        with patch("src.data.export_npz.load_session", side_effect=_fake_load_session):
            return export_npz.export_dev(
                self.root, subjects, out, normalize=normalize,
                config_path=self.cfg_path, **kwargs,
            )

    def test_normalize_field_saved_and_shape_aligned(self):
        out = self.root / "data.npz"
        summary = self._run([1], out, normalize=True)
        self.assertEqual(summary["n_trials"], 200)  # 两日 × 100
        self.assertTrue(out.exists())

        payload = np.load(out, allow_pickle=False)
        self.assertEqual(tuple(payload["X"].shape), (200, 62, 512))
        self.assertEqual(payload["y"].shape[0], 200)
        self.assertEqual(payload["subject_id"].shape[0], 200)
        self.assertEqual(payload["session"].shape[0], 200)
        self.assertEqual(payload["trial_id"].shape[0], 200)
        # normalize 字段随 npz 保存
        self.assertEqual(bool(payload["normalize"]), True)

    def test_raw_default_filename_differs_from_normalized(self):
        self.assertEqual(export_npz.DEFAULT_OUT_NORMALIZED, Path("splits/data.npz"))
        self.assertEqual(export_npz.DEFAULT_OUT_RAW, Path("splits/data_raw.npz"))
        self.assertNotEqual(export_npz.DEFAULT_OUT_NORMALIZED,
                            export_npz.DEFAULT_OUT_RAW)

    def test_raw_export_saves_normalize_false(self):
        out = self.root / "data_raw.npz"
        summary = self._run([1], out, normalize=False)
        self.assertEqual(summary["normalize"], False)
        payload = np.load(out, allow_pickle=False)
        self.assertEqual(bool(payload["normalize"]), False)

    def test_holdout_rejected_in_export(self):
        with self.assertRaises(ValueError):
            self._run([3], self.root / "leak.npz")

    def test_length_mismatch_raises(self):
        # 直接构造长度不一致的数组，验证一致性校验（含 session）。
        arrays = [
            np.zeros(200), np.zeros(199),
            np.zeros(200), np.zeros(200), np.asarray(["t"] * 200),
        ]
        with self.assertRaises(ValueError):
            export_npz._aligned_lengths(arrays)

    def test_cli_raw_defaults_to_raw_filename(self):
        out_dir = self.root / "splits"
        with patch("src.data.export_npz._default_subjects", return_value=[1]), \
             patch("src.data.export_npz.export_dev", return_value={"out": "x"}) as m:
            rc = export_npz.main([
                "--root", str(self.root), "--config", str(self.cfg_path), "--raw",
            ])
        self.assertEqual(rc, 0)
        _, kwargs = m.call_args
        self.assertEqual(kwargs["normalize"], False)
        self.assertEqual(m.call_args.args[2], export_npz.DEFAULT_OUT_RAW)


if __name__ == "__main__":
    unittest.main()
