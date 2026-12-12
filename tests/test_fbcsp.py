# -*- coding: utf-8 -*-
"""FBCSP + LDA 基线测试。

数据是 synthetic：两类试次在 10 Hz 上使用不同通道（一类偏 ch0–1，另一类偏 ch2–3），
叠加随机噪声。目的只是证明"频带分解→CSP→对数方差→LDA"这条链能分开两类、
接口输出符合约定，不代表任何真实脑电结果。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.models.fbcsp import FBCSPLDA
from src.training.baseline import train_fbcsp

FS = 128.0
N_CH, N_T = 4, 256


def make_data(n_per_class: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(N_T) / FS
    alpha = np.sin(2 * np.pi * 10.0 * t)
    trials, labels = [], []
    for label, active in ((0, (0, 1)), (1, (2, 3))):
        for _ in range(n_per_class):
            x = rng.normal(0.0, 0.3, size=(N_CH, N_T))
            for ch in active:
                x[ch] += rng.uniform(0.8, 1.2) * alpha
            trials.append(x.astype(np.float32))
            labels.append(label)
    return np.stack(trials), np.array(labels, dtype=np.int64)


class TestFBCSP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_data()

    def test_separable_data_is_learned(self):
        model = FBCSPLDA(fs=FS).fit(self.X, self.y)
        proba = model.predict_proba(self.X)
        self.assertEqual(proba.shape, (len(self.y), 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        acc = (proba.argmax(axis=1) == self.y).mean()
        self.assertGreater(acc, 0.9, f"synthetic 可分数据准确率过低：{acc:.3f}")

    def test_feature_dimension(self):
        model = FBCSPLDA(fs=FS, m_filters=2).fit(self.X, self.y)
        n_bands = len(model.bands)
        self.assertEqual(model.n_features(), n_bands * 2 * 2)
        self.assertEqual(model.transform(self.X).shape, (len(self.y), n_bands * 4))

    def test_band_above_nyquist_rejected(self):
        with self.assertRaises(ValueError):
            FBCSPLDA(fs=64.0, bands=((60, 70),))

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            FBCSPLDA(fs=FS).fit(self.X[:10], np.zeros(10, dtype=np.int64))

    def test_deterministic(self):
        p1 = FBCSPLDA(fs=FS).fit(self.X, self.y).predict_proba(self.X[:6])
        p2 = FBCSPLDA(fs=FS).fit(self.X, self.y).predict_proba(self.X[:6])
        np.testing.assert_allclose(p1, p2, atol=1e-6)

    def test_probability_columns_match_class_index(self):
        """第二类试次（ch2–3 强）的预测概率第 1 列应明显偏大。"""
        model = FBCSPLDA(fs=FS).fit(self.X, self.y)
        proba = model.predict_proba(self.X[self.y == 1])
        self.assertGreater(float(proba[:, 1].mean()), 0.8)

    def test_transform_before_fit_rejected(self):
        with self.assertRaises(RuntimeError):
            FBCSPLDA(fs=FS).transform(self.X)


class TestBaselineEntry(unittest.TestCase):
    def test_train_fbcsp_writes_artifact_and_meta(self):
        X, y = make_data(8)
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/models/fbcsp_lda.json")
            .read_text(encoding="utf-8")
        )
        cfg["input"]["fs"] = FS
        cfg["input"]["n_channels"] = N_CH
        tmp = Path(tempfile.mkdtemp(prefix="b_fbcsp_"))
        res = train_fbcsp(
            X=X, y=y, train_idx=np.arange(len(y)), cfg=cfg,
            split_id="synthetic_split", artifact_path=str(tmp / "fbcsp.pkl"),
        )
        self.assertTrue((tmp / "fbcsp.pkl").exists())
        self.assertTrue((tmp / "fbcsp.pkl.meta.json").exists())
        meta = json.loads((tmp / "fbcsp.pkl.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["model_name"], "fbcsp_lda")
        self.assertEqual(meta["input_spec"]["n_channels"], N_CH)
        self.assertEqual(meta["split_id"], "synthetic_split")
        self.assertEqual(len(res["artifact_digest"]), 64)

    def test_missing_fs_rejected(self):
        X, y = make_data(4)
        with self.assertRaises(ValueError):
            train_fbcsp(X=X, y=y, train_idx=np.arange(len(y)),
                        cfg={"fbcsp": {}, "input": {}})


if __name__ == "__main__":
    unittest.main()
