# -*- coding: utf-8 -*-
"""源训练 / 候选适配 / 检查点接口测试。

数据为 synthetic 随机张量（8 通道，48 个假试次），只用 1–2 轮训练检查接口行为：
权重是否按候选冻结、BatchNorm 统计是否变化、检查点摘要是否一致。
这些测试不产生任何分类性能结论。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.models import CANDIDATES
from src.training.checkpoint import code_version, load_checkpoint, read_meta, state_dict_digest
from src.training.trainer import predict_proba, train_candidate, train_source

N_CH, N_T, N = 8, 256, 48
MODEL_CFG = {
    "name": "eegnet",
    "n_classes": 2,
    "params": {"F1": 4, "D": 2, "F2": 8, "kern_length": 64, "sep_kern": 16,
               "pool1": 4, "pool2": 8, "dropout": 0.5},
}
INPUT_CFG = {"fs": 128, "n_channels": N_CH}
FAST = {"epochs": 2, "batch_size": 8, "lr": 1e-3, "patience": 5, "seed": 0,
        "device": "cpu"}


def synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N, N_CH, N_T)).astype(np.float32)
    y = np.tile(np.array([0, 1], dtype=np.int64), N // 2)
    return X, y


class TestTrainingInterface(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="b_train_"))
        self.X, self.y = synthetic()

    def _train_source(self):
        return train_source(
            X=self.X, y=self.y,
            train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
            model_cfg=MODEL_CFG, train_cfg=FAST, input_cfg=INPUT_CFG,
            source_subjects=["synthetic"], split_id="synthetic_split",
            checkpoint_path=str(self.tmp / "src.pt"),
        )

    def test_source_training_writes_checkpoint(self):
        res = self._train_source()
        self.assertTrue((self.tmp / "src.pt").exists())
        self.assertTrue((self.tmp / "src.pt.meta.json").exists())
        self.assertEqual(len(res["history"]), 2)
        meta = read_meta(self.tmp / "src.pt")
        for key in ("model_name", "source_subjects", "split_id", "seeds",
                    "input_spec", "code_version", "weight_digest"):
            self.assertIn(key, meta)
        self.assertEqual(meta["input_spec"]["n_channels"], N_CH)
        self.assertEqual(meta["input_spec"]["n_samples"], N_T)

    def test_checkpoint_digest_stable(self):
        res = self._train_source()
        meta = read_meta(self.tmp / "src.pt")
        model = res["model"]
        self.assertEqual(meta["weight_digest"], state_dict_digest(model.state_dict()))
        # 重新读入后摘要仍一致
        import src.models as M
        clone = M.build_model(MODEL_CFG, N_CH, N_T)
        load_checkpoint(self.tmp / "src.pt", clone)
        self.assertEqual(state_dict_digest(clone.state_dict()), meta["weight_digest"])

    def test_c1_only_updates_head(self):
        src = self._train_source()
        w_before = {k: v.clone() for k, v in src["model"].state_dict().items()}
        res = train_candidate(
            X=self.X, y=self.y, cal_idx=np.arange(0, 20),
            checkpoint_path=str(self.tmp / "src.pt"), candidate="C1",
            train_cfg=FAST, out_checkpoint=str(self.tmp / "c1.pt"),
            split_id="synthetic_split",
        )
        after = res["model"].state_dict()
        self.assertTrue(torch.equal(w_before["block1.0.weight"], after["block1.0.weight"]))
        self.assertTrue(torch.equal(w_before["block2.0.weight"], after["block2.0.weight"]))
        self.assertFalse(torch.equal(w_before["fc.weight"], after["fc.weight"]))
        # BatchNorm running 统计量固定
        self.assertTrue(torch.equal(w_before["block1.1.running_mean"],
                                    after["block1.1.running_mean"]))
        meta = read_meta(self.tmp / "c1.pt")
        self.assertEqual(meta["candidate"], "C1")
        self.assertEqual(meta["source_weight_digest"], src["weight_digest"])

    def test_c2_updates_last_block_only(self):
        self._train_source()
        res = train_candidate(
            X=self.X, y=self.y, cal_idx=np.arange(0, 20),
            checkpoint_path=str(self.tmp / "src.pt"), candidate="C2",
            train_cfg=FAST,
        )
        names = res["trainable"]
        self.assertTrue(all(n.startswith(("block2.", "fc.")) for n in names), names)

    def test_c0_is_untouched_source(self):
        src = self._train_source()
        res = train_candidate(
            X=self.X, y=self.y, cal_idx=np.arange(0, 20),
            checkpoint_path=str(self.tmp / "src.pt"), candidate="C0", train_cfg={},
        )
        self.assertEqual(res["history"], [])
        self.assertEqual(
            state_dict_digest(res["model"].state_dict()), src["weight_digest"]
        )

    def test_all_candidates_share_source_digest(self):
        src = self._train_source()
        for cand in CANDIDATES:
            with self.subTest(candidate=cand):
                res = train_candidate(
                    X=self.X, y=self.y, cal_idx=np.arange(0, 12),
                    checkpoint_path=str(self.tmp / "src.pt"), candidate=cand,
                    train_cfg=FAST,
                )
                self.assertEqual(res["meta"]["source_weight_digest"], src["weight_digest"])

    def test_predict_proba_columns(self):
        self._train_source()
        proba = predict_proba(self._train_source()["model"], self.X[:10])
        self.assertEqual(proba.shape, (10, 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_code_version_is_string(self):
        self.assertIsInstance(code_version(), str)
        self.assertTrue(code_version())

    def test_normalize_declared_but_data_raw_rejected(self):
        """声明 normalize=True 但喂的是原始幅值数据 → 必须报错，而不是悄悄训练。"""
        with self.assertRaises(ValueError):
            train_source(
                X=self.X, y=self.y,
                train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
                model_cfg=MODEL_CFG, train_cfg=FAST,
                input_cfg={**INPUT_CFG, "normalize": True},
            )

    def test_normalized_data_passes_and_is_recorded(self):
        Xn = self.X.astype(np.float64)
        Xn = (Xn - Xn.mean(axis=-1, keepdims=True)) / (
            Xn.std(axis=-1, keepdims=True) + 1e-8
        )
        res = train_source(
            X=Xn.astype(np.float32), y=self.y,
            train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
            model_cfg=MODEL_CFG, train_cfg=FAST,
            input_cfg={**INPUT_CFG, "normalize": True},
        )
        self.assertTrue(res["meta"]["input_spec"]["normalize"])

    def test_subject_overlap_rejected(self):
        """训练与验证出现同一被试时必须报错，防止早停泄漏。"""
        subject = np.array(["s1"] * N)
        with self.assertRaises(ValueError):
            train_source(
                X=self.X, y=self.y,
                train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
                model_cfg=MODEL_CFG, train_cfg=FAST, input_cfg=INPUT_CFG,
                subject=subject,
            )

    def test_meta_records_train_and_validation_subjects(self):
        subject = np.array(["s1"] * 36 + ["s2"] * 12)
        res = train_source(
            X=self.X, y=self.y,
            train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
            model_cfg=MODEL_CFG, train_cfg=FAST, input_cfg=INPUT_CFG,
            subject=subject, split_id="synthetic_subject_split",
        )
        self.assertEqual(res["meta"]["train_subjects"], ["s1"])
        self.assertEqual(res["meta"]["val_subjects"], ["s2"])
        # 来源名单 = 训练 ∪ 验证，供 C/D 核对是否只用了开发组被试
        self.assertEqual(res["meta"]["source_subjects"], ["s1", "s2"])

    def test_predict_proba_normalize_guard(self):
        res = self._train_source()
        with self.assertRaises(ValueError):
            predict_proba(res["model"], self.X[:5], expected_normalize=True)

    def test_npz_normalize_mismatch_rejected(self):
        from src.training.train import _resolve_normalize

        with self.assertRaises(ValueError):
            _resolve_normalize({"normalize": np.array(True)}, {"normalize": False})
        self.assertTrue(_resolve_normalize({"normalize": np.array(True)},
                                          {"normalize": True}))

    def test_select_metric_records_all_val_metrics(self):
        """select_metric 可切换，且每轮都记录 loss / bacc / auc，供复核。"""
        res = train_source(
            X=self.X, y=self.y,
            train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
            model_cfg=MODEL_CFG, train_cfg={**FAST, "select_metric": "val_auc"},
            input_cfg=INPUT_CFG, source_subjects=["synthetic"],
            split_id="synthetic_split",
        )
        for key in ("val_loss", "val_bacc", "val_auc"):
            self.assertIn(key, res["history"][0])
        self.assertEqual(res["meta"]["train_cfg"]["select_metric"], "val_auc")

    def test_unknown_select_metric_rejected(self):
        with self.assertRaises(ValueError):
            train_source(
                X=self.X, y=self.y,
                train_idx=np.arange(0, 36), val_idx=np.arange(36, N),
                model_cfg=MODEL_CFG, train_cfg={**FAST, "select_metric": "val_f1"},
                input_cfg=INPUT_CFG,
            )

    def test_auc_and_bacc_on_known_case(self):
        """手工核对：完全可分时 AUC=1、bacc=1；全错时 AUC=0。"""
        from src.training.trainer import _balanced_accuracy, _roc_auc

        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(_roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(_roc_auc(labels, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        # 并列分数：AUC 应为 0.5
        self.assertAlmostEqual(_roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)
        self.assertAlmostEqual(
            _balanced_accuracy(labels, np.array([0, 1, 1, 0])), 0.5
        )
        self.assertAlmostEqual(
            _balanced_accuracy(labels, np.array([0, 0, 1, 1])), 1.0
        )


if __name__ == "__main__":
    unittest.main()
