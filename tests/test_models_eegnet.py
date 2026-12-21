# -*- coding: utf-8 -*-
"""EEGNet 结构与 C0–C3 冻结规则的接口测试。

全部使用 synthetic 随机张量（8 通道 × 256 点，小滤波器数），目的是让测试在几秒内跑完，
不涉及真实数据，也不产生任何准确率结论。
"""

from __future__ import annotations

import numpy as np
import torch
import unittest

from src.models import (
    EEGNet,
    apply_candidate,
    build_model,
    freeze_bn_running_stats,
    trainable_names,
)
from src.training.inputs import check_dataset
from src.training.trainer import predict_proba

N_CH, N_T = 8, 256


def small_model() -> EEGNet:
    return EEGNet(n_classes=2, n_channels=N_CH, n_samples=N_T, F1=4, D=2, F2=8)


def rand_batch(n: int = 6) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(n, N_CH, N_T)).astype(np.float32)


class TestEEGNetShape(unittest.TestCase):
    def test_forward_output_shape(self):
        model = small_model()
        out = model(torch.from_numpy(rand_batch(6)).unsqueeze(1))
        self.assertEqual(tuple(out.shape), (6, 2))
        self.assertFalse(torch.all(out.softmax(dim=1) == 0))

    def test_features_shape(self):
        model = small_model()
        feats = model.forward_features(torch.from_numpy(rand_batch(6)).unsqueeze(1))
        # F2 * (T / (pool1*pool2)) = 8 * 256/32
        self.assertEqual(tuple(feats.shape), (6, 8 * 8))

    def test_invalid_time_length_rejected(self):
        with self.assertRaises(ValueError):
            EEGNet(n_channels=N_CH, n_samples=250)  # 250 不能被 32 整除

    def test_openbmi_62ch_512_forward_backward(self):
        """OpenBMI 实际输入形状：62 通道 × 512 点（4 s @128 Hz），前向与反向都要通。"""
        model = EEGNet(n_channels=62, n_samples=512, F1=4, D=2, F2=8)
        x = torch.randn(4, 1, 62, 512)
        y = torch.tensor([0, 1, 0, 1])
        out = model(x)
        self.assertEqual(tuple(out.shape), (4, 2))
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(grads))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                            if p.grad is not None))

    def test_unknown_backbone_rejected(self):
        with self.assertRaises(ValueError):
            build_model({"name": "conformer"}, N_CH, N_T)


class TestProbabilityOrder(unittest.TestCase):
    def test_column_index_matches_class_index(self):
        """把分类头 bias 设成 [0, 5]，第 2 列（索引 1）必须接近 1，证明列序=类别序。"""
        model = small_model()
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.copy_(torch.tensor([0.0, 5.0]))
        proba = predict_proba(model, rand_batch(4))
        self.assertEqual(proba.shape, (4, 2))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue((proba[:, 1] > 0.99).all())
        self.assertTrue((proba[:, 0] < 0.01).all())


class TestFreezeRules(unittest.TestCase):
    def test_candidate_scopes(self):
        expected = {
            "C0": lambda n: False,
            "C1": lambda n: n.startswith("fc."),
            "C2": lambda n: n.startswith("fc.") or n.startswith("block2."),
            "C3": lambda n: True,
        }
        for candidate, pred in expected.items():
            with self.subTest(candidate=candidate):
                model = small_model()
                names = apply_candidate(model, candidate)
                self.assertEqual(set(names), set(trainable_names(model, candidate)))
                for n, p in model.named_parameters():
                    self.assertEqual(p.requires_grad, pred(n), f"{candidate} {n}")

    def test_c0_has_no_trainable_params(self):
        model = small_model()
        self.assertEqual(apply_candidate(model, "C0"), [])
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 0)

    def test_unknown_candidate_rejected(self):
        with self.assertRaises(ValueError):
            apply_candidate(small_model(), "C9")

    def test_bn_running_stats_frozen(self):
        """momentum 置 0 后，跑一步训练 running_mean 必须不变。"""
        model = small_model()
        apply_candidate(model, "C3")
        freeze_bn_running_stats(model)
        bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        self.assertTrue(bns)
        self.assertTrue(all(m.momentum == 0.0 for m in bns))
        before = [m.running_mean.clone() for m in bns]

        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        x = torch.from_numpy(rand_batch(8)).unsqueeze(1)
        y = torch.tensor([0, 1, 0, 1, 0, 1, 1, 0])
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()

        for m, b in zip(bns, before):
            self.assertTrue(torch.equal(m.running_mean, b))


class TestConstraints(unittest.TestCase):
    def test_max_norm_applied(self):
        model = small_model()
        with torch.no_grad():
            model.block1[2].weight.mul_(50.0)
            model.fc.weight.mul_(50.0)
        model.apply_constraints()
        dw_norm = model.block1[2].weight.flatten(1).norm(dim=1)
        fc_norm = model.fc.weight.norm(dim=1)
        self.assertTrue((dw_norm <= 1.0 + 1e-5).all(), dw_norm)
        self.assertTrue((fc_norm <= 0.25 + 1e-6).all(), fc_norm)


class TestInputChecks(unittest.TestCase):
    def test_label_out_of_range(self):
        X = rand_batch(4)
        with self.assertRaises(ValueError):
            check_dataset(X, np.array([0, 1, 2, 0]), fs=128)

    def test_missing_fs(self):
        with self.assertRaises(ValueError):
            check_dataset(rand_batch(4), np.array([0, 1, 0, 1]))

    def test_fs_mismatch(self):
        with self.assertRaises(ValueError):
            check_dataset(rand_batch(4), np.array([0, 1, 0, 1]), fs=250, expected_fs=128)

    def test_nan_rejected(self):
        X = rand_batch(4)
        X[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check_dataset(X, np.array([0, 1, 0, 1]), fs=128)

    def test_channel_mismatch(self):
        with self.assertRaises(ValueError):
            check_dataset(rand_batch(4), np.array([0, 1, 0, 1]), fs=128, n_channels=58)


if __name__ == "__main__":
    unittest.main()
