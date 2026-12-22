# -*- coding: utf-8 -*-
"""手算样例核对指标公式（synthetic，不代表任何 EEG 实验结果）。"""
import unittest

import numpy as np

from src.evaluation.metrics import UndefinedMetric, bacc, confusion, kappa, roc_auc


class MetricsHandCalcTests(unittest.TestCase):
    def test_bacc_kappa_hand(self):
        # y_true: 0,0,1,1 ; y_pred: 0,1,1,1
        # 左类召回 1/2，右类召回 2/2=1 → BAcc = (0.5 + 1) / 2 = 0.75
        # po = 3/4 = 0.75；pe = 0.5*0.25 + 0.5*0.75 = 0.5
        # Kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        self.assertEqual(confusion(y_true, y_pred), {"tn": 1, "fp": 1, "fn": 0, "tp": 2})
        self.assertAlmostEqual(bacc(y_true, y_pred), 0.75)
        self.assertAlmostEqual(kappa(y_true, y_pred), 0.5)

    def test_auc_hand_with_ties(self):
        # 负类分数 0.2, 0.5；正类分数 0.5, 0.8；按「正类分数 > 负类分数」数 4 个配对：
        # 正 0.5 vs 负 0.2 胜(1)；正 0.5 vs 负 0.5 平(0.5)；
        # 正 0.8 vs 负 0.2 胜(1)；正 0.8 vs 负 0.5 胜(1)
        # AUC = (1 + 0.5 + 1 + 1) / 4 = 0.875
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.8]), 0.875)

    def test_auc_extremes(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(roc_auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)
        # 全部并列：AUC = 0.5
        self.assertAlmostEqual(roc_auc(y, [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_undefined_metrics_raise_with_reason(self):
        with self.assertRaises(UndefinedMetric):
            bacc([0, 0, 0], [0, 0, 0])
        with self.assertRaises(UndefinedMetric):
            roc_auc([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
        with self.assertRaises(UndefinedMetric):
            kappa([1, 1, 1], [1, 1, 1])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bacc([0, 2], [0, 1])
        with self.assertRaises(ValueError):
            bacc([0, 1], [0])
        with self.assertRaises(ValueError):
            roc_auc([0, 1], [0.1, float("nan")])
        with self.assertRaises(UndefinedMetric):
            roc_auc(np.array([1, 1]), np.array([0.1, 0.2]))


if __name__ == "__main__":
    unittest.main()
