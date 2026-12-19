# -*- coding: utf-8 -*-
"""第二日预测评分接口的 synthetic 手算样例。"""
import copy
import unittest

from src.evaluation.scoring import score_predictions


def _rows():
    y_true = [0, 0, 1, 1]
    p_right = [0.2, 0.5, 0.5, 0.8]
    out = []
    for i, (yt, pr) in enumerate(zip(y_true, p_right)):
        pl = round(1.0 - pr, 6)
        out.append({
            "run_id": "syn_r1", "dataset": "synthetic", "subject": "t1",
            "session": "sess02", "trial_id": i, "y_true": yt,
            "p_left": pl, "p_right": pr, "y_pred": 1 if pr > pl else 0,
        })
    return out


class ScoringTests(unittest.TestCase):
    def test_hand_metrics(self):
        result = score_predictions(_rows())
        self.assertAlmostEqual(result["bacc"], 0.75)
        self.assertAlmostEqual(result["kappa"], 0.5)
        self.assertAlmostEqual(result["auc"], 0.875)
        self.assertEqual(result["n_trials"], 4)
        self.assertEqual(result["undefined"], {})

    def test_undefined_metrics_not_zero_filled(self):
        rows = _rows()
        for row in rows:
            row["y_true"] = 0
            row["p_right"] = 0.2
            row["p_left"] = 0.8
            row["y_pred"] = 0
        result = score_predictions(rows)
        self.assertIsNone(result["bacc"])
        self.assertIsNone(result["kappa"])
        self.assertIsNone(result["auc"])
        self.assertEqual(set(result["undefined"]), {"bacc", "kappa", "auc"})
        self.assertTrue(all(result["undefined"].values()))

    def test_rejects_invalid_or_mixed_predictions(self):
        bad = _rows()
        bad[0]["y_pred"] = 1
        with self.assertRaises(ValueError):
            score_predictions(bad)
        mixed = _rows()
        mixed[0]["subject"] = "t2"
        with self.assertRaises(ValueError):
            score_predictions(mixed)
        duplicate = copy.deepcopy(_rows())
        duplicate.append(copy.deepcopy(duplicate[0]))
        with self.assertRaises(ValueError):
            score_predictions(duplicate)


if __name__ == "__main__":
    unittest.main()
