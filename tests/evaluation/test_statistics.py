# -*- coding: utf-8 -*-
"""被试级种子平均与配对统计的 synthetic 手算样例。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation.statistics import (
    aggregate_seeds,
    degradation_ratio,
    holm_adjust,
    missingness_report,
    paired_bootstrap_ci,
    paired_comparison_table,
    selection_regret,
    wilcoxon_signed_rank,
    write_summary_csv,
)


def _result(subject, rule, seed, value, *, missing_auc=False, backbone="eegnet",
            dataset="synthetic", budget=10, split_id="fold1"):
    return {
        "dataset": dataset, "backbone": backbone, "split_id": split_id,
        "budget_per_class": budget, "selection_rule": rule, "subject": subject,
        "pretrain_seed": 0, "sample_seed": 0, "finetune_seed": seed,
        "bacc": value, "kappa": value, "auc": "" if missing_auc else value,
    }


class StatisticsTests(unittest.TestCase):
    def test_aggregate_seeds_averages_and_reports_missing(self):
        rows = [
            _result("s1", "m", 0, 0.6),
            _result("s1", "m", 1, 0.8, missing_auc=True),
            _result("s1", "m", 2, 0.7),
            _result("s2", "m", 0, 0.5),
        ]
        agg = aggregate_seeds(rows)
        self.assertEqual(len(agg), 2)
        first = agg[0]
        self.assertEqual(first["subject"], "s1")
        self.assertEqual(first["n_seeds"], 3)
        self.assertAlmostEqual(first["bacc"], 0.7)
        self.assertAlmostEqual(first["auc"], 0.65)  # 只用两个有效种子，不把缺失当 0
        self.assertEqual(first["auc_n"], 2)
        self.assertEqual(first["auc_missing"], 1)

        with self.assertRaises(ValueError):
            aggregate_seeds(rows + [_result("s1", "m", 0, 0.6)])
        with self.assertRaises(ValueError):
            aggregate_seeds([{"subject": "s1"}])

    def test_bootstrap_ci_deterministic_and_hand_constant(self):
        low, high = paired_bootstrap_ci([0.1, 0.1, 0.1], n_resamples=200, seed=0)
        self.assertAlmostEqual(low, 0.1)
        self.assertAlmostEqual(high, 0.1)
        diffs = [0.1, -0.2, 0.3, 0.0, 0.15]
        first = paired_bootstrap_ci(diffs, n_resamples=500, seed=7)
        second = paired_bootstrap_ci(diffs, n_resamples=500, seed=7)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], np.mean(diffs))
        self.assertGreaterEqual(first[1], np.mean(diffs))
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([], seed=0)

    def test_wilcoxon_and_holm_hand(self):
        self.assertEqual(wilcoxon_signed_rank([0.0, 0.0]), {
            "statistic": 0.0, "p_value": 1.0, "n_nonzero": 0,
        })
        symmetric = wilcoxon_signed_rank([1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
        self.assertAlmostEqual(symmetric["p_value"], 1.0)
        self.assertEqual(symmetric["n_nonzero"], 6)

        # Holm 手算：排序 0.01*3=0.03，0.03*2=0.06，0.04*1=0.04 累积取最大 -> 0.06
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(holm_adjust([0.01, None, 0.02]), [0.02, None, 0.02])
        with self.assertRaises(ValueError):
            holm_adjust([1.2])

    def test_degradation_ratio_and_regret(self):
        # s1 0.4<0.5 退化；s2 0.6>=0.5 不退化；s3 0.5<0.6 退化
        ratio = degradation_ratio([0.4, 0.6, 0.5], [0.5, 0.5, 0.6])
        self.assertAlmostEqual(ratio, 2.0 / 3.0)
        self.assertAlmostEqual(
            degradation_ratio([0.4, 0.6], [0.5, 0.5], tolerance=0.2), 0.0,
        )
        regret = selection_regret([0.5, 0.6], [0.7, 0.6])
        self.assertAlmostEqual(regret["mean"], 0.1)
        self.assertAlmostEqual(regret["per_subject"][0], 0.2)
        self.assertAlmostEqual(regret["per_subject"][1], 0.0)
        with self.assertRaises(ValueError):
            selection_regret([0.6], [0.5])

    def test_paired_comparison_table_holm_and_missing_pairs(self):
        # 3 个被试，方法 m 减基线 C0 的差为 [0.1, 0.2, 0.3]；另一比较 neg 为 [-0.1,-0.2,-0.3]
        rows = []
        for subject, base in (("s1", 0.5), ("s2", 0.5), ("s3", 0.5)):
            rows.append(_result(subject, "m", 0, base + {"s1": 0.1, "s2": 0.2, "s3": 0.3}[subject]))
            rows.append(_result(subject, "neg", 0, base - {"s1": 0.1, "s2": 0.2, "s3": 0.3}[subject]))
            rows.append(_result(subject, "C0", 0, base))
        agg = aggregate_seeds(rows)
        table = paired_comparison_table(
            agg, [("m", "C0"), ("neg", "C0")],
            n_resamples=200, seed=0,
        )
        self.assertEqual(len(table), 2)
        first = table[0]
        self.assertEqual(first["method"], "m")
        self.assertEqual(first["n_subjects"], 3)
        self.assertAlmostEqual(first["mean_diff"], 0.2)
        self.assertLessEqual(first["ci_low"], first["ci_high"])
        self.assertAlmostEqual(first["degradation_ratio"], 0.0)
        self.assertIsNotNone(first["wilcoxon_p"])
        self.assertIsNotNone(first["wilcoxon_p_holm"])
        self.assertGreaterEqual(first["wilcoxon_p_holm"], first["wilcoxon_p"])
        self.assertAlmostEqual(table[1]["degradation_ratio"], 1.0)

        # 缺少成对分数的被试计入 n_missing_pairs，不被当作 0
        rows2 = rows + [_result("s4", "m", 0, 0.9)]
        agg2 = aggregate_seeds(rows2)
        table2 = paired_comparison_table(
            agg2, [("m", "C0")], n_resamples=100, seed=0,
        )
        self.assertEqual(table2[0]["n_subjects"], 3)
        self.assertEqual(table2[0]["n_missing_pairs"], 1)

    def test_missingness_report_by_status_and_metric(self):
        rows = [
            {**_result("s1", "m", 0, 0.6), "status": "completed"},
            {**_result("s2", "m", 0, ""), "status": "failed"},
            {**_result("s3", "m", 0, ""), "status": "not_run"},
        ]
        report = missingness_report(rows)
        self.assertEqual(len(report), 3)
        by_status = {row["status"]: row for row in report}
        self.assertEqual(by_status["completed"]["bacc_n"], 1)
        self.assertEqual(by_status["completed"]["bacc_missing"], 0)
        self.assertEqual(by_status["failed"]["bacc_n"], 0)
        self.assertEqual(by_status["failed"]["bacc_missing"], 1)
        self.assertEqual(by_status["not_run"]["auc_missing"], 1)

    def test_write_summary_csv_exclusive_and_empty_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            write_summary_csv(path, [{"a": 1, "b": None}])
            self.assertEqual(path.read_text(encoding="utf-8").splitlines(),
                             ["a,b", "1,"])
            with self.assertRaises(FileExistsError):
                write_summary_csv(path, [{"a": 2, "b": None}])


if __name__ == "__main__":
    unittest.main()
