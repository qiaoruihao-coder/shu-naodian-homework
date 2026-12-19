# -*- coding: utf-8 -*-
"""E2 简单选择与等权集成的 synthetic 单元测试（无真实 EEG 结果）。"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.baselines.selection import (
    PredictionAlignmentError,
    day1_oof_selection,
    equal_weight_ensemble,
    fixed_selection,
    history_best_selection,
    run_e2_selections,
    selected_predictions,
)
from src.selection import Calibration

Y = np.tile([0, 1], 5)


def _oof(preds):
    """把各候选的 0/1 预测转成 (4, N, 2) 合法概率数组。"""
    out = []
    for pred in preds:
        right = np.where(np.asarray(pred) == 1, 0.8, 0.2)
        out.append(np.stack([1.0 - right, right], axis=1))
    return np.stack(out)


def make_cal(subject, *, oof=None, separation=None, drift=None, digest="sha",
             split="fold1", sources=("src",), y=None):
    y = Y.copy() if y is None else np.asarray(y)
    if oof is None:
        preds = [np.zeros_like(y), y.copy(), y.copy(), np.ones_like(y)]
        oof = _oof(preds)
    return Calibration(subject, split, digest, tuple(sources), y, oof,
                       separation=separation, drift=drift)


def make_records(by_subject, *, budget=5, split_id="fold1", checkpoint_id="sha"):
    rows = []
    for subject, values in by_subject.items():
        for k, value in enumerate(values):
            rows.append({
                "subject": subject, "split_id": split_id,
                "checkpoint_id": checkpoint_id, "budget_per_class": budget,
                "candidate": f"C{k}", "bacc": value,
            })
    return rows


def predictions(candidate, trial_ids=(0, 1), p_right=(0.1, 0.8), y_true=(0, 1)):
    subject = "t1"
    out = []
    for tid, pr, yt in zip(trial_ids, p_right, y_true):
        pl = round(1.0 - pr, 6)
        out.append({
            "run_id": f"syn_{candidate}", "dataset": "synthetic",
            "subject": subject, "session": "sess02", "trial_id": tid,
            "y_true": yt, "p_left": pl, "p_right": pr,
            "y_pred": 1 if pr > pl else 0,
        })
    return out


class SimpleSelectionTests(unittest.TestCase):
    def test_fixed_selection_and_validation(self):
        target = make_cal("t1")
        row = fixed_selection(target, "C1", held_out={"t1"}, run_id="r1")
        self.assertEqual(row["candidate"], "C1")
        self.assertEqual(row["selection_rule"], "fixed_C1")
        self.assertEqual(row["budget_per_class"], 5)
        self.assertEqual(row["feature_version"], "v1")
        with self.assertRaises(ValueError):
            fixed_selection(target, "C4", held_out={"t1"}, run_id="r1")
        with self.assertRaises(ValueError):
            fixed_selection(target, "C0", held_out={"other"}, run_id="r1")

    def test_day1_oof_best_hand_and_tie(self):
        y = Y
        preds = [
            np.zeros_like(y),                 # 全 0：BAcc 0.5
            np.array([1, 1, 0, 1, 0, 1, 0, 1, 0, 1]),  # 左 4/5，右 5/5 -> 0.9
            y.copy(),                         # 全对 -> 1.0
            np.ones_like(y),                  # 全 1：BAcc 0.5
        ]
        target = make_cal("t1", oof=_oof(preds))
        row = day1_oof_selection(target, held_out={"t1"}, run_id="r1")
        self.assertEqual(row["candidate"], "C2")
        self.assertAlmostEqual(row["day1_bacc_C0"], 0.5)
        self.assertAlmostEqual(row["day1_bacc_C1"], 0.9)
        self.assertAlmostEqual(row["day1_bacc_C2"], 1.0)
        # 并列时取更小索引 C0
        tied = _oof([y, y, y, y])
        row_tie = day1_oof_selection(make_cal("t1", oof=tied), held_out={"t1"}, run_id="r1")
        self.assertEqual(row_tie["candidate"], "C0")

    def test_history_best_hand_and_errors(self):
        target = make_cal("t1")
        history = [make_cal("h1"), make_cal("h2")]
        records = make_records({
            "h1": [0.5, 0.6, 0.7, 0.6],
            "h2": [0.5, 0.5, 0.8, 0.4],
        })
        row = history_best_selection(
            history, records, target, held_out={"t1"}, run_id="r1",
        )
        self.assertEqual(row["candidate"], "C2")
        self.assertAlmostEqual(row["history_bacc_C2"], 0.75)
        self.assertAlmostEqual(row["history_bacc_C1"], 0.55)

        # 并列：C1 与 C3 平均都 0.7，取更小索引 C1
        tied = make_records({
            "h1": [0.5, 0.7, 0.5, 0.7],
            "h2": [0.5, 0.7, 0.5, 0.7],
        })
        row_tie = history_best_selection(
            history, tied, target, held_out={"t1"}, run_id="r1",
        )
        self.assertEqual(row_tie["candidate"], "C1")

        with self.assertRaises(ValueError):
            history_best_selection(history, records[:-1], target, held_out={"t1"}, run_id="r1")
        with self.assertRaises(ValueError):
            history_best_selection(
                [history[0], make_cal("t1")], records, target,
                held_out={"t1"}, run_id="r1",
            )
        with self.assertRaises(ValueError):
            history_best_selection(
                [make_cal("h1"), make_cal("h1")], records, target,
                held_out={"t1"}, run_id="r1",
            )

    def test_equal_weight_ensemble_aligns_by_trial_key_not_row_order(self):
        by_candidate = {
            "C0": predictions("C0", p_right=(0.1, 0.8)),
            "C1": predictions("C1", p_right=(0.3, 0.6))[::-1],
            "C2": predictions("C2", p_right=(0.2, 0.7)),
            "C3": predictions("C3", p_right=(0.4, 0.9)),
        }
        rows = equal_weight_ensemble(by_candidate, run_id="ens")
        self.assertEqual([row["trial_id"] for row in rows], [0, 1])
        self.assertAlmostEqual(rows[0]["p_right"], 0.25)
        self.assertAlmostEqual(rows[1]["p_right"], 0.75)
        self.assertAlmostEqual(rows[0]["p_left"], 0.75)
        self.assertEqual([row["y_pred"] for row in rows], [0, 1])
        self.assertEqual({row["run_id"] for row in rows}, {"ens"})

    def test_selected_predictions_for_candidate_and_ensemble(self):
        base = {
            "C0": predictions("C0", p_right=(0.1, 0.8)),
            "C1": predictions("C1", p_right=(0.3, 0.6)),
            "C2": predictions("C2", p_right=(0.2, 0.7)),
            "C3": predictions("C3", p_right=(0.4, 0.9)),
        }
        chosen = selected_predictions(base, "C1", run_id="locked")
        self.assertEqual({row["run_id"] for row in chosen}, {"locked"})
        self.assertEqual([row["p_right"] for row in chosen], [0.3, 0.6])
        ens = selected_predictions(base, "ensemble", run_id="locked_ens")
        self.assertAlmostEqual(ens[0]["p_right"], 0.25)
        self.assertAlmostEqual(ens[1]["p_right"], 0.75)
        with self.assertRaises(ValueError):
            selected_predictions(base, "C4", run_id="x")
        partial = {"C1": base["C1"]}
        with self.assertRaises(ValueError):
            selected_predictions(partial, "C2", run_id="x")

    def test_ensemble_reports_missing_duplicate_and_conflict(self):
        base = {
            "C0": predictions("C0"), "C1": predictions("C1"),
            "C2": predictions("C2"), "C3": predictions("C3"),
        }
        missing = {k: list(v) for k, v in base.items()}
        missing["C2"] = missing["C2"][:-1]
        with self.assertRaises(PredictionAlignmentError) as ctx:
            equal_weight_ensemble(missing, run_id="ens")
        self.assertIn("C2", ctx.exception.missing)

        dup = {k: list(v) for k, v in base.items()}
        dup["C1"].append(dict(dup["C1"][0]))
        with self.assertRaises(PredictionAlignmentError) as ctx:
            equal_weight_ensemble(dup, run_id="ens")
        self.assertIn("C1", ctx.exception.duplicates)

        conflict = {k: list(v) for k, v in base.items()}
        conflict["C3"][1]["y_true"] = 0
        with self.assertRaises(PredictionAlignmentError) as ctx:
            equal_weight_ensemble(conflict, run_id="ens")
        self.assertTrue(ctx.exception.conflicts)

        incomplete = {k: v for k, v in base.items() if k != "C3"}
        with self.assertRaises(PredictionAlignmentError) as ctx:
            equal_weight_ensemble(incomplete, run_id="ens")
        self.assertEqual(ctx.exception.missing_candidates, ["C3"])

    def test_run_e2_selections_writes_all_rules_exclusively(self):
        preds = [
            np.zeros_like(Y),
            np.array([1, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
            Y.copy(),
            np.ones_like(Y),
        ]
        target = make_cal("t1", oof=_oof(preds))
        history = [make_cal("h1"), make_cal("h2")]
        records = make_records({
            "h1": [0.5, 0.6, 0.7, 0.6],
            "h2": [0.5, 0.5, 0.8, 0.4],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e2" / "selection_log.csv"
            rows = run_e2_selections(
                history, [target], records, held_out={"t1"}, run_id="e2", output=path,
            )
            self.assertEqual(len(rows), 7)
            self.assertEqual(
                {row["selection_rule"] for row in rows},
                {"fixed_C0", "fixed_C1", "fixed_C2", "fixed_C3",
                 "history_best", "day1_oof_best", "equal_weight_ensemble"},
            )
            chosen = {row["selection_rule"]: row["candidate"] for row in rows}
            self.assertEqual(chosen["history_best"], "C2")
            self.assertEqual(chosen["day1_oof_best"], "C2")
            self.assertEqual(chosen["equal_weight_ensemble"], "ensemble")
            with path.open(encoding="utf-8") as fh:
                saved = list(csv.DictReader(fh))
            self.assertEqual(len(saved), 7)
            self.assertIn("history_bacc_C2", saved[0])
            with self.assertRaises(FileExistsError):
                run_e2_selections(
                    history, [target], records, held_out={"t1"}, run_id="e2", output=path,
                )


if __name__ == "__main__":
    unittest.main()
