# -*- coding: utf-8 -*-
"""E3/E4 配置与运行器的 synthetic 测试（复用 C 的 run_fold，不产生真实结果）。"""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.evaluation.experiments import (
    load_experiment_config,
    run_c_ablation,
    shuffle_permutation,
    validate_experiment_config,
)
from src.evaluation.validate import check_selection_log
from src.selection import Calibration, fit

ROOT = Path(__file__).resolve().parents[2]
E3_CONFIG = ROOT / "configs" / "ablation" / "e3_supervision.json"
E4_CONFIG = ROOT / "configs" / "ablation" / "e4_design.json"
Y = np.tile([0, 1], 5)


def make_cal(subject, *, extended=False):
    p = np.eye(2)[Y]
    oof = np.stack([p, p, p, p])
    if extended:
        return Calibration(subject, "fold1", "sha", ("src",), Y, oof,
                           separation=1.0, drift=(0.1, 0.2, 0.3))
    return Calibration(subject, "fold1", "sha", ("src",), Y, oof)


def make_records():
    rows = []
    for subject in ("a", "b"):
        for k, value in enumerate([0.5, 0.4, 0.7, 0.2]):
            rows.append({
                "subject": subject, "split_id": "fold1", "checkpoint_id": "sha",
                "budget_per_class": 5, "candidate": f"C{k}", "bacc": value,
            })
    return rows


def read_csv(path):
    with Path(path).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class ExperimentConfigTests(unittest.TestCase):
    def test_configs_cover_e3_and_e4(self):
        e3 = load_experiment_config(E3_CONFIG)
        self.assertEqual(set(e3["experiments"]), {"cross_day", "same_day", "shuffle"})
        self.assertEqual(
            {v["supervision"] for v in e3["experiments"].values()},
            {"cross_day", "same_day", "shuffle"},
        )
        e4 = load_experiment_config(E4_CONFIG)
        self.assertEqual(
            set(e4["experiments"]),
            {"full", "no_penalty", "drop_score", "drop_disagreement",
             "drop_separation", "drop_drift"},
        )
        self.assertEqual(e4["experiments"]["no_penalty"]["penalty"], 0.0)
        for name in ("drop_score", "drop_disagreement", "drop_separation", "drop_drift"):
            self.assertEqual(e4["experiments"][name]["drop"], name.removeprefix("drop_"))

    def test_config_validation_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            validate_experiment_config({"experiments": {"x": {"supervision": "bad"}}})
        with self.assertRaises(ValueError):
            validate_experiment_config({"experiments": {"x": {"drop": "drift2"}}})
        with self.assertRaises(ValueError):
            validate_experiment_config({"experiments": {"x": {"unknown": 1}}})
        with self.assertRaises(ValueError):
            validate_experiment_config({"experiments": {"x": {"repeats": 1}}})
        with self.assertRaises(ValueError):
            validate_experiment_config({"experiments": {}})

    def test_shuffle_permutation_matches_c_semantics(self):
        rows = [make_cal("a"), make_cal("b"), make_cal("c")]
        scores = np.array([
            [0.5, 0.4, 0.7, 0.3],
            [0.5, 0.6, 0.5, 0.4],
            [0.5, 0.3, 0.8, 0.2],
        ])
        seed = 11
        perm = shuffle_permutation(3, seed)
        self.assertEqual(perm, [int(i) for i in np.random.default_rng(seed).permutation(3)])
        target = make_cal("t")
        selected_shuffle = fit(rows, scores, held_out={"t"}, seed=seed,
                               repeats=4, supervision="shuffle").select(target)
        selected_manual = fit(rows, scores[perm], held_out={"t"}, seed=seed,
                              repeats=4, supervision="cross_day").select(target)
        self.assertEqual(selected_shuffle["candidate"], selected_manual["candidate"])
        np.testing.assert_allclose(selected_shuffle["gain"], selected_manual["gain"])
        np.testing.assert_allclose(selected_shuffle["sd"], selected_manual["sd"])


class AblationRunnerTests(unittest.TestCase):
    def test_e3_runner_logs_and_permutation(self):
        rows = [make_cal("b"), make_cal("a")]
        target = make_cal("t")
        with tempfile.TemporaryDirectory() as tmp:
            results = run_c_ablation(
                rows, [target], make_records(), held_out={"t"},
                config=E3_CONFIG, output_dir=tmp, run_id="e3", seed=3,
            )
            self.assertEqual(len(results), 3)
            for item in results:
                log = read_csv(item["selection_log"])
                report = check_selection_log(
                    log, held_out={"t"}, split_id="fold1",
                    source_digest={"sha"}, budget_per_class=5,
                )
                self.assertTrue(report.ok, msg=report.as_dict())
                self.assertEqual(log[0]["run_id"], item["run_id"])
                meta = json.loads(Path(item["meta"]).read_text(encoding="utf-8"))
                self.assertEqual(meta["params"]["seed"], 3)
            shuffle = next(i for i in results if i["experiment"] == "shuffle")
            self.assertIsNotNone(shuffle["permutation"])
            payload = json.loads(Path(shuffle["permutation"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["history_subjects"], ["a", "b"])
            self.assertEqual(payload["permutation"], shuffle_permutation(2, 3))
            self.assertEqual(
                payload["permuted_subjects"],
                [payload["history_subjects"][i] for i in payload["permutation"]],
            )
            # 不覆盖已有产物
            with self.assertRaises(FileExistsError):
                run_c_ablation(
                    rows, [target], make_records(), held_out={"t"},
                    config=E3_CONFIG, output_dir=tmp, run_id="e3", seed=3,
                )

    def test_e4_v2_axes_reject_v1_before_writing(self):
        rows = [make_cal("a"), make_cal("b")]
        target = make_cal("t")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_c_ablation(
                    rows, [target], make_records(), held_out={"t"},
                    config=E4_CONFIG, output_dir=tmp, run_id="e4_v1", seed=0,
                )
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_e4_runner_uses_c_switches(self):
        rows = [make_cal("a", extended=True), make_cal("b", extended=True)]
        target = replace(make_cal("t", extended=True))
        with tempfile.TemporaryDirectory() as tmp:
            results = run_c_ablation(
                rows, [target], make_records(), held_out={"t"},
                config=E4_CONFIG, output_dir=tmp, run_id="e4", seed=0,
            )
            self.assertEqual(len(results), 6)
            for item in results:
                log = read_csv(item["selection_log"])
                report = check_selection_log(
                    log, held_out={"t"}, split_id="fold1",
                    source_digest={"sha"}, budget_per_class=5,
                )
                self.assertTrue(report.ok, msg=report.as_dict())
                self.assertEqual(log[0]["drop"], "" if item["params"]["drop"] is None
                                 else item["params"]["drop"])
                self.assertEqual(log[0]["penalty"],
                                 str(item["params"]["penalty"]))
            no_penalty = next(i for i in results if i["experiment"] == "no_penalty")
            log = read_csv(no_penalty["selection_log"])
            self.assertEqual(float(log[0]["penalty"]), 0.0)
            for k in range(4):
                self.assertAlmostEqual(
                    float(log[0][f"score_C{k}"]), float(log[0][f"gain_C{k}"]),
                )


if __name__ == "__main__":
    unittest.main()
