# -*- coding: utf-8 -*-
"""开发组结果校验器手算样例与反例（全部 synthetic，不代表任何 EEG 实验结果）。

手算场景：开发组 h1、h2、t1，封存 s1；外层留出 t1；历史 h1、h2。
目标 t1 第二日 4 个试次：y_true=[0,0,1,1]，p_right=[0.2,0.5,0.5,0.8]，
p_left=[0.8,0.5,0.5,0.2]，y_pred=[0,0,0,1]。
手算：左召回 2/2，右召回 1/2 → BAcc=(1+0.5)/2=0.75；
po=3/4，pe=0.5*0.75+0.5*0.25=0.5 → Kappa=(0.75-0.5)/(1-0.5)=0.5；
AUC 见 test_metrics_handcalc → 0.875。
"""
import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.evaluation.metrics import bacc, kappa, roc_auc
from src.evaluation.validate import (
    check_budgets,
    check_predictions,
    main,
    validate_bundle,
)

SPLIT_ID = "dev_fold1"
INPUT_SPEC = {"fs": 128, "n_channels": 62, "n_samples": 512, "n_classes": 2,
              "class_order": [0, 1]}


def _checkpoint(candidate, weight_digest, source_digest="src_digest_t1"):
    return {
        "model_name": "eegnet",
        "source_subjects": ["h1", "h2"],
        "split_id": SPLIT_ID,
        "seeds": {"pretrain_seed": 0, "finetune_seed": 0},
        "input_spec": dict(INPUT_SPEC),
        "code_version": "testcommit",
        "candidate": candidate,
        "weight_digest": weight_digest,
        "source_weight_digest": source_digest,
        "dataset": "openbmi",
        "subject": "t1",
    }


def make_bundle():
    split = {
        "split_id": SPLIT_ID,
        "dataset": "openbmi",
        "dev_subjects": ["h1", "h2", "t1"],
        "sealed_subjects": ["s1"],
        "outer_held_out": ["t1"],
        "evaluation_trial_ids": {"t1": [0, 1, 2, 3]},
        "history_subjects": ["h1", "h2"],
        "source_subjects": ["h1", "h2"],
        "history_sources": {"h1": ["h2"], "h2": ["h1"]},
    }
    budget_table = {"split_id": SPLIT_ID, "day1_session": "sess01", "subjects": {}}
    for subject in ("h1", "h2", "t1"):
        entry = {"session": "sess01", "budgets": {}}
        for budget in (5, 10, 20, 50):
            ids = list(range(2 * budget))
            entry["budgets"][str(budget)] = {"trial_ids": ids, "y": [i % 2 for i in ids]}
        budget_table["subjects"][subject] = entry

    predictions = []
    y_true = [0, 0, 1, 1]
    p_right = [0.2, 0.5, 0.5, 0.8]
    for i, (yt, pr) in enumerate(zip(y_true, p_right)):
        pl = round(1.0 - pr, 6)
        predictions.append({
            "run_id": "dev_r10", "dataset": "openbmi", "subject": "t1",
            "session": "sess02", "trial_id": i, "y_true": yt,
            "p_left": pl, "p_right": pr, "y_pred": 1 if pr > pl else 0,
        })

    records = []
    for subject, values in {"h1": [0.5, 0.6, 0.7, 0.55],
                            "h2": [0.55, 0.5, 0.65, 0.6]}.items():
        for k, value in enumerate(values):
            records.append({
                "subject": subject, "split_id": SPLIT_ID,
                "checkpoint_id": f"src_{subject}", "budget_per_class": 10,
                "candidate": f"C{k}", "bacc": value,
            })

    checkpoints = [
        _checkpoint("C0", "src_digest_t1"),
        _checkpoint("C1", "w_c1"),
        _checkpoint("C2", "w_c2"),
        _checkpoint("C3", "w_c3"),
    ]
    source_meta = _checkpoint("source", "src_digest_t1")
    source_meta.pop("source_weight_digest")

    selection_log = [{
        "run_id": "dev_r10", "subject": "t1", "split_id": SPLIT_ID,
        "checkpoint_id": "src_digest_t1", "budget_per_class": "10",
        "candidate": "C2", "penalty": "0.5", "threshold": "0.0",
        "feature_version": "v1", "alpha": 1.0, "seed": 0, "repeats": 32,
        "drop": "", "supervision": "cross_day",
        "gain_C0": 0.0, "gain_C1": 0.06, "gain_C2": 0.10, "gain_C3": 0.04,
        "sd_C0": 0.0, "sd_C1": 0.02, "sd_C2": 0.08, "sd_C3": 0.02,
        # score = gain - 0.5 * sd
        "score_C0": 0.0, "score_C1": 0.05, "score_C2": 0.06, "score_C3": 0.03,
    }]
    return {
        "split": split,
        "budget_table": budget_table,
        "predictions": predictions,
        "records": records,
        "selection_log": selection_log,
        "checkpoints": checkpoints,
        "source_checkpoints": [source_meta],
        "day1_session": "sess01",
    }


def codes_after(mutator, bundle=None):
    data = bundle if bundle is not None else make_bundle()
    mutator(data)
    return validate_bundle(data).codes()


class ValidatorHandCalcTests(unittest.TestCase):
    def test_valid_bundle_and_hand_metrics(self):
        bundle = make_bundle()
        report = validate_bundle(bundle)
        self.assertTrue(report.ok, msg=report.as_dict())
        rows = bundle["predictions"]
        yt = [r["y_true"] for r in rows]
        yp = [r["y_pred"] for r in rows]
        pr = [r["p_right"] for r in rows]
        self.assertAlmostEqual(bacc(yt, yp), 0.75)
        self.assertAlmostEqual(kappa(yt, yp), 0.5)
        self.assertAlmostEqual(roc_auc(yt, pr), 0.875)

    def test_prediction_mutations(self):
        def duplicate(b):
            b["predictions"].append(copy.deepcopy(b["predictions"][0]))
        self.assertIn("predictions.duplicate_key", codes_after(duplicate))

        def flip_pred(b):
            b["predictions"][0]["y_pred"] = 1
        self.assertIn("predictions.y_pred_mismatch", codes_after(flip_pred))

        def bad_sum(b):
            b["predictions"][0]["p_left"] = 0.9
        self.assertIn("predictions.probability_sum", codes_after(bad_sum))

        def sealed(b):
            b["predictions"][0]["subject"] = "s1"
        self.assertIn("isolation.sealed_subject", codes_after(sealed))

        def unknown_session(b):
            b["predictions"][0]["session"] = "unknown"
        self.assertIn("predictions.session", codes_after(unknown_session))

        empty = check_predictions([])
        self.assertIn("predictions.empty", empty.codes())
        missing_col = check_predictions([{"run_id": "x"}])
        self.assertIn("missing.predictions_column", missing_col.codes())

    def test_budget_mutations(self):
        def not_nested(b):
            item = b["budget_table"]["subjects"]["t1"]["budgets"]["10"]
            item["trial_ids"] = list(range(1, 21))
            item["y"] = [i % 2 for i in item["trial_ids"]]
        self.assertIn("budgets.not_nested", codes_after(not_nested))

        def imbalanced(b):
            item = b["budget_table"]["subjects"]["t1"]["budgets"]["5"]
            item["y"] = [0] * 10
        self.assertIn("budgets.class_balance", codes_after(imbalanced))

        def wrong_day(b):
            b["budget_table"]["subjects"]["t1"]["session"] = "sess02"
        self.assertIn("budgets.session", codes_after(wrong_day))

        def sealed_subject(b):
            b["budget_table"]["subjects"]["s1"] = copy.deepcopy(
                b["budget_table"]["subjects"]["h1"])
        self.assertIn("budgets.excluded_subject", codes_after(sealed_subject))

        def duplicate_trial(b):
            item = b["budget_table"]["subjects"]["t1"]["budgets"]["5"]
            item["trial_ids"][-1] = item["trial_ids"][0]
        self.assertIn("budgets.duplicate_trial", codes_after(duplicate_trial))

        # 直接调用：允许试次集合能拦下非首日试次
        table = make_bundle()["budget_table"]
        allowed = {("t1", str(i)) for i in range(10)}
        report = check_budgets(table, day1_session="sess01", dev_subjects=["t1"],
                               allowed_trial_keys=allowed)
        self.assertIn("budgets.trial_not_day1", report.codes())

    def test_isolation_mutations(self):
        def held_out_record(b):
            b["records"][0]["subject"] = "t1"
        self.assertIn("isolation.record_subject", codes_after(held_out_record))

        def history_in_selection(b):
            b["selection_log"][0]["subject"] = "h1"
        code_set = codes_after(history_in_selection)
        self.assertIn("isolation.selection_subject", code_set)
        self.assertIn("selection.missing_subject", code_set)

        def source_overlap(b):
            b["checkpoints"][0]["source_subjects"] = ["h1", "h2", "t1"]
        self.assertIn("isolation.checkpoint_sources", codes_after(source_overlap))

        def pseudo_target_in_sources(b):
            b["split"]["history_sources"]["h1"] = ["h1", "h2"]
        self.assertIn("isolation.history_sources", codes_after(pseudo_target_in_sources))

        def dev_sealed_overlap(b):
            b["split"]["sealed_subjects"] = ["h1"]
        self.assertIn("isolation.dev_sealed_overlap", codes_after(dev_sealed_overlap))

        def source_sealed(b):
            b["split"]["source_subjects"] = ["h1", "h2", "s1"]
        self.assertIn("isolation.source_sealed_overlap", codes_after(source_sealed))

        def history_held_out(b):
            b["split"]["history_subjects"] = ["h1", "h2", "t1"]
        self.assertIn("isolation.history_held_out_overlap", codes_after(history_held_out))

        def record_bad_bacc(b):
            b["records"][0]["bacc"] = float("nan")
        self.assertIn("records.bacc", codes_after(record_bad_bacc))

        # 核心名单字段为空列表必须报错（封存名单允许为空）
        for field in ("dev_subjects", "outer_held_out", "history_subjects", "source_subjects"):
            def empty_split_field(b, field=field):
                b["split"][field] = []
            self.assertIn("missing.split_field", codes_after(empty_split_field))

        def record_duplicate(b):
            b["records"].append(copy.deepcopy(b["records"][0]))
        self.assertIn("records.duplicate", codes_after(record_duplicate))

    def test_weight_provenance_mutations(self):
        def c2_other_source(b):
            b["checkpoints"][2]["source_weight_digest"] = "other"
        self.assertIn("weights.source_digest_mismatch", codes_after(c2_other_source))

        def c0_changed(b):
            b["checkpoints"][0]["weight_digest"] = "changed"
        self.assertIn("weights.c0_changed", codes_after(c0_changed))

        def source_mismatch(b):
            b["source_checkpoints"][0]["weight_digest"] = "other"
        code_set = codes_after(source_mismatch)
        self.assertIn("weights.source_checkpoint_mismatch", code_set)

        def missing_c3(b):
            b["checkpoints"].pop()
        self.assertIn("missing.candidate", codes_after(missing_c3))

        def spec_mismatch(b):
            b["checkpoints"][1]["input_spec"]["fs"] = 250
        self.assertIn("weights.input_spec_mismatch", codes_after(spec_mismatch))

        def no_pretrain_seed(b):
            b["checkpoints"][1]["seeds"] = {"finetune_seed": 0}
        self.assertIn("weights.pretrain_seed", codes_after(no_pretrain_seed))

        def missing_source_meta(b):
            b["source_checkpoints"] = []
        self.assertIn("missing.source_checkpoint", codes_after(missing_source_meta))

        # 同一外层折多个目标共用源检查点：按 manifest 附带的 subject/budget 分组，
        # 各目标各自应有完整 C0–C3，不应误报重复候选
        b = make_bundle()
        t2 = [copy.deepcopy(m) for m in b["checkpoints"]]
        for meta in t2:
            meta["subject"] = "t2"
        b["checkpoints"] = b["checkpoints"] + t2
        self.assertTrue(validate_bundle(b).ok, msg=validate_bundle(b).as_dict())

        # 同目标同预算内重复候选仍应报错
        b = make_bundle()
        b["checkpoints"][3]["subject"] = "t1"
        dup = copy.deepcopy(b["checkpoints"][3])
        b["checkpoints"].append(dup)
        self.assertIn("weights.duplicate_candidate", validate_bundle(b).codes())

    def test_selection_log_mutations(self):
        def bad_formula(b):
            b["selection_log"][0]["score_C2"] = 0.02
        self.assertIn("selection.score_formula", codes_after(bad_formula))

        def wrong_candidate(b):
            b["selection_log"][0]["candidate"] = "C1"
        self.assertIn("selection.candidate_rule", codes_after(wrong_candidate))

        def threshold_fallback(b):
            b["selection_log"][0]["threshold"] = 0.5
        self.assertIn("selection.candidate_rule", codes_after(threshold_fallback))

        def post_hoc_field(b):
            b["selection_log"][0]["day2_bacc"] = 0.9
        self.assertIn("selection.post_hoc_field", codes_after(post_hoc_field))

        def bad_version(b):
            b["selection_log"][0]["feature_version"] = "v3"
        self.assertIn("selection.feature_version", codes_after(bad_version))

        def bad_drop(b):
            b["selection_log"][0]["drop"] = "separation"
        self.assertIn("selection.drop", codes_after(bad_drop))

        def wrong_digest(b):
            b["selection_log"][0]["checkpoint_id"] = "wrong"
        self.assertIn("weights.selection_digest_mismatch", codes_after(wrong_digest))

        def bad_budget(b):
            b["selection_log"][0]["budget_per_class"] = "15"
        self.assertIn("selection.budget", codes_after(bad_budget))

        def duplicate_row(b):
            b["selection_log"].append(copy.deepcopy(b["selection_log"][0]))
        self.assertIn("selection.duplicate_subject", codes_after(duplicate_row))

        # penalty=0 时 score 必须等于 gain（无惩罚消融）
        def zero_penalty_ok(b):
            row = b["selection_log"][0]
            row["penalty"] = "0.0"
            row["score_C1"] = row["gain_C1"]
            row["score_C2"] = row["gain_C2"]
            row["score_C3"] = row["gain_C3"]
            row["score_C0"] = row["gain_C0"]
        self.assertTrue(codes_after(zero_penalty_ok) == set())

    def test_missing_components(self):
        bundle = make_bundle()
        del bundle["records"]
        self.assertIn("missing.component", validate_bundle(bundle).codes())
        bundle = make_bundle()
        del bundle["predictions"]
        self.assertIn("missing.component", validate_bundle(bundle).codes())

    def test_cli_roundtrip(self):
        bundle = make_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "split.json").write_text(
                json.dumps(bundle["split"], ensure_ascii=False), encoding="utf-8")
            (root / "budget_table.json").write_text(
                json.dumps(bundle["budget_table"], ensure_ascii=False), encoding="utf-8")
            (root / "records.json").write_text(
                json.dumps(bundle["records"], ensure_ascii=False), encoding="utf-8")
            for i, meta in enumerate(bundle["checkpoints"]):
                (root / f"ckpt_{i}.json").write_text(
                    json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            (root / "source.json").write_text(
                json.dumps(bundle["source_checkpoints"][0], ensure_ascii=False),
                encoding="utf-8")
            _write_csv(root / "predictions.csv", bundle["predictions"], bom=True)
            _write_csv(root / "selection_log.csv", bundle["selection_log"])
            manifest = {
                "split": "split.json",
                "budget_table": "budget_table.json",
                "predictions": "predictions.csv",
                "records": "records.json",
                "selection_log": "selection_log.csv",
                "checkpoints": [f"ckpt_{i}.json" for i in range(4)],
                "source_checkpoints": ["source.json"],
                "day1_session": "sess01",
            }
            (root / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                code = main([str(root / "manifest.json")])
            payload = json.loads(out.getvalue())
            self.assertEqual(code, 0, msg=payload)
            self.assertTrue(payload["ok"])

            # 再破坏预测文件：重复试次键 → 退出码 1
            bad = bundle["predictions"] + [copy.deepcopy(bundle["predictions"][0])]
            _write_csv(root / "predictions.csv", bad, bom=True)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main([str(root / "manifest.json")])
            payload = json.loads(out.getvalue())
            self.assertEqual(code, 1)
            self.assertIn("predictions.duplicate_key",
                          {issue["code"] for issue in payload["issues"]})


def _write_csv(path, rows, *, bom=False):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    encoding = "utf-8-sig" if bom else "utf-8"
    with path.open("w", newline="", encoding=encoding) as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
