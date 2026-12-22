# -*- coding: utf-8 -*-
"""E2 简单选择规则与等权概率集成。

输入与 C 的 ``Calibration`` 对齐：固定候选、按历史组同预算平均 BAcc 最佳、
首日折外（OOF）BAcc 最佳，以及 C0–C3 等权概率集成。所有规则只使用首日预算
与历史被试的第二日成绩；集成按完整试次键（dataset, subject, session, trial_id）
对齐，缺项直接报错，不按行号拼接。

这些是 synthetic 测试覆盖的代码接口，不含任何真实实验结果。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.evaluation.metrics import bacc
from src.selection import check_row
from src.selection.batch import align

CANDIDATES = ("C0", "C1", "C2", "C3")
PREDICTION_KEY = ("dataset", "subject", "session", "trial_id")
PREDICTION_COLUMNS = (
    "run_id", "dataset", "subject", "session", "trial_id",
    "y_true", "p_left", "p_right", "y_pred",
)
SELECTION_COLUMNS = (
    "run_id", "owner", "selection_rule", "subject", "split_id",
    "checkpoint_id", "budget_per_class", "candidate", "feature_version",
)


class PredictionAlignmentError(ValueError):
    """候选预测无法按完整试次键对齐；属性列出缺项、重复或冲突。"""

    def __init__(self, message, *, missing=None, duplicates=None, conflicts=None,
                 unexpected=None, missing_candidates=None):
        super().__init__(message)
        self.missing = missing or {}
        self.duplicates = duplicates or {}
        self.conflicts = conflicts or {}
        self.unexpected = unexpected or {}
        self.missing_candidates = list(missing_candidates or [])


def _feature_version(target) -> str:
    return "v2" if target.separation is not None else "v1"


def _trial_key(row: dict) -> tuple[str, str, str, str]:
    return tuple(str(row.get(col, "")).strip() for col in PREDICTION_KEY)


def _validate_target(target, held_out) -> None:
    if not isinstance(held_out, (set, frozenset, tuple, list)) or not held_out:
        raise ValueError("必须提供非空外层留出被试集合")
    if target.subject not in held_out:
        raise ValueError(f"目标被试 {target.subject!r} 不在外层留出集合中")
    check_row(target, frozenset(held_out), target.split, len(target.y))
    # 顺带校验 y 类别平衡与 oof 形状/概率范围（复用 C 的检查）
    target.features(None)


def _base_row(target, *, run_id, selection_rule, candidate) -> dict:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id 不能为空")
    return {
        "run_id": run_id,
        "owner": "D",
        "selection_rule": selection_rule,
        "subject": target.subject,
        "split_id": target.split,
        "checkpoint_id": target.digest,
        "budget_per_class": len(target.y) // 2,
        "candidate": candidate,
        "feature_version": _feature_version(target),
    }


def fixed_selection(target, candidate, *, held_out, run_id, selection_rule=None) -> dict:
    """固定使用某一个候选（C0–C3），不读取任何后续日信息。"""
    if candidate not in CANDIDATES:
        raise ValueError(f"固定候选非法：{candidate!r}")
    _validate_target(target, held_out)
    return _base_row(
        target, run_id=run_id,
        selection_rule=selection_rule or f"fixed_{candidate}",
        candidate=candidate,
    )


def day1_oof_selection(target, *, held_out, run_id, selection_rule="day1_oof_best") -> dict:
    """只用目标被试首日预算内的折外预测，选 OOF BAcc 最高的候选（并列取更小索引）。"""
    _validate_target(target, held_out)
    y = np.asarray(target.y)
    p = np.asarray(target.oof)
    scores = []
    for k in range(len(CANDIDATES)):
        pred = p[k].argmax(axis=1)
        scores.append(float(bacc(y, pred)))
    winner = int(np.argmax(scores))
    row = _base_row(target, run_id=run_id, selection_rule=selection_rule,
                    candidate=CANDIDATES[winner])
    for k, value in enumerate(scores):
        row[f"day1_bacc_C{k}"] = value
    return row


def history_best_selection(history, records, target, *, held_out, run_id,
                           selection_rule="history_best") -> dict:
    """按历史组同预算各候选平均第二日 BAcc 选最佳（并列取更小索引）。"""
    _validate_target(target, held_out)
    if not isinstance(history, (list, tuple)) or not history:
        raise ValueError("历史校准表不能为空")
    subjects = [row.subject for row in history]
    if len(set(subjects)) != len(subjects):
        raise ValueError("历史校准表被试必须唯一")
    if target.subject in subjects:
        raise ValueError("目标被试不能出现在历史校准表中")
    size = len(target.y)
    for row in history:
        if row.subject in held_out:
            raise ValueError(f"留出被试 {row.subject} 不能出现在历史校准表中")
        if len(row.y) != size:
            raise ValueError("历史校准表与目标预算长度不一致")
        check_row(row, frozenset(held_out), target.split, size)
    aligned = align(list(history), records)
    mean_scores = np.mean(np.asarray(aligned, dtype=float), axis=0)
    winner = int(np.argmax(mean_scores))
    row = _base_row(target, run_id=run_id, selection_rule=selection_rule,
                    candidate=CANDIDATES[winner])
    for k, value in enumerate(mean_scores):
        row[f"history_bacc_C{k}"] = float(value)
    return row


def equal_weight_ensemble(predictions_by_candidate, *, run_id) -> list[dict]:
    """把 C0–C3 的预测概率按完整试次键对齐后等权平均。

    ``predictions_by_candidate`` 为 ``{"C0": rows, ...}``。任一候选缺试次、
    试次键重复、y_true 在不同候选间不一致时抛出 ``PredictionAlignmentError``。
    """
    if not isinstance(predictions_by_candidate, dict):
        raise ValueError("predictions_by_candidate 必须是候选到行列表的字典")
    missing_candidates = [c for c in CANDIDATES if c not in predictions_by_candidate]
    if missing_candidates:
        raise PredictionAlignmentError(
            f"缺少候选预测：{missing_candidates}",
            missing_candidates=missing_candidates,
        )
    unknown = sorted(set(predictions_by_candidate) - set(CANDIDATES))
    if unknown:
        raise ValueError(f"未知候选：{unknown}")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("集成 run_id 不能为空")

    tables: dict[str, dict[tuple, dict]] = {}
    duplicates: dict[str, list] = {}
    for candidate in CANDIDATES:
        rows = predictions_by_candidate[candidate]
        if not isinstance(rows, list) or not rows:
            raise PredictionAlignmentError(
                f"候选 {candidate} 的预测为空", missing_candidates=[],
            )
        table: dict[tuple, dict] = {}
        duplicated: list = []
        for row in rows:
            missing_cols = [col for col in PREDICTION_COLUMNS if col not in row]
            if missing_cols:
                raise ValueError(f"候选 {candidate} 预测缺少列：{missing_cols}")
            key = _trial_key(row)
            if key in table:
                duplicated.append(key)
                continue
            table[key] = row
        if duplicated:
            duplicates[candidate] = sorted(set(duplicated))
        tables[candidate] = table
    if duplicates:
        raise PredictionAlignmentError(
            f"候选预测存在重复试次键：{duplicates}", duplicates=duplicates,
        )

    base_order = list(tables[CANDIDATES[0]].keys())
    base_keys = set(base_order)
    missing: dict[str, list] = {}
    unexpected: dict[str, list] = {}
    for candidate in CANDIDATES[1:]:
        keys = set(tables[candidate])
        lacked = base_keys - keys
        extra = keys - base_keys
        if lacked:
            missing[candidate] = sorted(lacked)
        if extra:
            unexpected[candidate] = sorted(extra)
    if missing or unexpected:
        raise PredictionAlignmentError(
            f"候选预测试次键不一致：缺少 {missing}，多出 {unexpected}",
            missing=missing, unexpected=unexpected,
        )

    conflicts: dict[tuple, dict] = {}
    out: list[dict] = []
    for key in base_order:
        rows = [tables[candidate][key] for candidate in CANDIDATES]
        labels = {}
        for candidate, row in zip(CANDIDATES, rows):
            try:
                labels[candidate] = int(str(row["y_true"]).strip())
            except (TypeError, ValueError):
                labels[candidate] = row["y_true"]
        if len(set(labels.values())) != 1:
            conflicts[key] = labels
            continue
        if labels[CANDIDATES[0]] not in (0, 1):
            raise ValueError(f"y_true 只能是 0/1：{key} -> {labels[CANDIDATES[0]]!r}")
        lefts, rights = [], []
        for candidate, row in zip(CANDIDATES, rows):
            try:
                p_left = float(row["p_left"])
                p_right = float(row["p_right"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"候选 {candidate} 概率不是数值：{key}") from exc
            if not (np.isfinite(p_left) and np.isfinite(p_right)):
                raise ValueError(f"候选 {candidate} 概率不是有限数值：{key}")
            if p_left < 0 or p_right < 0 or p_left > 1 or p_right > 1:
                raise ValueError(f"候选 {candidate} 概率越界：{key}")
            if abs(p_left + p_right - 1.0) > 1e-5:
                raise ValueError(f"候选 {candidate} 概率和不为 1：{key}")
            lefts.append(p_left)
            rights.append(p_right)
        p_left_mean = float(np.mean(lefts))
        p_right_mean = float(np.mean(rights))
        out.append({
            "run_id": run_id,
            "dataset": rows[0]["dataset"],
            "subject": rows[0]["subject"],
            "session": rows[0]["session"],
            "trial_id": rows[0]["trial_id"],
            "y_true": labels[CANDIDATES[0]],
            "p_left": p_left_mean,
            "p_right": p_right_mean,
            "y_pred": 1 if p_right_mean > p_left_mean else 0,
        })
    if conflicts:
        raise PredictionAlignmentError(
            f"同一试次键在不同候选间 y_true 不一致：{conflicts}",
            conflicts=conflicts,
        )
    return out


def _write_rows(path, rows, fieldnames) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def selected_predictions(predictions_by_candidate, candidate, *, run_id) -> list[dict]:
    """按已锁定选择取出第二日预测：候选 C0–C3 或 ``ensemble`` 等权集成。

    只做预测选择，不查看第二日标签来决定候选；返回行以 ``run_id`` 标记本次方法。
    """
    if candidate == "ensemble":
        return equal_weight_ensemble(predictions_by_candidate, run_id=run_id)
    if candidate not in CANDIDATES:
        raise ValueError(f"候选非法：{candidate!r}")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id 不能为空")
    if not isinstance(predictions_by_candidate, dict) or candidate not in predictions_by_candidate:
        raise ValueError(f"缺少候选 {candidate} 的第二日预测")
    rows = predictions_by_candidate[candidate]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"候选 {candidate} 的第二日预测为空")
    selected = []
    for row in rows:
        missing = [col for col in PREDICTION_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"候选 {candidate} 预测缺少列：{missing}")
        selected.append({**row, "run_id": run_id})
    return selected


def run_e2_selections(history, targets, records, *, held_out, run_id, output) -> list[dict]:
    """对一折目标生成 E2 全部简单规则的锁定选择日志（只读输入，不评分）。

    规则：固定 C0–C3、历史组同预算最佳、首日 OOF 最佳、C0–C3 等权集成。
    输出 CSV 使用独立规则日志列，不复用 C 的选择日志列（C 日志含预测收益与惩罚）。
    """
    held_out = frozenset(held_out)
    if not run_id or not held_out:
        raise ValueError("run_id 与 held_out 不能为空")
    if len(targets) != len(held_out) or {t.subject for t in targets} != held_out:
        raise ValueError("必须为每个留出被试提供一个目标校准")
    if not history:
        raise ValueError("历史校准表不能为空")

    rows: list[dict] = []
    for target in targets:
        for candidate in CANDIDATES:
            rows.append(fixed_selection(
                target, candidate, held_out=held_out, run_id=run_id,
                selection_rule=f"fixed_{candidate}",
            ))
        rows.append(history_best_selection(
            history, records, target, held_out=held_out, run_id=run_id,
            selection_rule="history_best",
        ))
        rows.append(day1_oof_selection(
            target, held_out=held_out, run_id=run_id,
            selection_rule="day1_oof_best",
        ))
        row = _base_row(
            target, run_id=run_id, selection_rule="equal_weight_ensemble",
            candidate="ensemble",
        )
        rows.append(row)

    fieldnames = list(SELECTION_COLUMNS)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    _write_rows(output, rows, fieldnames)
    return rows


__all__ = [
    "CANDIDATES", "PREDICTION_KEY", "PredictionAlignmentError",
    "day1_oof_selection", "equal_weight_ensemble", "fixed_selection",
    "history_best_selection", "run_e2_selections", "selected_predictions",
]
