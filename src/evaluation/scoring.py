# -*- coding: utf-8 -*-
"""第二日逐试次预测评分（只读，不参与任何选择）。

输入为符合 CONTRACTS 的 predictions 行（一次运行、一个目标被试的一个会话）。
指标不可定义时返回 None 并在 ``undefined`` 中写明原因，绝不以 0 代替。
"""
from __future__ import annotations

from .metrics import UndefinedMetric, bacc, kappa, roc_auc
from .validate import check_predictions


def score_predictions(rows) -> dict:
    """校验预测行并计算 BAcc、Kappa、AUC（以 p_right 为右手分数）。"""
    report = check_predictions(rows)
    if not report.ok:
        raise ValueError(f"预测文件未通过校验：{report.as_dict()}")
    contexts = {
        (str(row["dataset"]).strip(), str(row["subject"]).strip(), str(row["session"]).strip())
        for row in rows
    }
    if len(contexts) != 1:
        raise ValueError("一次评分只能包含同一 dataset/subject/session 的预测")
    dataset, subject, session = next(iter(contexts))
    y_true = [int(str(row["y_true"]).strip()) for row in rows]
    y_pred = [int(str(row["y_pred"]).strip()) for row in rows]
    scores = [float(row["p_right"]) for row in rows]

    def _safe(metric):
        try:
            return float(metric()), None
        except UndefinedMetric as exc:
            return None, str(exc)

    result = {
        "dataset": dataset,
        "subject": subject,
        "session": session,
        "run_id": str(rows[0]["run_id"]).strip(),
        "n_trials": len(rows),
        "undefined": {},
    }
    for name, fn in (
        ("bacc", lambda: bacc(y_true, y_pred)),
        ("kappa", lambda: kappa(y_true, y_pred)),
        ("auc", lambda: roc_auc(y_true, scores)),
    ):
        value, reason = _safe(fn)
        result[name] = value
        if reason is not None:
            result["undefined"][name] = reason
    return result


__all__ = ["score_predictions"]
