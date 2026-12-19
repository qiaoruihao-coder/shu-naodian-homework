# -*- coding: utf-8 -*-
"""二分类（0=左手，1=右手）指标，手写公式便于核对。

只用 NumPy，不依赖 torch，便于在没有 GPU / 没有 PyTorch 的机器上独立验证。
指标不可定义时抛出 UndefinedMetric（带原因），调用方应记录为空并写明原因，
不能填 0（见 docs/CONTRACTS.md「记录格式」）。
"""
from __future__ import annotations

import numpy as np


class UndefinedMetric(ValueError):
    """当前样本下该指标不可定义；异常消息说明原因。"""


def _labels(y_true, y_pred):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape or len(yt) == 0:
        raise ValueError("y_true 与 y_pred 必须是非空且等长的一维数组")
    if not (np.isin(yt, (0, 1)).all() and np.isin(yp, (0, 1)).all()):
        raise ValueError("标签只能是 0（左）或 1（右）")
    return yt.astype(np.int64), yp.astype(np.int64)


def confusion(y_true, y_pred) -> dict[str, int]:
    """返回以类别 1（右手）为正类的混淆矩阵计数。"""
    yt, yp = _labels(y_true, y_pred)
    return {
        "tn": int(((yt == 0) & (yp == 0)).sum()),
        "fp": int(((yt == 0) & (yp == 1)).sum()),
        "fn": int(((yt == 1) & (yp == 0)).sum()),
        "tp": int(((yt == 1) & (yp == 1)).sum()),
    }


def bacc(y_true, y_pred) -> float:
    """Balanced Accuracy = 各类召回率的平均。缺失任一真实类别时不可定义。"""
    yt, yp = _labels(y_true, y_pred)
    recalls = []
    for cls in (0, 1):
        support = int((yt == cls).sum())
        if support == 0:
            raise UndefinedMetric(f"真实标签缺少类别 {cls}，平衡准确率不可定义")
        recalls.append(int(((yt == cls) & (yp == cls)).sum()) / support)
    return float(sum(recalls) / 2.0)


def kappa(y_true, y_pred) -> float:
    """Cohen's Kappa = (po - pe) / (1 - pe)。"""
    yt, yp = _labels(y_true, y_pred)
    n = len(yt)
    observed = float((yt == yp).mean())
    expected = 0.0
    for cls in (0, 1):
        expected += float((yt == cls).mean()) * float((yp == cls).mean())
    if abs(1.0 - expected) < 1e-12:
        raise UndefinedMetric("机遇一致率 pe = 1（仅含单一类别），Kappa 不可定义")
    return float((observed - expected) / (1.0 - expected))


def roc_auc(y_true, scores) -> float:
    """二分类 ROC AUC，按分数越高越倾向类别 1（右手）计算。

    使用 Mann-Whitney 秩和公式，并列分数取平均秩（平局记 0.5）。
    真实标签只含一类时不可定义。
    """
    yt = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if yt.ndim != 1 or s.ndim != 1 or yt.shape != s.shape or len(yt) == 0:
        raise ValueError("y_true 与 scores 必须是非空且等长的一维数组")
    if not np.isin(yt, (0, 1)).all():
        raise ValueError("标签只能是 0（左）或 1（右）")
    if not np.isfinite(s).all():
        raise ValueError("AUC 分数必须是有限数值")
    yt = yt.astype(np.int64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise UndefinedMetric("真实标签只含一个类别，AUC 不可定义")

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        # 排序位置 i..j 的名次是 i+1..j+1，平均秩为 (i+1 + j+1)/2
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1

    rank_sum_pos = float(ranks[yt == 1].sum())
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))
