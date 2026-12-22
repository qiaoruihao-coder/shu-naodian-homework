# -*- coding: utf-8 -*-
"""传统基线（FBCSP + LDA）的训练入口。

与 ``train_source`` / ``train_candidate`` 共用同一套输入约定：A 给 ``X``、``y``、
``fs`` 和样本下标，B 不自己切数据。区别是这里没有"源模型 + 候选微调"的概念，
FBCSP 直接在给定训练样本上拟合一次，属于对照方法（README 6.2）。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.models.fbcsp import FBCSPLDA
from src.training.checkpoint import build_meta, sha256_file
from src.training.inputs import check_dataset, check_indices, check_normalization
from src.training.trainer import _balanced_accuracy


def select_m_filters(
    X: np.ndarray,
    y: np.ndarray,
    *,
    base_params: dict,
    m_grid: list[int],
    inner_cv: int,
    seed: int,
    log: Callable[[str], None] | None = None,
) -> tuple[int, dict]:
    """只用给定的训练数据做内层交叉验证，选 ``m_filters``。

    注意：X、y 必须已经是"外层训练集"，测试集不得传入。
    选择指标是平衡准确率；分数相同时取更小的 m（模型更简单）。
    """
    labels, counts = np.unique(y, return_counts=True)
    if not np.array_equal(labels, np.array([0, 1])):
        raise ValueError(f"内层交叉验证需要 0/1 两类，收到 {labels.tolist()}")
    if counts.min() < inner_cv:
        raise ValueError(
            f"每类最少 {int(counts.min())} 个样本，少于 inner_cv={inner_cv}，"
            "无法分层划分；请调小 inner_cv 或增加预算"
        )

    skf = StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=seed)
    scores: dict[int, float] = {}
    for m in m_grid:
        fold_scores = []
        for tr, va in skf.split(X, y):
            model = FBCSPLDA(**{**base_params, "m_filters": int(m)})
            model.fit(X[tr], y[tr])
            pred = model.predict_proba(X[va]).argmax(axis=1)
            fold_scores.append(_balanced_accuracy(y[va], pred))
        scores[int(m)] = float(np.mean(fold_scores))
        if log:
            log(f"  内层 CV：m={m} 平均平衡准确率 {scores[int(m)]:.3f}")

    best_m = max((int(m) for m in m_grid), key=lambda m: (scores[m], -m))
    detail = {
        "inner_cv": inner_cv,
        "m_grid": [int(m) for m in m_grid],
        "scores": {str(k): v for k, v in scores.items()},
        "selected_m": best_m,
        "metric": "balanced_accuracy",
        "tie_break": "smaller_m",
        "source": "仅外层训练集",
    }
    return best_m, detail


def train_fbcsp(
    *,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    cfg: dict,
    split_id: str = "unknown",
    subject: np.ndarray | None = None,
    artifact_path: str | None = None,
    data_normalized: bool | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """在给定训练下标上拟合 FBCSP + LDA。

    cfg 形如 ``{"input": {"fs": 128, "n_channels": 58},
                "fbcsp": {...}, "selection": {...}, "seed": 0}``，
    来自 configs/models/fbcsp_lda.json。

    若 ``selection.inner_cv >= 2``，会**只用 train_idx 内部**的分层交叉验证
    从 ``m_grid`` 里选 ``m_filters``，再在全部训练样本上重拟合；测试集不参与。
    """
    input_cfg = dict(cfg.get("input", {}))
    fs = input_cfg.get("fs")
    n_channels = input_cfg.get("n_channels", int(X.shape[1]))
    check_dataset(X, y, fs=fs, expected_fs=fs, n_channels=n_channels, name="FBCSP 训练数据")
    train_idx = check_indices(train_idx, len(y), "train_idx")
    normalize = input_cfg.get("normalize", False)
    if normalize is not False:
        raise ValueError('FBCSP 需要未标准化片段')
    if data_normalized is None and (n_channels == 62 or "normalize" in input_cfg):
        raise ValueError('请从 NPZ 读取 normalize 并传入 data_normalized')
    if data_normalized is not None:
        flag = np.asarray(data_normalized)
        if flag.shape != () or flag.dtype.kind != 'b' or flag.item():
            raise ValueError('FBCSP 要求 NPZ normalize=False')
    check_normalization(X[train_idx], normalize, name="FBCSP 训练数据")

    seed = int(cfg.get("seed", 0))
    np.random.seed(seed)

    fbcsp_cfg = dict(cfg.get("fbcsp", {}))
    fbcsp_cfg.setdefault("fs", fs)
    X_train = np.asarray(X)[train_idx]
    y_train = np.asarray(y)[train_idx]

    sel_cfg = dict(cfg.get("selection", {}))
    inner_cv = int(sel_cfg.get("inner_cv", 1))
    selection_detail: dict | None = None
    if inner_cv >= 2:
        m_grid = [int(m) for m in sel_cfg.get("m_grid", [fbcsp_cfg.get("m_filters", 2)])]
        best_m, selection_detail = select_m_filters(
            X_train, y_train,
            base_params=fbcsp_cfg, m_grid=m_grid, inner_cv=inner_cv,
            seed=int(sel_cfg.get("seed", seed)), log=log,
        )
        fbcsp_cfg["m_filters"] = best_m
        if log:
            log(f"内层 CV 选定 m_filters={best_m}")

    model = FBCSPLDA(**fbcsp_cfg)
    model.fit(X_train, y_train)

    subjects = (
        sorted({str(s) for s in np.unique(subject[train_idx])})
        if subject is not None else ["unknown"]
    )
    meta = build_meta(
        model_name="fbcsp_lda",
        model_params=model.params(),
        source_subjects=subjects,
        split_id=split_id,
        seeds={"fit_seed": seed},
        input_spec={
            "n_channels": int(X.shape[1]),
            "n_samples": int(X.shape[2]),
            "n_classes": 2,
            "fs": fs,
            "normalize": normalize,
            "shape": "N,C,T",
            "class_order": [0, 1],
        },
        candidate="baseline",
        extra={
            "n_train_trials": int(len(train_idx)),
            "n_features": model.n_features(),
            "selection": selection_detail or {"inner_cv": 1, "note": "未启用内层选择，使用配置中的 m_filters"},
            "note": "传统基线；输入不额外滤波，频带分解由 FBCSP 自身完成",
        },
    )

    digest = None
    if artifact_path:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(model, fh)
        digest = sha256_file(path)
        meta["artifact_digest"] = digest
        (path.parent / f"{path.name}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if selection_detail:
            (path.parent / f"{path.name}.select_log.json").write_text(
                json.dumps(selection_detail, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    return {
        "model": model,
        "meta": meta,
        "artifact_digest": digest,
        "selection": selection_detail,
    }
