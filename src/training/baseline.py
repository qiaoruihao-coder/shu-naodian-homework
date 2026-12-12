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

import numpy as np

from src.models.fbcsp import FBCSPLDA
from src.training.checkpoint import build_meta, sha256_file
from src.training.inputs import check_dataset, check_indices


def train_fbcsp(
    *,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    cfg: dict,
    split_id: str = "unknown",
    subject: np.ndarray | None = None,
    artifact_path: str | None = None,
) -> dict:
    """在给定训练下标上拟合 FBCSP + LDA。

    cfg 形如 ``{"input": {"fs": 128, "n_channels": 58},
                "fbcsp": {...}, "seed": 0}``，来自 configs/models/fbcsp_lda.json。
    """
    input_cfg = dict(cfg.get("input", {}))
    fs = input_cfg.get("fs")
    n_channels = input_cfg.get("n_channels", int(X.shape[1]))
    check_dataset(X, y, fs=fs, expected_fs=fs, n_channels=n_channels, name="FBCSP 训练数据")
    train_idx = check_indices(train_idx, len(y), "train_idx")

    seed = int(cfg.get("seed", 0))
    np.random.seed(seed)

    fbcsp_cfg = dict(cfg.get("fbcsp", {}))
    fbcsp_cfg.setdefault("fs", fs)
    model = FBCSPLDA(**fbcsp_cfg)
    model.fit(X[train_idx], np.asarray(y)[train_idx])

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
            "shape": "N,C,T",
            "class_order": [0, 1],
        },
        candidate="baseline",
        extra={
            "n_train_trials": int(len(train_idx)),
            "n_features": model.n_features(),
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

    return {"model": model, "meta": meta, "artifact_digest": digest}
