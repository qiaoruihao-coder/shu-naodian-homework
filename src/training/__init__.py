# -*- coding: utf-8 -*-
"""训练层：源训练、候选适配、概率预测、特征提取与检查点。

A 只需要 ``train_source``；C/D 只需要 ``predict_proba`` / ``extract_features``；
命令行入口见 src/training/train.py。
"""

from .baseline import train_fbcsp
from .inputs import CLASS_NAMES, CLASS_ORDER, check_dataset, check_indices
from .trainer import (
    TrainConfig,
    extract_features,
    predict_proba,
    train_candidate,
    train_source,
)

__all__ = [
    "CLASS_NAMES",
    "CLASS_ORDER",
    "TrainConfig",
    "check_dataset",
    "check_indices",
    "extract_features",
    "predict_proba",
    "train_candidate",
    "train_fbcsp",
    "train_source",
]
