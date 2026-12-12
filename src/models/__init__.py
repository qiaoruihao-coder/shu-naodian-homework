# -*- coding: utf-8 -*-
"""模型层：主干构造与候选冻结规则。

对外只需要三个入口：
    build_model(model_cfg, n_channels, n_samples)  构造主干
    apply_candidate(model, "C0".."C3")             设定冻结范围
    freeze_bn_running_stats(model)                 固定 BatchNorm 运行统计量
"""

from .eegnet import EEGNet, build_model
from .fbcsp import FBCSPLDA
from .freeze import (
    CANDIDATES,
    apply_candidate,
    freeze_bn_running_stats,
    set_train_mode,
    trainable_names,
    trainable_parameter_count,
)

__all__ = [
    "EEGNet",
    "FBCSPLDA",
    "build_model",
    "CANDIDATES",
    "apply_candidate",
    "freeze_bn_running_stats",
    "set_train_mode",
    "trainable_names",
    "trainable_parameter_count",
]
