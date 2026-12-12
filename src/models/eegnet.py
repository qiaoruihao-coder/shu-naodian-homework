# -*- coding: utf-8 -*-
"""EEGNet-8,2 的 PyTorch 实现。

来源
----
- 论文：Lawhern et al., "EEGNet: A Compact Convolutional Network for
  EEG-based Brain-Computer Interfaces", arXiv:1611.08024v4 (2018)，
  正式版发表于 J. Neural Eng., doi:10.1088/1741-2552/aace8c。
- 官方代码：https://github.com/vlawhern/arl-eegmodels 的 EEGModels.py
  （United States Government 部分 CC0 1.0，其余 Apache-2.0）。
  本文件按该文件中的 ``EEGNet`` 函数逐层复现，不依据摘要猜测结构。

与官方实现的对应关系
------------------
    Keras                                    PyTorch（本文件）
    Conv2D(F1, (1, kernLength), same)   ->   Conv2d(1, F1, (1, kern_length), padding="same")
    BatchNormalization()                ->   BatchNorm2d(eps=1e-3, momentum=0.99)
    DepthwiseConv2D((Chans,1), D,       ->   Conv2d(F1, F1*D, (n_channels, 1),
        depthwise_constraint=max_norm(1.))       groups=F1)，约束由 apply_constraints() 实现
    AveragePooling2D((1,4))             ->   AvgPool2d((1, pool1))
    SeparableConv2D(F2, (1,16), same)   ->   Conv2d(groups=F1*D, (1,16), same) + Conv2d(1x1)
    AveragePooling2D((1,8))             ->   AvgPool2d((1, pool2))
    Dense(nb_classes, max_norm(0.25))   ->   Linear(...)，约束同样由 apply_constraints() 实现
    Activation('softmax')               ->   本类输出 logits，softmax 在 predict_proba 中统一做

有意保留的差异
--------------
1. 输出为 logits，不接 softmax：PyTorch 交叉熵自带 log-softmax，且概率列序需要
   在预测接口（src/training/trainer.py）里统一固定，避免两处各写一遍。
2. Keras 的 ``max_norm`` 是每次参数更新后重新归一化，PyTorch 没有对应层，改为在
   训练循环里显式调用 ``apply_constraints()``（数学定义一致：L2 范数超过上界才缩放）。
3. BatchNorm 的 eps 与 momentum 显式对齐 Keras 默认值（1e-3 / 0.99），PyTorch 默认
   是 1e-5 / 0.1，若不显式指定会引入未被记录的行为差异。
4. 默认 dropout 取官方函数默认值 0.5，可在配置中改；官方文档提醒 SpatialDropout2D
   在 SMR/BCI-IV 2a 上会明显掉点，故本实现只提供 Dropout。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """输入 ``(N, 1, C, T)`` float32，输出 logits ``(N, n_classes)``。

    参数
    ----
    n_classes : 类别数，本项目为 2（0=左手，1=右手，由 A 的标签映射决定）。
    n_channels, n_samples : 单个试次的通道数与采样点数，必须与输入张量一致。
    kern_length : 第一层时间卷积长度。官方建议取采样率的一半（128 Hz -> 64）。
    F1, D, F2 : 时间滤波器数、每个时间滤波器内的空间滤波器数、逐点卷积输出数。
    pool1, pool2 : 两级平均池化的时间窗长度（官方 4 与 8）。
    sep_kern : 可分离卷积的时间卷积核长度（官方 16）。
    dropout : dropout 比例（官方默认 0.5）。
    """

    # 供冻结规则使用的结构化名字：C1 只训练 head，C2 再加最后一个特征模块。
    head_name = "fc"
    last_feature_name = "block2"

    def __init__(
        self,
        n_classes: int = 2,
        n_channels: int = 58,
        n_samples: int = 256,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kern_length: int = 64,
        sep_kern: int = 16,
        pool1: int = 4,
        pool2: int = 8,
        dropout: float = 0.5,
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes 至少为 2，收到 {n_classes}")
        if n_samples % (pool1 * pool2) != 0:
            raise ValueError(
                f"n_samples={n_samples} 不能被 pool1*pool2={pool1 * pool2} 整除，"
                "池化后时间维无法对齐"
            )
        if kern_length > n_samples:
            raise ValueError(f"kern_length={kern_length} 超过 n_samples={n_samples}")

        self.n_classes = int(n_classes)
        self.n_channels = int(n_channels)
        self.n_samples = int(n_samples)
        self.model_params = dict(
            F1=F1, D=D, F2=F2, kern_length=kern_length, sep_kern=sep_kern,
            pool1=pool1, pool2=pool2, dropout=dropout,
        )

        def bn(ch: int) -> nn.BatchNorm2d:
            return nn.BatchNorm2d(ch, eps=bn_eps, momentum=bn_momentum)

        # 第 1 块：时间卷积 -> 深度空间卷积（每个时间滤波器内部学空间滤波器）
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kern_length), padding="same", bias=False),
            bn(F1),
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False),
            bn(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, pool1)),
            nn.Dropout(dropout),
        )

        # 第 2 块：可分离卷积 = 深度时间卷积 + 1x1 逐点卷积（跨时间带组合空间滤波器）
        self.block2 = nn.Sequential(
            nn.Conv2d(
                F1 * D, F1 * D, kernel_size=(1, sep_kern),
                padding="same", groups=F1 * D, bias=False,
            ),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            bn(F2),
            nn.ELU(),
            nn.AvgPool2d((1, pool2)),
            nn.Dropout(dropout),
        )

        n_flat = F2 * (n_samples // (pool1 * pool2))
        self.fc = nn.Linear(n_flat, n_classes)

    # ---------------------------------------------------------------- 前向
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """返回分类头之前的展平特征 ``(N, F2*T/32)``，供选择器与特征接口使用。"""
        return self.block2(self.block1(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    # ---------------------------------------------------------------- 约束
    def apply_constraints(self) -> None:
        """复现官方 max_norm：深度卷积 1.0，全连接 0.25，只在超界时缩放。"""
        depthwise = self.block1[2].weight
        with torch.no_grad():
            norm = depthwise.flatten(1).norm(dim=1, keepdim=True)
            scale = (norm / 1.0).clamp(min=1.0)
            depthwise.div_(scale.view(-1, 1, 1, 1))

            norm = self.fc.weight.flatten(1).norm(dim=1, keepdim=True)
            scale = (norm / 0.25).clamp(min=1.0)
            self.fc.weight.div_(scale)

    # ---------------------------------------------------------------- 描述
    def input_spec(self, fs: float | None = None) -> dict:
        return {
            "n_channels": self.n_channels,
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "fs": fs,
            "shape": "N,1,C,T",
            "class_order": list(range(self.n_classes)),
        }

    def n_parameters(self, trainable_only: bool = False) -> int:
        ps = self.parameters()
        return int(sum(p.numel() for p in ps if (p.requires_grad or not trainable_only)))


def build_model(model_cfg: dict, n_channels: int, n_samples: int) -> nn.Module:
    """按配置构造模型。

    ``model_cfg`` 形如 ``{"name": "eegnet", "params": {...}, "n_classes": 2}``，
    来自 ``configs/models/*.json``。只支持已实现的主干，未知名字直接报错，避免
    配置写错却静默换成别的模型。
    """
    name = str(model_cfg.get("name", "eegnet")).lower()
    if name != "eegnet":
        raise ValueError(f"尚未实现的主干：{name}（当前只提供 eegnet）")
    params = dict(model_cfg.get("params", {}))
    params.pop("n_channels", None)
    params.pop("n_samples", None)
    return EEGNet(
        n_classes=int(model_cfg.get("n_classes", 2)),
        n_channels=n_channels,
        n_samples=n_samples,
        **params,
    )
