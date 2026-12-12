# -*- coding: utf-8 -*-
"""C0–C3 冻结规则。

依据 README 4.2 节与 docs/CONTRACTS.md「模型和候选接口」：

==========  ====================================  ==========================
候选        更新哪些参数                            本文件的实现口径
==========  ====================================  ==========================
C0          不更新                                  全部 requires_grad=False
C1          只训练分类头                            只放开 EEGNet.fc
C2          最后一个特征模块 + 分类头               放开 EEGNet.block2 与 fc
C3          整个网络                                全部放开
==========  ====================================  ==========================

「最后一个特征模块」由模型自己声明（EEGNet.last_feature_name = "block2"），
换主干（如 Conformer）时由新主干提供同名属性，冻结代码不改。

所有候选都必须固定 BatchNorm 的运行统计量：候选之间不能用不同的数据统计量，
因此 ``freeze_bn_running_stats`` 把 momentum 置 0，前向仍可训练、但 running_mean
与 running_var 不再更新，最终推理用的仍是源训练得到的统计量。
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

CANDIDATES: tuple[str, ...] = ("C0", "C1", "C2", "C3")


def _prefixes(model: nn.Module, candidate: str) -> tuple[str, ...]:
    """返回该候选允许更新的参数名前缀；空元组表示全部冻结。"""
    candidate = candidate.upper()
    if candidate not in CANDIDATES:
        raise ValueError(f"未知候选 {candidate}，只能是 {CANDIDATES}")
    head = getattr(model, "head_name", None)
    last = getattr(model, "last_feature_name", None)
    if head is None:
        raise ValueError(f"{type(model).__name__} 未声明 head_name，无法应用冻结规则")
    if candidate == "C0":
        return ()
    if candidate == "C1":
        return (f"{head}.",)
    if candidate == "C2":
        if last is None:
            raise ValueError(f"{type(model).__name__} 未声明 last_feature_name，无法实现 C2")
        return (f"{head}.", f"{last}.")
    return ("",)  # C3：全部


def trainable_names(model: nn.Module, candidate: str) -> list[str]:
    """列出该候选下会参与更新的参数名（应用前的预演，便于测试与记录）。"""
    prefixes = _prefixes(model, candidate)
    return [n for n, _ in model.named_parameters() if _match(n, prefixes)]


def apply_candidate(model: nn.Module, candidate: str) -> list[str]:
    """就地设置 requires_grad，返回实际可训练参数名列表。"""
    prefixes = _prefixes(model, candidate)
    for name, param in model.named_parameters():
        param.requires_grad_(candidate.upper() != "C0" and _match(name, prefixes))
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if candidate.upper() == "C0" and names:
        raise RuntimeError("C0 不应有可训练参数")
    return names


def freeze_bn_running_stats(model: nn.Module) -> int:
    """把所有权重更新期 BN 的 momentum 置 0，冻结 running_mean / running_var。

    momentum=0 表示 ``running = 1*running + 0*batch``，统计量不再变化；训练模式下
    BN 仍按当前 batch 归一化，这是标准 BatchNorm 行为，不额外加 hack。
    返回被处理的 BN 模块数。
    """
    count = 0
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.momentum = 0.0
            module.track_running_stats = True
            count += 1
    return count


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _match(name: str, prefixes: Iterable[str]) -> bool:
    for prefix in prefixes:
        if prefix == "" or name.startswith(prefix):
            return True
    return False


def set_train_mode(model: nn.Module, trainable_only: bool = True) -> None:
    """冻结部分参数的模块切到 eval，避免 dropout 与 BN 训练行为影响被冻结特征。

    C0/C1 的冻结浅层在 eval 下更接近部署时行为（dropout 关闭）；C3 全网络训练时
    仍让 dropout 生效。C1/C2 折中：只把完全冻结的子模块设为 eval。
    """
    model.train()
    if not trainable_only:
        return
    for module in model.children():
        if all(not p.requires_grad for p in module.parameters(recurse=True)):
            module.eval()
