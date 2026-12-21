# -*- coding: utf-8 -*-
"""训练入口对输入的最低限度检查。

按 docs/CONTRACTS.md：A 输出 X 为 float32 的 试次×通道×时间，y 为一维整数标签，
左右手映射为 0/1；B 在模型入口显式转成张量形状，不重复滤波、标准化或标签映射。

这里只做「不合法就报错」，不做静默补齐：类别越界、采样率缺失或不符、通道数与
配置不一致、含 NaN，都直接抛 ValueError，避免错误数据安静地训出一个模型。
"""

from __future__ import annotations

import numpy as np

# 标签语义由 A 的映射表固定：0=左手，1=右手。概率列序与这个顺序严格一致。
CLASS_ORDER: tuple[int, ...] = (0, 1)
CLASS_NAMES: tuple[str, str] = ("left", "right")


def check_dataset(
    X: np.ndarray,
    y: np.ndarray,
    *,
    fs: float | None = None,
    expected_fs: float | None = None,
    n_channels: int | None = None,
    n_classes: int = 2,
    name: str = "数据",
) -> None:
    """检查 X/y 形状与取值，不通过就抛 ValueError。"""
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 3:
        raise ValueError(f"{name} X 必须是 3 维 (试次, 通道, 时间)，收到 {X.ndim} 维 {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"{name} y 必须是 1 维，收到 {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{name} X 与 y 试次数不一致：{X.shape[0]} vs {y.shape[0]}")
    if X.shape[0] == 0:
        raise ValueError(f"{name} 为空")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{name} y 必须是整数标签，收到 dtype={y.dtype}")
    bad = np.setdiff1d(np.unique(y), np.arange(n_classes))
    if bad.size:
        raise ValueError(f"{name} 出现越界标签 {bad.tolist()}，合法范围 0..{n_classes - 1}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} X 含 NaN 或 inf")
    if n_channels is not None and X.shape[1] != n_channels:
        raise ValueError(
            f"{name} 通道数 {X.shape[1]} 与模型配置的 {n_channels} 不一致，"
            "通道顺序需由 A 的通道清单固定"
        )
    if fs is None:
        raise ValueError(f"{name} 缺少采样率 fs，无法确认输入时间轴")
    if expected_fs is not None and float(fs) != float(expected_fs):
        raise ValueError(
            f"{name} 采样率 {fs} Hz 与模型配置的 {expected_fs} Hz 不一致；"
            "重采样属于 A 的预处理范围，模型端不静默转换"
        )


def check_indices(indices: np.ndarray, n: int, name: str = "索引") -> np.ndarray:
    """检查下标数组：整型、非空、不越界、不重复。划分由 A 给出，这里只校验。"""
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError(f"{name} 必须是非空一维整数数组，收到 {idx.shape}")
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"{name} 必须是整数类型，收到 {idx.dtype}")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"{name} 越界：范围 {idx.min()}..{idx.max()}，样本数 {n}")
    if np.unique(idx).size != idx.size:
        raise ValueError(f"{name} 含重复下标")
    return idx.astype(np.int64)


def check_normalization(
    X: np.ndarray, expected: bool, *, tol: float = 0.05, name: str = "数据"
) -> None:
    """按 OpenBMI 协议核对输入是否已"逐试次逐通道标准化"。

    - EEGNet 要求 ``normalize=True``：每个试次的每个通道均值 0、标准差 1；
    - FBCSP 要求 ``normalize=False``：保留原始幅值，频带能量才有意义。

    只有 ``expected=True`` 时能可靠校验（未标准化数据没有固定特征可断言），
    因此 ``expected=False`` 直接放行，只在元数据里记录以便追溯。
    """
    if not expected:
        return
    arr = np.asarray(X, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} 含非有限值")
    mean = np.abs(arr.mean(axis=-1))
    std = np.abs(arr.std(axis=-1) - 1.0)
    if mean.max() > tol or std.max() > tol:
        raise ValueError(
            f"{name} 声明为已逐试次标准化，但实测 |均值| 最大 {mean.max():.3f}、"
            f"|标准差-1| 最大 {std.max():.3f}（容差 {tol}）。"
            "请确认没有误用 normalize=False 的片段。"
        )
