# -*- coding: utf-8 -*-
"""FBCSP + LDA 传统基线。

FBCSP = Filter Bank Common Spatial Pattern（Ang et al., 2008）：
1. 把信号切到若干相邻频带（本项目 4–40 Hz 切 9 段，因为 derivatives 已做过 0.5–40 Hz 带通）；
2. 每个频带内用 CSP 学空间滤波器：让一类试次的方差尽量大、另一类尽量小；
3. 把空间滤波后各分量的对数方差作为特征；
4. 所有频带的特征拼起来，送入 LDA 分类。

为什么要有这条基线：EEGNet 是黑盒，深度学习分数必须有一个"经典方法"作参照。
若 EEGNet 打不过 FBCSP，就不能说深度模型有效；若 FBCSP 在少样本下更好，
也说明 EEGNet 的小样本校准存在问题（见 README 6.2 与 E1）。

与 EEGNet 的接口差别（必须写进结果里，不能混为一谈）：
- FBCSP 自带频带分解，**不需要**再做 0.5–2.5 s 之外的额外滤波；
- 特征标准化与 LDA 只在训练样本上拟合，测试样本不参与任何统计量；
- 输入仍是 A 给的 ``(试次, 通道, 时间点)`` float32，采样率由配置写明。
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 经典 FBCSP 的 9 个频带（4–40 Hz，每段 4 Hz）
DEFAULT_BANDS: tuple[tuple[float, float], ...] = (
    (4, 8), (8, 12), (12, 16), (16, 20), (20, 24),
    (24, 28), (28, 32), (32, 36), (36, 40),
)


def _trial_covariance(x: np.ndarray) -> np.ndarray:
    """单试次空间协方差，按迹归一化，保证不同试次幅值量级可比。"""
    x = x - x.mean(axis=1, keepdims=True)
    cov = x @ x.T
    trace = np.trace(cov)
    return cov / trace if trace > 0 else cov


def _fit_csp(X: np.ndarray, y: np.ndarray, m_filters: int, reg: float) -> np.ndarray:
    """两类 CSP：返回 2*m 个空间滤波器，列向量。"""
    covs = {0: [], 1: []}
    for trial, label in zip(X, y):
        covs[int(label)].append(_trial_covariance(trial))
    n_channels = X.shape[1]
    c0 = np.mean(covs[0], axis=0) + reg * np.eye(n_channels)
    c1 = np.mean(covs[1], axis=0) + reg * np.eye(n_channels)
    composite = c0 + c1 + reg * np.eye(n_channels)

    # 广义特征分解：c0 w = λ composite w；λ 越大，越偏第一类
    eigvals, eigvecs = eigh(c0, composite)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    m = min(m_filters, n_channels // 2)
    return np.concatenate([eigvecs[:, :m], eigvecs[:, -m:]], axis=1)


class FBCSPLDA:
    """滤波器组 + CSP 特征 + LDA。接口与 EEGNet 对齐：fit / predict_proba / transform。"""

    def __init__(
        self,
        fs: float,
        bands: tuple[tuple[float, float], ...] | list[list[float]] = DEFAULT_BANDS,
        m_filters: int = 2,
        reg: float = 1e-6,
        shrinkage: str | float = "auto",
        bandpass_order: int = 4,
    ) -> None:
        self.fs = float(fs)
        self.bands = tuple((float(lo), float(hi)) for lo, hi in bands)
        self.m_filters = int(m_filters)
        self.reg = float(reg)
        self.shrinkage = shrinkage
        self.bandpass_order = int(bandpass_order)

        if not self.bands:
            raise ValueError("bands 不能为空")
        for lo, hi in self.bands:
            if not (0 < lo < hi < self.fs / 2):
                raise ValueError(
                    f"频带 ({lo}, {hi}) 不合法：要求 0 < lo < hi < fs/2={self.fs / 2}"
                )

        self.filters_: list[np.ndarray] | None = None
        self.pipeline_: Pipeline | None = None
        self.classes_: np.ndarray | None = None

    # ---------------------------------------------------------------- 内部
    def _bandpass(self, X: np.ndarray, lo: float, hi: float) -> np.ndarray:
        sos = butter(self.bandpass_order, [lo, hi], btype="bandpass", fs=self.fs, output="sos")
        # 沿时间轴滤波；filtfilt 双向，避免相位偏移
        return sosfiltfilt(sos, np.asarray(X, dtype=np.float64), axis=-1)

    def _band_features(self, Xb: np.ndarray, W: np.ndarray) -> np.ndarray:
        projected = np.einsum("kc,nct->nkt", W.T, Xb)  # (N, 2m, T)
        var = projected.var(axis=2)
        return np.log(var + 1e-10)

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"X 必须是 (N,C,T)，收到 {X.shape}")
        if self.filters_ is not None and X.shape[1] != self.filters_[0].shape[0]:
            raise ValueError(
                f"通道数 {X.shape[1]} 与训练时的 {self.filters_[0].shape[0]} 不一致"
            )
        return X.astype(np.float64, copy=False)

    # ---------------------------------------------------------------- 接口
    def transform(self, X: np.ndarray) -> np.ndarray:
        """返回 (N, 频带数 × 2m) 的对数方差特征。先 fit 再调用。"""
        if self.filters_ is None:
            raise RuntimeError("FBCSPLDA 尚未 fit")
        X = self._check_X(X)
        feats = [
            self._band_features(self._bandpass(X, lo, hi), W)
            for (lo, hi), W in zip(self.bands, self.filters_)
        ]
        return np.concatenate(feats, axis=1).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FBCSPLDA":
        X = self._check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(f"y 形状 {y.shape} 与 X 试次数 {len(X)} 不匹配")
        labels = np.unique(y)
        if not np.array_equal(labels, np.array([0, 1])):
            raise ValueError(
                f"训练标签必须同时包含 0 和 1，收到 {labels.tolist()}；"
                "单类数据无法算 CSP 与 LDA"
            )

        self.filters_ = []
        for lo, hi in self.bands:
            Xb = self._bandpass(X, lo, hi)
            self.filters_.append(_fit_csp(Xb, y, self.m_filters, self.reg))

        feats = self.transform(X)
        self.pipeline_ = Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.shrinkage)),
        ])
        self.pipeline_.fit(feats, y)
        self.classes_ = self.pipeline_.named_steps["lda"].classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回 (N,2)，列序必须与项目约定一致：第 0 列 0=左手，第 1 列 1=右手。"""
        if self.pipeline_ is None:
            raise RuntimeError("FBCSPLDA 尚未 fit")
        if not np.array_equal(self.classes_, np.array([0, 1])):
            raise RuntimeError(f"LDA 类别顺序异常：{self.classes_.tolist()}")
        return self.pipeline_.predict_proba(self.transform(X)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)

    def n_features(self) -> int:
        if self.filters_ is None:
            raise RuntimeError("FBCSPLDA 尚未 fit")
        return int(sum(W.shape[1] for W in self.filters_))

    def params(self) -> dict:
        """保存进检查点元数据的超参数（不含拟合结果）。"""
        return {
            "fs": self.fs,
            "bands": [[lo, hi] for lo, hi in self.bands],
            "m_filters": self.m_filters,
            "reg": self.reg,
            "shrinkage": self.shrinkage,
            "bandpass_order": self.bandpass_order,
        }
