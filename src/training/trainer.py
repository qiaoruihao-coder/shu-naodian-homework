# -*- coding: utf-8 -*-
"""共享源训练与候选适配接口。

调用关系（对应 README 7.1 与 docs/CONTRACTS.md「模型和候选接口」）：

    A：数据 + 划分 + 预算样本下标  ->  train_source(...)  ->  源检查点
                                                             |
    B：复用同一源检查点  ->  train_candidate(C1/C2/C3)  ->  predict_proba / extract_features
                                                             |
    C/D：拿候选的折外概率与特征，做选择与评估

几条硬规则在这里落地：
1. 划分与预算下标由 A 传入，本模块不自己切数据（不制造第二套划分）。
2. 源训练只更新网络；适配阶段先 apply_candidate 再训练，BatchNorm 运行统计量固定。
3. 每次更新后调用模型的 apply_constraints()，复现官方 max_norm。
4. 预测概率列序严格为 CLASS_ORDER（0=左手，1=右手），不做任何重排。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from src.models import apply_candidate, build_model, freeze_bn_running_stats, set_train_mode
from src.training.checkpoint import build_meta, load_checkpoint, read_meta, save_checkpoint
from src.training.inputs import (
    CLASS_ORDER,
    check_dataset,
    check_indices,
    check_normalization,
)


@dataclass
class TrainConfig:
    """训练超参数。学习率与轮数在开发数据上确定，正式实验写进配置存档。"""

    epochs: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10          # 源训练早停；候选适配不使用早停
    seed: int = 0
    device: str = "cpu"
    # 早停与选模型看哪个验证指标。默认看损失；数据不平衡时建议换成 val_bacc 或 val_auc。
    # 只能用验证集，绝对不能用测试集（见 AGENTS.md 实验纪律）。
    select_metric: str = "val_loss"

    def __post_init__(self) -> None:
        if self.select_metric not in SELECT_METRICS:
            raise ValueError(
                f"select_metric={self.select_metric!r} 不受支持，"
                f"可选 {SELECT_METRICS}"
            )

    @classmethod
    def from_dict(cls, cfg: dict | None) -> "TrainConfig":
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"训练配置含未知字段：{sorted(unknown)}")
        return cls(**cfg)


def _device(cfg: TrainConfig) -> torch.device:
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("配置要求 cuda，但当前环境没有可用 GPU；请改为 cpu 或换机器")
    return torch.device(cfg.device)


def _as_tensor(X: np.ndarray) -> torch.Tensor:
    """(N, C, T) -> (N, 1, C, T) float32；模型输入形状在这里显式确定。"""
    arr = np.asarray(X, dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(1)


def _iter_batches(n: int, batch_size: int, order: np.ndarray):
    for start in range(0, n, batch_size):
        sel = order[start:start + batch_size]
        yield sel


SELECT_METRICS: tuple[str, ...] = ("val_loss", "val_auc", "val_bacc")
# 指标方向：损失越小越好，AUC / 平衡准确率越大越好
_METRIC_SIGN = {"val_loss": -1.0, "val_auc": 1.0, "val_bacc": 1.0}


def _balanced_accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    """各类召回率的平均；两类都缺失时返回 nan。与最终评估口径一致（D 负责正式指标）。"""
    recalls = []
    for cls in np.unique(labels):
        mask = labels == cls
        recalls.append(float((preds[mask] == cls).mean()))
    return float(np.mean(recalls)) if len(recalls) == 2 else float("nan")


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """秩和公式算 AUC（平分秩处理并列），只用于早停，不替代 D 的评估实现。"""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(sorted_scores), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    positive = labels[order] == 1
    n_pos = int(positive.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _eval_metrics(
    model: nn.Module, Xt: torch.Tensor, yt: torch.Tensor, device, batch_size: int
) -> dict:
    """在给定数据上算 loss / 平衡准确率 / AUC，供早停与日志使用。"""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total = 0.0
    probs, labels = [], []
    with torch.no_grad():
        for idx in _iter_batches(len(yt), batch_size, np.arange(len(yt))):
            logits = model(Xt[idx].to(device))
            total += float(loss_fn(logits, yt[idx].to(device)))
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(yt[idx].numpy())
    prob = np.concatenate(probs)
    lab = np.concatenate(labels)
    pred = (prob >= 0.5).astype(np.int64)
    return {
        "val_loss": total / len(yt),
        "val_bacc": _balanced_accuracy(lab, pred),
        "val_auc": _roc_auc(lab, prob),
    }


def _train_epochs(
    model: nn.Module,
    Xt: torch.Tensor,
    yt: torch.Tensor,
    cfg: TrainConfig,
    *,
    val: tuple[torch.Tensor, torch.Tensor] | None,
    log: Callable[[str], None] | None,
) -> tuple[list[dict], dict | None]:
    """跑固定或早停训练，返回逐轮记录与最佳权重。早停只看 val（源训练才有）。"""
    device = _device(cfg)
    # 先把模型搬到目标设备，再建优化器：否则在 GPU 上会出现参数与输入设备不一致
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("当前候选没有可训练参数（C0 无需训练）")
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(cfg.seed)

    history: list[dict] = []
    best = {"score": float("inf") * _METRIC_SIGN[cfg.select_metric], "state": None, "epoch": 0}
    wait = 0
    for epoch in range(1, cfg.epochs + 1):
        set_train_mode(model)
        order = rng.permutation(len(yt))
        running, seen = 0.0, 0
        for idx in _iter_batches(len(yt), cfg.batch_size, order):
            xb = Xt[idx].to(device)
            yb = yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            apply_constraints = getattr(model, "apply_constraints", None)
            if callable(apply_constraints):
                apply_constraints()
            running += loss.item() * len(yb)
            seen += len(yb)

        record = {"epoch": epoch, "train_loss": running / seen}
        if val is not None:
            record.update(_eval_metrics(model, val[0], val[1], device, cfg.batch_size))
        history.append(record)
        if log:
            if val is None:
                log(f"epoch {epoch:3d}  train {record['train_loss']:.4f}")
            else:
                log(
                    f"epoch {epoch:3d}  train {record['train_loss']:.4f}"
                    f"  val_loss {record['val_loss']:.4f}"
                    f"  val_bacc {record['val_bacc']:.3f}"
                    f"  val_auc {record['val_auc']:.3f}"
                )

        if val is None:
            continue
        score = record[cfg.select_metric]
        if not np.isfinite(score):
            continue
        sign = _METRIC_SIGN[cfg.select_metric]
        improved = (score > best["score"] + 1e-6) if sign > 0 else (score < best["score"] - 1e-6)
        if improved:
            best = {
                "score": score,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                if log:
                    log(f"{cfg.select_metric} 连续 {cfg.patience} 轮无改善，提前停止")
                break

    if val is not None and best["state"] is not None:
        model.load_state_dict(best["state"])
    return history, (best if val is not None else None)


def train_source(
    *,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    model_cfg: dict,
    train_cfg: dict | None,
    input_cfg: dict | None = None,
    source_subjects: list[str] | None = None,
    split_id: str = "unknown",
    subject: np.ndarray | None = None,
    checkpoint_path: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """训练源模型（跨被试），返回 model / meta / history。

    train_idx 与 val_idx 必须来自 A 的划分文件；本函数不会自己切分。
    """
    input_cfg = dict(input_cfg or {})
    fs = input_cfg.get("fs")
    n_channels = input_cfg.get("n_channels", int(X.shape[1]))
    check_dataset(X, y, fs=fs, expected_fs=fs, n_channels=n_channels, name="源训练数据")
    train_idx = check_indices(train_idx, len(y), "train_idx")
    val_idx = check_indices(val_idx, len(y), "val_idx")
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("train_idx 与 val_idx 有交集，划分泄漏")

    train_people = val_people = None
    if subject is None and n_channels == 62:
        raise ValueError('OpenBMI 源训练必须提供逐试次 subject')
    if subject is not None:
        ids = np.asarray(subject)
        if ids.shape != (len(y),):
            raise ValueError('subject 应与标签逐行对齐')
        def people(indices):
            names = {str(s).strip() for s in ids[indices]}
            if names & {'', 'None', 'nan', 'unknown'}:
                raise ValueError('缺少被试编号')
            return sorted(names)
        train_people, val_people = people(train_idx), people(val_idx)
        if set(train_people) & set(val_people):
            raise ValueError('源训练与验证被试重叠')
        union = set(train_people) | set(val_people)
        if source_subjects is not None and set(map(str, source_subjects)) != union:
            raise ValueError('来源名单应包含且仅包含训练与验证被试')
        source_subjects = sorted(union)

    normalize = input_cfg.get("normalize")
    if n_channels == 62 and normalize is not True:
        raise ValueError('OpenBMI EEGNet 需要 normalize=True')
    if normalize is not None:
        check_normalization(X[train_idx], bool(normalize), name="源训练数据")
        check_normalization(X[val_idx], bool(normalize), name="源验证数据")

    # 试次不重叠之外，被试也不许跨边：C/D 靠这两份名单核对泄漏
    cfg = TrainConfig.from_dict(train_cfg)
    torch.manual_seed(cfg.seed)
    model = build_model(model_cfg, n_channels=int(X.shape[1]), n_samples=int(X.shape[2]))
    model.expected_normalization = normalize
    Xt, yt = _as_tensor(X[train_idx]), torch.from_numpy(np.asarray(y[train_idx], dtype=np.int64))
    Xv, yv = _as_tensor(X[val_idx]), torch.from_numpy(np.asarray(y[val_idx], dtype=np.int64))

    history, best = _train_epochs(model, Xt, yt, cfg, val=(Xv, yv), log=log)

    if source_subjects is None:
        source_subjects = ["unknown"]
    input_spec = model.input_spec(fs=fs)
    input_spec["normalize"] = normalize
    meta = build_meta(
        model_name=model_cfg.get("name", "eegnet"),
        model_params=getattr(model, "model_params", {}),
        source_subjects=source_subjects,
        split_id=split_id,
        seeds={"pretrain_seed": cfg.seed},
        input_spec=input_spec,
        candidate="source",
        extra={
            "train_cfg": {
                "epochs": cfg.epochs, "batch_size": cfg.batch_size, "lr": cfg.lr,
                "weight_decay": cfg.weight_decay, "patience": cfg.patience,
                "select_metric": cfg.select_metric,
            },
            "n_train_trials": int(len(train_idx)),
            "n_val_trials": int(len(val_idx)),
            "best_epoch": None if best is None else best["epoch"],
            "train_subjects": train_people,
            "val_subjects": val_people,
        },
    )
    digest = None
    if checkpoint_path:
        digest = save_checkpoint(checkpoint_path, model, meta)
        meta["weight_digest"] = digest
    return {"model": model, "meta": meta, "history": history, "weight_digest": digest}


def train_candidate(
    *,
    X: np.ndarray,
    y: np.ndarray,
    cal_idx: np.ndarray,
    checkpoint_path: str,
    candidate: str,
    train_cfg: dict | None,
    out_checkpoint: str | None = None,
    split_id: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """用源检查点 + 首日预算样本训练 C1/C2/C3（C0 直接返回源模型）。"""
    source_meta = read_meta(checkpoint_path)
    spec = source_meta["input_spec"]
    fs = spec.get("fs")
    n_channels = int(spec["n_channels"])
    n_samples = int(spec["n_samples"])

    check_dataset(
        X, y, fs=fs, expected_fs=fs, n_channels=n_channels,
        n_classes=int(spec.get("n_classes", 2)), name="适配数据",
    )
    if int(X.shape[2]) != n_samples:
        raise ValueError(f"适配数据时间点 {X.shape[2]} 与源模型输入 {n_samples} 不一致")
    cal_idx = check_indices(cal_idx, len(y), "cal_idx")
    if spec.get("normalize") is not None:
        check_normalization(X[cal_idx], bool(spec["normalize"]), name="适配数据")

    cfg = TrainConfig.from_dict(train_cfg)
    torch.manual_seed(cfg.seed)
    model = build_model(
        {"name": source_meta["model_name"], "n_classes": spec["n_classes"],
         "params": source_meta.get("model_params", {})},
        n_channels=n_channels, n_samples=n_samples,
    )
    load_checkpoint(checkpoint_path, model)

    trainable = apply_candidate(model, candidate)
    freeze_bn_running_stats(model)

    history: list[dict] = []
    if candidate.upper() != "C0":
        Xt = _as_tensor(X[cal_idx])
        yt = torch.from_numpy(np.asarray(y[cal_idx], dtype=np.int64))
        history, _ = _train_epochs(model, Xt, yt, cfg, val=None, log=log)

    meta = build_meta(
        model_name=source_meta["model_name"],
        model_params=source_meta.get("model_params", {}),
        source_subjects=source_meta.get("source_subjects", []),
        split_id=split_id or source_meta.get("split_id", "unknown"),
        seeds={
            "pretrain_seed": source_meta.get("seeds", {}).get("pretrain_seed"),
            "finetune_seed": cfg.seed,
        },
        input_spec=spec,
        candidate=candidate.upper(),
        extra={
            "train_subjects": source_meta.get("train_subjects"),
            "val_subjects": source_meta.get("val_subjects"),
            "source_weight_digest": source_meta.get("weight_digest"),
            "source_checkpoint": str(checkpoint_path),
            "trainable_params": trainable,
            "n_cal_trials": int(len(cal_idx)),
            "train_cfg": {
                "epochs": cfg.epochs, "batch_size": cfg.batch_size,
                "lr": cfg.lr, "weight_decay": cfg.weight_decay,
            },
            "bn_running_stats_frozen": True,
        },
    )
    digest = None
    if out_checkpoint:
        digest = save_checkpoint(out_checkpoint, model, meta)
        meta["weight_digest"] = digest
    return {"model": model, "meta": meta, "history": history, "trainable": trainable}


def predict_proba(model: nn.Module, X: np.ndarray, *, batch_size: int = 256,
                  device: str = "cpu",
                  expected_normalize: bool | None = None) -> np.ndarray:
    """返回 (N, n_classes) 概率，列序严格等于 CLASS_ORDER（0=左手，1=右手）。

    标准化检查取 ``expected_normalize``；不传时回退到模型自带的
    ``expected_normalization``（源/候选训练时已写入），两者都没有则跳过检查。
    """
    expected = (expected_normalize if expected_normalize is not None
                else getattr(model, "expected_normalization", None))
    if expected is not None:
        check_normalization(X, bool(expected), name="模型输入")
    model.eval()
    model.to(device)
    out: list[np.ndarray] = []
    with torch.no_grad():
        for idx in _iter_batches(len(X), batch_size, np.arange(len(X))):
            logits = model(_as_tensor(X[idx]).to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    proba = np.concatenate(out, axis=0).astype(np.float32)
    if list(model.input_spec().get("class_order", [])) != list(range(proba.shape[1])):
        raise RuntimeError("模型类别顺序与概率列序不一致")
    if proba.shape[1] != len(CLASS_ORDER):
        raise ValueError(f"概率列数 {proba.shape[1]} 与约定的类别数 {len(CLASS_ORDER)} 不一致")
    return proba


def extract_features(model: nn.Module, X: np.ndarray, *, batch_size: int = 256,
                     device: str = "cpu") -> np.ndarray:
    """分类头之前的特征 (N, F2*T/32)，供 C 的选择器与特征分析使用。"""
    check_normalization(X, getattr(model, "expected_normalization", False), name="模型输入")
    model.eval()
    model.to(device)
    out: list[np.ndarray] = []
    with torch.no_grad():
        for idx in _iter_batches(len(X), batch_size, np.arange(len(X))):
            feats = model.forward_features(_as_tensor(X[idx]).to(device))
            out.append(feats.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)
