# -*- coding: utf-8 -*-
"""导出开发组训练输入 data.npz（A 侧交付物）。

字段（与 docs/CONTRACTS.md 数据接口对齐）：
- X: float32, shape (N, C, T)，试次 × 62 通道 × 512 点（128 Hz, 0–4 s）
- y: int64, shape (N,)，0=left, 1=right
- subject_id: int64, shape (N,)
- session: int64, shape (N,)（1=校准首日，2=评分次日）
- trial_id: str, shape (N,)，全局唯一
- fs: int，128
- channels: str 列表，62 通道原序
- normalize: bool，本次导出是否逐试次逐通道标准化
- dataset: 固定 "OpenBMI"

只读配置 dev_subjects；holdout_subjects 为封存终测组，强制隔离，
即使手动指定编号也拒绝读取。EEGNet 用标准化分支（normalize=True），
FBCSP 用未标准化片段（normalize=False），两者默认导出文件名不同，避免互相覆盖。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.openbmi import load_session
from src.data.manifest import (
    enforce_holdout_isolation,
    session_file,
    SESSIONS,
    FS,
    N_CHANNELS,
    WINDOW_SAMPLES,
    DEFAULT_CONFIG,
)


# 默认文件名按标准化分支区分：EEGNet 用标准化片段，FBCSP 用未标准化片段。
DEFAULT_OUT_NORMALIZED = Path("splits/data.npz")
DEFAULT_OUT_RAW = Path("splits/data_raw.npz")


def _aligned_lengths(arrays: Sequence[np.ndarray]) -> int:
    """返回首个数组长度；所有数组长度必须完全一致，否则报错。"""
    lengths = [int(a.shape[0]) for a in arrays]
    first = lengths[0]
    if any(n != first for n in lengths):
        raise ValueError(f"样本数对齐失败: 各数组长度 {lengths}")
    return first


def export_dev(root: Path, subject_ids: list[int], out_path: Path,
               normalize: bool = True, config_path: Path = DEFAULT_CONFIG) -> dict:
    # 封存组强制隔离：手动指定 holdout 编号也不得读取。
    subject_ids = enforce_holdout_isolation(subject_ids, config_path)

    X_list, y_list, subj_list, sess_list, tid_list = [], [], [], [], []
    channels_ref: tuple[str, ...] | None = None

    for sid in subject_ids:
        for session in SESSIONS:
            folder = root / f"sess{session:02d}"
            path = folder / session_file(sid, session)
            X, y, channels, _starts = load_session(path, normalize=normalize)
            if channels_ref is None:
                channels_ref = channels
            elif channels_ref != channels:
                raise ValueError(f"被试 {sid} session {session} 通道顺序不一致")
            n = X.shape[0]
            for i in range(n):
                tid_list.append(f"subj{sid:02d}_s{session}_t{i:03d}")
            X_list.append(X)
            y_list.append(y)
            subj_list.append(np.full(n, sid, dtype=np.int64))
            sess_list.append(np.full(n, session, dtype=np.int64))

    X = np.concatenate(X_list, axis=0).astype(np.float32)
    y = np.concatenate(y_list, axis=0).astype(np.int64)
    subject_id = np.concatenate(subj_list, axis=0)
    session = np.concatenate(sess_list, axis=0)
    trial_id = np.asarray(tid_list)

    # 基础校验
    if X.ndim != 3 or X.shape[1] != N_CHANNELS or X.shape[2] != WINDOW_SAMPLES:
        raise ValueError(f"X 形状异常: {X.shape}")
    # 所有数组（含 session）长度必须完全一致，不使用链式 != 比较。
    n = _aligned_lengths([X, y, subject_id, session, trial_id])
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("标签只能是 0/1")
    if len(np.unique(trial_id)) != len(trial_id):
        raise ValueError("trial_id 存在重复")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X, y=y, subject_id=subject_id, session=session,
        trial_id=trial_id, fs=FS, channels=np.asarray(channels_ref),
        normalize=np.asarray(normalize),
        dataset=np.asarray("OpenBMI"),
    )

    summary = {
        "n_trials": int(n),
        "shape": list(X.shape),
        "n_left": int((y == 0).sum()),
        "n_right": int((y == 1).sum()),
        "n_subjects": len(subject_ids),
        "sessions": {str(s): int((session == s).sum()) for s in SESSIONS},
        "normalize": normalize,
        "out": str(out_path),
    }
    return summary


def _default_subjects(config_path: Path) -> list[int]:
    if not config_path.exists():
        return []
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    return [int(s) for s in cfg.get("dev_subjects", [])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="OpenBMI MAT 根目录")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=None,
                        help="输出 npz 路径；缺省按 normalize 分支取默认文件名")
    parser.add_argument("--raw", action="store_true",
                        help="导出未标准化片段（FBCSP 用）；默认逐试次标准化（EEGNet 用）")
    args = parser.parse_args(argv)

    subjects = _default_subjects(args.config)
    if not subjects:
        raise SystemExit("配置 dev_subjects 为空，拒绝导出")

    normalize = not args.raw
    out_path = args.out if args.out is not None else (
        DEFAULT_OUT_RAW if args.raw else DEFAULT_OUT_NORMALIZED
    )

    summary = export_dev(args.root, subjects, out_path, normalize=normalize,
                         config_path=args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
