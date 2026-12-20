# -*- coding: utf-8 -*-
"""OpenBMI 开发组清单、质控与试次清单（A 范围）。

复用 :mod:`src.openbmi.load_session` 读取离线运动想象段，本模块只做：

- 单人两日文件摘要、逐试次清单；
- 会话完整性、类别计数、试次不重叠、时间不越界、跨日通道顺序一致性核对；
- 开发组批量清单聚合与落盘（JSON / CSV）。

协议口径（docs/OPENBMI.md）：62 通道、原始 1000 Hz 重采样到 128 Hz、
提示后 0–4 s（512 点）；只读 ``EEG_MI_train``，不读在线反馈段；
原始标签 1=右、2=左，统一编码 0=左、1=右。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.io import loadmat

from src.openbmi import load_session

# 冻结名单：只读 dev_subjects；holdout_subjects 为封存终测组，方案冻结前强制隔离。
# 即使命令行手动指定封存编号，也不得加载其标签与试次。
DEFAULT_CONFIG = Path("configs/data/openbmi_dev.json")


def _load_config(config_path: Path) -> dict:
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def _split_lists(cfg: dict) -> tuple[list[int], list[int]]:
    dev = [int(s) for s in cfg.get("dev_subjects", [])]
    holdout = [int(s) for s in cfg.get("holdout_subjects", [])]
    return dev, holdout


def enforce_holdout_isolation(subject_ids: Sequence[int], config_path: Path) -> list[int]:
    """过滤掉封存终测组被试；只要请求了 holdout 编号就直接报错，不静默忽略。

    返回校验通过、可读取的开发组编号。
    """
    cfg = _load_config(config_path)
    dev, holdout = _split_lists(cfg)
    requested = [int(s) for s in subject_ids]
    leaked = sorted(set(requested) & set(holdout))
    if leaked:
        raise ValueError(
            f"封存终测组被试 {leaked} 在方案冻结前不得读取标签；"
            "请仅使用开发组 dev_subjects，本次请求被拒绝。"
        )
    if dev:
        unknown = sorted(set(requested) - set(dev) - set(holdout))
        if unknown:
            raise ValueError(f"被试 {unknown} 不在冻结的 dev/holdout 名单内，拒绝读取。")
    return requested

# ---- 协议常量（与 configs/data/openbmi_dev.json 保持一致） ----
FS_RAW = 1000
FS = 128
N_CHANNELS = 62
WINDOW_SECONDS = 4.0
WINDOW_RAW_SAMPLES = 4000
WINDOW_SAMPLES = 512
N_TRIALS_PER_SESSION = 100
N_PER_CLASS = 50
SESSIONS = (1, 2)

TRIAL_CSV_COLUMNS = (
    "dataset", "subject", "session", "trial_id",
    "y_true", "label_name", "start_raw", "start_sec",
)


def session_file(subject_id: int, session: int) -> str:
    """返回某日某被试的离线 MAT 文件名（OpenBMI 命名口径）。"""
    return f"sess{session:02d}_subj{subject_id:02d}_EEG_MI.mat"


def _class_counts(y: np.ndarray) -> dict[str, int]:
    y = np.asarray(y)
    return {"left": int((y == 0).sum()), "right": int((y == 1).sum())}


def _trial_records(subject_id: int, session: int, y: np.ndarray,
                   starts: np.ndarray) -> list[dict]:
    records = []
    for i, (label, start) in enumerate(zip(np.asarray(y), np.asarray(starts))):
        records.append({
            "dataset": "OpenBMI",
            "subject": f"subj{subject_id:02d}",
            "session": session,
            "trial_id": f"subj{subject_id:02d}_s{session}_t{i:03d}",
            "y_true": int(label),
            "label_name": "right" if int(label) == 1 else "left",
            "start_raw": int(start),
            "start_sec": round(float(start) / FS_RAW, 6),
        })
    return records


def _qc_session_arrays(x: np.ndarray, y: np.ndarray, starts: np.ndarray,
                       channels: Sequence[str]) -> list[str]:
    """在已读取的数组上做显式 QC，返回 issue 列表（load_session 已兜底校验）。"""
    issues: list[str] = []
    code = np.where(np.asarray(y) == 1, 1, 0)
    counts = {"left": int((code == 0).sum()), "right": int((code == 1).sum())}
    if counts["left"] != N_PER_CLASS or counts["right"] != N_PER_CLASS:
        issues.append("class_count_mismatch")
    if starts.ndim != 1 or len(starts) != N_TRIALS_PER_SESSION:
        issues.append("cue_index_invalid")
    else:
        if np.any(np.diff(starts) < WINDOW_RAW_SAMPLES):
            issues.append("trial_overlap")
        raw_len = x.shape[0]
        if int(starts[0]) < 0 or int(starts[-1]) + WINDOW_RAW_SAMPLES > raw_len:
            issues.append("out_of_bounds")
    if len(set(channels)) != N_CHANNELS or len(channels) != N_CHANNELS:
        issues.append("channel_spec_mismatch")
    if not np.isfinite(x).all():
        issues.append("non_finite")
    return issues


def build_session(root: Path, subject_id: int, session: int) -> dict:
    """读取单个被试单日离线段，返回文件摘要 + 试次清单 + QC 记录。"""
    folder = root / f"sess{session:02d}"
    fname = session_file(subject_id, session)
    path = folder / fname
    record: dict = {
        "file": fname,
        "session": session,
        "status": "missing",
        "n_trials": 0,
        "shape": None,
        "counts": {"left": 0, "right": 0},
        "channels": [],
        "starts_raw": [],
        "trials": [],
        "issues": [],
        "message": None,
    }

    issues: list[str] = []
    try:
        raw = loadmat(path, variable_names=["EEG_MI_train"], simplify_cells=True)["EEG_MI_train"]
        x_raw = np.asarray(raw["x"])
        starts_raw = np.asarray(raw["t"])
        issues = _qc_session_arrays(x_raw, np.asarray(raw["y_dec"]), starts_raw,
                                    tuple(map(str, raw["chan"])))
        X, y, channels, starts = load_session(path, normalize=True)
    except FileNotFoundError as exc:
        record["status"] = "error"
        record["issues"] = issues + ["missing_session"]
        record["message"] = f"{type(exc).__name__}: {exc}"
        return record
    except Exception as exc:
        record["status"] = "error"
        record["issues"] = issues + ["session_load_error"]
        record["message"] = f"{type(exc).__name__}: {exc}"
        return record

    record["issues"] = issues
    record.update(
        status="ok",
        n_trials=int(len(y)),
        shape=list(X.shape),
        counts=_class_counts(y),
        channels=list(channels),
        starts_raw=[int(s) for s in starts],
        trials=_trial_records(subject_id, session, y, starts),
    )
    return record


def build_subject_manifest(root: Path, subject_id: int,
                          sessions: Sequence[int] = SESSIONS) -> dict:
    """汇总一名被试两日数据，并做跨日通道顺序一致性核对。"""
    sessions_data = {int(s): build_session(root, subject_id, int(s)) for s in sessions}
    issues: list[str] = []
    missing = [int(s) for s, r in sessions_data.items() if r["status"] != "ok"]
    if missing:
        issues.append("missing_session")

    ok = [r for r in sessions_data.values() if r["status"] == "ok"]
    channel_match: bool | None = None
    if len(ok) == len(sessions):
        channel_match = sessions_data[int(sessions[0])]["channels"] == sessions_data[int(sessions[1])]["channels"]
        if not channel_match:
            issues.append("channel_order_mismatch")

    for record in sessions_data.values():
        for issue in record["issues"]:
            if issue not in issues:
                issues.append(issue)

    return {
        "dataset": "OpenBMI",
        "subject": f"subj{subject_id:02d}",
        "subject_id": subject_id,
        "protocol": {
            "fs_raw": FS_RAW,
            "fs": FS,
            "n_channels": N_CHANNELS,
            "tmin": 0.0,
            "tmax": WINDOW_SECONDS,
            "window_samples": WINDOW_SAMPLES,
            "offline_only": True,
            "use_feedback": False,
        },
        "label_map": {
            "raw": {"1": "right", "2": "left"},
            "codes": {"left": 0, "right": 1},
        },
        "sessions": {str(s): sessions_data[int(s)] for s in sessions},
        "qc": {
            "status": "pass" if not issues else "fail",
            "issues": issues,
            "missing_sessions": missing,
            "channel_order_match": channel_match,
        },
    }


def build_batch_manifest(root: Path, subject_ids: Sequence[int],
                        sessions: Sequence[int] = SESSIONS) -> dict:
    """聚合开发组多名被试的清单与 QC 汇总。"""
    subjects = [build_subject_manifest(root, int(sid), sessions) for sid in subject_ids]
    failed = [s["subject"] for s in subjects if s["qc"]["status"] != "pass"]
    issue_counts: dict[str, int] = {}
    for s in subjects:
        for issue in s["qc"]["issues"]:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "dataset": "OpenBMI",
        "summary": {
            "n_subjects": len(subjects),
            "n_pass": len(subjects) - len(failed),
            "n_fail": len(failed),
            "failed_subjects": failed,
            "issue_counts": issue_counts,
        },
        "subjects": subjects,
    }


def save_manifest(manifest: dict, out_dir: Path) -> dict[str, Path]:
    """落盘清单：manifest.json、trials.csv、qc_summary.csv。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["manifest"] = manifest_path

    trials_path = out_dir / "trials.csv"
    with trials_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TRIAL_CSV_COLUMNS))
        writer.writeheader()
        for subject in manifest["subjects"]:
            for session in subject["sessions"].values():
                for trial in session["trials"]:
                    writer.writerow({k: trial[k] for k in TRIAL_CSV_COLUMNS})
    paths["trials"] = trials_path

    qc_path = out_dir / "qc_summary.csv"
    with qc_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["subject", "qc_status", "issues", "channel_order_match",
                         "n_trials_s1", "n_trials_s2"])
        for subject in manifest["subjects"]:
            s1 = subject["sessions"]["1"]
            s2 = subject["sessions"]["2"]
            writer.writerow([
                subject["subject"], subject["qc"]["status"],
                ";".join(subject["qc"]["issues"]),
                subject["qc"]["channel_order_match"],
                s1["n_trials"], s2["n_trials"],
            ])
    paths["qc_summary"] = qc_path
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="OpenBMI 离线 MAT 所在根目录，其下含 sess01 / sess02")
    parser.add_argument("--subjects", type=int, nargs="*", default=None,
                        help="被试编号；缺省取配置 dev_subjects")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("splits/manifest"))
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    if args.subjects is not None:
        subject_ids = enforce_holdout_isolation(args.subjects, args.config)
    else:
        dev, holdout = _split_lists(cfg)
        if not dev:
            raise SystemExit(
                "未提供被试编号：请用 --subjects 指定，或在配置 dev_subjects 中冻结开发名单；"
                "未冻结名单不得读取封存数据。"
            )
        subject_ids = enforce_holdout_isolation(dev, args.config)

    manifest = build_batch_manifest(args.root, subject_ids)
    save_manifest(manifest, args.out)
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))

    # QC 存在失败被试时返回非零退出码，便于 CI / 批处理感知异常。
    if manifest["summary"]["n_fail"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
