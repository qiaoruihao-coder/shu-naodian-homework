# -*- coding: utf-8 -*-
"""统一训练入口（命令行）。

数据格式由 A 决定，这里只约定一个最小容器，避免 B 另造加载器：

    data.npz : X (N,C,T) float32, y (N,) int, subject (N,), session (N,) 可选,
               trial_id (N,) 可选, fs 标量
    split.json : {"split_id": "...", "train_idx": [...], "val_idx": [...],
                  "test_idx": [...]}            # A 的划分文件
    cal.json   : {"split_id": "...", "budget_per_class": 10, "cal_idx": [...]}

三种子命令：

    # 源训练（A 执行）
    python -m src.training.train source \
        --data data.npz --split split.json \
        --config configs/models/eegnet_source.json --out runs/B/src_01

    # 候选适配（B 执行，复用 A 的源检查点）
    python -m src.training.train adapt \
        --data data.npz --source-checkpoint runs/B/src_01/best.pt \
        --candidate C2 --cal cal.json \
        --config configs/models/eegnet_candidates.json --out runs/B/c2_01

    # 推理并写 predictions.csv（列序固定 p_left / p_right）
    python -m src.training.train predict \
        --data data.npz --checkpoint runs/B/c2_01/best.pt \
        --split split.json --out runs/B/c2_01_pred

只写真实产出的文件：训练日志、history.json、检查点与元数据、预测 CSV。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.training.checkpoint import read_meta
from src.training.trainer import extract_features, predict_proba, train_candidate, train_source


def _load_npz(path: str, *, normalized=True) -> dict:
    with np.load(path, allow_pickle=False) as payload:
        data = {k: payload[k] for k in payload.files}
    if 'subject_id' in data:
        if 'subject' in data and not np.array_equal(data['subject'], data['subject_id']):
            raise ValueError('subject 与 subject_id 不一致')
        data['subject'] = data['subject_id']
    if str(data.get('dataset', '')).lower() == 'openbmi' or 'normalize' in data:
        flag = data.get('normalize')
        if flag is None or flag.shape != () or flag.dtype.kind != 'b' or flag.item() != normalized:
            raise ValueError(f'NPZ 必须提供 normalize={normalized}，请按对应分支重新导出')
    for key in ("X", "y", "fs"):
        if key not in data:
            raise KeyError(f"{path} 缺少必需字段 {key}")
    data["fs"] = float(data["fs"])
    if "subject" not in data and "subject_id" in data:
        # A 的交付用 subject_id（int64），训练与泄漏检查统一读 subject
        data["subject"] = data["subject_id"]
    return data


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_logger(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


def _resolve_normalize(data: dict, input_cfg: dict, log=None) -> bool | None:
    """核对 NPZ 自带的 normalize 字段与配置是否一致。

    A 的 data.npz 会声明这份片段是否已逐试次标准化。配置与数据不一致说明拿错了文件
    （例如把 EEGNet 的标准化片段喂给 FBCSP），直接报错而不是静默训练。
    """
    cfg_norm = input_cfg.get("normalize")
    npz_norm = data.get("normalize")
    if npz_norm is not None:
        npz_norm = bool(np.asarray(npz_norm).reshape(-1)[0])
        if cfg_norm is not None and bool(cfg_norm) != npz_norm:
            raise ValueError(
                f"数据声明 normalize={npz_norm}，但配置要求 normalize={bool(cfg_norm)}；"
                "请确认没有把 EEGNet（已标准化）与 FBCSP（未标准化）的片段混用"
            )
        if log:
            log(f"NPZ normalize={npz_norm}，与配置一致")
        return npz_norm
    if cfg_norm is None and log:
        log("NPZ 未声明 normalize，配置也未要求，跳过一致性核对")
    return cfg_norm


def _cmd_source(args) -> int:
    data = _load_npz(args.data)
    split = _load_json(args.split)
    cfg = _load_json(args.config)
    run_dir = Path(args.out)
    log = _make_logger(run_dir)
    log(f"源训练开始：data={args.data} split={args.split} config={args.config}")
    _resolve_normalize(data, cfg.get("input", {}), log)

    result = train_source(
        X=data["X"], y=data["y"],
        train_idx=np.asarray(split["train_idx"], dtype=np.int64),
        val_idx=np.asarray(split["val_idx"], dtype=np.int64),
        model_cfg=cfg["model"], train_cfg=cfg["train"], input_cfg=cfg.get("input", {}),
        subject=data.get("subject"),
        split_id=str(split.get("split_id", "unknown")),
        checkpoint_path=str(run_dir / "best.pt"),
        log=log,
    )
    _save_json(run_dir / "history.json", {"history": result["history"]})
    _save_json(run_dir / "config_used.json", cfg)
    log(f"源训练完成，权重摘要 {result['weight_digest']}")
    return 0


def _cmd_adapt(args) -> int:
    data = _load_npz(args.data)
    cal = _load_json(args.cal)
    cfg = _load_json(args.config)
    candidate = args.candidate.upper()
    cand_cfg = cfg.get("candidates", {}).get(candidate)
    if cand_cfg is None:
        raise KeyError(f"{args.config} 中没有候选 {candidate} 的配置")
    train_cfg = dict(cand_cfg.get("train", {}))

    run_dir = Path(args.out)
    log = _make_logger(run_dir)
    source_meta = read_meta(args.source_checkpoint)
    log(
        f"候选 {candidate} 适配：源检查点 {args.source_checkpoint} "
        f"(digest={source_meta.get('weight_digest')}, split_id={source_meta.get('split_id')})"
    )

    result = train_candidate(
        X=data["X"], y=data["y"],
        cal_idx=np.asarray(cal["cal_idx"], dtype=np.int64),
        checkpoint_path=args.source_checkpoint,
        candidate=candidate,
        train_cfg=train_cfg,
        out_checkpoint=str(run_dir / "best.pt"),
        split_id=str(cal.get("split_id")),
        log=log,
    )
    _save_json(run_dir / "history.json", {"history": result["history"]})
    _save_json(run_dir / "config_used.json", cfg)
    log(f"候选 {candidate} 完成，可训练参数 {len(result['trainable'])} 个")
    return 0


def _cmd_predict(args) -> int:
    from src.models import build_model
    from src.training.checkpoint import load_checkpoint

    data = _load_npz(args.data)
    meta = read_meta(args.checkpoint)
    spec = meta["input_spec"]
    model = build_model(
        {"name": meta["model_name"], "n_classes": spec["n_classes"],
         "params": meta.get("model_params", {})},
        n_channels=int(spec["n_channels"]), n_samples=int(spec["n_samples"]),
    )
    load_checkpoint(args.checkpoint, model)
    model.eval()

    n = len(data["y"])
    if args.split:
        split = _load_json(args.split)
        idx = np.asarray(split.get("test_idx", np.arange(n)), dtype=np.int64)
        split_id = str(split.get("split_id", "unknown"))
    else:
        idx = np.arange(n)
        split_id = str(meta.get("split_id", "unknown"))

    proba = predict_proba(
        model, data["X"][idx],
        expected_normalize=meta.get("input_spec", {}).get("normalize"),
    )
    run_id = Path(args.out).name
    out_dir = Path(args.out)
    path = _write_predictions(out_dir, run_id, proba, idx, data, args.dataset)
    _save_json(
        out_dir / "predict_meta.json",
        {"split_id": split_id, "checkpoint": str(args.checkpoint),
         "weight_digest": meta.get("weight_digest"), "candidate": meta.get("candidate"),
         "n_trials": int(len(idx))},
    )
    print(f"已写出 {path}（{len(idx)} 条）", flush=True)

    if args.features:
        feats = extract_features(model, data["X"][idx])
        np.save(out_dir / "features.npy", feats)
        print(f"已写出特征 {(out_dir / 'features.npy')} 形状 {feats.shape}", flush=True)
    return 0


def _write_predictions(
    out_dir: Path, run_id: str, proba: np.ndarray, idx: np.ndarray,
    data: dict, dataset: str,
) -> Path:
    """按 CONTRACTS 规定的列序写 predictions.csv（p_left / p_right 对应 0/1）。"""
    n = len(data["y"])
    y_true = np.asarray(data["y"])[idx]
    subject = data.get("subject", np.array(["unknown"] * n))[idx]
    session = data.get("session", np.array(["unknown"] * n))[idx]
    trial_id = data.get("trial_id", np.arange(n))[idx]
    dataset = str(data.get("dataset", dataset))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["run_id", "dataset", "subject", "session", "trial_id",
             "y_true", "p_left", "p_right", "y_pred"]
        )
        for i in range(len(idx)):
            writer.writerow([
                run_id, dataset, subject[i], session[i], trial_id[i],
                int(y_true[i]), f"{proba[i, 0]:.6f}", f"{proba[i, 1]:.6f}",
                int(np.argmax(proba[i])),
            ])
    return path


def _cmd_fbcsp(args) -> int:
    """传统基线：在 --train-key 指定的下标上拟合，在 test_idx 上预测。"""
    from src.training.baseline import train_fbcsp

    data = _load_npz(args.data, normalized=False)
    split = _load_json(args.split)
    cfg = _load_json(args.config)
    run_dir = Path(args.out)
    log = _make_logger(run_dir)
    run_id = run_dir.name
    log(f"FBCSP 基线开始：data={args.data} split={args.split} config={args.config}")
    _resolve_normalize(data, cfg.get("input", {}), log)

    if args.train_key not in split:
        raise KeyError(f"{args.split} 中没有 {args.train_key}，可用键：{sorted(split)}")
    result = train_fbcsp(
        data_normalized=data.get("normalize"),
        X=data["X"], y=data["y"],
        train_idx=np.asarray(split[args.train_key], dtype=np.int64),
        cfg=cfg,
        split_id=str(split.get("split_id", "unknown")),
        subject=data.get("subject"),
        artifact_path=str(run_dir / "fbcsp.pkl"),
        log=log,
    )
    _save_json(run_dir / "config_used.json", cfg)
    log(
        f"FBCSP 拟合完成：训练试次 {result['meta']['n_train_trials']}，"
        f"特征 {result['meta']['n_features']} 维，摘要 {result['artifact_digest']}"
    )

    idx = np.asarray(split.get("test_idx", np.arange(len(data["y"]))), dtype=np.int64)
    proba = result["model"].predict_proba(data["X"][idx])
    path = _write_predictions(run_dir / "pred", run_id, proba, idx, data, args.dataset)
    _save_json(
        run_dir / "pred" / "predict_meta.json",
        {"split_id": result["meta"]["split_id"], "baseline": "fbcsp_lda",
         "artifact_digest": result["artifact_digest"], "n_trials": int(len(idx))},
    )
    print(f"已写出 {path}（{len(idx)} 条）", flush=True)

    if args.features:
        feats = result["model"].transform(data["X"][idx])
        np.save(run_dir / "pred" / "features.npy", feats)
        print(f"已写出特征 {(run_dir / 'pred' / 'features.npy')} 形状 {feats.shape}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EEGNet 源训练 / 候选适配 / FBCSP 基线 / 预测统一入口")
    sub = parser.add_subparsers(dest="stage", required=True)

    p_src = sub.add_parser("source", help="跨被试源训练")
    p_src.add_argument("--data", required=True)
    p_src.add_argument("--split", required=True)
    p_src.add_argument("--config", required=True)
    p_src.add_argument("--out", required=True)
    p_src.set_defaults(func=_cmd_source)

    p_adapt = sub.add_parser("adapt", help="C1–C3 候选适配（复用源检查点）")
    p_adapt.add_argument("--data", required=True)
    p_adapt.add_argument("--source-checkpoint", required=True)
    p_adapt.add_argument("--candidate", required=True, choices=["C0", "C1", "C2", "C3"])
    p_adapt.add_argument("--cal", required=True)
    p_adapt.add_argument("--config", required=True)
    p_adapt.add_argument("--out", required=True)
    p_adapt.set_defaults(func=_cmd_adapt)

    p_pred = sub.add_parser("predict", help="写 predictions.csv")
    p_pred.add_argument("--data", required=True)
    p_pred.add_argument("--checkpoint", required=True)
    p_pred.add_argument("--split", default=None)
    p_pred.add_argument("--out", required=True)
    p_pred.add_argument("--dataset", default="unknown")
    p_pred.add_argument("--features", action="store_true", help="同时导出分类头前特征")
    p_pred.set_defaults(func=_cmd_predict)

    p_fb = sub.add_parser("fbcsp", help="传统基线 FBCSP + LDA（在给定下标上拟合，在 test_idx 上预测）")
    p_fb.add_argument("--data", required=True)
    p_fb.add_argument("--split", required=True)
    p_fb.add_argument("--config", required=True)
    p_fb.add_argument("--out", required=True)
    p_fb.add_argument("--train-key", default="train_idx",
                      help="用 split 里的哪个下标训练：train_idx（跨被试）或 cal_idx（首日预算）")
    p_fb.add_argument("--dataset", default="unknown")
    p_fb.add_argument("--features", action="store_true", help="同时导出 FBCSP 特征")
    p_fb.set_defaults(func=_cmd_fbcsp)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
