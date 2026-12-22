# -*- coding: utf-8 -*-
"""E3 监督切换与 E4 设计消融运行器（复用 C 的 ``selection.batch.run_fold``）。

运行器只做三件事：读取 ``configs/ablation/*.json``、按配置调用 C 的
``run_fold`` 写出 ``selection_log.csv``、为 ``shuffle`` 记录实际置换索引。
不复制或改写 C 的选择器算法，不读取任何后续日标签用于选择。

配置中的超参数是结构性的初始值，需在开发组数据上确认后冻结；本模块不包含
真实实验结果。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.selection.batch import run_fold

ALLOWED_PARAMS = {
    "alpha", "repeats", "drop", "supervision", "penalty", "threshold", "seed",
}
ALLOWED_SUPERVISION = {"cross_day", "same_day", "shuffle"}
ALLOWED_DROP = {None, "score", "disagreement", "separation", "drift"}


def _validate_params(params, where="config") -> dict:
    if not isinstance(params, dict):
        raise ValueError(f"{where} 必须是字典")
    unknown = sorted(set(params) - ALLOWED_PARAMS)
    if unknown:
        raise ValueError(f"{where} 含未知参数：{unknown}")
    out = dict(params)
    if "supervision" in out and out["supervision"] not in ALLOWED_SUPERVISION:
        raise ValueError(f"{where}.supervision 非法：{out['supervision']!r}")
    if "drop" in out and out["drop"] not in ALLOWED_DROP:
        raise ValueError(f"{where}.drop 非法：{out['drop']!r}")
    if "alpha" in out:
        value = out["alpha"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{where}.alpha 必须是正有限数")
        out["alpha"] = float(value)
    if "repeats" in out:
        value = out["repeats"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(f"{where}.repeats 必须是 >=2 的整数")
    if "penalty" in out:
        value = out["penalty"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{where}.penalty 必须是非负有限数")
        out["penalty"] = float(value)
    if "threshold" in out:
        value = out["threshold"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{where}.threshold 必须是非负有限数")
        out["threshold"] = float(value)
    if "seed" in out:
        value = out["seed"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{where}.seed 必须是非负整数")
    return out


def validate_experiment_config(data) -> dict:
    """校验并规范化配置字典：``defaults`` 与 ``experiments``。"""
    if not isinstance(data, dict):
        raise ValueError("实验配置必须是 JSON 对象")
    unknown = sorted(set(data) - {"_note", "defaults", "experiments"})
    if unknown:
        raise ValueError(f"实验配置含未知顶层字段：{unknown}")
    defaults = _validate_params(data.get("defaults", {}), "defaults")
    experiments = data.get("experiments")
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError("实验配置必须包含非空 experiments 字典")
    normalized = {}
    for name, params in experiments.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("实验名称必须是非空字符串")
        normalized[name] = _validate_params(params, f"experiments[{name}]")
    return {"defaults": defaults, "experiments": normalized}


def load_experiment_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return validate_experiment_config(json.load(fh))


def shuffle_permutation(n_history: int, seed: int) -> list[int]:
    """返回与 C ``fit`` 中 ``np.random.default_rng(seed).permutation(y)`` 相同的索引。"""
    if isinstance(n_history, bool) or not isinstance(n_history, int) or n_history < 1:
        raise ValueError("n_history 必须是正整数")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed 必须是非负整数")
    return [int(i) for i in np.random.default_rng(seed).permutation(n_history)]


def _write_json_exclusive(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def run_c_ablation(history, targets, records, *, held_out, config, output_dir,
                   run_id, seed=0, alpha=1.0, repeats=32, penalty=1.0,
                   threshold=0.0) -> list[dict]:
    """按配置逐个实验调用 C 的 ``run_fold``，返回每个实验的产物清单。

    ``config`` 可为配置 JSON 路径或已加载的字典。``shuffle`` 实验会额外写出
    ``permutation.json``，记录历史被试排序后的实际置换索引与置换后对应被试。
    """
    cfg = load_experiment_config(config) if isinstance(config, (str, Path)) else \
        validate_experiment_config(config)
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id 不能为空")
    history = list(history)
    targets = list(targets)
    base = _validate_params({
        "alpha": alpha, "repeats": repeats, "penalty": penalty,
        "threshold": threshold, "supervision": "cross_day", "drop": None,
        "seed": seed,
    }, "base")
    root = Path(output_dir)
    plans = {}
    for name, overrides in cfg["experiments"].items():
        params = dict(base)
        params.update(cfg["defaults"])
        params.update(overrides)
        params = _validate_params(params, f"experiments[{name}]")
        # seed 等必需参数在 base 已提供；supervision/drop 明确写入 params
        run_dir = root / name
        log_path = run_dir / "selection_log.csv"
        if (log_path.exists() or (run_dir / "permutation.json").exists()
                or (run_dir / "run_meta.json").exists()):
            raise FileExistsError(f"实验产物已存在：{run_dir}")
        plans[name] = (params, log_path)
    if not plans:
        raise ValueError("没有可运行的实验")
    needs_v2 = any(
        params.get("drop") in ("separation", "drift")
        for params, _ in plans.values()
    )
    if needs_v2:
        for row in [*history, *targets]:
            if getattr(row, "separation", None) is None or getattr(row, "drift", None) is None:
                raise ValueError("drop=separation/drift 需要同时提供 separation 与 drift 的 v2 Calibration")

    history_sorted = sorted(history, key=lambda row: row.subject)
    history_subjects = [row.subject for row in history_sorted]
    results = []
    for name, (params, log_path) in plans.items():
        exp_run_id = f"{run_id}:{name}"
        logs = run_fold(
            history, targets, records, held_out=held_out, run_id=exp_run_id,
            output=log_path,
            alpha=params["alpha"], seed=params["seed"], repeats=params["repeats"],
            drop=params.get("drop"), supervision=params.get("supervision", "cross_day"),
            penalty=params["penalty"], threshold=params["threshold"],
        )
        permutation_path = None
        if params.get("supervision") == "shuffle":
            perm = shuffle_permutation(len(history_subjects), params["seed"])
            permutation_path = log_path.parent / "permutation.json"
            _write_json_exclusive(permutation_path, {
                "experiment": name,
                "run_id": exp_run_id,
                "supervision": "shuffle",
                "seed": params["seed"],
                "history_subjects": history_subjects,
                "permutation": perm,
                "permuted_subjects": [history_subjects[i] for i in perm],
                "meaning": "permuted_scores[i] = original_scores[permutation[i]]",
            })
        meta_path = log_path.parent / "run_meta.json"
        _write_json_exclusive(meta_path, {
            "experiment": name,
            "run_id": exp_run_id,
            "params": params,
            "n_history": len(history),
            "n_targets": len(targets),
            "n_records": len(records),
            "n_log_rows": len(logs),
            "selection_log": str(log_path),
            "permutation_file": str(permutation_path) if permutation_path else None,
        })
        results.append({
            "experiment": name,
            "run_id": exp_run_id,
            "params": params,
            "selection_log": str(log_path),
            "permutation": str(permutation_path) if permutation_path else None,
            "meta": str(meta_path),
        })
    return results


__all__ = [
    "ALLOWED_DROP", "ALLOWED_PARAMS", "ALLOWED_SUPERVISION",
    "load_experiment_config", "run_c_ablation", "shuffle_permutation",
    "validate_experiment_config",
]
