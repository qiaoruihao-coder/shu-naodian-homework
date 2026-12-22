# -*- coding: utf-8 -*-
"""被试级汇总与配对统计（D 的评估统计接口）。

流程按方案要求：先在同一被试内部对多个种子取平均（各指标分别平均，缺失不填 0），
再按被试做配对差、95% 配对重采样区间、Wilcoxon 符号秩检验和 Holm 校正，并报告
相对 C0 的适配退化比例与事后选择遗憾。所有输入为 synthetic 可测试的普通行字典。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

DEFAULT_GROUP_KEYS = (
    "dataset", "backbone", "split_id", "budget_per_class", "selection_rule",
    "subject",
)
DEFAULT_METRICS = ("bacc", "kappa", "auc")
DEFAULT_SEED_KEYS = ("pretrain_seed", "sample_seed", "finetune_seed")


def _metric_value(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("指标不能是布尔值")
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in {"nan", "none", "null"}:
            return None
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"指标不是数值：{value!r}") from exc
    elif isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        raise ValueError(f"指标不是数值：{value!r}")
    return number if math.isfinite(number) else None


def aggregate_seeds(rows, *, group_keys=DEFAULT_GROUP_KEYS,
                    metrics=DEFAULT_METRICS, seed_keys=DEFAULT_SEED_KEYS) -> list[dict]:
    """在每个（上下文、被试）组内对种子结果取平均。

    输入行需含 ``group_keys``、``seed_keys`` 与各指标字段；指标为空/NaN 记为缺失，
    输出 ``<metric>``（无有效值时为 None）、``<metric>_n``、``<metric>_missing``
    和 ``n_seeds``。同一组内重复种子组合会报错，避免静默重复计入。
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("results 行不能为空")
    group_keys = tuple(group_keys)
    metrics = tuple(metrics)
    seed_keys = tuple(seed_keys)
    groups: dict[tuple, dict] = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"results[{i}] 必须是字典")
        missing = [k for k in (*group_keys, *seed_keys, *metrics) if k not in row]
        if missing:
            raise ValueError(f"results[{i}] 缺少字段：{missing}")
        context = tuple(row[k] for k in group_keys)
        seed = tuple(str(row[k]) if row[k] is not None else "" for k in seed_keys)
        if not seed or any(not val.strip() for val in seed):
            raise ValueError("种子组合不完整")
        entry = groups.setdefault(context, {"rows": [], "seeds": set()})
        if seed in entry["seeds"]:
            raise ValueError(f"同一组内种子重复：context={context}, seed={seed}")
        entry["seeds"].add(seed)
        entry["rows"].append(row)

    out = []
    for context, entry in groups.items():
        item = {key: value for key, value in zip(group_keys, context)}
        item["n_seeds"] = len(entry["rows"])
        for metric in metrics:
            values = [_metric_value(row[metric]) for row in entry["rows"]]
            valid = [v for v in values if v is not None]
            used = sorted(tuple(str(row[k]) for k in seed_keys)
                          for row, val in zip(entry['rows'], values) if val is not None)
            item[f'{metric}_seed_ids'] = json.dumps(used)
            item[metric] = float(np.mean(valid)) if valid else None
            item[f"{metric}_n"] = len(valid)
            item[f"{metric}_missing"] = len(values) - len(valid)
        out.append(item)
    return out


def missingness_report(rows, *,
                       group_keys=("dataset", "backbone", "split_id",
                                   "budget_per_class", "selection_rule", "status"),
                       metrics=DEFAULT_METRICS) -> list[dict]:
    """按上下文与运行状态汇总缺失指标数（空值不当作 0，也不静默丢弃行）。"""
    if not isinstance(rows, list) or not rows:
        raise ValueError("results 行不能为空")
    group_keys = tuple(group_keys)
    metrics = tuple(metrics)
    groups: dict[tuple, list[dict]] = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"results[{i}] 必须是字典")
        missing = [k for k in (*group_keys, *metrics) if k not in row]
        if missing:
            raise ValueError(f"results[{i}] 缺少字段：{missing}")
        context = tuple(row[k] for k in group_keys)
        groups.setdefault(context, []).append(row)
    out = []
    for context, entries in groups.items():
        item = {key: value for key, value in zip(group_keys, context)}
        item["n_rows"] = len(entries)
        for metric in metrics:
            values = [_metric_value(row[metric]) for row in entries]
            valid = sum(value is not None for value in values)
            item[f"{metric}_n"] = valid
            item[f"{metric}_missing"] = len(values) - valid
        out.append(item)
    return out


def paired_bootstrap_ci(diffs, *, n_resamples: int = 5000, seed: int = 0,
                        confidence: float = 0.95) -> tuple[float, float]:
    """对配对差的均值做百分位置信区间（有放回按被试重采样）。"""
    values = np.asarray(diffs, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("配对差必须是非空有限一维数组")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples 必须是正整数")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed 必须是非负整数")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence 必须在 (0, 1) 内")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def wilcoxon_signed_rank(diffs) -> dict:
    """双侧 Wilcoxon 符号秩检验；全零差返回 statistic=0、p=1。"""
    values = np.asarray(diffs, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("配对差必须是非空有限一维数组")
    nonzero = values[np.abs(values) > 1e-15]
    if len(nonzero) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}
    if len(nonzero) == 1:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 1}
    result = wilcoxon(nonzero, alternative="two-sided")
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n_nonzero": int(len(nonzero)),
    }


def holm_adjust(p_values) -> list:
    """Holm 逐步校正，保留输入顺序；None 原样保留。"""
    values = list(p_values)
    indexed = []
    for index, value in enumerate(values):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError("p 值必须是数值或 None")
        p = float(value)
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"p 值越界：{value!r}")
        indexed.append((p, index))
    m = len(indexed)
    adjusted = [None] * len(values)
    running = 0.0
    for rank, (p, index) in enumerate(sorted(indexed), start=1):
        candidate = min(1.0, (m - rank + 1) * p)
        running = max(running, candidate)
        adjusted[index] = float(running)
    return adjusted


def degradation_ratio(method_scores, baseline_scores, *, tolerance: float = 0.0) -> float:
    """相对基线下降的被试比例（严格低于 baseline - tolerance）。"""
    method = np.asarray(method_scores, dtype=float)
    baseline = np.asarray(baseline_scores, dtype=float)
    if (method.ndim != 1 or baseline.ndim != 1 or len(method) == 0
            or method.shape != baseline.shape
            or not np.isfinite(method).all() or not np.isfinite(baseline).all()):
        raise ValueError("method_scores 与 baseline_scores 必须等长、非空且有限")
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance 必须是非负有限数")
    return float((method < baseline - tolerance).mean())


def selection_regret(chosen_scores, posthoc_best_scores) -> dict:
    """事后最佳候选分数减实际选中分数（只作诊断，不进入选择流程）。"""
    chosen = np.asarray(chosen_scores, dtype=float)
    best = np.asarray(posthoc_best_scores, dtype=float)
    if (chosen.ndim != 1 or best.ndim != 1 or len(chosen) == 0
            or chosen.shape != best.shape
            or not np.isfinite(chosen).all() or not np.isfinite(best).all()):
        raise ValueError("chosen_scores 与 posthoc_best_scores 必须等长、非空且有限")
    regrets = best - chosen
    if np.any(regrets < -1e-12):
        raise ValueError("事后最佳分数不能低于实际选中分数（请检查是否选错候选）")
    regrets = np.maximum(regrets, 0.0)
    return {"mean": float(regrets.mean()), "per_subject": [float(x) for x in regrets]}


def paired_comparison_table(per_subject_rows, comparisons, *, metric: str = "bacc",
                            group_keys=("dataset", "backbone", "split_id", "budget_per_class"),
                            n_resamples: int = 5000, seed: int = 0,
                            confidence: float = 0.95, tolerance: float = 0.0) -> list[dict]:
    """对 ``aggregate_seeds`` 的输出做多个方法的被试级配对比较并作 Holm 校正。

    ``comparisons`` 为 ``[(method, baseline), ...]``；差值定义为
    ``method - baseline``。缺少一侧分数的被试不参与该配对，但在 ``n_missing_pairs``
    中计数。所有返回比较的 Wilcoxon p 值作为一个确认性家族做 Holm 校正。
    """
    if not isinstance(per_subject_rows, list) or not per_subject_rows:
        raise ValueError("per_subject_rows 不能为空")
    pairs = []
    for comparison in comparisons:
        if not isinstance(comparison, (tuple, list)) or len(comparison) != 2:
            raise ValueError("比较必须是 (method, baseline) 二元组")
        method, baseline = comparison
        if not isinstance(method, str) or not isinstance(baseline, str) or not method or not baseline:
            raise ValueError("比较方法名必须是非空字符串")
        pairs.append((method, baseline))
    if not pairs:
        raise ValueError("至少需要一个配对比较")
    group_keys = tuple(group_keys)

    seed_sets = {}
    grouped: dict[tuple, dict[str, dict]] = {}
    for i, row in enumerate(per_subject_rows):
        if not isinstance(row, dict):
            raise ValueError(f"per_subject_rows[{i}] 必须是字典")
        required = ("subject", "selection_rule", metric, *group_keys)
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"per_subject_rows[{i}] 缺少字段：{missing}")
        context = tuple(row[k] for k in group_keys)
        subject = str(row["subject"])
        method = str(row["selection_rule"])
        bucket = grouped.setdefault(context, {}).setdefault(method, {})
        if subject in bucket:
            raise ValueError(f"同一上下文/方法/被试出现重复行：{context}, {method}, {subject}")
        bucket[subject] = _metric_value(row[metric])
        seed_sets[context, method, subject] = row.get(f'{metric}_seed_ids')

    out = []
    for context, methods in grouped.items():
        base_context = {key: value for key, value in zip(group_keys, context)}
        for method, baseline in pairs:
            method_map = methods.get(method, {})
            baseline_map = methods.get(baseline, {})
            for subject in method_map.keys() & baseline_map.keys():
                if method_map[subject] is None or baseline_map[subject] is None:
                    continue
                left = seed_sets[context, method, subject]
                right = seed_sets[context, baseline, subject]
                if not left or left != right:
                    raise ValueError(f'有效种子组合缺失或不同: {context}, {subject}, {method}, {baseline}')
            all_subjects = sorted(set(method_map) | set(baseline_map))
            common = [
                s for s in all_subjects
                if s in method_map and s in baseline_map
                and method_map[s] is not None and baseline_map[s] is not None
            ]
            row = {
                **base_context,
                "method": method,
                "baseline": baseline,
                "metric": metric,
                "n_subjects": len(common),
                "n_missing_pairs": len(all_subjects) - len(common),
                "mean_method": None,
                "mean_baseline": None,
                "mean_diff": None,
                "ci_low": None,
                "ci_high": None,
                "wilcoxon_statistic": None,
                "wilcoxon_p": None,
                "wilcoxon_n_nonzero": None,
                "degradation_ratio": None,
            }
            if common:
                method_values = np.asarray([method_map[s] for s in common], dtype=float)
                baseline_values = np.asarray([baseline_map[s] for s in common], dtype=float)
                diffs = method_values - baseline_values
                low, high = paired_bootstrap_ci(
                    diffs, n_resamples=n_resamples, seed=seed, confidence=confidence,
                )
                test = wilcoxon_signed_rank(diffs)
                row.update({
                    "mean_method": float(method_values.mean()),
                    "mean_baseline": float(baseline_values.mean()),
                    "mean_diff": float(diffs.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "wilcoxon_statistic": test["statistic"],
                    "wilcoxon_p": test["p_value"],
                    "wilcoxon_n_nonzero": test["n_nonzero"],
                    "degradation_ratio": degradation_ratio(
                        method_values, baseline_values, tolerance=tolerance,
                    ),
                })
            out.append(row)
    adjusted = holm_adjust([row["wilcoxon_p"] for row in out])
    for row, q in zip(out, adjusted):
        row["wilcoxon_p_holm"] = q
    return out


def write_summary_csv(path: str | Path, rows, *, fieldnames=None) -> Path:
    """把汇总表写成 CSV（独占创建，None 写为空字符串，不覆盖已有文件）。"""
    if not isinstance(rows, list) or not rows:
        raise ValueError("汇总表不能为空")
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ("" if row.get(key) is None else row.get(key))
                for key in fieldnames
            })
    return path


__all__ = [
    "aggregate_seeds", "degradation_ratio", "holm_adjust", "missingness_report",
    "paired_bootstrap_ci", "paired_comparison_table", "selection_regret",
    "wilcoxon_signed_rank", "write_summary_csv",
]
