# -*- coding: utf-8 -*-
"""开发组结果校验器（只读检查，不修改任何产物）。

校验五组约束（见 docs/CONTRACTS.md、docs/OPENBMI.md、docs/tasks/D.md）：
1. 试次键：predictions.csv 的键唯一、概率合法、y_pred 与概率列序一致；
2. 嵌套预算：首日每类 5/10/20/50 个试次逐级包含、左右各半、来自首日；
3. 被试隔离：外层留出被试不进历史行/选择器训练/源训练，封存名单不出现；
4. 权重来源：同主干同折同种子的 C0–C3 共用同一源权重摘要，C0 未被更新；
5. 选择日志：复用 C 的 selection_log.csv，核对公式与选择规则，禁止第二日/事后分数列。

所有检查只读内存中的行/字典，返回 Report；本模块不依赖 torch，可独立运行。
CLI 入口：python -m src.evaluation.validate <manifest.json>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

BUDGETS = (5, 10, 20, 50)
CANDIDATES = ("C0", "C1", "C2", "C3")
PREDICTION_COLUMNS = (
    "run_id", "dataset", "subject", "session", "trial_id",
    "y_true", "p_left", "p_right", "y_pred",
)
SELECTION_COLUMNS = (
    "run_id", "subject", "split_id", "checkpoint_id", "budget_per_class", "candidate",
    "penalty", "threshold", "feature_version",
    "gain_C0", "gain_C1", "gain_C2", "gain_C3",
    "sd_C0", "sd_C1", "sd_C2", "sd_C3",
    "score_C0", "score_C1", "score_C2", "score_C3",
)
RECORD_COLUMNS = (
    "subject", "split_id", "checkpoint_id", "budget_per_class", "candidate", "bacc",
)
FORBIDDEN_SELECTION_TOKENS = ("bacc", "day2", "day_2", "oracle", "posthoc", "post_hoc", "y_true", "y_pred")
FEATURE_DROP = {
    "v1": {"", "score", "disagreement"},
    "v2": {"", "score", "disagreement", "separation", "drift"},
}
SUPERVISIONS = {"cross_day", "same_day", "shuffle"}
PROB_SUM_TOL = 1e-5


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    where: str = ""

    def as_dict(self) -> dict:
        return {"code": self.code, "where": self.where, "message": self.message}


class Report:
    """收集检查问题；ok 表示没有任何问题。"""

    def __init__(self):
        self.issues: list[Issue] = []

    def add(self, code: str, message: str, where: str = "") -> None:
        self.issues.append(Issue(code, message, where))

    def merge(self, other: "Report") -> "Report":
        self.issues.extend(other.issues)
        return self

    @property
    def ok(self) -> bool:
        return not self.issues

    def codes(self) -> set[str]:
        return {issue.code for issue in self.issues}

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "issue_count": len(self.issues),
            "issues": [issue.as_dict() for issue in self.issues],
        }


# ---------------------------------------------------------------- 基础解析

def _nonempty(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _label(value):
    """只接受整数 0/1（或字符串 '0'/'1'）；其余返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text in ("0", "1"):
            return int(text)
        return None
    if isinstance(value, int):
        return value if value in (0, 1) else None
    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    return None


def _trial(value) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return _nonempty(value)


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, str) and value.strip() == "":
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _unique_strings(values):
    return isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values) \
        and len(set(values)) == len(values)


# ---------------------------------------------------------------- 1. 试次键

def check_predictions(rows) -> Report:
    """核对逐试次预测文件（predictions.csv 的行列表）。"""
    report = Report()
    if rows is None:
        report.add("missing.predictions", "未提供逐试次预测")
        return report
    if not rows:
        report.add("predictions.empty", "逐试次预测为空")
        return report
    present = set().union(*(set(row.keys()) for row in rows))
    missing = [col for col in PREDICTION_COLUMNS if col not in present]
    if missing:
        report.add("missing.predictions_column", f"predictions 缺少列：{missing}", "predictions")
        return report

    run_ids = set()
    seen: dict[tuple, int] = {}
    for i, row in enumerate(rows):
        where = f"predictions[{i}]"
        run_id = _nonempty(row.get("run_id"))
        if not run_id:
            report.add("predictions.run_id", "run_id 为空", where)
        run_ids.add(run_id)
        dataset = _nonempty(row.get("dataset"))
        subject = _nonempty(row.get("subject"))
        session = _nonempty(row.get("session"))
        trial = _trial(row.get("trial_id"))
        if not dataset:
            report.add("predictions.dataset", "dataset 为空", where)
        if not subject or subject.lower() == "unknown":
            report.add("predictions.subject", f"subject 缺失或为 unknown：{subject!r}", where)
        if not session or session.lower() == "unknown":
            report.add("predictions.session", f"session 缺失或为 unknown：{session!r}", where)
        if not trial:
            report.add("predictions.trial_id", "trial_id 为空", where)

        key = (dataset, subject, session, trial)
        if key in seen:
            report.add("predictions.duplicate_key",
                       f"试次键 {key} 与第 {seen[key]} 行重复", where)
        else:
            seen[key] = i

        y_true = _label(row.get("y_true"))
        y_pred = _label(row.get("y_pred"))
        if y_true is None:
            report.add("predictions.y_true", f"y_true 非法：{row.get('y_true')!r}", where)
        if y_pred is None:
            report.add("predictions.y_pred", f"y_pred 非法：{row.get('y_pred')!r}", where)
        p_left = _number(row.get("p_left"))
        p_right = _number(row.get("p_right"))
        if p_left is None or p_right is None:
            report.add("predictions.probability", "概率不是有限数值", where)
            continue
        if not (0.0 <= p_left <= 1.0 and 0.0 <= p_right <= 1.0):
            report.add("predictions.probability_range",
                       f"概率越界：p_left={p_left}, p_right={p_right}", where)
        if abs(p_left + p_right - 1.0) > PROB_SUM_TOL:
            report.add("predictions.probability_sum",
                       f"p_left + p_right = {p_left + p_right:.6f}，不接近 1", where)
        if y_pred is not None:
            # 与 np.argmax([p_left, p_right]) 一致：并列时取 0
            expected = 1 if p_right > p_left else 0
            if y_pred != expected:
                report.add("predictions.y_pred_mismatch",
                           f"y_pred={y_pred} 与概率 (p_left={p_left}, p_right={p_right}) "
                           f"不一致，期望 {expected}", where)
    if len(run_ids - {""}) > 1:
        report.add("predictions.multiple_run_ids",
                   f"同一预测文件包含多个 run_id：{sorted(run_ids - {''})}", "predictions")
    return report


# ---------------------------------------------------------------- 2. 嵌套预算

def _budget_entry(budget_map, budget):
    for key in (str(budget), budget):
        if key in budget_map:
            return budget_map[key]
    return None


def check_budgets(table, *, day1_session=None, dev_subjects=None, excluded_subjects=(),
                  allowed_trial_keys=None, budgets=BUDGETS) -> Report:
    """核对首日校准预算表。

    table 结构：
        {
          "split_id": "...",                # 可选
          "day1_session": "sess01",         # 可选，被试级可覆盖
          "subjects": {
            "<subject>": {
              "session": "sess01",
              "budgets": {"5": {"trial_ids": [...], "y": [...]}, ...}
            }
          }
        }
    """
    report = Report()
    if table is None:
        report.add("missing.budget_table", "未提供预算表")
        return report
    subjects = table.get("subjects") if isinstance(table, dict) else None
    if not isinstance(subjects, dict) or not subjects:
        report.add("budgets.structure", "预算表缺少非空的 subjects 字典", "budgets")
        return report
    excluded = {str(s) for s in excluded_subjects}
    dev = {str(s) for s in dev_subjects} if dev_subjects is not None else None

    for subject, entry in subjects.items():
        where = f"budgets[{subject}]"
        if not isinstance(subject, str) or not subject.strip():
            report.add("budgets.subject", f"被试标识非法：{subject!r}", where)
            continue
        if excluded and subject in excluded:
            report.add("budgets.excluded_subject",
                       f"被试 {subject} 属于留出/封存名单，不得出现在校准预算表", where)
        if dev is not None and subject not in dev:
            report.add("budgets.unknown_subject", f"被试 {subject} 不在开发组名单", where)
        if not isinstance(entry, dict):
            report.add("budgets.structure", "被试条目必须是字典", where)
            continue
        session = _nonempty(entry.get("session", table.get("day1_session")))
        if not session or session.lower() == "unknown":
            report.add("budgets.session", "缺少首日 session 标识", where)
        elif day1_session is not None and session != day1_session:
            report.add("budgets.session",
                       f"预算表 session={session!r} 不是协议首日 {day1_session!r}", where)

        budget_map = entry.get("budgets")
        if not isinstance(budget_map, dict):
            report.add("budgets.structure", "缺少 budgets 字典", where)
            continue

        parsed: dict[int, dict[str, int]] = {}
        for budget in budgets:
            item = _budget_entry(budget_map, budget)
            bwhere = f"{where}.budget={budget}"
            if not isinstance(item, dict):
                report.add("missing.budget", f"缺少每类预算 {budget} 的条目", bwhere)
                continue
            trial_ids = item.get("trial_ids")
            labels = item.get("y")
            if not isinstance(trial_ids, list) or not isinstance(labels, list):
                report.add("budgets.structure", "trial_ids 与 y 必须是列表", bwhere)
                continue
            if len(trial_ids) != 2 * budget:
                report.add("budgets.size",
                           f"每类 {budget} 应共 {2 * budget} 个试次，实际 {len(trial_ids)}", bwhere)
            if len(labels) != len(trial_ids):
                report.add("budgets.length_mismatch",
                           f"trial_ids({len(trial_ids)}) 与 y({len(labels)}) 长度不一致", bwhere)
                continue
            mapping: dict[str, int] = {}
            counts = {0: 0, 1: 0}
            for tid_raw, y_raw in zip(trial_ids, labels):
                tid = _trial(tid_raw)
                y = _label(y_raw)
                if not tid:
                    report.add("budgets.trial_id", "trial_id 为空", bwhere)
                    continue
                if y is None:
                    report.add("budgets.label", f"标签非法：{y_raw!r}", bwhere)
                    continue
                if tid in mapping:
                    report.add("budgets.duplicate_trial",
                               f"预算内 trial_id 重复：{tid}", bwhere)
                    continue
                mapping[tid] = y
                counts[y] += 1
                if allowed_trial_keys is not None and (subject, tid) not in allowed_trial_keys:
                    report.add("budgets.trial_not_day1",
                               f"trial_id={tid} 不在首日允许试次集合中", bwhere)
            if counts[0] != budget or counts[1] != budget:
                report.add("budgets.class_balance",
                           f"每类预算 {budget}：左(0)={counts[0]}，右(1)={counts[1]}", bwhere)
            parsed[budget] = mapping

        ordered = [b for b in sorted(budgets) if b in parsed]
        for low, high in zip(ordered, ordered[1:]):
            missing_ids = sorted(set(parsed[low]) - set(parsed[high]))
            if missing_ids:
                report.add("budgets.not_nested",
                           f"每类预算 {low} 不是预算 {high} 的子集，缺少 {missing_ids[:5]}",
                           where)
        # 同一 trial_id 在不同预算中标签必须一致
        common: dict[str, int] = {}
        for budget in ordered:
            for tid, y in parsed[budget].items():
                if tid in common and common[tid] != y:
                    report.add("budgets.label_conflict",
                               f"trial_id={tid} 在不同预算中标签不一致", where)
                common.setdefault(tid, y)
    return report


# ---------------------------------------------------------------- 3. 被试隔离

def _check_split(split, report: Report) -> dict:
    """校验划分清单本身并返回规范化字段；不做跨文件检查。"""
    out = {"split_id": _nonempty(split.get("split_id"))}
    if not out["split_id"] or out["split_id"] == "unknown":
        report.add("isolation.split_id", "split_id 缺失或为 unknown", "split")
    fields = {
        "dev_subjects": split.get("dev_subjects"),
        "outer_held_out": split.get("outer_held_out"),
        "history_subjects": split.get("history_subjects"),
        "source_subjects": split.get("source_subjects"),
    }
    sealed = split.get("sealed_subjects", [])
    for name, value in fields.items():
        if not _unique_strings(value) or not value:
            report.add("missing.split_field",
                       f"split 字段 {name} 必须是非空、不重复的字符串列表", "split")
            fields[name] = []
        else:
            fields[name] = list(value)
    if not _unique_strings(sealed):
        report.add("missing.split_field",
                   "split 字段 sealed_subjects 必须是不重复的字符串列表", "split")
        sealed = []
    fields["sealed_subjects"] = list(sealed)

    dev = set(fields["dev_subjects"])
    held = set(fields["outer_held_out"])
    history = set(fields["history_subjects"])
    source = set(fields["source_subjects"])
    sealed_set = set(sealed)
    if dev & sealed_set:
        report.add("isolation.dev_sealed_overlap",
                   f"开发组与封存名单重叠：{sorted(dev & sealed_set)}", "split")
    if not held <= dev:
        report.add("isolation.held_out_not_dev",
                   f"外层留出被试不在开发组：{sorted(held - dev)}", "split")
    if not history <= dev:
        report.add("isolation.history_not_dev",
                   f"历史被试不在开发组：{sorted(history - dev)}", "split")
    if history & held:
        report.add("isolation.history_held_out_overlap",
                   f"历史被试与外层留出重叠：{sorted(history & held)}", "split")
    if not source <= dev:
        report.add("isolation.source_not_dev",
                   f"源训练被试不在开发组：{sorted(source - dev)}", "split")
    if source & held:
        report.add("isolation.source_held_out_overlap",
                   f"源训练被试包含外层留出：{sorted(source & held)}", "split")
    if source & sealed_set:
        report.add("isolation.source_sealed_overlap",
                   f"源训练被试包含封存终测被试：{sorted(source & sealed_set)}", "split")
    out.update(fields)

    # 生成历史行时，源训练也要排除该行伪目标被试
    history_sources = split.get("history_sources")
    if history_sources is not None:
        if not isinstance(history_sources, dict):
            report.add("isolation.history_sources", "history_sources 必须是字典", "split")
        else:
            for subject, sources in history_sources.items():
                where = f"split.history_sources[{subject}]"
                if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
                    report.add("isolation.history_sources", "来源列表必须是字符串列表", where)
                    continue
                if subject not in history:
                    report.add("isolation.history_sources",
                               f"{subject} 不是历史被试", where)
                bad = sorted(set(sources) & (held | {subject} | sealed_set))
                if bad:
                    report.add("isolation.history_sources",
                               f"为历史行 {subject} 生成源权重时来源含 {bad}", where)
                if not set(sources) <= dev:
                    report.add("isolation.history_sources",
                               f"历史行来源不在开发组：{sorted(set(sources) - dev)}", where)
    return out


def check_isolation(split, *, selection_rows=None, records=None,
                    checkpoints=None, prediction_rows=None) -> Report:
    """核对被试隔离。split 为划分清单字典，其余为可选产物行。"""
    report = Report()
    if split is None:
        report.add("missing.split", "未提供划分清单")
        return report
    fields = _check_split(split, report)
    split_id = fields["split_id"]
    dev = set(fields["dev_subjects"])
    held = set(fields["outer_held_out"])
    history = set(fields["history_subjects"])
    sealed = set(fields["sealed_subjects"])

    if records is not None:
        if not isinstance(records, list) or not records:
            report.add("records.empty", "历史成绩 records 为空", "records")
        else:
            seen = set()
            for i, record in enumerate(records):
                where = f"records[{i}]"
                if not isinstance(record, dict):
                    report.add("records.structure", "记录必须是字典", where)
                    continue
                missing = [c for c in RECORD_COLUMNS if c not in record]
                if missing:
                    report.add("missing.records_column", f"records 缺少字段：{missing}", where)
                    continue
                subject = _nonempty(record["subject"])
                if subject in held or subject in sealed or subject not in history:
                    report.add("isolation.record_subject",
                               f"历史成绩记录 subject={subject!r} 不属于历史被试"
                               f"（留出 {sorted(held)}，封存 {sorted(sealed)}）", where)
                if _nonempty(record["split_id"]) != split_id:
                    report.add("isolation.record_split",
                               f"记录 split_id={record['split_id']!r} 与本折 {split_id!r} 不一致",
                               where)
                if _nonempty(record["candidate"]) not in CANDIDATES:
                    report.add("records.candidate",
                               f"候选非法：{record['candidate']!r}", where)
                score = _number(record["bacc"])
                if score is None or not (0.0 <= score <= 1.0):
                    report.add("records.bacc", f"bacc 必须是 0 到 1 的有限数：{record['bacc']!r}",
                               where)
                if not _nonempty(record["checkpoint_id"]):
                    report.add("records.checkpoint_id", "checkpoint_id 为空", where)
                key = (_nonempty(record["subject"]), _nonempty(record["split_id"]),
                       _nonempty(record["checkpoint_id"]), _nonempty(record["budget_per_class"]),
                       _nonempty(record["candidate"]))
                if key in seen:
                    report.add("records.duplicate", f"历史成绩记录重复：{key}", where)
                seen.add(key)

    if selection_rows is not None:
        if not isinstance(selection_rows, list) or not selection_rows:
            report.add("selection.empty", "选择日志为空", "selection_log")
        else:
            for i, row in enumerate(selection_rows):
                where = f"selection_log[{i}]"
                subject = _nonempty(row.get("subject"))
                if subject not in held:
                    report.add("isolation.selection_subject",
                               f"选择日志 subject={subject!r} 不是本折外层留出被试 {sorted(held)}",
                               where)
                if _nonempty(row.get("split_id")) != split_id:
                    report.add("isolation.selection_split",
                               f"选择日志 split_id={row.get('split_id')!r} 与本折 {split_id!r} 不一致",
                               where)

    if checkpoints is not None:
        if not isinstance(checkpoints, list) or not checkpoints:
            report.add("checkpoints.empty", "未提供检查点元数据", "checkpoints")
        else:
            for i, meta in enumerate(checkpoints):
                where = f"checkpoints[{i}]"
                if not isinstance(meta, dict):
                    report.add("checkpoints.structure", "检查点元数据必须是字典", where)
                    continue
                sources = meta.get("source_subjects")
                if not _unique_strings(sources) or not sources:
                    report.add("isolation.checkpoint_sources",
                               "检查点 source_subjects 缺失或非法", where)
                    continue
                source_set = set(sources)
                bad = sorted(source_set & (held | sealed))
                if bad:
                    report.add("isolation.checkpoint_sources",
                               f"检查点源训练被试包含留出/封存：{bad}", where)
                if not source_set <= dev:
                    report.add("isolation.checkpoint_sources",
                               f"检查点源训练被试不在开发组：{sorted(source_set - dev)}", where)
                if _nonempty(meta.get("split_id")) != split_id:
                    report.add("isolation.checkpoint_split",
                               f"检查点 split_id={meta.get('split_id')!r} 与本折 {split_id!r} 不一致",
                               where)
                target = _nonempty(meta.get("subject") or meta.get("target_subject"))
                if target and target in source_set:
                    report.add("isolation.target_in_sources",
                               f"目标被试 {target} 出现在源训练名单中", where)

    if prediction_rows is not None:
        for i, row in enumerate(prediction_rows):
            where = f"predictions[{i}]"
            subject = _nonempty(row.get("subject"))
            if subject in sealed:
                report.add("isolation.sealed_subject",
                           f"封存终测被试 {subject} 出现在开发期产物中", where)
            elif subject not in dev and subject != "":
                report.add("isolation.unknown_subject",
                           f"被试 {subject!r} 不在开发组名单", where)
    return report


# ---------------------------------------------------------------- 4. 权重来源

def _source_key(meta):
    seeds = meta.get("seeds") if isinstance(meta.get("seeds"), dict) else {}
    seed = seeds.get("pretrain_seed")
    sources = meta.get("source_subjects")
    sources_key = tuple(sorted(sources)) if isinstance(sources, list) else None
    return (meta.get("dataset"), _nonempty(meta.get("model_name")), _nonempty(meta.get("split_id")),
            seed, sources_key)


def _target_key(meta):
    """同一源权重下按目标上下文区分候选组（可来自元数据或 manifest 附带字段）。"""
    target = _nonempty(meta.get("subject") or meta.get("target_subject"))
    budget = _nonempty(meta.get("budget_per_class"))
    return (target, budget)


def check_weight_provenance(checkpoints, *, source_checkpoints=None,
                            require_all: bool = True) -> Report:
    """核对 C0–C3 同源权重：同主干、同折、同预训练种子、同源训练名单。"""
    report = Report()
    if not isinstance(checkpoints, list) or not checkpoints:
        report.add("missing.checkpoints", "未提供候选检查点元数据")
        return report
    required = ("model_name", "source_subjects", "split_id", "seeds", "input_spec",
                "code_version", "weight_digest", "source_weight_digest", "candidate")
    groups: dict[tuple, list[dict]] = {}
    for i, meta in enumerate(checkpoints):
        where = f"checkpoints[{i}]"
        if not isinstance(meta, dict):
            report.add("weights.meta_structure", "检查点元数据必须是字典", where)
            continue
        missing = [key for key in required if key not in meta]
        if missing:
            report.add("missing.checkpoint_field", f"检查点元数据缺少字段：{missing}", where)
            continue
        candidate = _nonempty(meta.get("candidate"))
        if candidate not in CANDIDATES:
            report.add("weights.candidate", f"候选非法：{meta.get('candidate')!r}", where)
            continue
        for field in ("model_name", "weight_digest", "source_weight_digest"):
            if not _nonempty(meta.get(field)):
                report.add("weights.meta_field", f"{field} 为空", where)
        if not _nonempty(meta.get("code_version")):
            report.add("weights.meta_field", "code_version 为空", where)
        if _nonempty(meta.get("split_id")) in ("", "unknown"):
            report.add("weights.meta_field", "split_id 缺失或为 unknown", where)
        if not isinstance(meta.get("input_spec"), dict) or not meta.get("input_spec"):
            report.add("weights.meta_field", "input_spec 缺失或为空", where)
        seeds = meta.get("seeds")
        if not isinstance(seeds, dict) or seeds.get("pretrain_seed") is None:
            report.add("weights.pretrain_seed", "seeds.pretrain_seed 缺失", where)
        if not _unique_strings(meta.get("source_subjects")) or not meta.get("source_subjects"):
            report.add("weights.source_subjects", "source_subjects 缺失或为空", where)
        groups.setdefault(_source_key(meta), []).append({"index": i, "meta": meta})

    for key, members in groups.items():
        label = f"group{key}"
        # 同一外层折内可能有多个目标被试（manifest 可附带 subject/budget_per_class）；
        # 候选齐全与重复按目标上下文检查，同源摘要与 input_spec 仍按整个源权重组检查。
        context_members: dict[tuple, list[dict]] = {}
        for m in members:
            context_members.setdefault(_target_key(m["meta"]), []).append(m)
        for context, subset in context_members.items():
            clabel = f"{label}/target={context}" if any(context) else label
            candidates = [_nonempty(m["meta"]["candidate"]) for m in subset]
            if len(set(candidates)) != len(candidates):
                report.add("weights.duplicate_candidate",
                           f"同组({key}, target={context}) 候选重复：{candidates}", clabel)
            if require_all:
                for cand in CANDIDATES:
                    if cand not in candidates:
                        report.add("missing.candidate",
                                   f"同组({key}, target={context}) 缺少候选 {cand} 的检查点",
                                   clabel)
        digests = {_nonempty(m["meta"]["source_weight_digest"]) for m in members}
        if len(digests) > 1:
            report.add("weights.source_digest_mismatch",
                       f"同主干同折同种子下 C0–C3 源权重摘要不一致：{sorted(digests)}", label)
        specs = {json.dumps(m["meta"]["input_spec"], sort_keys=True, ensure_ascii=False)
                 for m in members}
        if len(specs) > 1:
            report.add("weights.input_spec_mismatch",
                       f"同组候选的 input_spec 不一致：{sorted(specs)}", label)
        for m in members:
            meta = m["meta"]
            if _nonempty(meta["candidate"]) == "C0" and \
                    _nonempty(meta["weight_digest"]) != _nonempty(meta["source_weight_digest"]):
                report.add("weights.c0_changed",
                           "C0 不更新权重，但 weight_digest 与 source_weight_digest 不同",
                           f"checkpoints[{m['index']}]")

    if source_checkpoints is not None:
        if not isinstance(source_checkpoints, list) or not source_checkpoints:
            report.add("missing.source_checkpoint", "未提供源检查点元数据")
        else:
            sources: dict[tuple, list[str]] = {}
            for i, meta in enumerate(source_checkpoints):
                where = f"source_checkpoints[{i}]"
                if not isinstance(meta, dict):
                    report.add("weights.source_meta", "源检查点元数据必须是字典", where)
                    continue
                missing = [k for k in ("model_name", "source_subjects", "split_id", "seeds",
                                       "input_spec", "code_version", "weight_digest", "candidate")
                           if k not in meta]
                if missing:
                    report.add("missing.source_checkpoint_field",
                               f"源检查点元数据缺少字段：{missing}", where)
                    continue
                if _nonempty(meta.get("candidate")) != "source":
                    report.add("weights.source_meta",
                               f"源检查点 candidate 应为 source：{meta.get('candidate')!r}", where)
                if not _nonempty(meta.get("weight_digest")):
                    report.add("weights.source_meta", "源检查点 weight_digest 为空", where)
                    continue
                sources.setdefault(_source_key(meta), []).append(_nonempty(meta["weight_digest"]))
            for key, members in groups.items():
                label = f"group{key}"
                if key not in sources:
                    report.add("missing.source_checkpoint",
                               f"同组({key}) 未找到对应的源检查点", label)
                    continue
                expected = {_nonempty(m["meta"]["source_weight_digest"]) for m in members}
                if len(sources[key]) > 1:
                    report.add("weights.source_checkpoint_ambiguous",
                               f"同组({key}) 匹配到多个源检查点摘要：{sources[key]}", label)
                if not expected <= set(sources[key]):
                    report.add("weights.source_checkpoint_mismatch",
                               f"候选记录的 source_weight_digest={sorted(expected)} 与源检查点 "
                               f"weight_digest={sources[key]} 不一致", label)
    return report


# ---------------------------------------------------------------- 5. 选择日志

def _parse_row_fields(row, names):
    """从行里解析数值字段，返回 (values, 有问题字段列表)。"""
    values, bad = {}, []
    for name in names:
        number = _number(row.get(name))
        if number is None:
            bad.append(name)
        else:
            values[name] = number
    return values, bad


def check_selection_log(rows, *, held_out=None, split_id=None, source_digest=None,
                        budget_per_class=None, require_complete: bool = True) -> Report:
    """核对 C 的 selection_log.csv 行列表；不反推、不接受第二日/事后分数列。"""
    report = Report()
    if rows is None:
        report.add("missing.selection_log", "未提供选择日志")
        return report
    if not rows:
        report.add("selection.empty", "选择日志为空")
        return report
    present = set().union(*(set(row.keys()) for row in rows))
    missing = [col for col in SELECTION_COLUMNS if col not in present]
    if missing:
        report.add("missing.selection_log_column", f"选择日志缺少列：{missing}", "selection_log")
        return report
    for col in sorted(present):
        lower = col.lower()
        if any(token in lower for token in FORBIDDEN_SELECTION_TOKENS):
            report.add("selection.post_hoc_field",
                       f"选择日志出现第二日/事后分数列：{col}", "selection_log")

    run_ids = set()
    seen_subjects = set()
    budget_allowed = {str(b) for b in BUDGETS}
    digest_allowed = set()
    if isinstance(source_digest, str):
        digest_allowed = {source_digest}
    elif source_digest is not None:
        digest_allowed = {str(d) for d in source_digest}

    for i, row in enumerate(rows):
        where = f"selection_log[{i}]"
        run_id = _nonempty(row.get("run_id"))
        if not run_id:
            report.add("selection.run_id", "run_id 为空", where)
        run_ids.add(run_id)
        subject = _nonempty(row.get("subject"))
        if not subject:
            report.add("selection.subject", "subject 为空", where)
        elif subject in seen_subjects:
            report.add("selection.duplicate_subject", f"被试 {subject} 出现多行", where)
        seen_subjects.add(subject)
        if held_out is not None and subject not in {str(s) for s in held_out}:
            report.add("isolation.selection_subject",
                       f"选择日志 subject={subject!r} 不是本折留出被试 {sorted(map(str, held_out))}",
                       where)
        if split_id is not None and _nonempty(row.get("split_id")) != split_id:
            report.add("selection.split_id",
                       f"split_id={row.get('split_id')!r} 与本折 {split_id!r} 不一致", where)
        digest = _nonempty(row.get("checkpoint_id"))
        if not digest:
            report.add("selection.checkpoint_id", "checkpoint_id 为空", where)
        elif digest_allowed and digest not in digest_allowed:
            report.add("weights.selection_digest_mismatch",
                       f"checkpoint_id={digest!r} 不在源权重摘要集合 {sorted(digest_allowed)} 中",
                       where)

        budget = _nonempty(row.get("budget_per_class"))
        if budget not in budget_allowed:
            report.add("selection.budget", f"budget_per_class 非法：{row.get('budget_per_class')!r}",
                       where)
        if budget_per_class is not None and budget != str(budget_per_class):
            report.add("selection.budget", f"budget_per_class={budget!r} 与预期 {budget_per_class} 不一致",
                       where)
        candidate = _nonempty(row.get("candidate"))
        if candidate not in CANDIDATES:
            report.add("selection.candidate", f"候选非法：{row.get('candidate')!r}", where)

        params, bad = _parse_row_fields(row, ("penalty", "threshold"))
        if bad:
            report.add("selection.parameter", f"参数不是有限数值：{bad}", where)
            penalty = threshold = None
        else:
            penalty, threshold = params["penalty"], params["threshold"]
            if penalty < 0 or threshold < 0:
                report.add("selection.parameter",
                           f"penalty={penalty}, threshold={threshold} 不能为负", where)

        numeric = [f"{name}_C{k}" for name in ("gain", "sd", "score") for k in range(4)]
        values, bad = _parse_row_fields(row, numeric)
        if bad:
            report.add("selection.numeric", f"数值字段缺失或非法：{bad}", where)
        else:
            for k in range(4):
                if values[f"sd_C{k}"] < 0:
                    report.add("selection.sd_negative", f"sd_C{k} 为负", where)
            if penalty is not None:
                for k in range(4):
                    expected = values[f"gain_C{k}"] - penalty * values[f"sd_C{k}"]
                    if not math.isclose(values[f"score_C{k}"], expected,
                                        rel_tol=1e-6, abs_tol=1e-6):
                        report.add("selection.score_formula",
                                   f"score_C{k}={values[f'score_C{k}']} 不等于 "
                                   f"gain_C{k} - penalty*sd_C{k} = {expected}", where)
            scores = [values[f"score_C{k}"] for k in range(4)]
            best_value = max(scores)
            winner = scores.index(best_value)
            if threshold is not None:
                expected_candidate = f"C{winner}" if best_value > threshold else "C0"
                if candidate != expected_candidate:
                    report.add("selection.candidate_rule",
                               f"按 score 与 threshold={threshold} 应选 {expected_candidate}，"
                               f"日志记录 {candidate}", where)

        version = _nonempty(row.get("feature_version"))
        if version not in FEATURE_DROP:
            report.add("selection.feature_version", f"feature_version 非法：{version!r}", where)
        drop = _nonempty(row.get("drop")) if "drop" in row else ""
        if version in FEATURE_DROP and drop not in FEATURE_DROP[version]:
            report.add("selection.drop",
                       f"feature_version={version} 不允许 drop={drop!r}", where)
        supervision = _nonempty(row.get("supervision")) if "supervision" in row else ""
        if supervision and supervision not in SUPERVISIONS:
            report.add("selection.supervision", f"supervision 非法：{row.get('supervision')!r}", where)

    if len(run_ids - {""}) > 1:
        report.add("selection.multiple_run_ids",
                   f"同一选择日志包含多个 run_id：{sorted(run_ids - {''})}", "selection_log")
    if held_out is not None and require_complete:
        expected_subjects = {str(s) for s in held_out}
        missing_subjects = sorted(expected_subjects - seen_subjects)
        if missing_subjects:
            report.add("selection.missing_subject",
                       f"选择日志缺少留出被试：{missing_subjects}", "selection_log")
    return report


# ---------------------------------------------------------------- 汇总与 CLI

def _prediction_sets(predictions):
    if predictions is None:
        return None
    if isinstance(predictions, list) and predictions and isinstance(predictions[0], list):
        return predictions
    return [predictions]


def _check_alignment(bundle, predictions, report):
    """Match locked selections against an independent, predeclared day-2 trial list."""
    split = bundle['split']
    table = bundle.get('budget_table') or {}
    sid = _nonempty(split.get('split_id'))
    dataset = _nonempty(split.get('dataset'))
    if not dataset or not sid or _nonempty(table.get('split_id')) != sid:
        report.add('bundle.context', '缺少数据集或预算表与外层划分不一致')
    if table.get('dataset', dataset) != dataset:
        report.add('bundle.dataset', '预算表数据集不一致')
    targets = {str(x) for x in split.get('outer_held_out', [])}
    history = {str(x) for x in split.get('history_subjects', [])}
    trials = split.get('evaluation_trial_ids')
    if not isinstance(trials, dict) or set(trials) != targets:
        report.add('bundle.trials', '划分必须为每个留出被试提供独立次日试次清单')
        return
    expected = set()
    budgets = set()
    for row in bundle.get('selection_log') or []:
        if not isinstance(row, dict):
            continue
        sub, run = _nonempty(row.get('subject')), _nonempty(row.get('run_id'))
        ids = trials.get(sub)
        if not run or not isinstance(ids, list) or not ids or len(set(map(str, ids))) != len(ids):
            report.add('bundle.trials', '运行编号或次日试次清单无效')
            continue
        budgets.add(str(row.get('budget_per_class')))
        expected.update((run, sub, str(t)) for t in ids)
    if not budgets or {k[1] for k in expected} != targets:
        report.add('bundle.targets', '选择日志与外层目标不一致')
    actual = []
    for row in predictions or []:
        if not isinstance(row, dict):
            continue
        session = str(row.get('session')).lower()
        if session not in ('2', '02', 'sess02', 'session2', 'session_2', 'day2'):
            report.add('bundle.day', '评分必须使用第二日')
        if row.get('dataset') != dataset or row.get('split_id', sid) != sid:
            report.add('bundle.prediction_context', '预测数据集或划分不一致')
        actual.append(tuple(str(row.get(k)) for k in ('run_id', 'subject', 'trial_id')))
    if set(actual) != expected or len(actual) != len(expected):
        report.add('bundle.prediction_keys', '运行、被试、次日试次键缺失、重复或错配')
    required = {(h, b, f'C{i}') for h in history for b in budgets for i in range(4)}
    found, origins = set(), {}
    for row in bundle.get('records') or []:
        if not isinstance(row, dict):
            continue
        key = tuple(str(row.get(k)) for k in ('subject', 'budget_per_class', 'candidate'))
        digest = _nonempty(row.get('checkpoint_id'))
        if (key in found or not digest or origins.setdefault(key[:2], digest) != digest
                or row.get('split_id') != sid or row.get('dataset', dataset) != dataset):
            report.add('bundle.record_context', '历史记录重复、来源或划分错配')
        found.add(key)
    if found != required:
        report.add('bundle.records', '历史被试每档预算必须完整包含 C0 到 C3')


def validate_bundle(bundle: dict) -> Report:
    """对完整开发组结果包做全部检查。

    bundle 必需键：split, budget_table, predictions, records, selection_log, checkpoints。
    另可带 source_checkpoints、day1_session、allowed_trial_keys。
    predictions 可以是行列表，或多个行列表（多个 run）。
    """
    report = Report()
    for key in ("split", "budget_table", "predictions", "records",
                "selection_log", "checkpoints"):
        if key not in bundle or bundle[key] is None:
            report.add("missing.component", f"结果包缺少组成部分：{key}", key)
    if "split" not in bundle and all(k not in bundle for k in
                                     ("budget_table", "predictions", "records",
                                      "selection_log", "checkpoints")):
        return report
    split = bundle.get("split")
    if split is None:
        return report

    fields = {
        "split_id": _nonempty(split.get("split_id")),
        "dev_subjects": split.get("dev_subjects") if isinstance(split.get("dev_subjects"), list) else [],
        "outer_held_out": split.get("outer_held_out") if isinstance(split.get("outer_held_out"), list) else [],
        "sealed_subjects": split.get("sealed_subjects", []) if isinstance(split.get("sealed_subjects", []), list) else [],
        "history_subjects": split.get("history_subjects") if isinstance(split.get("history_subjects"), list) else [],
    }
    held_out = {str(s) for s in fields["outer_held_out"]}
    split_id = fields["split_id"] or None
    day1_session = bundle.get("day1_session") or split.get("day1_session")

    pred_sets = _prediction_sets(bundle.get("predictions"))
    flat_predictions = None
    if pred_sets is not None:
        flat_predictions = []
        for rows in pred_sets:
            report.merge(check_predictions(rows))
            if isinstance(rows, list):
                flat_predictions.extend(rows)
    if "budget_table" in bundle and bundle["budget_table"] is not None:
        report.merge(check_budgets(
            bundle["budget_table"], day1_session=day1_session,
            dev_subjects=fields["dev_subjects"],
            # 外层留出被试的首日校准预算要用于选择/评分，不能排除；
            # 封存终测被试在名单冻结前不得读取，必须排除。
            excluded_subjects={str(s) for s in fields["sealed_subjects"]},
            allowed_trial_keys=bundle.get("allowed_trial_keys"),
        ))
    _check_alignment(bundle, flat_predictions, report)
    report.merge(check_isolation(
        split,
        selection_rows=bundle.get("selection_log"),
        records=bundle.get("records"),
        checkpoints=bundle.get("checkpoints"),
        prediction_rows=flat_predictions,
    ))

    checkpoints = bundle.get("checkpoints")
    if "checkpoints" in bundle and checkpoints is not None:
        report.merge(check_weight_provenance(
            checkpoints, source_checkpoints=bundle.get("source_checkpoints"),
            require_all=bool(bundle.get("require_all_candidates", True)),
        ))
    if "selection_log" in bundle and bundle["selection_log"] is not None:
        digests = set()
        if isinstance(checkpoints, list):
            for meta in checkpoints:
                if isinstance(meta, dict) and _nonempty(meta.get("source_weight_digest")):
                    digests.add(_nonempty(meta["source_weight_digest"]))
        for meta in bundle.get("source_checkpoints") or []:
            if isinstance(meta, dict) and _nonempty(meta.get("weight_digest")):
                digests.add(_nonempty(meta["weight_digest"]))
        report.merge(check_selection_log(
            bundle["selection_log"], held_out=held_out or None,
            split_id=split_id, source_digest=digests or None,
        ))
    return report


def load_csv(path: str | Path) -> list[dict]:
    """读取 CSV 为字典行；使用 utf-8-sig 兼容 B 写出的 BOM。"""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_bundle(manifest: dict, base_dir: str | Path = ".") -> dict:
    """按 manifest 路径加载结果包。相对路径相对 manifest 所在目录解析。"""
    base = Path(base_dir)

    def resolve(p):
        path = Path(p)
        return path if path.is_absolute() else base / path

    bundle: dict = {}
    for key in ("split", "budget_table", "records"):
        if key in manifest:
            bundle[key] = load_json(resolve(manifest[key]))
    if "selection_log" in manifest:
        bundle["selection_log"] = load_csv(resolve(manifest["selection_log"]))
    if "predictions" in manifest:
        pred = manifest["predictions"]
        paths = pred if isinstance(pred, list) else [pred]
        bundle["predictions"] = [load_csv(resolve(p)) for p in paths]
    for key in ("checkpoints", "source_checkpoints"):
        if key in manifest:
            entries = manifest[key]
            if isinstance(entries, str):
                entries = [entries]
            loaded = []
            for entry in entries:
                if isinstance(entry, dict):
                    path = resolve(entry["meta"])
                    meta = load_json(path)
                    for extra in ("dataset", "subject", "target_subject", "budget_per_class"):
                        if extra in entry:
                            meta[extra] = entry[extra]
                    loaded.append(meta)
                else:
                    loaded.append(load_json(resolve(entry)))
            bundle[key] = loaded
    for key in ("day1_session", "require_all_candidates"):
        if key in manifest:
            bundle[key] = manifest[key]
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验开发组结果包（只读）")
    parser.add_argument("manifest", type=Path, help="结果包 manifest JSON 路径")
    args = parser.parse_args(argv)
    manifest = load_json(args.manifest)
    bundle = load_bundle(manifest, args.manifest.parent)
    report = validate_bundle(bundle)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
