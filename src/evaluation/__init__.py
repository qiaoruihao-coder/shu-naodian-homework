# -*- coding: utf-8 -*-
"""D 的评估模块：指标与开发组结果校验器。

校验器函数按需惰性导入，避免 `python -m src.evaluation.validate` 时提前加载子模块。
"""
import importlib

from .metrics import UndefinedMetric, bacc, confusion, kappa, roc_auc

_VALIDATE_NAMES = {
    "Issue", "Report", "check_budgets", "check_isolation", "check_predictions",
    "check_selection_log", "check_weight_provenance", "load_bundle", "validate_bundle",
}

__all__ = [
    "UndefinedMetric", "bacc", "confusion", "kappa", "roc_auc",
    *_VALIDATE_NAMES,
]


def __getattr__(name):
    if name in _VALIDATE_NAMES:
        module = importlib.import_module(".validate", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
