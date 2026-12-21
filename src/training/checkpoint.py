# -*- coding: utf-8 -*-
"""检查点读写与元数据。

docs/CONTRACTS.md 要求检查点记录：模型名、源训练被试、split_id、种子、输入定义、
代码版本与权重摘要。这里统一成一个 dict，权重摘要按 state_dict 排序后逐张量哈希，
同一组权重在任何机器上得到同一个摘要，便于核对「C0–C3 是否共用同一源权重」。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

REQUIRED_META_KEYS = (
    "model_name",
    "source_subjects",
    "split_id",
    "seeds",
    "input_spec",
    "code_version",
)


def code_version() -> str:
    """代码版本：优先取环境变量 GIT_COMMIT，其次尝试 git，最后标记 unknown。"""
    env = os.environ.get("GIT_COMMIT")
    if env:
        return env.strip()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown(no-git)"


def state_dict_digest(state_dict: dict) -> str:
    """对 state_dict 做稳定哈希：按参数名排序，逐张量累加注入。"""
    h = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key]
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    """对任意产物文件算 sha256，用于传统基线的 pickle 摘要。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_meta(
    *,
    model_name: str,
    model_params: dict,
    source_subjects: list[str],
    split_id: str,
    seeds: dict,
    input_spec: dict,
    candidate: str = "source",
    extra: dict | None = None,
) -> dict:
    meta = {
        "model_name": model_name,
        "model_params": model_params,
        "source_subjects": list(source_subjects),
        "split_id": split_id,
        "seeds": dict(seeds),
        "input_spec": dict(input_spec),
        "candidate": candidate,
        "code_version": code_version(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        meta.update(extra)
    return meta


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> str:
    """保存权重 + 元数据 + 权重摘要，返回摘要字符串。"""
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"检查点元数据缺少字段：{missing}")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    digest = state_dict_digest(state)
    meta = dict(meta)
    meta["weight_digest"] = digest
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "meta": meta}, path)
    meta_path = path.parent / f"{path.name}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return digest


def load_checkpoint(path: str | Path, model: nn.Module) -> dict:
    """把权重灌进已构造好的模型，返回元数据。"""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"])
    model.expected_normalization = payload["meta"]["input_spec"].get("normalize")
    return payload["meta"]


def read_meta(path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    return payload["meta"]
