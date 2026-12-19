"""训练配置加载 — TOML 解析与训练中实时采样配置（sample_runtime.json）。

职责：读取训练 TOML 配置并提供嵌套取值助手；`load_sample_runtime_config`
承担 UI 训练中实时采样配置的读取（mtime 缓存，每步只做一次 stat）。
数据链路：训练启动参数（TOML 路径）→ `load_config`；训练输出目录 →
`sample_runtime.json` → 采样参数覆盖（anima 与 MOSS 共用）。
依赖：标准库（tomllib / tomli）。
副作用：按 mtime 缓存采样配置文件内容；文件缺失或损坏时返回 None，不抛异常。
"""

import json
import os
from typing import Any

tomllib: Any
try:
    import tomllib as _tomllib  # Python 3.11+

    tomllib = _tomllib
except ImportError:
    try:
        import tomli as _tomli  # fallback

        tomllib = _tomli
    except ImportError:
        tomllib = None  # 延迟到 load_config 报错，模块导入不被杀死（3.10 最小环境可收集测试）


def load_config(path: str) -> dict:
    """读取 TOML 配置文件，返回嵌套 dict。"""
    if tomllib is None:
        raise RuntimeError("需要 Python 3.11+ (内置 tomllib) 或安装 tomli: pip install tomli")
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_nested(d: dict, *keys, default=None):
    """安全取嵌套值。用法: get_nested(cfg, 'model', 'vae', default='')"""
    current: Any = d
    for k in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(k)
        if current is None:
            return default
    return current


_SAMPLE_RUNTIME_CACHE: dict[str, object | None] = {"path": None, "mtime": None, "data": None}


def load_sample_runtime_config(output_dir):
    """读取训练中实时采样配置（sample_runtime.json，UI 训练中可随时更新）。

    返回 dict 或 None（无文件/未变化/损坏）。mtime 缓存避免每步 IO：
    训练循环每步调用时仅做一次 stat。键名与 training_cfg 采样字段一致，
    由调用方决定哪些字段可以实时覆盖；anima 与 MOSS 共用同一份读取语义。
    """
    path = os.path.join(str(output_dir), "sample_runtime.json")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _SAMPLE_RUNTIME_CACHE.update(path=None, mtime=None, data=None)
        return None
    if _SAMPLE_RUNTIME_CACHE["path"] == path and _SAMPLE_RUNTIME_CACHE["mtime"] == mtime:
        return _SAMPLE_RUNTIME_CACHE["data"] or None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    _SAMPLE_RUNTIME_CACHE.update(path=path, mtime=mtime, data=data)
    return data or None
