# -*- coding: utf-8 -*-
"""用户配置持久化：默认配置存于 config/settings.default.json，用户修改写入 userdata/settings.json。"""
from __future__ import annotations

import json
import os
from typing import Any

from src.core.bg_presets import BG_PRESET_IDS
from src.paths import CONFIG_DIR, USERDATA_DIR

DEFAULT_SETTINGS_PATH = CONFIG_DIR / "settings.default.json"
USER_SETTINGS_PATH = USERDATA_DIR / "settings.json"
CURRENT_SCHEMA_VERSION = 2
# v2 起 1024 渐隐与羽化改为对齐官方原版；仍停留在 v1 出厂默认值的配置自动升级，用户改过的值保持不变
_V2_DEFAULT_UPGRADES: dict[str, tuple[Any, Any]] = {
    "fade_start": (600, 694),
    "fade_end": (1000, 1024),
    "feather_1024": (3.0, 1.0),
}

_FALLBACK_DEFAULTS: dict[str, Any] = {
    "schema_version": CURRENT_SCHEMA_VERSION,
    "language": "zh-Hans",
    "matting_model": "birefnet_lite_512_fp16",
    "pose_model": "rtmo_s_body7",
    "device_mode": "auto",
    "alpha_mode": "auto",
    "bottom_fade": True,
    "bg_preset": "auto",
    "fade_start": 694,
    "fade_end": 1024,
    "feather_512": 2.0,
    "feather_1024": 1.0,
    "feather_2048": 4.0,
    "input_dir": "",
    "output_dir": "",
    "game_dir": "",
    "auto_open_output": True,
}


_ENUMS: dict[str, tuple[str, ...]] = {
    "language": ("zh-Hans", "zh-Hant"),
    "device_mode": ("auto", "cpu", "gpu_only"),
    "alpha_mode": ("auto", "skip", "force"),
    "bg_preset": BG_PRESET_IDS,
}
_TRUE_STR = {"1", "true", "yes", "on"}
_FALSE_STR = {"0", "false", "no", "off", ""}


def _log(level: str, msg: str, *args: Any) -> None:
    try:
        from src.app.diagnostics import get_logger

        getattr(get_logger(), level)(msg, *args)
    except Exception:
        pass


def _coerce(key: str, value: Any, fallback: Any) -> Any:
    """按内置默认值类型校验/转换已知 key；不合法时返回 fallback。"""
    ref = _FALLBACK_DEFAULTS.get(key)
    try:
        if key in _ENUMS:
            return value if isinstance(value, str) and value in _ENUMS[key] else fallback
        if isinstance(ref, bool):
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            if isinstance(value, str) and value.strip().lower() in _TRUE_STR | _FALSE_STR:
                return value.strip().lower() in _TRUE_STR
            return fallback
        if isinstance(ref, int):
            if isinstance(value, bool):
                return fallback
            num = float(value)
            return int(round(num)) if num == num and abs(num) != float("inf") else fallback
        if isinstance(ref, float):
            if isinstance(value, bool):
                return fallback
            num = float(value)
            return num if num == num and abs(num) != float("inf") else fallback
        if isinstance(ref, str):
            return value if isinstance(value, str) else ("" if value is None else str(value))
    except (TypeError, ValueError):
        return fallback
    return value


def load_defaults() -> dict[str, Any]:
    """读取默认配置模板，缺失时回退内置默认值。"""
    data = dict(_FALLBACK_DEFAULTS)
    if DEFAULT_SETTINGS_PATH.is_file():
        try:
            raw = json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update(raw)
        except Exception:
            pass
    return data


def _migrate_settings(raw: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    for k, v in raw.items():
        if k in defaults and k != "schema_version":
            merged[k] = _coerce(k, v, defaults[k])
    try:
        raw_ver = int(raw.get("schema_version") or 1)
    except (TypeError, ValueError):
        raw_ver = 1
    if raw_ver < 2:
        for key, (old_default, _new) in _V2_DEFAULT_UPGRADES.items():
            if key in raw and merged.get(key) == old_default:
                merged[key] = defaults[key]
    # 兼容旧版 keep_bg_rgb=false 配置自动映射到 bg_preset="black"
    if "bg_preset" not in raw and raw.get("keep_bg_rgb") is False:
        merged["bg_preset"] = "black"
    merged["schema_version"] = CURRENT_SCHEMA_VERSION
    return merged


def load_settings() -> dict[str, Any]:
    """读取当前生效的用户配置。"""
    defaults = load_defaults()
    if not USER_SETTINGS_PATH.is_file():
        return defaults
    try:
        raw = json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return _migrate_settings(raw, defaults)
        err: Exception = ValueError(f"顶层不是 JSON 对象: {type(raw).__name__}")
    except OSError as e:
        _log("warning", "读取 settings.json 失败，本次使用默认配置: %s", e)
        return defaults
    except Exception as e:
        err = e
    bad = USER_SETTINGS_PATH.with_name(USER_SETTINGS_PATH.name + ".bad")
    try:
        os.replace(USER_SETTINGS_PATH, bad)
        _log("warning", "settings.json 解析失败，已备份为 %s 并恢复默认配置: %s", bad.name, err)
    except OSError as e:
        _log("warning", "settings.json 解析失败且备份失败（%s），本次使用默认配置: %s", e, err)
    return defaults


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """合并更新并原子写入 userdata/settings.json。"""
    cfg = load_settings()
    defaults = load_defaults()
    for k, v in updates.items():
        if k in defaults and k != "schema_version":
            cfg[k] = _coerce(k, v, cfg.get(k, defaults[k]))
    cfg["schema_version"] = CURRENT_SCHEMA_VERSION
    USER_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = USER_SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, USER_SETTINGS_PATH)
    return cfg
