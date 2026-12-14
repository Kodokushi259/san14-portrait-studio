# -*- coding: utf-8 -*-
"""output 目录导出索引：原图内容指纹（SHA-1）→ 已导出的 512/1024/2048 三件套成品名。

索引文件与成品放在同一个 output 目录里，不依赖原图所在文件夹，也不随清空队列丢失。
判断“这张图做过没有”时，以三件套 BMP 文件确实还在为准：用户手动删掉成品就视为未完成。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

INDEX_NAME = "san14_output_index.json"
SCHEMA_VERSION = 1
SET_SIZES = ("512", "1024", "2048")
TUNING_OVERRIDE_KEYS = (
    "face_override",
    "override_512",
    "override_1024",
    "override_2048",
    "b1_override",
    "b2_override",
)
TUNING_PARAM_KEYS = ("bg_preset",)
_LOCK = threading.RLock()
_INDEX_CACHE: dict[str, tuple[tuple[int, int], dict[str, dict[str, Any]]]] = {}
_CACHE_MAX_DIRS = 32


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"无法序列化 {type(obj).__name__}")


def extract_tuning(rec: dict[str, Any]) -> dict[str, Any]:
    """提取值得跨会话保留的单图微调配方（不含路径与硬件选项，无微调返回空字典）。"""
    out: dict[str, Any] = {}
    for k in TUNING_OVERRIDE_KEYS:
        val = rec.get(k)
        if val is not None:
            out[k] = copy.deepcopy(val)
    params = rec.get("params")
    if isinstance(params, dict):
        kept = {k: params[k] for k in TUNING_PARAM_KEYS if params.get(k) is not None and params.get(k) != ""}
        if kept:
            out["params"] = kept
    return out


def apply_tuning(rec: dict[str, Any], tuning: dict[str, Any] | None) -> bool:
    """将索引里的微调配方安全回填到新建会话；实际回填了至少一项时返回 True。"""
    if not isinstance(tuning, dict) or not tuning:
        return False
    applied = False
    for k in ("face_override", "override_512", "override_1024", "override_2048"):
        val = tuning.get(k)
        if isinstance(val, dict):
            rec[k] = copy.deepcopy(val)
            applied = True
    for k in ("b1_override", "b2_override"):
        val = tuning.get(k)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            rec[k] = float(val)
            applied = True
    t_params = tuning.get("params")
    if isinstance(t_params, dict):
        for k in TUNING_PARAM_KEYS:
            if t_params.get(k) is not None and t_params.get(k) != "":
                rec.setdefault("params", {})[k] = t_params[k]
                applied = True
    return applied


def file_sha1(path: str | Path) -> str | None:
    """原图文件内容指纹（与文件名、所在文件夹无关）。"""
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _index_path(out_dir: Path) -> Path:
    return Path(out_dir) / INDEX_NAME


def _cache_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _load(out_dir: Path) -> dict[str, dict[str, Any]]:
    p = _index_path(out_dir)
    key = _cache_key(p)
    with _LOCK:
        try:
            st = p.stat()
        except OSError:
            _INDEX_CACHE.pop(key, None)
            return {}
        sig = (st.st_mtime_ns, st.st_size)
        cached = _INDEX_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            entries = data.get("entries") if isinstance(data, dict) else None
            result = entries if isinstance(entries, dict) else {}
        except (OSError, ValueError):
            _INDEX_CACHE.pop(key, None)
            return {}
        if len(_INDEX_CACHE) >= _CACHE_MAX_DIRS and key not in _INDEX_CACHE:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = (sig, result)
        return result


def _save(out_dir: Path, entries: dict[str, dict[str, Any]]) -> None:
    p = _index_path(out_dir)
    key = _cache_key(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    payload = {"schema_version": SCHEMA_VERSION, "entries": entries}
    data = json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default).encode("utf-8")
    with _LOCK:
        try:
            tmp.write_bytes(data)
            os.replace(tmp, p)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        try:
            st = p.stat()
            if len(_INDEX_CACHE) >= _CACHE_MAX_DIRS and key not in _INDEX_CACHE:
                _INDEX_CACHE.clear()
            _INDEX_CACHE[key] = ((st.st_mtime_ns, st.st_size), copy.deepcopy(entries))
        except OSError:
            _INDEX_CACHE.pop(key, None)


def record_export(
    out_dir: Path,
    sha1: str | None,
    stem: str,
    outputs: dict[str, str],
    src_name: str = "",
    tuning: dict[str, Any] | None = None,
) -> None:
    """导出三件套后登记（同一张原图只保留最近一次导出的成品名与微调配方）。"""
    if not sha1:
        return
    files = {k: Path(v).name for k, v in outputs.items() if k in SET_SIZES}
    if set(files) != set(SET_SIZES):
        return
    entry: dict[str, Any] = {
        "stem": stem,
        "files": files,
        "src_name": src_name,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if isinstance(tuning, dict) and tuning:
        entry["tuning"] = tuning
    with _LOCK:
        entries = dict(_load(out_dir))
        entries[sha1] = entry
        _save(out_dir, entries)


def lookup(out_dir: Path, sha1: str | None) -> dict[str, Any] | None:
    """查原图是否导出过。返回 {stem, files, outputs(绝对路径), complete, tuning}；没有记录返回 None。

    complete=True 表示三件套 BMP 文件都还在 output 里。
    """
    if not sha1:
        return None
    with _LOCK:
        raw_entry = _load(out_dir).get(sha1)
        if not isinstance(raw_entry, dict) or not isinstance(raw_entry.get("files"), dict):
            return None
        files = dict(raw_entry["files"])
        stem = str(raw_entry.get("stem") or "")
        tuning = copy.deepcopy(raw_entry["tuning"]) if isinstance(raw_entry.get("tuning"), dict) else {}
    d = Path(out_dir)
    outputs = {k: str(d / Path(str(v)).name) for k, v in files.items() if k in SET_SIZES}
    complete = len(outputs) == len(SET_SIZES) and all(Path(p).is_file() for p in outputs.values())
    return {
        "stem": stem,
        "files": files,
        "outputs": outputs,
        "complete": complete,
        "tuning": tuning,
    }


def outputs_present(outputs: dict[str, str] | None) -> bool:
    """会话记录的导出路径是否三件套都还在。"""
    if not outputs:
        return False
    return all(outputs.get(k) and Path(outputs[k]).is_file() for k in SET_SIZES)
