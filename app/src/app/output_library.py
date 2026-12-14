# -*- coding: utf-8 -*-
"""读取 output\\ 目录里已导出的 512 / 1024 / 2048 BMP 三件套，供「导入游戏」直接使用。"""
from __future__ import annotations

import io
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config_store import load_settings
from src.core.bmp_io import read_bmp32
from src.paths import OUTPUT_DIR

SET_SUFFIXES = {"512": (512, 512), "1024": (1024, 1024), "2048": (2048, 1024)}
_THUMB_LOCK = threading.Lock()
_THUMB_CACHE: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_THUMB_CACHE_MAX = 256


def output_dir() -> Path:
    return Path(load_settings().get("output_dir") or OUTPUT_DIR)


def _split_name(name: str) -> tuple[str, str] | None:
    """'张飞_2048.bmp' -> ('张飞', '2048')；不是三件套命名的返回 None。"""
    if not name.lower().endswith(".bmp"):
        return None
    base = name[:-4]
    stem, sep, size = base.rpartition("_")
    if not sep or not stem or size not in SET_SUFFIXES:
        return None
    return stem, size


def list_output_sets(folder: Path | None = None) -> list[dict[str, Any]]:
    """按 stem 归组列出 output 下的 BMP 三件套（新导出的排在前面）。"""
    d = folder or output_dir()
    if not d.is_dir():
        return []
    groups: dict[str, dict[str, Any]] = {}
    for p in d.iterdir():
        parsed = _split_name(p.name)
        if parsed is None or not p.is_file():
            continue
        stem, size = parsed
        st = p.stat()
        g = groups.setdefault(stem, {"stem": stem, "files": {}, "mtime": 0})
        g["files"][size] = p.name
        g["mtime"] = max(g["mtime"], int(st.st_mtime))
    out = []
    for g in groups.values():
        g["complete"] = all(k in g["files"] for k in SET_SUFFIXES)
        out.append(g)
    out.sort(key=lambda g: (-g["mtime"], g["stem"].lower()))
    return out


def _set_file(folder: Path, stem: str, size: str) -> Path:
    if not stem or any(ch in stem for ch in '/\\:*?"<>|') or stem in (".", ".."):
        raise ValueError(f"非法的成品名称: {stem}")
    p = (folder / f"{stem}_{size}.bmp").resolve()
    if not p.is_relative_to(folder.resolve()):
        raise ValueError(f"非法的成品名称: {stem}")
    return p


def load_output_set(stem: str, folder: Path | None = None) -> dict[str, np.ndarray]:
    """读取并校验一套成品 BMP，返回与 get_rendered_arrays 相同键名的 RGBA 数组。"""
    d = folder or output_dir()
    arrays: dict[str, np.ndarray] = {}
    for size, (w, h) in SET_SUFFIXES.items():
        p = _set_file(d, stem, size)
        if not p.is_file():
            raise FileNotFoundError(f"output 里缺少 {p.name}，三件套不完整")
        rgba, meta = read_bmp32(p)
        if (meta["width"], meta["height"]) != (w, h):
            raise ValueError(f"{p.name} 尺寸为 {meta['width']}x{meta['height']}，应为 {w}x{h}")
        arrays[f"out_{size}"] = rgba
    return arrays


def render_output_thumb(stem: str, folder: Path | None = None, size: int = 160) -> bytes:
    """从 512 成品生成 JPEG 缩略图（裁掉右侧 28px 留空区，与游戏槽位缩略图一致）。"""
    d = folder or output_dir()
    p = _set_file(d, stem, "512")
    st = p.stat()
    key = (str(p).lower(), int(st.st_mtime_ns), int(st.st_size))
    with _THUMB_LOCK:
        cached = _THUMB_CACHE.get(key)
        if cached is not None:
            _THUMB_CACHE.move_to_end(key)
            return cached
    rgba, _ = read_bmp32(p)
    im = Image.fromarray(np.ascontiguousarray(rgba[:, : min(484, rgba.shape[1]), :3]), "RGB").resize(
        (size, size), Image.BILINEAR
    )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    data = buf.getvalue()
    with _THUMB_LOCK:
        _THUMB_CACHE[key] = data
        while len(_THUMB_CACHE) > _THUMB_CACHE_MAX:
            _THUMB_CACHE.popitem(last=False)
    return data
