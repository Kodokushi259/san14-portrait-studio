# -*- coding: utf-8 -*-
"""素材队列去重：按原图文件内容（SHA-1）判断“同一张图”，与文件名、加入方式无关。"""
from __future__ import annotations

import hashlib
from typing import Any

from src.core.output_index import file_sha1

__all__ = ["bytes_sha1", "clean_folder_label", "file_sha1", "redundant_duplicates"]
# 多份重复时保留进度最多的那份：已导出 > 已就绪 > 其它；同级保留先加入的
_STATUS_RANK = {"exported": 3, "ready": 2, "running": 1, "pending": 0, "error": 0}


def bytes_sha1(raw: bytes) -> str:
    return hashlib.sha1(raw).hexdigest()


def clean_folder_label(folder: str | None) -> str:
    """前端传来的来源文件夹（相对路径，如“第一批/武将”）规整为统一的“/”分隔显示名。"""
    if not folder:
        return ""
    parts = [p for p in str(folder).replace("\\", "/").split("/") if p and p not in (".", "..")]
    return "/".join(parts)[:200]


def redundant_duplicates(records: list[dict[str, Any]]) -> list[str]:
    """返回应移除的重复会话 sid（records 需按加入顺序排列）。"""
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for i, rec in enumerate(records):
        key = rec.get("src_sha1")
        if key:
            groups.setdefault(key, []).append((i, rec))
    drop: list[str] = []
    for items in groups.values():
        if len(items) < 2:
            continue

        def score(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int]:
            idx, r = item
            has_matte = 1 if (r.get("matte_rgba") is not None or r.get("matte_cache")) else 0
            return (_STATUS_RANK.get(r.get("status", ""), 0), has_matte, -idx)

        keeper = max(items, key=score)
        drop.extend(r["sid"] for _, r in items if r is not keeper[1])
    return drop
