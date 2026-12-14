# -*- coding: utf-8 -*-
"""素材队列工作区自动保存：会话清单、原图副本、蒙版与预览图落盘，下次启动原样恢复。

目录结构（默认 app/userdata/workspace/）：
- sessions.json        会话清单（微调参数、切分线、导出记录等，原子写入）
- sources/<sid>_*.png   拖入/上传素材的副本（input\\ 目录里的原图只记录路径，不复制）
- mattes/<sid>.png      当前蒙版（含细抠画板的手动修改）
- previews/<sid>/*.png  三视图预览，启动后无需重算即可直接显示
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np

from src.app.diagnostics import get_logger
from src.paths import ROOT

MANIFEST_NAME = "sessions.json"
SCHEMA_VERSION = 1
PERSIST_KEYS = (
    "sid",
    "name",
    "stem",
    "src_path",
    "src_sha1",
    "src_folder",
    "status",
    "error",
    "matte_cache",
    "src_size",
    "matting_info",
    "align_info",
    "info_1024",
    "info_2048",
    "face_override",
    "override_512",
    "override_1024",
    "override_2048",
    "b1_override",
    "b2_override",
    "params",
    "outputs",
)
_PATH_KEYS = ("src_path", "matte_cache")
_SID_RE = re.compile(r"^[0-9a-f]{6,32}$")
_KIND_RE = re.compile(r"^[a-z0-9_]{1,40}$")
_WS_PREFIX = "ws:"
_ROOT_PREFIX = "root:"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"无法序列化 {type(obj).__name__}")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class WorkspacePersist:
    """工作区文件读写（只做 I/O，不持有会话状态；调用方负责加锁与快照）。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.sources_dir = self.root / "sources"
        self.mattes_dir = self.root / "mattes"
        self.previews_dir = self.root / "previews"
        self.manifest_path = self.root / MANIFEST_NAME
        self._io_lock = threading.Lock()

    def ensure_dirs(self) -> None:
        for d in (self.sources_dir, self.mattes_dir, self.previews_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---------- 路径相对化：整个工具文件夹搬家后仍能恢复 ----------
    def _to_stored_path(self, value: Any) -> Any:
        if not value:
            return value
        p = Path(str(value))
        try:
            rp = p.resolve()
        except OSError:
            return str(p)
        for prefix, base in ((_WS_PREFIX, self.root), (_ROOT_PREFIX, ROOT)):
            try:
                return prefix + rp.relative_to(base.resolve()).as_posix()
            except (ValueError, OSError):
                continue
        return str(p)

    def _from_stored_path(self, value: Any) -> Any:
        if not value or not isinstance(value, str):
            return value
        if value.startswith(_WS_PREFIX):
            return str(self.root / value[len(_WS_PREFIX):])
        if value.startswith(_ROOT_PREFIX):
            return str(ROOT / value[len(_ROOT_PREFIX):])
        return value

    # ---------- 会话清单 ----------
    def save_manifest(self, records: list[dict[str, Any]]) -> None:
        items = []
        for rec in records:
            item = {k: rec.get(k) for k in PERSIST_KEYS}
            for k in _PATH_KEYS:
                item[k] = self._to_stored_path(item.get(k))
            if isinstance(item.get("outputs"), dict):  # 导出成品路径同样相对化，工具文件夹搬家后仍能核对成品是否还在
                item["outputs"] = {k: self._to_stored_path(v) for k, v in item["outputs"].items()}
            items.append(item)
        payload = json.dumps(
            {"schema_version": SCHEMA_VERSION, "sessions": items},
            ensure_ascii=False,
            indent=1,
            default=_json_default,
        ).encode("utf-8")
        with self._io_lock:
            _atomic_write(self.manifest_path, payload)

    def load_manifest(self) -> list[dict[str, Any]]:
        if not self.manifest_path.is_file():
            return []
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            items = data.get("sessions") if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise ValueError("sessions 字段缺失")
        except Exception as e:
            bad = self.manifest_path.with_name(MANIFEST_NAME + ".bad")
            get_logger().warning("工作区清单损坏，已改名留档 %s: %s", bad.name, e)
            try:
                os.replace(self.manifest_path, bad)
            except OSError:
                pass
            return []
        out = []
        for item in items:
            if not isinstance(item, dict) or not _SID_RE.match(str(item.get("sid") or "")):
                continue
            rec = {k: item.get(k) for k in PERSIST_KEYS}
            for k in _PATH_KEYS:
                rec[k] = self._from_stored_path(rec.get(k))
            if isinstance(rec.get("outputs"), dict):
                rec["outputs"] = {k: self._from_stored_path(v) for k, v in rec["outputs"].items()}
            out.append(rec)
        return out

    # ---------- 预览图 ----------
    def write_previews(self, sid: str, previews: dict[str, bytes]) -> None:
        if not _SID_RE.match(sid):
            return
        d = self.previews_dir / sid
        try:
            with self._io_lock:
                d.mkdir(parents=True, exist_ok=True)
                for kind, data in previews.items():
                    if _KIND_RE.match(kind) and data:
                        _atomic_write(d / f"{kind}.png", data)
        except OSError as e:
            get_logger().warning("预览图保存失败 sid=%s: %s", sid, e)

    def read_preview(self, sid: str, kind: str) -> bytes | None:
        if not _SID_RE.match(sid) or not _KIND_RE.match(kind):
            return None
        p = self.previews_dir / sid / f"{kind}.png"
        try:
            return p.read_bytes() if p.is_file() else None
        except OSError:
            return None

    def drop_previews(self, sid: str) -> None:
        if _SID_RE.match(sid):
            shutil.rmtree(self.previews_dir / sid, ignore_errors=True)

    def prune_orphans(self, keep_sids: set[str], keep_files: set[str]) -> int:
        """删除清单里已不存在的会话留下的副本 / 蒙版 / 预览（上次异常退出时可能残留）。"""
        keep_norm = {os.path.normcase(os.path.abspath(p)) for p in keep_files if p}
        removed = 0
        for d in (self.sources_dir, self.mattes_dir):
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.is_file() and os.path.normcase(os.path.abspath(p)) not in keep_norm:
                    try:
                        p.unlink()
                        removed += 1
                    except OSError:
                        pass
        if self.previews_dir.is_dir():
            for p in self.previews_dir.iterdir():
                if p.is_dir() and p.name not in keep_sids:
                    shutil.rmtree(p, ignore_errors=True)
                    removed += 1
        return removed
