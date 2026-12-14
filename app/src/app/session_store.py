# -*- coding: utf-8 -*-
"""单图会话状态管理、预览缓存、单线程批处理队列与 SSE 事件总线。"""
from __future__ import annotations

from contextlib import contextmanager
import io
import json
import math
import queue
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.app.diagnostics import get_logger, get_process_memory_mb
from src.app.session_dedupe import bytes_sha1, clean_folder_label, file_sha1, redundant_duplicates
from src.app.workspace_persist import WorkspacePersist
from src.config_store import load_settings
from src.core.alpha_utils import ALPHA_TH, decon_and_clear_rgb
from src.core.output_index import apply_tuning, extract_tuning
from src.core.output_index import lookup as index_lookup
from src.core.output_index import outputs_present, record_export
from src.core.pipeline import collect_images, export_three_bmps, prepare_matte, render_all_from_matte
from src.paths import CACHE_DIR, OUTPUT_DIR, load_image_rgba, sanitize_stem

UPLOAD_DIR = CACHE_DIR / "uploads"
MATTE_CACHE_DIR = CACHE_DIR / "mattes"
PREVIEW_MAX_DIM = 1200
SPLIT_UNIT_H = 1024  # 2048 呼吸图基准单元高度，B1/B2 合法范围 [0, 1023]
SPLIT_MIN_GAP = 30  # 保证 b1 < b2 - 30
MASK_DIFF_TH = 2  # 预览尺度下与当前蒙版差异 > 2/255 才视为用户涂改
MASK_DILATE_PX = 3
# 全局工具栏 / 设置页参数：仅参与本次运行合并，不永久写进单图 rec["params"]，避免锁死全局设置
_GLOBAL_RUN_PARAM_KEYS = frozenset({
    "matting_model",
    "alpha_mode",
    "bottom_fade",
    "device_mode",
    "fade_start",
    "fade_end",
    "feather_512",
    "feather_1024",
    "feather_2048",
})


def _session_only_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """过滤全局工具栏/设置项，仅保留单图专属覆盖参数（如 bg_preset、pose_model 等）。"""
    if not isinstance(params, dict):
        return {}
    return {k: v for k, v in params.items() if k not in _GLOBAL_RUN_PARAM_KEYS}


def _encode_png(rgba: np.ndarray, max_dim: int | None = None) -> bytes:
    im = Image.fromarray(rgba, "RGBA")
    if max_dim and max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _write_matte_cache(path: Path, rgba: np.ndarray) -> None:
    """无损写出 RGBA 蒙版缓存（内存编码后按字节写入，中文路径安全）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"蒙版缓存编码失败: {path}")
    path.write_bytes(buf.tobytes())


def _read_matte_cache(path: Path) -> np.ndarray | None:
    try:
        bgra = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
        return None
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)


def _preview_alpha(alpha: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """按与 /image/mask 预览完全相同的方式（thumbnail 1200 BILINEAR）缩小，再对齐到提交尺寸。"""
    im = Image.fromarray(alpha, "L")
    if max(im.size) > PREVIEW_MAX_DIM:
        im.thumbnail((PREVIEW_MAX_DIM, PREVIEW_MAX_DIM), Image.BILINEAR)
    if im.size != size_wh:
        im = im.resize(size_wh, Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def merge_preview_mask(orig_alpha: np.ndarray, sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """只在用户实际涂改的像素（与当前蒙版预览差异 > 阈值，适当膨胀）用放大后的新蒙版替换原分辨率 alpha。"""
    h0, w0 = orig_alpha.shape[:2]
    if sub.shape[:2] == (h0, w0):
        diff = cv2.absdiff(orig_alpha, sub) > MASK_DIFF_TH
        up = sub
    else:
        hs, ws = sub.shape[:2]
        cur = _preview_alpha(orig_alpha, (ws, hs))
        diff_small = (cv2.absdiff(cur, sub) > MASK_DIFF_TH).astype(np.uint8)
        k = 2 * MASK_DILATE_PX + 1
        diff_small = cv2.dilate(diff_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        diff = cv2.resize(diff_small, (w0, h0), interpolation=cv2.INTER_NEAREST) > 0
        up = cv2.resize(sub, (w0, h0), interpolation=cv2.INTER_LINEAR)
    out = orig_alpha.copy()
    out[diff] = up[diff]
    return out, diff


def _clamp_split(b1: Any, b2: Any, moved: str) -> tuple[float | None, float | None]:
    """服务端夹紧手动 B1/B2：范围 [0, 1023] 且 b1 < b2 - 30（冲突时优先挪动本次未修改的那条线）。"""
    vals: list[float | None] = []
    for v in (b1, b2):
        if v is None:
            vals.append(None)
            continue
        f = float(v)
        if not math.isfinite(f):
            raise ValueError("B1/B2 切分线必须是有限数值")
        vals.append(min(float(SPLIT_UNIT_H - 1), max(0.0, f)))
    c1, c2 = vals
    if c1 is not None and c2 is not None and not c1 < c2 - SPLIT_MIN_GAP:
        gap = SPLIT_MIN_GAP + 1.0
        if moved == "b2":
            c1 = c2 - gap
            if c1 < 0.0:
                c1, c2 = 0.0, gap
        else:
            c2 = c1 + gap
            if c2 > SPLIT_UNIT_H - 1:
                c2 = float(SPLIT_UNIT_H - 1)
                c1 = c2 - gap
    return c1, c2


class SessionStore:
    """线程安全的会话与后台任务队列管理器。

    workspace_dir 非空时开启自动保存：上传副本、蒙版、预览与会话清单写入该目录，
    下次启动调用 restore_workspace() 原样恢复；为空时（单元测试 / CLI）仅用临时缓存目录。
    """

    def __init__(self, workspace_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._regen_lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._subscribers: list[queue.Queue[str]] = []
        self._cancel_flag = threading.Event()
        self._pending_jobs = 0  # 入队 +1、处理完/被取消 -1，避免 get() 与标志位之间的竞态窗口
        self._active_sync_ops = 0  # 同步重抠/微调/蒙版/导出活跃计数，防止看门狗误杀
        self._ws = WorkspacePersist(workspace_dir) if workspace_dir else None
        self._upload_dir = self._ws.sources_dir if self._ws else UPLOAD_DIR
        self._matte_dir = self._ws.mattes_dir if self._ws else MATTE_CACHE_DIR
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="san14-worker")
        self._worker.start()

    @contextmanager
    def _track_sync_op(self):
        with self._lock:
            self._active_sync_ops += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_sync_ops = max(0, self._active_sync_ops - 1)

    def has_active_tasks(self) -> bool:
        with self._lock:
            return self._pending_jobs > 0 or self._active_sync_ops > 0

    def _is_alive(self, sid: str, rec: dict[str, Any]) -> bool:
        """校验会话仍在队列中且未被删除/重建（调用方需持锁）。"""
        return self._sessions.get(sid) is rec

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        msg = f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def _unique_stem(self, stem: str, *, allow_existing_stem: str | None = None) -> str:
        """同名素材或与 output 已有成品撞名时分配 _2、_3…，防止静默覆盖旧成品。调用方需持锁。"""
        taken = {sanitize_stem(r["stem"]).lower() for r in self._sessions.values()}
        allow_key = sanitize_stem(allow_existing_stem).lower() if allow_existing_stem else None
        out_dir = self._default_out_dir()

        def _disk_occupied(safe_name: str) -> bool:
            if allow_key is not None and safe_name.lower() == allow_key:
                return False
            return any((out_dir / f"{safe_name}_{sz}.bmp").is_file() for sz in ("512", "1024", "2048"))

        cand, n = stem, 2
        while True:
            safe = sanitize_stem(cand)
            if safe.lower() not in taken and not _disk_occupied(safe):
                return cand
            cand = f"{stem}_{n}"
            n += 1

    @staticmethod
    def _blank_record(sid: str, name: str, src_path: str) -> dict[str, Any]:
        return {
            "sid": sid,
            "name": name,
            "stem": Path(name).stem,
            "src_path": src_path,
            "src_missing": False,  # 原图是否已从磁盘移走（轻量缓存标记，避免 list_sessions 高频 stat）
            "src_sha1": None,  # 原图内容指纹，用于加入时去重
            "src_folder": "",  # 来源文件夹显示名（队列按它分组）
            "status": "pending",  # pending | running | ready | exported | error
            "error": "",
            "src_rgb": None,
            "matte_rgba": None,
            "matte_cache": None,
            "src_size": [0, 0],
            "rendered": None,
            "previews": {},
            "matting_info": {},
            "align_info": {},
            "info_1024": {},
            "info_2048": {},
            "face_override": None,
            "override_512": None,
            "override_1024": None,
            "override_2048": None,
            "b1_override": None,
            "b2_override": None,
            "params": {},
            "outputs": {},
        }

    @staticmethod
    def _tune_kwargs(rec: dict[str, Any]) -> dict[str, Any]:
        """render_all_from_matte 所需的全部手动微调参数（调用方需持锁）。"""
        return {
            "face_override": rec["face_override"],
            "override_512": rec["override_512"],
            "override_1024": rec["override_1024"],
            "override_2048": rec.get("override_2048"),
            "b1_override": rec["b1_override"],
            "b2_override": rec["b2_override"],
        }

    def _find_by_sha1(self, sha1: str | None) -> dict[str, Any] | None:
        """调用方需持锁。"""
        if not sha1:
            return None
        for sid in self._order:
            rec = self._sessions.get(sid)
            if rec and rec.get("src_sha1") == sha1:
                return rec
        return None

    @staticmethod
    def _default_out_dir() -> Path:
        return Path(load_settings().get("output_dir") or OUTPUT_DIR)

    @staticmethod
    def _rec_out_dir(rec: dict[str, Any]) -> Path:
        return Path({**load_settings(), **rec["params"]}.get("output_dir") or OUTPUT_DIR)

    def _check_known(
        self, sha1: str | None, name: str, *, force: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """检查是否重复/已导出，返回 (拦截响应或 None, output 索引记录或 None)。

        队列里已有同一张图始终返回 duplicate=True；
        output 索引里有完整成品时，force=False 拦截返回 already_done=True，force=True 放行返工并带出原记录。
        """
        with self._lock:
            existing = self._find_by_sha1(sha1)
            if existing is not None:
                return {**self._public_view(existing), "duplicate": True, "already_done": False}, None
        done = index_lookup(self._default_out_dir(), sha1)
        if done and done["complete"] and not force:
            return {"sid": None, "name": name, "stem": done["stem"], "duplicate": False, "already_done": True}, done
        return None, done

    def _record_export(self, rec: dict[str, Any], out_dir: Path, outputs: dict[str, str]) -> None:
        try:
            record_export(
                out_dir,
                rec.get("src_sha1"),
                sanitize_stem(rec["stem"]),
                outputs,
                rec["name"],
                tuning=extract_tuning(rec),
            )
        except Exception as e:
            get_logger().warning("output 导出索引写入失败: %s", e)

    def _sync_export_status(self, rec: dict[str, Any]) -> bool:
        """已导出但 output 里的成品被删了：视为未完成。调用方需持锁；状态有变化返回 True。"""
        if rec["status"] != "exported" or outputs_present(rec.get("outputs")):
            return False
        rec["status"] = "ready" if (rec["matte_rgba"] is not None or rec.get("matte_cache")) else "pending"
        return True

    def add_file(
        self,
        src_path: Path,
        display_name: str | None = None,
        folder: str = "",
        sha1: str | None = None,
        force: bool = False,
        _defer_save: bool = False,
    ) -> dict[str, Any]:
        """加入一张素材。队列里已有同一张图返回已有会话（duplicate=True）；
        output 里已有它的完整成品时默认不进队列（already_done=True），force=True 放行返工并沿用原成品名与微调。"""
        sha1 = sha1 or file_sha1(src_path)
        name = display_name or src_path.name
        known, done = self._check_known(sha1, name, force=force)
        if known is not None:
            return known
        with self._lock:
            existing = self._find_by_sha1(sha1)
            if existing is not None:
                return {**self._public_view(existing), "duplicate": True, "already_done": False}
            sid = uuid.uuid4().hex[:12]
            rec = self._blank_record(sid, name, str(src_path))
            rec["src_sha1"] = sha1
            rec["src_folder"] = clean_folder_label(folder)
            rework_stem = str(done.get("stem") or "") if done else ""
            allow_stem = rework_stem or None
            preferred_stem = rework_stem if (force and done and done["complete"] and rework_stem) else rec["stem"]
            rec["stem"] = self._unique_stem(preferred_stem, allow_existing_stem=allow_stem)
            tuning_restored = apply_tuning(rec, done.get("tuning") if done else None)
            self._sessions[sid] = rec
            self._order.append(sid)
            pub = self._public_view(rec)
        if not _defer_save:
            self._save_manifest()
        return {**pub, "duplicate": False, "already_done": False, "tuning_restored": tuning_restored}

    def add_uploaded_bytes(
        self, filename: str, raw: bytes, folder: str = "", force: bool = False
    ) -> dict[str, Any]:
        sha1 = bytes_sha1(raw)
        safe_name = Path(filename).name or f"upload_{uuid.uuid4().hex[:6]}.png"
        known, _ = self._check_known(sha1, safe_name, force=force)
        if known is not None:
            return known
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        dst = self._upload_dir / f"{uuid.uuid4().hex[:6]}_{safe_name}"
        dst.write_bytes(raw)
        # 展示名使用原始文件名（不带随机前缀）
        rec = self.add_file(dst, display_name=safe_name, folder=folder, sha1=sha1, force=force)
        if rec.get("duplicate") or rec.get("already_done"):  # 并发上传同一张图时，后到的那份副本不留
            dst.unlink(missing_ok=True)
        return rec

    def scan_folder(self, folder: Path, force: bool = False) -> tuple[list[dict[str, Any]], int, int]:
        """递归扫描目录加入素材，返回 (新加入的会话, 已在队列中跳过的张数, output 里已有成品跳过的张数)。"""
        added, dup, done = [], 0, 0
        root_name = folder.name
        for p in collect_images(folder):
            try:
                rel_parent = p.relative_to(folder).parent.as_posix()
            except ValueError:
                rel_parent = "."
            if rel_parent in ("", "."):
                sub_folder = root_name
            else:
                sub_folder = f"{root_name}/{rel_parent}" if root_name else rel_parent
            rec = self.add_file(p, folder=sub_folder, force=force, _defer_save=True)
            if rec.get("duplicate"):
                dup += 1
            elif rec.get("already_done"):
                done += 1
            else:
                added.append(rec)
        if added:
            self._save_manifest()
        return added, dup, done

    def remove_duplicates(self) -> list[str]:
        """移除内容重复的会话，每组只保留进度最多的一份；返回被移除的 sid。"""
        with self._lock:
            recs = [self._sessions[sid] for sid in self._order if sid in self._sessions]
            drop = redundant_duplicates(recs)
        for sid in drop:
            self.delete_session(sid)
        return drop

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            recs = [self._sessions[sid] for sid in self._order if sid in self._sessions]
            changed = [self._sync_export_status(r) for r in recs]
            out = [self._public_view(r) for r in recs]
        if any(changed):
            self._save_manifest()
        return out

    def get_session(self, sid: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._sessions.get(sid)
            return self._public_view(rec) if rec else None

    @staticmethod
    def _drop_matte_cache(rec: dict[str, Any]) -> None:
        cache = rec.get("matte_cache")
        rec["matte_cache"] = None
        if cache:
            try:
                Path(cache).unlink(missing_ok=True)
            except OSError:
                pass

    def _release_files(self, rec: dict[str, Any]) -> None:
        """删除会话自身的上传副本、蒙版缓存与预览（不动用户 input 目录里的原图）。"""
        self._drop_matte_cache(rec)
        try:
            src = Path(rec["src_path"])
            if src.resolve().is_relative_to(self._upload_dir.resolve()):
                src.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        if self._ws:
            self._ws.drop_previews(rec["sid"])

    def delete_session(self, sid: str) -> bool:
        with self._lock:
            rec = self._sessions.pop(sid, None)
            if rec is None:
                return False
            if sid in self._order:
                self._order.remove(sid)
        self._release_files(rec)
        self._save_manifest()
        return True

    def clear_all(self) -> None:
        self.cancel_batch()
        with self._lock:
            recs = list(self._sessions.values())
            self._sessions.clear()
            self._order.clear()
        for rec in recs:
            self._release_files(rec)
        self._save_manifest()

    # ---------- 工作区自动保存 / 恢复 ----------
    def _save_manifest(self) -> None:
        if not self._ws:
            return
        try:
            with self._lock:
                snapshot = [dict(self._sessions[sid]) for sid in self._order if sid in self._sessions]
                self._ws.save_manifest(snapshot)
        except Exception as e:
            get_logger().warning("工作区清单保存失败: %s", e)

    def _persist_matte(self, sid: str) -> None:
        """自动保存模式下把当前内存蒙版落盘（含细抠修改），下次启动无需重新抠图。"""
        if not self._ws:
            return
        with self._lock:
            rec = self._sessions.get(sid)
            matte = rec["matte_rgba"] if rec else None
        if matte is None:
            return
        path = self._matte_dir / f"{sid}.png"
        try:
            _write_matte_cache(path, matte)
        except Exception as e:
            get_logger().warning("蒙版保存失败 sid=%s: %s", sid, e)
            return
        with self._lock:
            if rec is self._sessions.get(sid) and rec["matte_rgba"] is matte:
                rec["matte_cache"] = str(path)

    def restore_workspace(self) -> int:
        """启动时从工作区清单恢复素材队列；返回恢复的会话数。"""
        if not self._ws:
            return 0
        self._ws.ensure_dirs()
        restored = 0
        keep_files: set[str] = set()
        with self._lock:
            for item in self._ws.load_manifest():
                sid = item["sid"]
                if sid in self._sessions or not item.get("name") or not item.get("src_path"):
                    continue
                rec = self._blank_record(sid, str(item["name"]), str(item["src_path"]))
                for k, v in item.items():
                    if k in rec and v is not None:
                        rec[k] = v
                rec["params"] = _session_only_params(rec.get("params"))
                src_ok = Path(rec["src_path"]).is_file()
                rec["src_missing"] = not src_ok
                cache = rec.get("matte_cache")
                if not (cache and Path(cache).is_file()):
                    rec["matte_cache"] = None
                if rec["matte_cache"]:
                    rec["status"] = rec["status"] if rec["status"] in ("ready", "exported") else "ready"
                    rec["error"] = ""
                elif not src_ok:
                    rec["status"] = "error"
                    rec["error"] = f"原图文件已不存在: {rec['src_path']}"
                else:
                    rec["status"] = "pending"
                    rec["error"] = ""
                if src_ok and not rec.get("src_sha1"):
                    rec["src_sha1"] = file_sha1(rec["src_path"])  # v2.0 早期清单没有指纹，恢复时补算
                orig_stem = str(rec["stem"] or Path(rec["name"]).stem)
                rec["stem"] = self._unique_stem(orig_stem, allow_existing_stem=orig_stem)
                self._sessions[sid] = rec
                self._order.append(sid)
                keep_files.update(p for p in (rec["src_path"], rec["matte_cache"]) if p)
                restored += 1
            keep_sids = set(self._order)
            for sid in self._order:
                self._sync_export_status(self._sessions[sid])
            exported = [dict(self._sessions[sid]) for sid in self._order if self._sessions[sid]["status"] == "exported"]
        self._ws.prune_orphans(keep_sids, keep_files)
        # 把当前队列里已导出的图补登进 output 索引（含旧条目缺微调配方时补齐；更早清空过的旧成品不追溯）
        for rec in exported:
            known = index_lookup(self._rec_out_dir(rec), rec.get("src_sha1"))
            need_tuning = bool(extract_tuning(rec)) and not (known and known.get("tuning"))
            if not known or not known["complete"] or need_tuning:
                self._record_export(rec, self._rec_out_dir(rec), rec["outputs"])
        self._save_manifest()
        if restored:
            get_logger().info("已从工作区恢复 %d 个素材会话", restored)
        return restored

    def _public_view(self, rec: dict[str, Any]) -> dict[str, Any]:
        if rec["src_rgb"] is not None:
            h, w = rec["src_rgb"].shape[:2]
        else:
            w, h = rec.get("src_size") or (0, 0)
        return {
            "sid": rec["sid"],
            "name": rec["name"],
            "stem": rec["stem"],
            "src_folder": rec.get("src_folder") or "",
            "src_sha1": rec.get("src_sha1") or "",
            "src_size": [w, h],
            "status": rec["status"],
            "error": rec["error"],
            "matting_info": rec["matting_info"],
            "align_info": rec["align_info"],
            "info_1024": rec["info_1024"],
            "info_2048": rec["info_2048"],
            "face_override": rec["face_override"],
            "override_512": rec["override_512"],
            "override_1024": rec["override_1024"],
            "override_2048": rec.get("override_2048"),
            "b1_override": rec["b1_override"],
            "b2_override": rec["b2_override"],
            "params": rec["params"],
            "outputs": rec["outputs"],
            "has_matte": rec["matte_rgba"] is not None or bool(rec.get("matte_cache")),
            "src_missing": bool(rec.get("src_missing", False)),
        }

    def _ensure_arrays(self, sid: str) -> bool:
        """批处理导出后大数组已释放：按需从缓存懒加载蒙版、从原图重读 RGB（原图移走时回退使用蒙版 RGB）。"""
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec:
                return False
            if rec["src_rgb"] is not None and rec["matte_rgba"] is not None:
                return True
            cache = rec.get("matte_cache")
            src_path = rec["src_path"]
        if not cache or not Path(cache).is_file():
            return False
        matte = _read_matte_cache(Path(cache))
        if matte is None:
            return False
        src_missing = False
        if src_path and Path(src_path).is_file():
            src_rgb = load_image_rgba(src_path)[:, :, :3].copy()
            if src_rgb.shape[:2] != matte.shape[:2]:
                get_logger().warning("蒙版缓存与原图尺寸不一致，将重新抠图: %s", src_path)
                return False
        else:
            src_missing = True
            src_rgb = matte[:, :, :3].copy()
        with self._lock:
            if rec.get("matte_cache") != cache:
                return rec["src_rgb"] is not None and rec["matte_rgba"] is not None
            rec["src_missing"] = src_missing
            if rec["matte_rgba"] is None or rec["src_rgb"] is None:
                rec["src_rgb"] = src_rgb
                rec["matte_rgba"] = matte
        return True

    def enqueue_batch(
        self,
        sids: list[str] | None,
        params: dict[str, Any] | None = None,
        export: bool = True,
        rematte: bool = True,
    ) -> int:
        """rematte=True：「全部生成」强制重新抠图覆盖（保留微调参数）；False：「继续生成未完成」沿用已有蒙版。"""
        self._cancel_flag.clear()
        with self._lock:
            targets = sids if sids else [sid for sid in self._order if self._sessions[sid]["status"] in ("pending", "error")]
        count = 0
        for sid in targets:
            with self._lock:
                if sid not in self._sessions:
                    continue
                self._sessions[sid]["status"] = "pending"
                self._sessions[sid]["error"] = ""
                self._pending_jobs += 1
                self._queue.put({"type": "process", "sid": sid, "params": dict(params or {}), "export": export, "rematte": rematte})
            count += 1
        return count

    def cancel_batch(self) -> None:
        self._cancel_flag.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                self._pending_jobs = max(0, self._pending_jobs - 1)
            self._queue.task_done()
        self._emit("batch_cancelled", {"ok": True})

    def _refresh_previews(self, rec: dict[str, Any]) -> None:
        rnd = rec.get("rendered_temp") or rec["rendered"]
        out512 = rnd["out_512"]
        out2048 = rnd["out_2048"]
        rgb512 = np.dstack([out512[:, :, :3], np.full(out512.shape[:2], 255, dtype=np.uint8)])
        rgb2048 = np.dstack([out2048[:, :, :3], np.full(out2048.shape[:2], 255, dtype=np.uint8)])
        rec["previews"] = {
            "source": _encode_png(np.dstack([rec["src_rgb"], np.full(rec["src_rgb"].shape[:2], 255, np.uint8)]), max_dim=PREVIEW_MAX_DIM),
            "matte": _encode_png(rec["matte_rgba"], max_dim=PREVIEW_MAX_DIM),
            "mask": _encode_png(
                np.dstack([rec["matte_rgba"][:, :, 3]] * 3 + [np.full(rec["matte_rgba"].shape[:2], 255, np.uint8)]),
                max_dim=PREVIEW_MAX_DIM,
            ),
            "preview_512": _encode_png(out512),
            "preview_512_rgb": _encode_png(rgb512),
            "preview_1024": _encode_png(rnd["out_1024"], max_dim=768),
            "preview_2048": _encode_png(out2048, max_dim=1280),
            "preview_2048_rgb": _encode_png(rgb2048, max_dim=1280),
            "unit_2048": _encode_png(rnd["unit_2048"]),
        }
        if self._ws:
            self._ws.write_previews(rec["sid"], rec["previews"])

    def _reuse_existing_matte(self, sid: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        """「继续生成未完成」：已有蒙版（生成过、细抠过或从工作区恢复）就直接沿用，只按当前微调出图导出。"""
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec or (rec["matte_rgba"] is None and not rec.get("matte_cache")):
                return None
        if not self._ensure_arrays(sid):
            return None
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec or rec["src_rgb"] is None or rec["matte_rgba"] is None:
                return None
            return rec["src_rgb"], rec["matte_rgba"], dict(rec["matting_info"])

    def _run_process(self, sid: str, params: dict[str, Any], export: bool, rematte: bool = True) -> None:
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec:
                return
            rec["status"] = "running"
            persisted = _session_only_params(params)
            if persisted:
                rec["params"] = {**rec["params"], **persisted}
            merged_params = {**load_settings(), **rec["params"], **(params or {})}
            src_path = Path(rec["src_path"])
        self._emit("session_update", {"sid": sid, "status": "running", "stage": "matting"})

        try:
            reused = None if rematte else self._reuse_existing_matte(sid)
            if reused is not None:
                src_rgb, matte_rgba, mat_info = reused
                get_logger().info("沿用已有蒙版，跳过重新抠图: %s", src_path.name)
            else:
                src_rgb, matte_rgba, mat_info = prepare_matte(
                    src_path,
                    model_id=merged_params.get("matting_model"),
                    alpha_mode=str(merged_params.get("alpha_mode", "auto")),
                    device_mode=str(merged_params.get("device_mode", "auto")),
                )
            with self._lock:
                if not self._is_alive(sid, rec):
                    return
                tune = self._tune_kwargs(rec)
            self._emit("session_update", {"sid": sid, "status": "running", "stage": "rendering"})
            rendered = render_all_from_matte(
                src_rgb,
                matte_rgba,
                params=merged_params,
                has_orig_bg=bool(mat_info.get("has_orig_bg", True)),
                **tune,
            )
            outputs: dict[str, str] = {}
            cache_path: Path | None = None
            if export:
                with self._lock:
                    if not self._is_alive(sid, rec):
                        return
                    stem = rec["stem"]
                out_dir = Path(merged_params.get("output_dir") or OUTPUT_DIR)
                outputs = export_three_bmps(out_dir, stem, rendered)
                with self._lock:
                    if not self._is_alive(sid, rec):
                        return
                self._record_export(rec, out_dir, outputs)
            if export or self._ws:
                with self._lock:
                    if not self._is_alive(sid, rec):
                        return
                # 蒙版落盘：批处理导出后释放大数组、预览/重算/细抠时再懒加载；自动保存模式下供下次启动恢复
                cache_path = self._matte_dir / f"{sid}.png"
                try:
                    _write_matte_cache(cache_path, matte_rgba)
                except Exception as ce:
                    get_logger().warning("蒙版缓存写入失败，保留内存副本: %s", ce)
                    cache_path = None

            with self._lock:
                if not self._is_alive(sid, rec):
                    if cache_path is not None:
                        try:
                            cache_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    return
                if rec.get("matte_cache") and rec.get("matte_cache") != (str(cache_path) if cache_path else None):
                    self._drop_matte_cache(rec)
                rec["src_rgb"] = src_rgb
                rec["matte_rgba"] = matte_rgba
                rec["src_size"] = [int(src_rgb.shape[1]), int(src_rgb.shape[0])]
                rec["rendered"] = None  # 批处理导出后释放 512/1024/2048 原始大数组，避免多图堆积内存
                rec["matting_info"] = mat_info
                rec["align_info"] = rendered["align_info"]
                rec["info_1024"] = rendered["info_1024"]
                rec["info_2048"] = rendered["info_2048"]
                rec["outputs"] = outputs
                rec["status"] = "exported" if export else "ready"
                rec["rendered_temp"] = rendered
                self._refresh_previews(rec)
                rec.pop("rendered_temp", None)
                if not export:
                    rec["rendered"] = rendered
                if cache_path is not None:
                    rec["matte_cache"] = str(cache_path)
                    if export:
                        rec["src_rgb"] = None
                        rec["matte_rgba"] = None
                pub = self._public_view(rec)
            del src_rgb, matte_rgba
            self._save_manifest()
            ws_mb, pm_mb = get_process_memory_mb()
            get_logger().info(
                "完成 %s | model=%s(%.2fs, %s) | align=%s | 2048 B1=%.1f B2=%.1f (%s) | RAM WS=%.0fMB PM=%.0fMB",
                rec["name"],
                mat_info.get("model_id"),
                mat_info.get("elapsed_s", 0.0),
                mat_info.get("device_label") or mat_info.get("provider") or "auto",
                rendered["align_info"].get("method"),
                rendered["info_2048"].get("B1", 0.0),
                rendered["info_2048"].get("B2", 0.0),
                rendered["info_2048"].get("source"),
                ws_mb,
                pm_mb,
            )
            with self._lock:
                if not self._is_alive(sid, rec):
                    return
            self._emit("session_done", pub)
        except Exception as e:
            get_logger().exception("处理素材失败 %s", src_path)
            with self._lock:
                if not self._is_alive(sid, rec):
                    return
                rec["status"] = "error"
                rec["error"] = str(e)
                pub = self._public_view(rec)
            self._save_manifest()
            self._emit("session_error", pub)

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if self._cancel_flag.is_set():
                    continue
                if job["type"] == "process":
                    self._run_process(job["sid"], job["params"], job["export"], job.get("rematte", True))
            except Exception:
                get_logger().exception("批处理工作线程异常")
            finally:
                with self._lock:
                    self._pending_jobs = max(0, self._pending_jobs - 1)
                self._queue.task_done()

    def rematte_sync(self, sid: str, params: dict[str, Any]) -> dict[str, Any]:
        """立即切换抠图模型/策略重新抠图并刷新三视图。"""
        with self._track_sync_op():
            with self._lock:
                rec = self._sessions.get(sid)
                if not rec:
                    raise KeyError("会话不存在")
                persisted = _session_only_params(params)
                merged = {**load_settings(), **rec["params"], **(params or {})}
                src_path = Path(rec["src_path"])
                tune = self._tune_kwargs(rec)

            src_rgb, matte_rgba, mat_info = prepare_matte(
                src_path,
                model_id=merged.get("matting_model"),
                alpha_mode=str(merged.get("alpha_mode", "force")),
                device_mode=str(merged.get("device_mode", "auto")),
            )
            rendered = render_all_from_matte(
                src_rgb,
                matte_rgba,
                params=merged,
                has_orig_bg=bool(mat_info.get("has_orig_bg", True)),
                **tune,
            )
            with self._lock:
                if not self._is_alive(sid, rec):
                    raise KeyError("会话不存在")
                if persisted:
                    rec["params"] = {**rec["params"], **persisted}
                self._drop_matte_cache(rec)
                rec["src_rgb"] = src_rgb
                rec["matte_rgba"] = matte_rgba
                rec["src_missing"] = False
                rec["src_size"] = [int(src_rgb.shape[1]), int(src_rgb.shape[0])]
                rec["rendered"] = rendered
                rec["matting_info"] = mat_info
                rec["align_info"] = rendered["align_info"]
                rec["info_1024"] = rendered["info_1024"]
                rec["info_2048"] = rendered["info_2048"]
                rec["status"] = "ready"
                rec["error"] = ""
                self._refresh_previews(rec)
            self._persist_matte(sid)
            self._save_manifest()
            with self._lock:
                return self._public_view(rec)

    def recompute_sync(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        """复用已缓存抠图蒙版，秒级重算对齐、B1/B2 切分与羽化（渲染成功后再提交参数，防止越界残留）。"""
        with self._track_sync_op():
            self._ensure_arrays(sid)
            need_matte = False
            src_path: Path | None = None
            init_merged: dict[str, Any] = {}
            with self._lock:
                rec = self._sessions.get(sid)
                if not rec:
                    raise KeyError("会话不存在")
                if rec["matte_rgba"] is None or rec["src_rgb"] is None:
                    need_matte = True
                    src_path = Path(rec["src_path"])
                    init_merged = {**load_settings(), **rec["params"]}

            if need_matte and src_path is not None:
                src_rgb_new, matte_new, mat_info_new = prepare_matte(
                    src_path,
                    model_id=init_merged.get("matting_model"),
                    alpha_mode="auto",
                    device_mode=str(init_merged.get("device_mode", "auto")),
                )
                with self._lock:
                    rec = self._sessions.get(sid)
                    if not rec:
                        raise KeyError("会话不存在")
                    if rec["matte_rgba"] is None or rec["src_rgb"] is None:
                        self._drop_matte_cache(rec)
                        rec["src_rgb"] = src_rgb_new
                        rec["matte_rgba"] = matte_new
                        rec["src_missing"] = False
                        rec["matting_info"] = mat_info_new
                self._persist_matte(sid)

            with self._lock:
                rec = self._sessions.get(sid)
                if not rec:
                    raise KeyError("会话不存在")
                next_tune = self._tune_kwargs(rec)
                for key in ("face_override", "override_512", "override_1024", "override_2048"):
                    if key in body:
                        next_tune[key] = body[key]
                has_split = "b1_override" in body or "b2_override" in body
                if has_split:
                    b1 = body["b1_override"] if "b1_override" in body else next_tune["b1_override"]
                    b2 = body["b2_override"] if "b2_override" in body else next_tune["b2_override"]
                    moved = "b2" if "b2_override" in body and "b1_override" not in body else "b1"
                    next_tune["b1_override"], next_tune["b2_override"] = _clamp_split(b1, b2, moved)
                req_params = body["params"] if isinstance(body.get("params"), dict) else {}
                persisted = _session_only_params(req_params)
                merged = {**load_settings(), **rec["params"], **req_params}
                src_rgb = rec["src_rgb"]
                matte_rgba = rec["matte_rgba"]
                has_orig_bg = bool((rec.get("matting_info") or {}).get("has_orig_bg", True))

            rendered = render_all_from_matte(
                src_rgb,
                matte_rgba,
                params=merged,
                has_orig_bg=has_orig_bg,
                **next_tune,
            )
            with self._lock:
                if not self._is_alive(sid, rec):
                    raise KeyError("会话不存在")
                for key in ("face_override", "override_512", "override_1024", "override_2048"):
                    if key in body:
                        rec[key] = next_tune[key]
                if has_split:
                    rec["b1_override"] = next_tune["b1_override"]
                    rec["b2_override"] = next_tune["b2_override"]
                if persisted:
                    rec["params"] = {**rec["params"], **persisted}
                rec["rendered"] = rendered
                rec["align_info"] = rendered["align_info"]
                rec["info_1024"] = rendered["info_1024"]
                rec["info_2048"] = rendered["info_2048"]
                rec["status"] = "ready"
                rec["error"] = ""
                self._refresh_previews(rec)
                pub = self._public_view(rec)
            self._save_manifest()
            return pub

    def update_mask_sync(self, sid: str, mask_png_bytes: bytes) -> dict[str, Any]:
        """接收细抠画板提交的预览尺度蒙版，仅替换涂改区域后去污并即时重算三视图。"""
        with self._track_sync_op():
            self._ensure_arrays(sid)
            with self._lock:
                rec = self._sessions.get(sid)
                if not rec or rec["src_rgb"] is None:
                    raise KeyError("会话未就绪")
                src_rgb = rec["src_rgb"]
                orig_matte = rec["matte_rgba"]
                h0, w0 = src_rgb.shape[:2]

            im = Image.open(io.BytesIO(mask_png_bytes))
            if im.mode in ("RGBA", "LA"):
                arr = np.array(im.convert("RGBA"), dtype=np.uint8)[:, :, 3]
            else:
                arr = np.array(im.convert("L"), dtype=np.uint8)

            if orig_matte is not None and orig_matte.shape[:2] == (h0, w0):
                new_alpha, changed = merge_preview_mask(orig_matte[:, :, 3], arr)
            else:
                new_alpha = arr if arr.shape[:2] == (h0, w0) else cv2.resize(arr, (w0, h0), interpolation=cv2.INTER_LINEAR)
                changed = None
            if not (new_alpha > ALPHA_TH).any():
                raise ValueError("蒙版全空，请保留至少一部分前景主体")

            new_matte = decon_and_clear_rgb(np.dstack([src_rgb, new_alpha]), alpha_th=1, unmix_fg=True)
            if changed is not None:
                keep = ~changed
                new_matte[keep] = orig_matte[keep]  # 未涂改区域逐像素保留原分辨率蒙版
            with self._lock:
                if not self._is_alive(sid, rec):
                    raise KeyError("会话不存在")
                self._drop_matte_cache(rec)
                rec["matte_rgba"] = new_matte
                rec["matting_info"] = {**rec["matting_info"], "edited_manually": True}
            self._persist_matte(sid)
            return self.recompute_sync(sid, {})

    def get_rendered_arrays(self, sid: str) -> tuple[dict[str, np.ndarray], str]:
        """获取指定会话的 512/1024/2048 RGBA 成品数组（必要时从蒙版缓存懒重算），返回 (rendered, display_name)。"""
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec or (rec.get("matte_rgba") is None and not rec.get("matte_cache")):
                raise KeyError("尚未生成预览，请先点击「继续生成未完成」或处理该图片")
            cfg = {**load_settings(), **rec["params"]}
            rnd = rec["rendered"]
            name = rec["name"]
        if rnd is None:
            if not self._ensure_arrays(sid):
                raise KeyError("蒙版缓存已失效，请重新处理该素材")
            with self._lock:
                rec = self._sessions.get(sid)
                if not rec or rec["src_rgb"] is None or rec["matte_rgba"] is None:
                    raise KeyError("会话数据不可用，请重新处理该素材")
                src_rgb, matte_rgba = rec["src_rgb"], rec["matte_rgba"]
                tune = self._tune_kwargs(rec)
                has_orig_bg = bool((rec.get("matting_info") or {}).get("has_orig_bg", True))
            rnd = render_all_from_matte(
                src_rgb,
                matte_rgba,
                params=cfg,
                has_orig_bg=has_orig_bg,
                **tune,
            )
        return rnd, name

    def export_sync(self, sid: str) -> dict[str, Any]:
        with self._track_sync_op():
            rnd, _ = self.get_rendered_arrays(sid)
            with self._lock:
                rec = self._sessions.get(sid)
                if not rec:
                    raise KeyError("会话不存在")
                cfg = {**load_settings(), **rec["params"]}
                stem = rec["stem"]
            out_dir = Path(cfg.get("output_dir") or OUTPUT_DIR)
            outputs = export_three_bmps(out_dir, stem, rnd)
            self._record_export(rec, out_dir, outputs)
            with self._lock:
                if not self._is_alive(sid, rec):
                    raise KeyError("会话不存在")
                rec["outputs"] = outputs
                rec["status"] = "exported"
                pub = self._public_view(rec)
            self._save_manifest()
            return pub

    def _regen_previews(self, sid: str) -> None:
        """恢复的会话若预览文件缺失：从蒙版缓存重算一次三视图预览。"""
        try:
            rnd, _ = self.get_rendered_arrays(sid)
            if not self._ensure_arrays(sid):
                return
        except Exception as e:
            get_logger().warning("恢复会话预览失败 sid=%s: %s", sid, e)
            return
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec or rec["src_rgb"] is None or rec["matte_rgba"] is None:
                return
            rec["rendered_temp"] = rnd
            try:
                self._refresh_previews(rec)
            finally:
                rec.pop("rendered_temp", None)

    def get_image_bytes(self, sid: str, kind: str) -> bytes | None:
        thumb_src: str | None = None
        with self._lock:
            rec = self._sessions.get(sid)
            if not rec:
                return None
            if kind in rec["previews"]:
                return rec["previews"][kind]
            if kind == "source_raw" and rec["src_path"]:
                if Path(rec["src_path"]).is_file():
                    rgba = load_image_rgba(rec["src_path"])
                    return _encode_png(rgba, max_dim=PREVIEW_MAX_DIM)
            if kind == "source_thumb":
                thumb_src = rec["src_path"] or None
            can_restore = bool(self._ws and rec.get("matte_cache"))
        if kind == "source_thumb":
            if not thumb_src or not Path(thumb_src).is_file():
                return None
            try:
                data = _encode_png(load_image_rgba(thumb_src), max_dim=128)
            except (OSError, ValueError):
                return None
            with self._lock:
                rec = self._sessions.get(sid)
                if rec is not None:
                    rec["previews"]["source_thumb"] = data
            return data
        if not can_restore:
            return None
        data = self._ws.read_preview(sid, kind)
        if data is None:
            with self._regen_lock:
                with self._lock:
                    rec = self._sessions.get(sid)
                    done = bool(rec and kind in rec["previews"])
                if not done:
                    self._regen_previews(sid)
            with self._lock:
                rec = self._sessions.get(sid)
                return rec["previews"].get(kind) if rec else None
        with self._lock:
            rec = self._sessions.get(sid)
            if rec is not None:
                rec["previews"].setdefault(kind, data)
        return data

    def cleanup_uploads(self) -> None:
        """清理临时上传副本与蒙版缓存（启动时清遗留、退出时清本次）；自动保存的工作区不在此清理。"""
        for d in (UPLOAD_DIR, MATTE_CACHE_DIR):
            if d.is_dir():
                for p in d.glob("*"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
