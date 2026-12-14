# -*- coding: utf-8 -*-
"""内置抠图模型在线下载器：支持国内镜像优先、断点续传、SHA256 校验与原子落盘。"""
from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from src.app.diagnostics import get_logger
from src.config_store import load_settings, save_settings
from src.matting.registry import compute_sha256, list_all_models
from src.paths import DETECT_MODELS_DIR, MATTING_MODELS_DIR

_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "San14PortraitWorkbench/2.0"
_OLD_WORKER_JOIN_S = 3.0


class _DownloadCancelled(Exception):
    """用户主动取消下载。"""


class ModelDownloadManager:
    """管理精简版/扩展模型的后台下载任务与实时进度状态。"""

    def __init__(
        self,
        models_dir: Path | None = None,
        models_provider: Callable[[], list[dict[str, Any]]] | None = None,
        auto_activate_on_done: bool = True,
    ) -> None:
        self._models_dir = models_dir
        self._models_provider = models_provider or list_all_models
        self._auto_activate_on_done = auto_activate_on_done
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._gens: dict[str, int] = {}

    def _target_dir(self, spec: dict[str, Any] | None = None) -> Path:
        if self._models_dir is not None:
            return self._models_dir
        if spec and spec.get("kind") == "pose":
            return DETECT_MODELS_DIR
        return MATTING_MODELS_DIR

    def _find_spec(self, model_id: str) -> dict[str, Any]:
        for m in self._models_provider():
            if m.get("id") == model_id:
                return m
        raise KeyError(f"未知模型 ID: {model_id}")

    def _update(self, model_id: str, gen: int | None = None, **fields: Any) -> dict[str, Any]:
        """更新任务状态；带 gen 时仅当它仍是该模型的最新任务才写入，防止旧线程覆盖新任务状态。"""
        with self._lock:
            if gen is not None and self._gens.get(model_id) != gen:
                return dict(self._tasks.get(model_id) or {"model_id": model_id})
            cur = dict(self._tasks.get(model_id) or {"model_id": model_id})
            cur.update(fields)
            cur["updated_at"] = round(time.time(), 3)
            self._tasks[model_id] = cur
            return dict(cur)

    def get_status(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._tasks.items()}

    def has_active_downloads(self) -> bool:
        """是否存在正在下载或校验中的后台模型任务。"""
        with self._lock:
            return any(t.get("status") in ("downloading", "verifying") for t in self._tasks.values())

    def start_download(self, model_id: str, source_id: str = "hf_mirror") -> dict[str, Any]:
        """启动后台异步下载任务；若已在下载则返回当前状态。"""
        spec = self._find_spec(model_id)
        sources = list(spec.get("download_sources") or [])
        if not sources:
            raise ValueError(f"模型 {model_id} 未配置在线下载源")

        target_dir = self._target_dir(spec)
        final_path = target_dir / spec["filename"]
        expected_sha = str(spec.get("sha256") or "").strip().lower()
        if final_path.is_file() and not expected_sha:
            size = final_path.stat().st_size
            return self._update(
                model_id,
                status="done",
                source_id=source_id,
                source_label="本地已就绪",
                downloaded_bytes=size,
                total_bytes=size,
                percent=100.0,
                speed_mbps=0.0,
                error="",
            )

        with self._lock:
            cur = self._tasks.get(model_id)
            if cur and cur.get("status") in ("downloading", "verifying"):
                return dict(cur)
            old_t = self._threads.get(model_id)
        if old_t is not None and old_t.is_alive():
            # 旧任务已被取消但线程仍在退出（可能卡在网络读），等它释放 .part 再开新任务
            old_t.join(timeout=_OLD_WORKER_JOIN_S)
            if old_t.is_alive():
                return self._update(
                    model_id,
                    status="cancelled",
                    speed_mbps=0.0,
                    busy=True,
                    error="上一个下载任务仍在退出中（正在断开网络连接），请稍等几秒再点继续下载。",
                )

        with self._lock:
            cur = self._tasks.get(model_id)
            if cur and cur.get("status") in ("downloading", "verifying"):
                return dict(cur)
            gen = self._gens.get(model_id, 0) + 1
            self._gens[model_id] = gen
            cancel_ev = threading.Event()
            self._cancels[model_id] = cancel_ev
            expected_bytes = int(spec.get("size_bytes") or (float(spec.get("size_mb") or 0) * 1024 * 1024))
            init_state = {
                "model_id": model_id,
                "status": "downloading",
                "source_id": source_id,
                "source_label": "准备连接下载源...",
                "downloaded_bytes": 0,
                "total_bytes": expected_bytes,
                "percent": 0.0,
                "speed_mbps": 0.0,
                "error": "",
                "busy": False,
                "updated_at": round(time.time(), 3),
            }
            self._tasks[model_id] = init_state
            ordered = _order_sources(sources, source_id)
            t = threading.Thread(
                target=self._run_worker,
                args=(spec, ordered, cancel_ev, gen),
                name=f"model-dl-{model_id}",
                daemon=True,
            )
            self._threads[model_id] = t
            t.start()
            return dict(init_state)

    def cancel_download(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            ev = self._cancels.get(model_id)
            if ev:
                ev.set()
            cur = self._tasks.get(model_id)
            if cur and cur.get("status") in ("downloading", "verifying"):
                cur["status"] = "cancelled"
                cur["speed_mbps"] = 0.0
                cur["error"] = "已暂停/取消（已下载部分将自动保留以便续传）"
                cur["updated_at"] = round(time.time(), 3)
            return dict(cur) if cur else None

    def _run_worker(
        self,
        spec: dict[str, Any],
        sources: list[dict[str, Any]],
        cancel_ev: threading.Event,
        gen: int | None = None,
    ) -> None:
        model_id = spec["id"]
        rel_dir_hint = "app\\models\\detect\\" if spec.get("kind") == "pose" else "app\\models\\matting\\"
        try:
            self._download_all_sources(spec, sources, cancel_ev, gen, rel_dir_hint)
        except _DownloadCancelled:
            self._update(
                model_id,
                gen,
                status="cancelled",
                speed_mbps=0.0,
                error="已暂停/取消（已下载部分已保留，下次可断点续传）",
            )
        except Exception as exc:
            get_logger().exception("模型下载线程异常 (%s)", model_id)
            self._update(
                model_id,
                gen,
                status="error",
                speed_mbps=0.0,
                error=f"下载异常：{exc}。可点击重试、切换下载源，或手动下载后放入 {rel_dir_hint}",
            )

    def _download_all_sources(
        self,
        spec: dict[str, Any],
        sources: list[dict[str, Any]],
        cancel_ev: threading.Event,
        gen: int | None,
        rel_dir_hint: str,
    ) -> None:
        model_id = spec["id"]
        filename = spec["filename"]
        expected_sha = str(spec.get("sha256") or "").strip().lower()
        expected_bytes = int(spec.get("size_bytes") or 0)

        target_dir = self._target_dir(spec)
        target_dir.mkdir(parents=True, exist_ok=True)
        part_path = target_dir / f"{filename}.part"
        final_path = target_dir / filename

        if final_path.is_file():
            size = final_path.stat().st_size
            self._update(model_id, gen, status="verifying", source_label="校验本地已有文件...",
                         downloaded_bytes=size, total_bytes=size, percent=100.0, speed_mbps=0.0)
            if not expected_sha or compute_sha256(final_path).lower() == expected_sha:
                self._update(model_id, gen, status="done", source_label="本地已就绪", error="")
                return
            get_logger().warning("本地模型 %s SHA256 与注册表不符，视为未安装并重新下载", final_path.name)

        last_err = ""
        for idx, src in enumerate(sources):
            if cancel_ev.is_set():
                raise _DownloadCancelled()
            src_id = src.get("id", f"src_{idx}")
            src_label = src.get("label_zh_hans") or src.get("url", "")
            self._update(model_id, gen, status="downloading", source_id=src_id, source_label=src_label, error="")
            try:
                _download_with_resume(
                    url=src["url"],
                    part_path=part_path,
                    expected_bytes=expected_bytes,
                    cancel_ev=cancel_ev,
                    on_progress=lambda dl, tot, spd: self._update(
                        model_id,
                        gen,
                        status="downloading",
                        source_id=src_id,
                        source_label=src_label,
                        downloaded_bytes=dl,
                        total_bytes=tot,
                        percent=round(min(100.0, dl * 100.0 / tot), 1) if tot > 0 else 0.0,
                        speed_mbps=round(spd, 2),
                    ),
                )
                actual_size = part_path.stat().st_size if part_path.is_file() else 0
                if expected_bytes > 0 and actual_size < expected_bytes:
                    # 连接提前断开：按网络错误处理，保留 .part 供下一源/下次续传
                    raise ConnectionError(f"下载不完整（{actual_size}/{expected_bytes} 字节）")
            except _DownloadCancelled:
                raise
            except Exception as net_err:
                last_err = f"{src_label}: {net_err}"
                get_logger().warning("模型下载源异常 (%s -> %s): %s", model_id, src_id, net_err)
                continue

            self._update(
                model_id,
                gen,
                status="verifying",
                downloaded_bytes=actual_size,
                total_bytes=expected_bytes or actual_size,
                percent=100.0,
                speed_mbps=0.0,
            )
            if expected_sha:
                got_sha = compute_sha256(part_path).lower()
                if got_sha != expected_sha:
                    part_path.unlink(missing_ok=True)
                    last_err = f"{src_label}: SHA256 校验未通过（可能镜像返回了异常页面）"
                    get_logger().warning("模型 SHA256 不符 (%s -> %s)，已删除 .part 尝试下一个源", model_id, src_id)
                    continue

            if cancel_ev.is_set():
                raise _DownloadCancelled()
            part_path.replace(final_path)
            if self._auto_activate_on_done:
                _ensure_active_model_if_missing(model_id, spec.get("kind", "matting"), self._models_provider)
            size = final_path.stat().st_size
            self._update(
                model_id,
                gen,
                status="done",
                downloaded_bytes=size,
                total_bytes=size,
                percent=100.0,
                speed_mbps=0.0,
                error="",
            )
            get_logger().info("模型在线安装完成: %s (%s, source=%s)", model_id, final_path.name, src_id)
            return

        fields: dict[str, Any] = {
            "status": "error",
            "speed_mbps": 0.0,
            "error": f"下载失败：{last_err}。可点击重试、切换下载源，或手动下载后放入 {rel_dir_hint}",
        }
        if "SHA256" in last_err:
            fields.update(percent=0.0, downloaded_bytes=0)
        self._update(model_id, gen, **fields)


def _order_sources(sources: list[dict[str, Any]], preferred_id: str) -> list[dict[str, Any]]:
    if not preferred_id or preferred_id == "auto":
        return list(sources)
    first = [s for s in sources if s.get("id") == preferred_id]
    rest = [s for s in sources if s.get("id") != preferred_id]
    return first + rest


def _download_with_resume(
    url: str,
    part_path: Path,
    expected_bytes: int,
    cancel_ev: threading.Event,
    on_progress: Callable[[int, int, float], None],
) -> None:
    existing = part_path.stat().st_size if part_path.is_file() else 0
    if expected_bytes > 0 and existing == expected_bytes:
        on_progress(existing, expected_bytes, 0.0)
        return
    if expected_bytes > 0 and existing > expected_bytes:
        part_path.unlink(missing_ok=True)
        existing = 0

    headers = {"User-Agent": _USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=25)
    except urllib.error.HTTPError as e:
        if e.code == 416 and existing > 0:
            part_path.unlink(missing_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            resp = urllib.request.urlopen(req, timeout=25)
            existing = 0
        else:
            raise

    with resp:
        status = getattr(resp, "status", 200)
        resume_ok = status == 206 and existing > 0
        mode = "ab" if resume_ok else "wb"
        downloaded = existing if resume_ok else 0

        cl_header = resp.headers.get("Content-Length")
        rem_len = int(cl_header) if cl_header and cl_header.isdigit() else 0
        total_bytes = expected_bytes or (downloaded + rem_len if rem_len > 0 else 0)

        t_last = time.monotonic()
        bytes_since = 0
        speed_mbps = 0.0
        on_progress(downloaded, total_bytes, 0.0)

        with open(part_path, mode) as f:
            while True:
                if cancel_ev.is_set():
                    raise _DownloadCancelled()
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                bytes_since += len(chunk)
                now = time.monotonic()
                dt = now - t_last
                if dt >= 0.25:
                    speed_mbps = (bytes_since / (1024 * 1024)) / dt
                    t_last = now
                    bytes_since = 0
                    on_progress(downloaded, total_bytes, speed_mbps)
        on_progress(downloaded, total_bytes, speed_mbps)


def _ensure_active_model_if_missing(
    model_id: str,
    kind: str,
    models_provider: Callable[[], list[dict[str, Any]]],
) -> None:
    try:
        cfg = load_settings()
        cfg_key = "pose_model" if kind == "pose" else "matting_model"
        cur_id = cfg.get(cfg_key)
        installed_ids = {
            m["id"] for m in models_provider()
            if m.get("installed") and m.get("kind", "matting") == kind
        }
        if not cur_id or cur_id not in installed_ids:
            save_settings({cfg_key: model_id})
    except Exception:
        pass


_DOWNLOADER: ModelDownloadManager | None = None
_DL_LOCK = threading.Lock()


def get_download_manager() -> ModelDownloadManager:
    global _DOWNLOADER
    with _DL_LOCK:
        if _DOWNLOADER is None:
            _DOWNLOADER = ModelDownloadManager()
        return _DOWNLOADER
