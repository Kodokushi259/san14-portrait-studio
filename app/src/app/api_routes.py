# -*- coding: utf-8 -*-
"""本地 Web API 路由处理：会话管理、预览图流、SSE 进度、模型管理与系统动作。"""
from __future__ import annotations

import json
import mimetypes
import os
import select
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.app.diagnostics import collect_diagnostics, get_logger, get_process_memory_mb, read_recent_logs
from src.app.importer_routes import handle_importer_get, handle_importer_write
from src.app.session_store import SessionStore
from src.config_store import load_settings, save_settings
from src.matting.downloader import get_download_manager
from src.core.model_manager import gpu_guard_tripped, reset_gpu_guard
from src.matting.registry import builtin_model_filenames, list_models, list_pose_models, register_custom_model
from src.paths import APP_DIR, DETECT_MODELS_DIR, INPUT_DIR, MATTING_MODELS_DIR, OUTPUT_DIR, WEB_DIR


def _is_client_disconnected(handler: Any) -> bool:
    """非阻塞探测 SSE 客户端 TCP 连接是否已关闭（避免等 15s ping 才释放 sse_counter）。"""
    conn = getattr(handler, "connection", None)
    if conn is None or not hasattr(conn, "fileno"):
        return False
    try:
        r, _, _ = select.select([conn], [], [], 0.0)
        if not r:
            return False
        peek = conn.recv(1, socket.MSG_PEEK)
        return len(peek) == 0
    except OSError:
        return True
    except Exception:
        return False


def _open_explorer(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        try:
            os.startfile(str(path))
        except Exception:
            subprocess.Popen(["explorer", str(path)])


def handle_get(
    handler: Any,
    path: str,
    query: dict[str, list[str]],
    store: SessionStore,
    on_heartbeat: Any,
    sse_counter: list[int],
    shutdown_event: Any = None,
) -> None:
    if path == "/api/health":
        on_heartbeat()
        _send_json(handler, 200, {"ok": True, "active_tasks": store.has_active_tasks()})
        return

    if path == "/api/config":
        on_heartbeat()
        ver_p = APP_DIR / "version.json"
        ver = json.loads(ver_p.read_text(encoding="utf-8")) if ver_p.is_file() else {}
        _send_json(handler, 200, {"settings": load_settings(), "version": ver})
        return

    if path == "/api/models":
        _send_json(handler, 200, {"models": list_models(), "pose_models": list_pose_models()})
        return

    if path == "/api/models/downloads":
        _send_json(handler, 200, {"downloads": get_download_manager().get_status()})
        return

    if path == "/api/diagnostics":
        diag = collect_diagnostics()
        diag["gpu_guard_tripped"] = bool(gpu_guard_tripped())
        _send_json(handler, 200, diag)
        return

    if path == "/api/logs":
        ws_mb, pm_mb = get_process_memory_mb()
        _send_json(handler, 200, {"logs": read_recent_logs(200), "mem": {"ws": ws_mb, "pm": pm_mb}})
        return

    if path == "/api/sessions":
        _send_json(handler, 200, {"sessions": store.list_sessions()})
        return

    if path.startswith("/api/importer/") and handle_importer_get(handler, path, query, _send_json):
        return

    if path == "/api/batch/events":
        on_heartbeat()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
        q = store.subscribe()
        sse_counter[0] += 1
        last_ping = time.time()
        try:
            handler.wfile.write(b": connected\n\n")
            handler.wfile.flush()
            while shutdown_event is None or not shutdown_event.is_set():
                try:
                    msg = q.get(timeout=0.35)
                    handler.wfile.write(msg.encode("utf-8"))
                    handler.wfile.flush()
                    last_ping = time.time()
                except Exception:
                    if shutdown_event is not None and shutdown_event.is_set():
                        break
                    if _is_client_disconnected(handler):
                        break
                    if time.time() - last_ping >= 5.0:
                        handler.wfile.write(b": ping\n\n")
                        handler.wfile.flush()
                        last_ping = time.time()
        except Exception:
            pass
        finally:
            sse_counter[0] = max(0, sse_counter[0] - 1)
            store.unsubscribe(q)
        return

    parts = [p for p in path.split("/") if p]
    if len(parts) == 3 and parts[:2] == ["api", "sessions"]:
        rec = store.get_session(parts[2])
        if not rec:
            _send_json(handler, 404, {"error": "会话不存在"})
        else:
            _send_json(handler, 200, rec)
        return

    if len(parts) == 5 and parts[:2] == ["api", "sessions"] and parts[3] == "image":
        data = store.get_image_bytes(parts[2], parts[4])
        if data is None:
            _send_json(handler, 404, {"error": "图片未就绪"})
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "image/png")
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(data)
        return

    # 静态前端资源
    if path in ("", "/"):
        on_heartbeat()
    rel = "index.html" if path in ("", "/") else path.lstrip("/")
    target = (WEB_DIR / rel).resolve()
    if not target.is_relative_to(WEB_DIR.resolve()) or not target.is_file():
        _send_json(handler, 404, {"error": "Not found"})
        return
    ctype, _ = mimetypes.guess_type(str(target))
    if target.suffix == ".js":
        ctype = "application/javascript; charset=utf-8"
    elif target.suffix == ".css":
        ctype = "text/css; charset=utf-8"
    elif target.suffix == ".html":
        ctype = "text/html; charset=utf-8"
    data = target.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", ctype or "application/octet-stream")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(data)


def handle_write(
    handler: Any,
    method: str,
    path: str,
    query: dict[str, list[str]],
    raw_body: bytes,
    store: SessionStore,
    on_heartbeat: Any,
    request_shutdown: Any,
    body_length: int | None = None,
) -> None:
    if path == "/api/heartbeat":
        on_heartbeat()
        _send_json(handler, 200, {"ok": True, "active_tasks": store.has_active_tasks()})
        return

    if path == "/api/shutdown":
        force = query.get("force", ["0"])[0] in ("1", "true", "yes")
        _send_json(handler, 200, {"ok": True, "force": force})
        # 点「安全退出」立即收尾；点窗口 × 留 1.5s 给 F5 刷新重连，若无新页面接入则执行同等安全退出
        request_shutdown(delay_s=0.25 if force else 1.5, force=force)
        return

    if path == "/api/config" and method == "PUT":
        data = json.loads(raw_body.decode("utf-8") or "{}")
        cfg = save_settings(data)
        _send_json(handler, 200, {"settings": cfg})
        return

    if path == "/api/sessions/upload" and method == "POST":
        name = query.get("name", ["upload.png"])[0]
        folder = query.get("folder", [""])[0]
        force = query.get("force", ["0"])[0] in ("1", "true", "yes")
        if not raw_body:
            _send_json(handler, 400, {"error": "空文件"})
            return
        rec = store.add_uploaded_bytes(name, raw_body, folder=folder, force=force)
        _send_json(
            handler,
            200,
            {
                "session": rec,
                "duplicate": bool(rec.get("duplicate")),
                "already_done": bool(rec.get("already_done")),
                "tuning_restored": bool(rec.get("tuning_restored")),
            },
        )
        return

    if path == "/api/sessions/scan-input" and method == "POST":
        data = json.loads(raw_body.decode("utf-8") or "{}")
        folder = Path(data.get("folder") or load_settings().get("input_dir") or INPUT_DIR)
        force = bool(data.get("force", False))
        if not folder.is_dir():
            _send_json(handler, 400, {"error": f"目录不存在: {folder}"})
            return
        added, dup, done = store.scan_folder(folder, force=force)
        restored = sum(1 for r in added if r.get("tuning_restored"))
        _send_json(
            handler,
            200,
            {
                "added": added,
                "count": len(added),
                "skipped": dup,
                "skipped_done": done,
                "tuning_restored": restored,
            },
        )
        return

    if path == "/api/sessions/dedupe" and method == "POST":
        removed = store.remove_duplicates()
        _send_json(handler, 200, {"removed": removed, "count": len(removed)})
        return

    if path == "/api/sessions/clear" and method == "POST":
        store.clear_all()
        _send_json(handler, 200, {"ok": True})
        return

    if path == "/api/batch/run" and method == "POST":
        data = json.loads(raw_body.decode("utf-8") or "{}")
        cnt = store.enqueue_batch(
            data.get("sids"),
            params=data.get("params"),
            export=bool(data.get("export", True)),
            rematte=bool(data.get("rematte", True)),
        )
        _send_json(handler, 200, {"queued": cnt})
        return

    if path == "/api/batch/cancel" and method == "POST":
        store.cancel_batch()
        _send_json(handler, 200, {"ok": True})
        return

    if path == "/api/models/import" and method == "POST":
        _handle_model_import(handler, query, raw_body, body_length)
        return

    if path == "/api/system/reset-gpu-guard" and method == "POST":
        reset_gpu_guard()
        get_logger().info("用户手动重置显卡熔断标志")
        _send_json(handler, 200, {"ok": True})
        return

    if path == "/api/models/download" and method == "POST":
        data = json.loads(raw_body.decode("utf-8") or "{}")
        model_id = str(data.get("model_id") or "").strip()
        source_id = str(data.get("source_id") or "hf_mirror").strip()
        try:
            task = get_download_manager().start_download(model_id, source_id=source_id)
            _send_json(handler, 200, {"ok": True, "download": task})
        except (KeyError, ValueError) as e:
            _send_json(handler, 400, {"error": str(e)})
        return

    if path == "/api/models/download-cancel" and method == "POST":
        data = json.loads(raw_body.decode("utf-8") or "{}")
        model_id = str(data.get("model_id") or "").strip()
        task = get_download_manager().cancel_download(model_id)
        _send_json(handler, 200, {"ok": True, "download": task})
        return

    if path == "/api/system/open-models" and method == "POST":
        data = json.loads(raw_body.decode("utf-8") or "{}") if raw_body else {}
        target = DETECT_MODELS_DIR if data.get("kind") == "pose" else MATTING_MODELS_DIR
        _open_explorer(target)
        _send_json(handler, 200, {"ok": True, "path": str(target)})
        return

    if path == "/api/system/open-output" and method == "POST":
        out_dir = Path(load_settings().get("output_dir") or OUTPUT_DIR)
        _open_explorer(out_dir)
        _send_json(handler, 200, {"ok": True, "path": str(out_dir)})
        return

    if path.startswith("/api/importer/") and handle_importer_write(handler, method, path, raw_body, store, _send_json):
        return

    parts = [p for p in path.split("/") if p]
    if len(parts) == 3 and parts[:2] == ["api", "sessions"] and method == "DELETE":
        ok = store.delete_session(parts[2])
        _send_json(handler, 200 if ok else 404, {"ok": ok})
        return

    if len(parts) == 4 and parts[:2] == ["api", "sessions"]:
        sid, action = parts[2], parts[3]
        try:
            if action == "rematte" and method == "POST":
                body = json.loads(raw_body.decode("utf-8") or "{}")
                _send_json(handler, 200, store.rematte_sync(sid, body))
                return
            if action == "recompute" and method == "POST":
                body = json.loads(raw_body.decode("utf-8") or "{}")
                _send_json(handler, 200, store.recompute_sync(sid, body))
                return
            if action == "mask" and method == "PUT":
                _send_json(handler, 200, store.update_mask_sync(sid, raw_body))
                return
            if action == "export" and method == "POST":
                _send_json(handler, 200, store.export_sync(sid))
                return
        except KeyError as e:
            _send_json(handler, 404, {"error": str(e)})
            return
        except Exception as e:
            get_logger().exception("会话操作异常 sid=%s action=%s", sid, action)
            _send_json(handler, 400, {"error": str(e)})
            return

    _send_json(handler, 404, {"error": "API 路径不存在"})


def _handle_model_import(handler: Any, query: dict[str, list[str]], raw_body: bytes, body_length: int | None) -> None:
    """自定义 ONNX 导入：拒绝与内置模型同名，body 从 rfile 流式写入 .part 后原子改名。"""
    name = Path(query.get("name", ["custom.onnx"])[0]).name
    try:
        in_sz = int(query.get("input_size", ["1024"])[0])
    except ValueError:
        in_sz = 0
    reject = ""
    if not name.lower().endswith(".onnx") or len(name) <= 5:
        reject = "仅支持 .onnx 模型文件"
    elif name.lower() in {fn.lower() for fn in builtin_model_filenames()}:
        reject = f"文件名 {name} 与内置模型重名，为防覆盖内置模型已拒绝导入，请改名后再导入"
    elif not 64 <= in_sz <= 4096:
        reject = "input_size 参数非法（应为 64~4096 的整数）"
    if reject:
        handler.close_connection = True  # 未读取的 body 不能留在 keep-alive 连接里
        _send_json(handler, 400, {"error": reject})
        return

    MATTING_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst = MATTING_MODELS_DIR / name
    part = MATTING_MODELS_DIR / f"{name}.import.part"
    try:
        with open(part, "wb") as f:
            if raw_body:
                f.write(raw_body)
            else:
                remaining = int(body_length or 0)
                while remaining > 0:
                    chunk = handler.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ConnectionError(f"上传中断，尚缺 {remaining} 字节")
                    f.write(chunk)
                    remaining -= len(chunk)
        if part.stat().st_size <= 0:
            raise ValueError("空文件")
        os.replace(part, dst)
    except Exception as e:
        handler.close_connection = True
        part.unlink(missing_ok=True)
        get_logger().warning("自定义模型导入失败 %s: %s", name, e)
        _send_json(handler, 400, {"error": f"模型导入失败: {e}"})
        return
    entry = register_custom_model(dst, name=Path(name).stem, input_size=in_sz)
    _send_json(handler, 200, {"model": entry, "models": list_models()})


def send_json(handler: Any, status: int, obj: dict[str, Any]) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(payload)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(payload)



_send_json = send_json
