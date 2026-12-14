# -*- coding: utf-8 -*-
"""本地 HTTP 服务与桌面级窗口入口：单实例锁、Token+Host/Origin 校验、Edge 独立窗口、防误杀心跳。"""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.app.api_routes import handle_get, handle_write, send_json
from src.app.diagnostics import get_logger, preflight_check, show_error_box
from src.app.launcher import _try_write_boot_log
from src.app.session_store import SessionStore
from src.core.model_manager import clear_gpu_probe
from src.importer import rdb_writer
from src.matting.downloader import get_download_manager
from src.paths import EDGE_PROFILE_DIR, USERDATA_DIR, WORKSPACE_DIR, ensure_runtime_dirs

SERVER_LOCK_FILE = USERDATA_DIR / ".server_lock.json"
MUTEX_NAME = "Local\\San14PortraitStudioV2Mutex"
HEARTBEAT_TIMEOUT_S = 180.0
MAX_DEFAULT_BODY_BYTES = 150 * 1024 * 1024
MAX_MODEL_IMPORT_BYTES = 1024 * 1024 * 1024
FORCE_EXIT_GRACE_S = 10.0
RDB_EXIT_GRACE_S = 120.0
MUTEX_REUSE_TIMEOUT_S = 15.0
MUTEX_REUSE_INTERVAL_S = 0.25


def _find_browser_app() -> list[str] | None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LocalAppData", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for p in candidates:
        if p.is_file():
            return [str(p)]
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return [found]
    return None


def _launch_ui(url: str) -> None:
    EDGE_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    browser = _find_browser_app()
    if browser:
        try:
            subprocess.Popen(
                [
                    browser[0],
                    f"--app={url}",
                    f"--user-data-dir={EDGE_PROFILE_DIR}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    # 独立 profile 禁止自动登录微软/Google 账号、同步扩展与后台联网
                    "--disable-sync",
                    "--disable-extensions",
                    "--disable-component-update",
                    "--disable-background-networking",
                    "--disable-features=msImplicitSignin,msEdgeAutoSignIn",
                ],
                close_fds=True,
            )
            return
        except Exception:
            pass
    webbrowser.open(url)


def _has_active_rdb_writes() -> bool:
    fn = getattr(rdb_writer, "has_active_rdb_writes", None)
    return bool(fn()) if callable(fn) else False


def _has_active_downloads() -> bool:
    fn = getattr(get_download_manager(), "has_active_downloads", None)
    return bool(fn()) if callable(fn) else False


def _has_active_work(store: SessionStore) -> bool:
    return bool(store.has_active_tasks() or _has_active_downloads() or _has_active_rdb_writes())


def _wait_inflight_before_exit(
    store: SessionStore,
    *,
    grace_s: float = FORCE_EXIT_GRACE_S,
    rdb_grace_s: float = RDB_EXIT_GRACE_S,
    poll_s: float = 0.1,
) -> None:
    """退出前优雅收尾：普通批处理/同步任务最多等 10s；若有活跃 RDB 写盘绝不在 10s 强杀，最多等到 120s。"""
    store.cancel_batch()
    t0 = time.monotonic()
    normal_until = t0 + grace_s
    rdb_until = t0 + rdb_grace_s
    while True:
        now = time.monotonic()
        if _has_active_rdb_writes():
            if now >= rdb_until:
                break
            time.sleep(poll_s)
            continue
        if store.has_active_tasks() and now < normal_until:
            time.sleep(poll_s)
            continue
        break


def _read_lock_pid() -> int | None:
    if not SERVER_LOCK_FILE.is_file():
        return None
    try:
        info = json.loads(SERVER_LOCK_FILE.read_text(encoding="utf-8"))
        pid = int(info.get("pid") or 0)
        return pid if pid > 0 else None
    except Exception:
        return None


def _is_pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = ctypes.c_uint32(0)
            if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _try_reuse_existing(open_browser: bool = True) -> bool:
    if not SERVER_LOCK_FILE.is_file():
        return False
    try:
        info = json.loads(SERVER_LOCK_FILE.read_text(encoding="utf-8"))
        port = int(info["port"])
        token = str(info["token"])
        url = f"http://127.0.0.1:{port}/?token={token}"
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/health?token={token}")
        # 强制绕过系统代理（防止 Clash/v2ray 等梯子劫持 127.0.0.1 健康检查）
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=1.5) as resp:
            if resp.status == 200:
                if open_browser:
                    _launch_ui(url)
                return True
    except Exception:
        pass
    return False


def _wait_existing_instance(
    timeout_s: float = MUTEX_REUSE_TIMEOUT_S,
    interval_s: float = MUTEX_REUSE_INTERVAL_S,
    *,
    open_browser: bool = True,
) -> str:
    """已有实例持有 Mutex 时轮询等待复用，最多 timeout_s 秒；返回 'reused' | 'alive' | 'takeover'。"""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        if _try_reuse_existing(open_browser=open_browser):
            return "reused"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(interval_s, remaining))
    pid = _read_lock_pid()
    if pid is not None and pid != os.getpid() and _is_pid_alive(pid):
        return "alive"
    return "takeover"


def _close_mutex(handle: Any) -> None:
    if sys.platform == "win32" and handle:
        try:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:
            pass


def _acquire_mutex():
    if sys.platform != "win32":
        return object(), True
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    handle = k32.CreateMutexW(None, False, MUTEX_NAME)
    err = ctypes.get_last_error()
    ERROR_ALREADY_EXISTS = 183
    return handle, (err != ERROR_ALREADY_EXISTS)


def run_server(open_browser: bool = True, port: int = 0) -> int:
    issues = preflight_check()
    if issues:
        msg = "\n\n".join(issues)
        try:
            get_logger().error("启动自检未通过: %s", msg)
        except Exception:
            pass
        hint = _try_write_boot_log("[preflight_check]\n" + msg + "\n")
        show_error_box("San14 呼吸立绘工具 · 启动检查未通过", msg + hint)
        return 2

    ensure_runtime_dirs()
    log = get_logger()

    mutex_handle, is_first = _acquire_mutex()
    if not is_first:
        decision = _wait_existing_instance(open_browser=open_browser)
        if decision != "takeover":
            if decision == "alive":
                log.warning("已有实例进程仍在运行（pid=%s）但未响应健康检查，取消重复启动", _read_lock_pid())
            _close_mutex(mutex_handle)
            return 0
        log.warning("已有实例锁等待超时且无存活进程，接管启动新实例")

    token = secrets.token_urlsafe(24)
    store = SessionStore(workspace_dir=WORKSPACE_DIR)
    store.cleanup_uploads()  # 清理上次异常退出遗留的临时上传副本与蒙版缓存
    try:
        store.restore_workspace()  # 恢复上次自动保存的素材队列（原图副本、蒙版、微调参数）
    except Exception:
        log.exception("恢复工作区失败，将以空队列启动")
    last_hb = [time.time()]
    sse_counter = [0]
    shutdown_event = threading.Event()
    shutdown_deadline: list[float | None] = [None]
    force_shutdown_flag = [False]
    hb_lock = threading.Lock()

    def on_heartbeat(reset_deadline: bool = True) -> None:
        with hb_lock:
            if force_shutdown_flag[0]:
                return
            last_hb[0] = time.time()
            if reset_deadline:
                shutdown_deadline[0] = None

    def request_shutdown(delay_s: float = 1.5, force: bool = False) -> None:
        with hb_lock:
            if force:
                force_shutdown_flag[0] = True
                shutdown_deadline[0] = time.time() + max(0.15, float(delay_s))
                store.cancel_batch()
                return
            # 窗口 × 触发：无论队列是否有任务都挂上短暂倒计时（F5 刷新会由新请求立即重置取消）
            shutdown_deadline[0] = time.time() + max(0.25, float(delay_s))

    server_ref: list[ThreadingHTTPServer] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            pass

        def _check_origin_and_auth(self, path: str, query: dict[str, list[str]]) -> bool:
            srv_port = server_ref[0].server_address[1]
            allowed_hosts = {f"127.0.0.1:{srv_port}", f"localhost:{srv_port}"}
            host = self.headers.get("Host", "")
            if host not in allowed_hosts:
                self.send_error(403, "Invalid Host")
                return False
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{srv_port}", f"http://localhost:{srv_port}"):
                self.send_error(403, "Invalid Origin")
                return False

            if path.startswith("/api/"):
                hdr_tok = self.headers.get("X-Auth-Token", "")
                qry_tok = query.get("token", [""])[0]
                if not secrets.compare_digest(hdr_tok or qry_tok, token):
                    self.send_error(401, "Unauthorized")
                    return False
            return True

        def _fail_500(self, method: str, exc: BaseException) -> None:
            get_logger().exception("未捕获的请求异常 %s %s", method, self.path)
            self.close_connection = True
            try:
                send_json(self, 500, {"ok": False, "error": f"服务器内部错误: {exc}"})
            except Exception:
                pass

        def do_GET(self) -> None:
            try:
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if not self._check_origin_and_auth(parsed.path, query):
                    return
                handle_get(self, parsed.path, query, store, on_heartbeat, sse_counter, shutdown_event)
            except Exception as exc:
                self._fail_500("GET", exc)

        def _handle_body(self, method: str) -> None:
            try:
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if not self._check_origin_and_auth(parsed.path, query):
                    return
                cl_raw = (self.headers.get("Content-Length") or "0").strip()
                if not cl_raw.isdigit():
                    self.close_connection = True
                    send_json(self, 400, {"ok": False, "error": f"Content-Length 非法: {cl_raw[:32]}"})
                    return
                length = int(cl_raw)
                is_import = parsed.path == "/api/models/import"
                limit = MAX_MODEL_IMPORT_BYTES if is_import else MAX_DEFAULT_BODY_BYTES
                if length > limit:
                    self.close_connection = True
                    self.send_error(413, "Payload too large")
                    return
                # 模型导入体积可达 1GB：不预读，交由路由从 rfile 流式落盘
                raw = b"" if is_import else (self.rfile.read(length) if length > 0 else b"")
                handle_write(
                    self, method, parsed.path, query, raw, store, on_heartbeat, request_shutdown,
                    body_length=length,
                )
            except Exception as exc:
                self._fail_500(method, exc)

        def do_POST(self) -> None:
            self._handle_body("POST")

        def do_PUT(self) -> None:
            self._handle_body("PUT")

        def do_DELETE(self) -> None:
            self._handle_body("DELETE")

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    server_ref.append(httpd)
    actual_port = httpd.server_address[1]
    SERVER_LOCK_FILE.write_text(
        json.dumps({"port": actual_port, "token": token, "pid": os.getpid()}),
        encoding="utf-8",
    )

    def watchdog() -> None:
        def _wait_inflight_and_exit() -> None:
            _wait_inflight_before_exit(store)

        while not shutdown_event.is_set():
            time.sleep(0.2)
            with hb_lock:
                is_force = force_shutdown_flag[0]
                dl = shutdown_deadline[0]
                idle = time.time() - last_hb[0]
            if is_force and dl is not None and time.time() >= dl:
                _wait_inflight_and_exit()
                break
            # 窗口全部关闭（sse_counter==0）且未在 1.5s 内 F5 重连 -> 执行与「安全退出」一致的优雅退出
            if dl is not None and time.time() >= dl and sse_counter[0] == 0:
                _wait_inflight_and_exit()
                break
            if _has_active_work(store):
                on_heartbeat(reset_deadline=False)
                continue
            if idle > HEARTBEAT_TIMEOUT_S and sse_counter[0] == 0:
                break
        shutdown_event.set()
        try:
            httpd.shutdown()
        except Exception:
            pass

    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()

    url = f"http://127.0.0.1:{actual_port}/?token={token}"
    log.info("服务已启动: http://127.0.0.1:%d (pid=%d)", actual_port, os.getpid())
    if open_browser:
        _launch_ui(url)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_event.set()
        httpd.server_close()
        store.cleanup_uploads()
        clear_gpu_probe()
        try:
            if SERVER_LOCK_FILE.is_file():
                SERVER_LOCK_FILE.unlink()
        except OSError:
            pass
        _close_mutex(mutex_handle)
        log.info("服务已安全退出 (port=%d, pid=%d)", actual_port, os.getpid())
    return 0


if __name__ == "__main__":
    sys.exit(run_server())
