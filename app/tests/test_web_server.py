# -*- coding: utf-8 -*-
"""本地 Web API 安全校验（Token / Host / Origin）、细抠回流、微调重算与诊断脱敏测试。"""
from __future__ import annotations

import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

from src.app.api_routes import handle_get, handle_write
from src.app.diagnostics import collect_diagnostics
from src.app.session_store import SessionStore
from src.core.bmp_io import EXPECTED_SIZES


class TestWebApiContract(unittest.TestCase):
    def setUp(self) -> None:
        self.token = "test_secret_token_123"
        self.store = SessionStore()
        self.sse = [0]
        self.hb_hits = [0]
        self.sd_calls: list[tuple[float, bool]] = []
        token = self.token
        store = self.store
        sse = self.sse
        on_hb = lambda: self.hb_hits.__setitem__(0, self.hb_hits[0] + 1)
        on_sd = lambda delay_s=0.0, force=False: self.sd_calls.append((delay_s, force))
        server_ref: list[ThreadingHTTPServer] = []

        class H:
            pass

        from http.server import BaseHTTPRequestHandler
        import secrets
        import urllib.parse

        class TestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: object) -> None:
                pass

            def _ok(self, path: str, query: dict[str, list[str]]) -> bool:
                port = server_ref[0].server_address[1]
                if self.headers.get("Host", "") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                    self.send_error(403)
                    return False
                origin = self.headers.get("Origin")
                if origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                    self.send_error(403)
                    return False
                if path.startswith("/api/"):
                    t = self.headers.get("X-Auth-Token", "") or query.get("token", [""])[0]
                    if not secrets.compare_digest(t, token):
                        self.send_error(401)
                        return False
                return True

            def do_GET(self) -> None:
                p = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(p.query)
                if self._ok(p.path, q):
                    handle_get(self, p.path, q, store, on_hb, sse)

            def _w(self, m: str) -> None:
                p = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(p.query)
                if not self._ok(p.path, q):
                    return
                n = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(n) if n > 0 else b""
                handle_write(self, m, p.path, q, raw, store, on_hb, on_sd)

            def do_POST(self) -> None:
                self._w("POST")

            def do_PUT(self) -> None:
                self._w("PUT")

            def do_DELETE(self) -> None:
                self._w("DELETE")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        server_ref.append(self.httpd)
        self.port = self.httpd.server_address[1]
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.store.cleanup_uploads()

    def test_auth_host_origin_and_mask_roundtrip(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        # 1. 无 token 访问 /api/health -> 401
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{base}/api/health")
        self.assertEqual(ctx.exception.code, 401)

        # 2. 恶意 Origin 访问 -> 403
        req_bad = urllib.request.Request(
            f"{base}/api/health?token={self.token}",
            headers={"Origin": "http://evil.example.com"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(req_bad)
        self.assertEqual(ctx2.exception.code, 403)

        # 3. 上传一张带透明通道的合成图，验证 recompute + mask PUT + image/preview_512?t=123
        arr = np.zeros((320, 240, 4), dtype=np.uint8)
        arr[40:280, 60:180] = [180, 140, 120, 255]
        buf = io.BytesIO()
        Image.fromarray(arr, "RGBA").save(buf, format="PNG")
        up_req = urllib.request.Request(
            f"{base}/api/sessions/upload?name=hero.png",
            data=buf.getvalue(),
            method="POST",
            headers={"X-Auth-Token": self.token},
        )
        with urllib.request.urlopen(up_req) as r:
            sid = json.loads(r.read().decode())["session"]["sid"]

        # recompute (支持 512 / 1024 / 2048 独立微调与跳过抠图直接出三视图)
        rec_req = urllib.request.Request(
            f"{base}/api/sessions/{sid}/recompute",
            data=json.dumps({
                "override_512": {"dx": 16, "dy": -12, "scale": 1.15},
                "override_1024": {"dx": -20, "dy": 15, "scale": 1.2, "fade_start": 640},
                "b1_override": 250,
                "b2_override": 550,
            }).encode(),
            method="POST",
            headers={"X-Auth-Token": self.token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(rec_req) as r:
            info = json.loads(r.read().decode())
        self.assertEqual(info["status"], "ready")
        self.assertEqual(info["override_512"]["dx"], 16)
        self.assertEqual(info["override_1024"]["fade_start"], 640)
        self.assertEqual(info["info_1024"]["fade_start"], 640.0)

        # 细抠画板上传单通道灰度 PNG
        mask_arr = np.zeros((320, 240), dtype=np.uint8)
        mask_arr[50:270, 70:170] = 255
        mbuf = io.BytesIO()
        Image.fromarray(mask_arr, "L").save(mbuf, format="PNG")
        m_req = urllib.request.Request(
            f"{base}/api/sessions/{sid}/mask",
            data=mbuf.getvalue(),
            method="PUT",
            headers={"X-Auth-Token": self.token},
        )
        with urllib.request.urlopen(m_req) as r:
            m_info = json.loads(r.read().decode())
        self.assertTrue(m_info["matting_info"].get("edited_manually"))

        # 图片 URL 带 ?t=...&token=... 能正常拿到 PNG
        with urllib.request.urlopen(f"{base}/api/sessions/{sid}/image/preview_512?t=123&token={self.token}") as r:
            png_data = r.read()
        self.assertTrue(png_data.startswith(b"\x89PNG"))

    def test_diagnostics_redaction(self) -> None:
        d = collect_diagnostics()
        self.assertIn("os", d)
        self.assertIn("models", d)
        import getpass
        user = getpass.getuser()
        if user and len(user) >= 3:
            self.assertNotIn(f"\\Users\\{user}", d.get("log_tail", ""))

    def test_models_registry_mirrors_and_downloads_endpoint(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        req = urllib.request.Request(f"{base}/api/models", headers={"X-Auth-Token": self.token})
        with urllib.request.urlopen(req) as r:
            payload = json.loads(r.read().decode())
        models = payload["models"]
        pose_models = payload["pose_models"]
        builtin = [m for m in models if not m.get("custom")]
        self.assertGreaterEqual(len(builtin), 2)
        self.assertEqual([m["id"] for m in pose_models], ["rtmo_s_body7", "rtmo_m_body7"])
        for m in builtin + pose_models:
            src_ids = [s.get("id") for s in m.get("download_sources", [])]
            self.assertIn("hf_mirror", src_ids)
            self.assertIn("huggingface", src_ids)

        req_dl = urllib.request.Request(f"{base}/api/models/downloads", headers={"X-Auth-Token": self.token})
        with urllib.request.urlopen(req_dl) as r:
            dl_obj = json.loads(r.read().decode())
        self.assertIn("downloads", dl_obj)

    def test_model_downloader_resume_and_sha256_verification(self) -> None:
        import hashlib
        import shutil
        from http.server import BaseHTTPRequestHandler
        from src.matting.downloader import ModelDownloadManager
        from src.paths import CACHE_DIR

        payload = b"SAN14_MOCK_ONNX_" * 8192
        sha_ok = hashlib.sha256(payload).hexdigest()
        work_dir = CACHE_DIR / "test_dl_models"
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        class FileHandler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    if start >= len(payload):
                        self.send_response(416)
                        self.end_headers()
                        return
                    part = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FileHandler)
        srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_t.start()
        try:
            mock_url = f"http://127.0.0.1:{srv.server_address[1]}/model_fp16.onnx"
            # 1) 预先写入半截 .part 文件，验证 Range 断点续传 + SHA256 校验通过后原子重命名
            (work_dir / "mock_ok.onnx.part").write_bytes(payload[:1024])
            specs = [
                {
                    "id": "mock_ok",
                    "filename": "mock_ok.onnx",
                    "size_bytes": len(payload),
                    "sha256": sha_ok,
                    "download_sources": [{"id": "hf_mirror", "label_zh_hans": "MockMirror", "url": mock_url}],
                },
                {
                    "id": "mock_bad_sha",
                    "filename": "mock_bad_sha.onnx",
                    "size_bytes": len(payload),
                    "sha256": "0" * 64,
                    "download_sources": [{"id": "hf_mirror", "label_zh_hans": "MockMirror", "url": mock_url}],
                },
            ]
            mgr = ModelDownloadManager(models_dir=work_dir, models_provider=lambda: specs, auto_activate_on_done=False)

            mgr.start_download("mock_ok", "hf_mirror")
            for _ in range(50):
                st = mgr.get_status().get("mock_ok", {})
                if st.get("status") in ("done", "error"):
                    break
                time.sleep(0.05)
            self.assertEqual(mgr.get_status()["mock_ok"]["status"], "done")
            self.assertTrue((work_dir / "mock_ok.onnx").is_file())
            self.assertFalse((work_dir / "mock_ok.onnx.part").exists())
            self.assertEqual((work_dir / "mock_ok.onnx").read_bytes(), payload)

            # 2) SHA256 不匹配时自动清理 .part 并报错
            mgr.start_download("mock_bad_sha", "hf_mirror")
            for _ in range(50):
                st = mgr.get_status().get("mock_bad_sha", {})
                if st.get("status") in ("done", "error"):
                    break
                time.sleep(0.05)
            self.assertEqual(mgr.get_status()["mock_bad_sha"]["status"], "error")
            self.assertFalse((work_dir / "mock_bad_sha.onnx").exists())
            self.assertFalse((work_dir / "mock_bad_sha.onnx.part").exists())
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work_dir, ignore_errors=True)

    def test_sse_disconnect_fast_and_window_close_shutdown(self) -> None:
        import socket

        base = f"http://127.0.0.1:{self.port}"
        # 1) 打开 SSE 后直接断开 TCP，验证 sse_counter 1.5s 内迅速归零（不再傻等 15s）
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=2.0)
        sock.sendall(
            f"GET /api/batch/events?token={self.token} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n\r\n".encode("ascii")
        )
        head = sock.recv(256)
        self.assertIn(b"200 OK", head)
        for _ in range(20):
            if self.sse[0] == 1:
                break
            time.sleep(0.05)
        self.assertEqual(self.sse[0], 1)
        sock.close()
        for _ in range(30):
            if self.sse[0] == 0:
                break
            time.sleep(0.05)
        self.assertEqual(self.sse[0], 0)

        # 2) 点窗口 × 发送 POST /api/shutdown -> 触发 1.5s 优雅关服倒计时
        req_sd = urllib.request.Request(f"{base}/api/shutdown?token={self.token}", data=b"{}", method="POST")
        with urllib.request.urlopen(req_sd) as r:
            self.assertEqual(r.status, 200)
        self.assertTrue(self.sd_calls)
        self.assertAlmostEqual(self.sd_calls[-1][0], 1.5, places=2)
        self.assertFalse(self.sd_calls[-1][1])

        # 3) F5 刷新请求 /api/config 会触发 on_heartbeat 取消关服倒计时
        hb_before = self.hb_hits[0]
        req_cfg = urllib.request.Request(f"{base}/api/config", headers={"X-Auth-Token": self.token})
        with urllib.request.urlopen(req_cfg) as r:
            self.assertEqual(r.status, 200)
        self.assertGreater(self.hb_hits[0], hb_before)


class TestServerWatchdogAndMutex(unittest.TestCase):
    def test_watchdog_active_work_and_rdb_grace_period(self) -> None:
        from unittest import mock
        from src.app import server

        self.assertEqual(server.HEARTBEAT_TIMEOUT_S, 180.0)
        self.assertEqual(server.FORCE_EXIT_GRACE_S, 10.0)
        self.assertEqual(server.RDB_EXIT_GRACE_S, 120.0)

        fake_store = mock.Mock()
        fake_store.has_active_tasks.return_value = False
        fake_dl = mock.Mock()
        fake_dl.has_active_downloads.return_value = False

        # 无活跃任务/下载/RDB 写盘 -> False（且 rdb_writer 缺少该函数时安全返回 False）
        with mock.patch.object(server, "get_download_manager", return_value=fake_dl), \
                mock.patch.object(server, "rdb_writer", object()):
            self.assertFalse(server._has_active_work(fake_store))

        # 活跃下载 -> True
        fake_dl.has_active_downloads.return_value = True
        with mock.patch.object(server, "get_download_manager", return_value=fake_dl), \
                mock.patch.object(server, "rdb_writer", object()):
            self.assertTrue(server._has_active_work(fake_store))
        fake_dl.has_active_downloads.return_value = False

        # 活跃 RDB 写盘 -> True
        fake_rdb = mock.Mock()
        fake_rdb.has_active_rdb_writes.return_value = True
        with mock.patch.object(server, "get_download_manager", return_value=fake_dl), \
                mock.patch.object(server, "rdb_writer", fake_rdb):
            self.assertTrue(server._has_active_work(fake_store))

        # _wait_inflight_before_exit：活跃 RDB 写盘绝不在普通 grace_s 强杀，须等到写盘完成
        rdb_done_at = time.monotonic() + 0.30
        fake_rdb.has_active_rdb_writes.side_effect = lambda: time.monotonic() < rdb_done_at
        t0 = time.monotonic()
        with mock.patch.object(server, "rdb_writer", fake_rdb):
            server._wait_inflight_before_exit(fake_store, grace_s=0.08, rdb_grace_s=1.5, poll_s=0.02)
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.25)
        self.assertLess(elapsed, 1.2)
        fake_store.cancel_batch.assert_called_once()

        # 普通批处理任务仅等待 grace_s 后收尾
        fake_store.reset_mock()
        fake_store.has_active_tasks.return_value = True
        fake_rdb.has_active_rdb_writes.side_effect = None
        fake_rdb.has_active_rdb_writes.return_value = False
        t1 = time.monotonic()
        with mock.patch.object(server, "rdb_writer", fake_rdb):
            server._wait_inflight_before_exit(fake_store, grace_s=0.10, rdb_grace_s=1.5, poll_s=0.02)
        elapsed2 = time.monotonic() - t1
        self.assertGreaterEqual(elapsed2, 0.08)
        self.assertLess(elapsed2, 0.6)

    def test_mutex_reuse_wait_and_takeover(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock
        from src.app import server

        # 1) 首实例启动中：第 3 次轮询才复用成功 -> 返回 reused
        attempts = [0]

        def delayed_reuse(open_browser: bool = True) -> bool:
            attempts[0] += 1
            return attempts[0] >= 3

        with mock.patch.object(server, "_try_reuse_existing", side_effect=delayed_reuse):
            res = server._wait_existing_instance(timeout_s=1.0, interval_s=0.01, open_browser=False)
        self.assertEqual(res, "reused")
        self.assertEqual(attempts[0], 3)

        # 2) 超时仍连不上且无锁文件 -> 允许接管 takeover
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / ".server_lock.json"
            with mock.patch.object(server, "SERVER_LOCK_FILE", lock_p), \
                    mock.patch.object(server, "_try_reuse_existing", return_value=False):
                self.assertEqual(server._wait_existing_instance(timeout_s=0.04, interval_s=0.01, open_browser=False), "takeover")

                # 3) 超时仍连不上且锁文件中 PID 已死 -> 允许接管 takeover
                lock_p.write_text(json.dumps({"port": 1, "token": "x", "pid": 999999}), encoding="utf-8")
                with mock.patch.object(server, "_is_pid_alive", return_value=False):
                    self.assertEqual(
                        server._wait_existing_instance(timeout_s=0.04, interval_s=0.01, open_browser=False),
                        "takeover",
                    )

                # 4) 超时仍连不上但锁文件中 PID 仍存活 -> 返回 alive（禁止起第二个实例）
                with mock.patch.object(server, "_is_pid_alive", return_value=True):
                    self.assertEqual(
                        server._wait_existing_instance(timeout_s=0.04, interval_s=0.01, open_browser=False),
                        "alive",
                    )

    def test_normal_server_exit_clears_gpu_probe_even_if_busy(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock
        from src.app import server
        from src.core import model_manager as mm

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            probe = td_p / ".gpu_probe"
            lock_p = td_p / ".server_lock.json"
            ws_dir = td_p / "ws"
            probe.write_text("infer:test", encoding="utf-8")
            mm.gpu_busy_enter()
            try:
                with mock.patch.object(mm, "GPU_PROBE_FILE", probe), \
                        mock.patch.object(server, "SERVER_LOCK_FILE", lock_p), \
                        mock.patch.object(server, "WORKSPACE_DIR", ws_dir), \
                        mock.patch.object(server, "preflight_check", return_value=[]), \
                        mock.patch.object(server, "_acquire_mutex", return_value=(None, True)), \
                        mock.patch.object(server.ThreadingHTTPServer, "serve_forever", side_effect=KeyboardInterrupt):
                    rc = server.run_server(open_browser=False, port=0)
                self.assertEqual(rc, 0)
                self.assertFalse(probe.exists(), "正常退出路径进入 finally 应显式清除 .gpu_probe")
            finally:
                mm.gpu_busy_exit()
                probe.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
