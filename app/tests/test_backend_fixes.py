# -*- coding: utf-8 -*-
"""后端审计修复回归测试：蒙版局部替换、B1/B2 夹紧、同名 stem、配置容错、脱敏、BMP alpha、下载器、GPU 熔断、导入防重名。"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import struct
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from src.paths import CACHE_DIR

WORK = CACHE_DIR / "test_backend_fixes"


def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


class TestSessionStoreFixes(unittest.TestCase):
    def setUp(self) -> None:
        from src.app.session_store import SessionStore

        self.store = SessionStore()

    def tearDown(self) -> None:
        self.store.clear_all()

    def test_clamp_split(self) -> None:
        from src.app.session_store import _clamp_split

        self.assertEqual(_clamp_split(250, 550, "b1"), (250.0, 550.0))
        self.assertEqual(_clamp_split(-50, 5000, "b1"), (0.0, 1023.0))
        self.assertEqual(_clamp_split(500, 510, "b1"), (500.0, 531.0))
        self.assertEqual(_clamp_split(500, 510, "b2"), (479.0, 510.0))
        self.assertEqual(_clamp_split(1020, 1000, "b1"), (992.0, 1023.0))
        self.assertEqual(_clamp_split(None, 400, "b2"), (None, 400.0))
        with self.assertRaises(ValueError):
            _clamp_split(float("nan"), 400, "b1")

    def test_merge_preview_mask_keeps_untouched_full_res(self) -> None:
        from src.app.session_store import merge_preview_mask

        rng = np.random.default_rng(0)
        orig = rng.integers(0, 256, size=(2400, 1800), dtype=np.uint8)
        im = Image.fromarray(orig, "L")
        im.thumbnail((1200, 1200), Image.BILINEAR)
        prev = np.asarray(im, dtype=np.uint8).copy()
        prev[100:200, 100:200] = 0  # 用户在预览上擦掉一块
        merged, changed = merge_preview_mask(orig, prev)
        self.assertEqual(merged.shape, orig.shape)
        self.assertTrue((merged[220:380, 220:380] == 0).all())
        far = ~changed
        self.assertTrue(np.array_equal(merged[far], orig[far]))
        self.assertLess(changed.mean(), 0.05)

    def test_unique_stem_and_upload_cleanup(self) -> None:
        arrs = []
        for k in range(3):  # 内容不同、文件名同名（内容相同的会被去重，见 test_workspace_and_batch_import）
            arr = np.zeros((64, 48, 4), dtype=np.uint8)
            arr[10:50, 10:40] = [200, 100 + k, 50, 255]
            arrs.append(arr)
        a = self.store.add_uploaded_bytes("hero.png", _png_bytes(arrs[0], "RGBA"))
        b = self.store.add_uploaded_bytes("hero.jpg", _png_bytes(arrs[1], "RGBA"))
        c = self.store.add_uploaded_bytes("HERO.webp", _png_bytes(arrs[2], "RGBA"))
        self.assertEqual([a["stem"], b["stem"], c["stem"]], ["hero", "hero_2", "HERO_3"])
        src_b = Path(self.store._sessions[b["sid"]]["src_path"])
        self.assertTrue(src_b.is_file())
        self.assertTrue(self.store.delete_session(b["sid"]))
        self.assertFalse(src_b.exists())

    def test_batch_export_releases_arrays_and_lazy_reload(self) -> None:
        out_dir = WORK / "out"
        shutil.rmtree(WORK, ignore_errors=True)
        arr = np.zeros((320, 240, 4), dtype=np.uint8)
        arr[40:280, 60:180] = [180, 140, 120, 255]
        rec = self.store.add_uploaded_bytes("lazy.png", _png_bytes(arr, "RGBA"))
        sid = rec["sid"]
        self.assertTrue(self.store.has_active_tasks() is False)
        self.store.enqueue_batch([sid], params={"output_dir": str(out_dir), "alpha_mode": "skip"}, export=True)
        self.assertTrue(self.store.has_active_tasks())
        for _ in range(400):
            if not self.store.has_active_tasks():
                break
            time.sleep(0.05)
        self.assertFalse(self.store.has_active_tasks())
        raw = self.store._sessions[sid]
        self.assertEqual(raw["status"], "exported", raw["error"])
        self.assertIsNone(raw["src_rgb"])
        self.assertIsNone(raw["matte_rgba"])
        self.assertTrue(Path(raw["matte_cache"]).is_file())
        pub = self.store.get_session(sid)
        self.assertTrue(pub["has_matte"])
        self.assertEqual(pub["src_size"], [240, 320])
        info = self.store.recompute_sync(sid, {"b1_override": 300, "b2_override": 310})
        self.assertEqual(info["status"], "ready")
        self.assertEqual((info["b1_override"], info["b2_override"]), (300.0, 331.0))
        self.assertIsNotNone(raw["matte_rgba"])
        shutil.rmtree(WORK, ignore_errors=True)

    def test_sync_ops_counted_in_has_active_tasks(self) -> None:
        from src.app import session_store as ss

        arr = np.zeros((320, 240, 4), dtype=np.uint8)
        arr[40:280, 60:180] = [180, 140, 120, 255]
        sid = self.store.add_uploaded_bytes("sync_track.png", _png_bytes(arr, "RGBA"))["sid"]
        seen: list[bool] = []
        orig_render = ss.render_all_from_matte

        def spy_render(*a, **kw):
            seen.append(self.store.has_active_tasks())
            return orig_render(*a, **kw)

        out_dir = WORK / "sync_out"
        shutil.rmtree(out_dir, ignore_errors=True)
        try:
            with mock.patch.object(ss, "render_all_from_matte", side_effect=spy_render):
                self.store.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out_dir)})
                self.assertFalse(self.store.has_active_tasks())
                self.store.recompute_sync(sid, {"override_512": {"dx": 4, "dy": 0, "scale": 1.0}})
                self.assertFalse(self.store.has_active_tasks())
                mask = np.zeros((320, 240), dtype=np.uint8)
                mask[40:280, 60:180] = 255
                self.store.update_mask_sync(sid, _png_bytes(mask, "L"))
                self.assertFalse(self.store.has_active_tasks())
            self.assertEqual(seen, [True, True, True])
            orig_export = ss.export_three_bmps
            export_seen: list[bool] = []

            def spy_export(*a, **kw):
                export_seen.append(self.store.has_active_tasks())
                return orig_export(*a, **kw)

            with mock.patch.object(ss, "export_three_bmps", side_effect=spy_export):
                self.store.export_sync(sid)
            self.assertEqual(export_seen, [True])
            self.assertFalse(self.store.has_active_tasks())
            # 异常退出也必须正确归零计数
            with self.assertRaises(KeyError):
                self.store.recompute_sync("nonexistent_sid", {})
            self.assertFalse(self.store.has_active_tasks())
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_global_settings_not_locked_by_session_params(self) -> None:
        from src.app import session_store as ss
        from src.config_store import load_defaults

        arr = np.zeros((320, 240, 4), dtype=np.uint8)
        arr[40:280, 60:180] = [180, 140, 120, 255]
        sid = self.store.add_uploaded_bytes("global_cfg.png", _png_bytes(arr, "RGBA"))["sid"]

        # 未处理会话的提示文案应指向「继续生成未完成」而非旧的「全部生成」
        with self.assertRaises(KeyError) as ctx:
            self.store.get_rendered_arrays(sid)
        self.assertIn("继续生成未完成", str(ctx.exception))
        self.assertNotIn("全部生成", str(ctx.exception))

        # _run_process 与 rematte_sync 不得把全局工具栏/设置项锁进 rec["params"]
        run_params = {
            "matting_model": "birefnet_lite_512_fp16",
            "alpha_mode": "skip",
            "bottom_fade": True,
            "device_mode": "cpu",
            "feather_512": 2.0,
            "bg_preset": "ink_cyan",
        }
        self.store._run_process(sid, run_params, export=False, rematte=True)
        rec_params = self.store.get_session(sid)["params"]
        for global_k in ("matting_model", "alpha_mode", "bottom_fade", "device_mode", "feather_512"):
            self.assertNotIn(global_k, rec_params)
        self.assertEqual(rec_params.get("bg_preset"), "ink_cyan")

        self.store.rematte_sync(sid, {"matting_model": "ben2_fp16", "alpha_mode": "skip", "bottom_fade": True, "device_mode": "cpu"})
        rec_params2 = self.store.get_session(sid)["params"]
        for global_k in ("matting_model", "alpha_mode", "bottom_fade", "device_mode"):
            self.assertNotIn(global_k, rec_params2)

        # 修改全局配置（关闭 bottom_fade、修改 feather_512）后对旧图 recompute 必须立即生效
        custom_cfg = {**load_defaults(), "bottom_fade": False, "feather_512": 6.5}
        captured_params: list[dict] = []
        orig_render = ss.render_all_from_matte

        def capture_render(*a, **kw):
            captured_params.append(dict(kw.get("params") or {}))
            return orig_render(*a, **kw)

        with mock.patch.object(ss, "load_settings", return_value=custom_cfg), \
                mock.patch.object(ss, "render_all_from_matte", side_effect=capture_render):
            updated = self.store.recompute_sync(sid, {})
        self.assertIs(updated["info_1024"]["bottom_fade"], False)
        self.assertEqual(captured_params[-1]["feather_512"], 6.5)

    def test_recompute_failure_does_not_corrupt_session_overrides(self) -> None:
        from src.app import session_store as ss

        arr = np.zeros((320, 240, 4), dtype=np.uint8)
        arr[40:280, 60:180] = [180, 140, 120, 255]
        sid = self.store.add_uploaded_bytes("rollback.png", _png_bytes(arr, "RGBA"))["sid"]
        self.store.rematte_sync(sid, {"alpha_mode": "skip"})
        good_512 = {"dx": 6, "dy": -4, "scale": 1.1}
        good_2048 = {"dx": 8, "dy": -2, "scale": 1.0}
        self.store.recompute_sync(
            sid,
            {
                "override_512": good_512,
                "override_2048": good_2048,
                "b1_override": 260,
                "b2_override": 560,
                "params": {"bg_preset": "ink_cyan"},
            },
        )

        # 模拟越界触发 2048 下身段为空抛错：不得污染原有合法微调参数
        with mock.patch.object(ss, "render_all_from_matte", side_effect=ValueError("2048 下身段为空")):
            with self.assertRaisesRegex(ValueError, "2048 下身段为空"):
                self.store.recompute_sync(
                    sid,
                    {
                        "override_512": {"dx": 999, "dy": 999, "scale": 0.1},
                        "override_2048": {"dx": 9999, "dy": 9999, "scale": 0.1},
                        "b1_override": 850,
                        "b2_override": 950,
                        "params": {"bg_preset": "sunset"},
                    },
                )

        pub = self.store.get_session(sid)
        self.assertEqual(pub["override_512"], good_512)
        self.assertEqual(pub["override_2048"], good_2048)
        self.assertEqual((pub["b1_override"], pub["b2_override"]), (260.0, 560.0))
        self.assertEqual(pub["params"].get("bg_preset"), "ink_cyan")

        # 后续继续正常微调与导出完全可用
        after = self.store.recompute_sync(sid, {"override_512": {"dx": 12, "dy": 0, "scale": 1.0}})
        self.assertEqual(after["status"], "ready")
        self.assertEqual(after["override_512"]["dx"], 12)
        self.assertEqual(after["override_2048"], good_2048)


class TestConfigAndDiagnostics(unittest.TestCase):
    def test_settings_bad_json_backup_and_coerce(self) -> None:
        import src.config_store as cs

        d = WORK / "cfg"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "settings.json"
        p.write_text("{broken", encoding="utf-8")
        with mock.patch.object(cs, "USER_SETTINGS_PATH", p):
            cfg = cs.load_settings()
            self.assertEqual(cfg["device_mode"], cs.load_defaults()["device_mode"])
            self.assertTrue((d / "settings.json.bad").is_file())
            self.assertFalse(p.exists())
            saved = cs.save_settings({
                "fade_start": "640.4", "feather_512": "2.5", "bottom_fade": "false",
                "device_mode": "turbo", "alpha_mode": "skip", "auto_open_output": 0, "feather_1024": "abc",
                "bg_preset": "ember_gold",
            })
            self.assertEqual(saved["fade_start"], 640)
            self.assertEqual(saved["feather_512"], 2.5)
            self.assertIs(saved["bottom_fade"], False)
            self.assertEqual(saved["device_mode"], "auto")
            self.assertEqual(saved["alpha_mode"], "skip")
            self.assertIs(saved["auto_open_output"], False)
            self.assertEqual(saved["feather_1024"], cs.load_defaults()["feather_1024"])
            self.assertEqual(saved["bg_preset"], "ember_gold")
            # 非法 bg_preset 回退默认 auto；旧版 keep_bg_rgb=False 自动迁移为 black
            p.write_text('{"keep_bg_rgb": false}', encoding="utf-8")
            self.assertEqual(cs.load_settings()["bg_preset"], "black")
            # v1 出厂默认的 1024 渐隐/羽化自动升级为官方对齐值；用户改过的值不动
            p.write_text('{"schema_version": 1, "fade_start": 600, "fade_end": 1000, "feather_1024": 3.0}', encoding="utf-8")
            up = cs.load_settings()
            self.assertEqual((up["fade_start"], up["fade_end"], up["feather_1024"]), (694, 1024, 1.0))
            p.write_text('{"schema_version": 1, "fade_start": 650, "feather_1024": 2.0}', encoding="utf-8")
            kept = cs.load_settings()
            self.assertEqual((kept["fade_start"], kept["feather_1024"]), (650, 2.0))
        shutil.rmtree(d, ignore_errors=True)

    def test_redact_case_and_slash_variants(self) -> None:
        import src.app.diagnostics as dg

        with mock.patch.object(dg.getpass, "getuser", return_value="Alice"), \
                mock.patch.object(dg.Path, "home", return_value=Path("C:\\Users\\Alice")):
            txt = "a C:\\Users\\Alice\\x b c:/users/alice/y c C:\\\\Users\\\\ALICE\\\\z d D:\\work\\alice_proj e"
            out = dg._redact(txt)
        self.assertNotIn("alice", out.lower())
        self.assertIn("<HOME>\\x", out)
        self.assertIn("<HOME>/y", out)


class TestImageIo(unittest.TestCase):
    def setUp(self) -> None:
        WORK.mkdir(parents=True, exist_ok=True)

    def test_bmp32_alpha_detected(self) -> None:
        from src.core.bmp_io import encode_bmp32
        from src.paths import has_file_alpha_channel, load_image_rgba

        arr = np.zeros((40, 30, 4), dtype=np.uint8)
        arr[..., :3] = 120
        arr[5:20, 5:20, 3] = 255
        p = WORK / "中文 透明.bmp"
        p.write_bytes(encode_bmp32(arr))
        self.assertTrue(has_file_alpha_channel(p))
        got = load_image_rgba(p)
        self.assertTrue(np.array_equal(got[..., 3], arr[..., 3]))
        # alpha 全 0 视为不透明
        arr[..., 3] = 0
        p.write_bytes(encode_bmp32(arr))
        self.assertFalse(has_file_alpha_channel(p))
        self.assertTrue((load_image_rgba(p)[..., 3] == 255).all())
        p.unlink()

    def test_large_jpeg_downscaled(self) -> None:
        from src.paths import load_image_rgba

        p = WORK / "big.jpg"
        Image.new("RGB", (9000, 3000), (10, 200, 30)).save(p, quality=80)
        got = load_image_rgba(p, max_side=4096)
        self.assertEqual(got.shape, (1365, 4096, 4))
        p.unlink()

    def test_bmp_atomic_no_tmp_left(self) -> None:
        from src.core.bmp_io import save_bmp32

        p = WORK / "atomic_512.bmp"
        save_bmp32(p, np.zeros((512, 512, 4), dtype=np.uint8))
        self.assertEqual(p.stat().st_size, 1_048_632)
        self.assertEqual(list(WORK.glob(".atomic_512.bmp.*")), [])
        p.unlink()


class TestDownloaderFixes(unittest.TestCase):
    def test_short_body_bad_sha_fallback_and_existing_file_check(self) -> None:
        from src.matting.downloader import ModelDownloadManager

        payload = b"SAN14_DL_" * 10000
        sha = hashlib.sha256(payload).hexdigest()
        d = WORK / "dl"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/short"):
                    body = payload[: len(payload) // 2]
                elif self.path.startswith("/garbage"):
                    body = b"X" * len(payload)
                else:
                    rng = self.headers.get("Range")
                    start = int(rng.split("=", 1)[1].split("-", 1)[0]) if rng else 0
                    body = payload[start:]
                    self.send_response(206 if start else 200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        spec = {
            "id": "m", "filename": "m.onnx", "size_bytes": len(payload), "sha256": sha,
            "download_sources": [
                {"id": "a", "url": f"{base}/short"},
                {"id": "b", "url": f"{base}/garbage"},
                {"id": "c", "url": f"{base}/ok"},
            ],
        }
        try:
            mgr = ModelDownloadManager(models_dir=d, models_provider=lambda: [spec], auto_activate_on_done=False)

            def wait() -> dict:
                for _ in range(200):
                    st = mgr.get_status().get("m", {})
                    if st.get("status") in ("done", "error", "cancelled"):
                        return st
                    time.sleep(0.05)
                return mgr.get_status().get("m", {})

            mgr.start_download("m", "a")
            self.assertEqual(wait()["status"], "done")
            self.assertEqual((d / "m.onnx").read_bytes(), payload)
            # 已存在但内容被篡改：SHA 不符视为未安装并重下
            (d / "m.onnx").write_bytes(b"tampered")
            mgr.start_download("m", "c")
            self.assertEqual(wait()["status"], "done")
            self.assertEqual((d / "m.onnx").read_bytes(), payload)
            # 旧线程状态不得覆盖新任务：用过期 gen 更新应被忽略
            mgr._update("m", -1, status="error", error="stale")
            self.assertEqual(mgr.get_status()["m"]["status"], "done")
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(d, ignore_errors=True)

    def test_worker_unexpected_exception_sets_error(self) -> None:
        from src.matting.downloader import ModelDownloadManager

        spec = {"id": "x", "filename": "x.onnx", "download_sources": [{"id": "a", "url": "http://127.0.0.1:9/x"}]}
        mgr = ModelDownloadManager(models_dir=WORK / "dl2", models_provider=lambda: [spec], auto_activate_on_done=False)
        with mock.patch.object(ModelDownloadManager, "_download_all_sources", side_effect=RuntimeError("boom")):
            mgr.start_download("x", "a")
            for _ in range(100):
                if mgr.get_status()["x"]["status"] == "error":
                    break
                time.sleep(0.02)
        st = mgr.get_status()["x"]
        self.assertEqual(st["status"], "error")
        self.assertIn("boom", st["error"])
        self.assertFalse(mgr.has_active_downloads())
        shutil.rmtree(WORK / "dl2", ignore_errors=True)

    def test_has_active_downloads_tracks_downloading_and_verifying(self) -> None:
        from src.matting.downloader import ModelDownloadManager

        mgr = ModelDownloadManager(models_dir=WORK / "dl_active", models_provider=lambda: [], auto_activate_on_done=False)
        self.assertFalse(mgr.has_active_downloads())
        mgr._update("m1", status="downloading")
        self.assertTrue(mgr.has_active_downloads())
        mgr._update("m1", status="verifying")
        self.assertTrue(mgr.has_active_downloads())
        mgr._update("m1", status="done")
        self.assertFalse(mgr.has_active_downloads())
        mgr._update("m2", status="cancelled")
        mgr._update("m3", status="error")
        self.assertFalse(mgr.has_active_downloads())

    def test_bat_launcher_ascii_crlf_and_copy_hint(self) -> None:
        bat = Path(__file__).resolve().parents[2] / "启动工具.bat"
        self.assertTrue(bat.is_file(), f"缺少启动脚本: {bat}")
        raw = bat.read_bytes()
        self.assertTrue(all(b < 128 for b in raw), "启动工具.bat 必须保持纯 ASCII")
        self.assertIn(b"\r\n", raw)
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), "启动工具.bat 必须使用 CRLF 换行")
        text = raw.decode("ascii")
        self.assertNotIn("chcp 65001", text.lower())
        self.assertIn("shortcut", text.lower())
        self.assertIn("desktop", text.lower())

    def test_gpu_fallback_reason_mentions_models_settings_tab(self) -> None:
        import src.core.model_manager as mm

        fake_model = WORK / "fake_hint.onnx"
        WORK.mkdir(parents=True, exist_ok=True)
        fake_model.write_bytes(b"fake")
        mgr = mm.ModelManager()
        mgr._gpu_guard_tripped = False
        try:
            with mock.patch.object(mm, "gpu_runtime_fallback_active", return_value=True), \
                    mock.patch.object(mm, "_preferred_gpu_providers", return_value=["DmlExecutionProvider"]), \
                    mock.patch.object(mm, "_load_cpu_session", return_value=mock.Mock()):
                mgr.get_matting_session("m_hint", fake_model, device_mode="auto")
            reason = mgr.get_matting_meta()["fallback_reason"]
            self.assertIn("模型与设置", reason)
            self.assertNotIn("在诊断中", reason)
        finally:
            fake_model.unlink(missing_ok=True)


class TestGpuGuardAndApi(unittest.TestCase):
    def setUp(self) -> None:
        from src.app.api_routes import handle_get, handle_write
        from src.app.session_store import SessionStore

        store = SessionStore()
        self.store = store

        class TH(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: object) -> None:
                pass

            def do_GET(self) -> None:
                import urllib.parse as up

                p = up.urlparse(self.path)
                handle_get(self, p.path, up.parse_qs(p.query), store, lambda: None, [0])

            def do_POST(self) -> None:
                import urllib.parse as up

                p = up.urlparse(self.path)
                n = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(n) if n else b""
                handle_write(self, "POST", p.path, up.parse_qs(p.query), raw, store, lambda: None, lambda **k: None)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), TH)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_reset_gpu_guard_and_diagnostics_field(self) -> None:
        import src.core.model_manager as mm

        mm.mark_gpu_runtime_fallback()
        with urllib.request.urlopen(f"{self.base}/api/diagnostics") as r:
            self.assertTrue(json.loads(r.read())["gpu_guard_tripped"])
        req = urllib.request.Request(f"{self.base}/api/system/reset-gpu-guard", data=b"", method="POST")
        with urllib.request.urlopen(req) as r:
            self.assertEqual(json.loads(r.read()), {"ok": True})
        self.assertFalse(mm.gpu_runtime_fallback_active())
        self.assertFalse(mm.GPU_PROBE_FILE.exists())
        with urllib.request.urlopen(f"{self.base}/api/diagnostics") as r:
            self.assertFalse(json.loads(r.read())["gpu_guard_tripped"])

    def test_import_rejects_builtin_filename(self) -> None:
        from src.matting.registry import builtin_model_filenames

        names = sorted(builtin_model_filenames())
        self.assertTrue(names)
        url = f"{self.base}/api/models/import?name={urllib.request.quote(names[0])}&input_size=1024"
        req = urllib.request.Request(url, data=b"fake", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_static_traversal_blocked(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/../src/paths.py")
        self.assertEqual(ctx.exception.code, 404)

    def test_source_thumb_size_and_cache(self) -> None:
        import src.app.session_store as ss

        WORK.mkdir(parents=True, exist_ok=True)
        src = WORK / "thumb_src.png"
        arr = np.full((300, 400, 4), (40, 120, 200, 255), dtype=np.uint8)
        Image.fromarray(arr, "RGBA").save(src, format="PNG")
        try:
            pub = self.store.add_file(src, force=True, _defer_save=True)
            sid = pub["sid"]
            data1 = self.store.get_image_bytes(sid, "source_thumb")
            self.assertIsNotNone(data1)
            im = Image.open(io.BytesIO(data1))
            self.assertLessEqual(max(im.size), 128)
            self.assertEqual(im.size, (128, 96))
            self.assertIn("source_thumb", self.store._sessions[sid]["previews"])
            with mock.patch.object(ss, "load_image_rgba", side_effect=AssertionError("should hit cache")):
                data2 = self.store.get_image_bytes(sid, "source_thumb")
                with urllib.request.urlopen(f"{self.base}/api/sessions/{sid}/image/source_thumb") as r:
                    self.assertEqual(r.status, 200)
                    data3 = r.read()
            self.assertEqual(data2, data1)
            self.assertEqual(data3, data1)
        finally:
            self.store.clear_all()
            src.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
