# -*- coding: utf-8 -*-
"""素材队列自动保存/恢复、output 成品三件套读取、批量导入与批量还原回归测试。"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.app.output_library import list_output_sets, load_output_set, render_output_thumb
from src.app.session_store import SessionStore
from src.core.bmp_io import save_bmp32
from src.importer.rdb_writer import import_portrait_sets, restore_portrait_sets
from src.importer.san14_rdb import get_importer_status, list_portrait_slots
try:
    from test_importer_rdb import _build_synthetic_rdb  # unittest discover -s tests
except ImportError:  # python -m unittest tests.xxx
    from tests.test_importer_rdb import _build_synthetic_rdb


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _sprite() -> np.ndarray:
    arr = np.zeros((320, 240, 4), dtype=np.uint8)
    arr[40:300, 60:180] = [180, 140, 120, 255]
    return arr


class TestWorkspacePersistence(unittest.TestCase):
    def test_save_restore_roundtrip_keeps_tuning_and_matte(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            s1 = SessionStore(workspace_dir=ws)
            rec = s1.add_uploaded_bytes("关羽 立绘.png", _png_bytes(_sprite()))
            sid = rec["sid"]
            s1.rematte_sync(sid, {"alpha_mode": "skip"})
            ov2048 = {"dx": 12, "dy": -8, "scale": 0.9}
            s1.recompute_sync(sid, {"override_512": {"dx": 5, "dy": 0, "scale": 1.1}, "override_2048": ov2048})

            manifest = json.loads((ws / "sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["sessions"][0]["sid"], sid)
            self.assertTrue(manifest["sessions"][0]["src_path"].startswith("ws:"), "上传副本须按工作区相对路径保存")
            self.assertTrue((ws / "mattes" / f"{sid}.png").is_file())
            self.assertTrue((ws / "previews" / sid / "preview_2048.png").is_file())

            # 模拟重启：新实例从工作区恢复
            s2 = SessionStore(workspace_dir=ws)
            self.assertEqual(s2.restore_workspace(), 1)
            pub = s2.get_session(sid)
            self.assertEqual(pub["name"], "关羽 立绘.png")
            self.assertEqual(pub["status"], "ready")
            self.assertTrue(pub["has_matte"])
            self.assertEqual(pub["override_2048"], ov2048)
            self.assertEqual(pub["override_512"]["scale"], 1.1)
            self.assertEqual(pub["src_size"], [240, 320])
            # 预览直接读盘，不需要重算
            self.assertIsNone(s2._sessions[sid]["matte_rgba"])
            png = s2.get_image_bytes(sid, "preview_512_rgb")
            self.assertTrue(png and png.startswith(b"\x89PNG"))
            self.assertIsNone(s2._sessions[sid]["matte_rgba"])
            # 预览文件丢失时从蒙版缓存重算
            (ws / "previews" / sid / "unit_2048.png").unlink()
            self.assertTrue(s2.get_image_bytes(sid, "unit_2048").startswith(b"\x89PNG"))
            # 恢复后继续微调与导入取图
            info = s2.recompute_sync(sid, {"override_2048": None})
            self.assertIsNone(info["override_2048"])
            rnd, _ = s2.get_rendered_arrays(sid)
            self.assertEqual(rnd["out_2048"].shape, (1024, 2048, 4))

            # 删除会话后副本 / 蒙版 / 预览一并清掉，清单为空
            self.assertTrue(s2.delete_session(sid))
            self.assertFalse((ws / "mattes" / f"{sid}.png").exists())
            self.assertFalse((ws / "previews" / sid).exists())
            self.assertEqual(list((ws / "sources").iterdir()), [])
            self.assertEqual(json.loads((ws / "sessions.json").read_text(encoding="utf-8"))["sessions"], [])

    def test_restore_marks_missing_source_and_prunes_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ext = Path(td) / "外部原图.png"
            ext.write_bytes(_png_bytes(_sprite()))
            s1 = SessionStore(workspace_dir=ws)
            pending = s1.add_file(ext)
            (ws / "sources").mkdir(parents=True, exist_ok=True)
            orphan = ws / "sources" / "orphan_x.png"
            orphan.write_bytes(b"junk")
            ext.unlink()

            s2 = SessionStore(workspace_dir=ws)
            self.assertEqual(s2.restore_workspace(), 1)
            pub = s2.get_session(pending["sid"])
            self.assertEqual(pub["status"], "error")
            self.assertIn("不存在", pub["error"])
            self.assertTrue(pub["src_missing"])
            self.assertFalse(orphan.exists())

    def test_restore_keeps_session_usable_when_source_missing_but_matte_exists(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            out = Path(td) / "output"
            ext = Path(td) / "关羽.png"
            ext.write_bytes(_png_bytes(_sprite()))
            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s1 = SessionStore(workspace_dir=ws)
                sid = s1.add_file(ext)["sid"]
                s1.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out)})
                s1.export_sync(sid)
                # 用户移走 input 原图，但工作区里的蒙版与 output 成品仍在
                ext.unlink()

                s2 = SessionStore(workspace_dir=ws)
                self.assertEqual(s2.restore_workspace(), 1)
                pub = s2.get_session(sid)
                self.assertEqual(pub["status"], "exported")
                self.assertEqual(pub["error"], "")
                self.assertTrue(pub["src_missing"])
                self.assertTrue(pub["has_matte"])
                # 回退使用蒙版 RGB：微调、重新导出和导入取图都可用不崩溃
                tuned = s2.recompute_sync(sid, {"override_512": {"dx": 6, "dy": -4, "scale": 1.1}})
                self.assertEqual(tuned["status"], "ready")
                self.assertTrue(tuned["src_missing"])
                rnd, _ = s2.get_rendered_arrays(sid)
                self.assertEqual(rnd["out_512"].shape, (512, 512, 4))
                exp = s2.export_sync(sid)
                self.assertEqual(exp["status"], "exported")
                # source_raw 原图缺失时不抛 500
                self.assertIsNone(s2.get_image_bytes(sid, "source_raw"))

    def test_delete_or_clear_during_batch_produces_no_ghost_files_or_events(self) -> None:
        from unittest import mock
        from src.app import session_store as ss

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            out = Path(td) / "out"
            s = SessionStore(workspace_dir=ws)
            sub = s.subscribe()
            try:
                sid = s.add_uploaded_bytes("ghost.png", _png_bytes(_sprite()))["sid"]
                orig_prepare = ss.prepare_matte

                def prepare_then_delete(*a, **kw):
                    res = orig_prepare(*a, **kw)
                    s.delete_session(sid)
                    return res

                with mock.patch.object(ss, "prepare_matte", side_effect=prepare_then_delete):
                    s._run_process(sid, {"alpha_mode": "skip", "output_dir": str(out)}, export=True, rematte=True)

                self.assertIsNone(s.get_session(sid))
                self.assertFalse(out.exists() and any(out.glob("ghost_*.bmp")), "已删除会话不得写出任何 BMP")
                self.assertFalse((ws / "mattes" / f"{sid}.png").exists(), "已删除会话不得写出蒙版缓存")
                self.assertFalse((ws / "previews" / sid).exists(), "已删除会话不得写出预览目录")
                events = []
                while not sub.empty():
                    events.append(sub.get_nowait())
                self.assertFalse(any("event: session_done" in e or "event: session_error" in e for e in events))

                # clear_all() 须先取消队列中所有待跑任务
                sids = []
                for k in range(3):
                    arr = _sprite()
                    arr[50, 70 + k] = [k + 1, 20, 30, 255]
                    sids.append(s.add_uploaded_bytes(f"q{k}.png", _png_bytes(arr))["sid"])
                with mock.patch.object(s, "cancel_batch", wraps=s.cancel_batch) as spy_cancel:
                    s.clear_all()
                    spy_cancel.assert_called_once()
                self.assertEqual(s.list_sessions(), [])
            finally:
                s.unsubscribe(sub)

    def test_continue_reuses_matte_and_force_rematte_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s = SessionStore(workspace_dir=Path(td) / "ws")
            sid = s.add_uploaded_bytes("edit.png", _png_bytes(_sprite()))["sid"]
            s.rematte_sync(sid, {"alpha_mode": "skip"})
            s.recompute_sync(sid, {"override_2048": {"dx": 10, "dy": 0, "scale": 1.0}})
            mask = np.zeros((320, 240), dtype=np.uint8)
            mask[40:200, 60:180] = 255  # 手动擦掉下半身
            buf = io.BytesIO()
            Image.fromarray(mask, "L").save(buf, format="PNG")
            s.update_mask_sync(sid, buf.getvalue())
            edited_alpha = s._sessions[sid]["matte_rgba"][:, :, 3].copy()
            params = {"alpha_mode": "skip", "output_dir": str(Path(td) / "out")}

            # 继续生成未完成：沿用细抠蒙版，直接导出
            s._run_process(sid, params, export=True, rematte=False)
            self.assertEqual(s._sessions[sid]["status"], "exported", s._sessions[sid]["error"])
            self.assertTrue(s._ensure_arrays(sid))
            self.assertTrue(np.array_equal(s._sessions[sid]["matte_rgba"][:, :, 3], edited_alpha))
            self.assertTrue(s._sessions[sid]["matting_info"].get("edited_manually"))

            # 全部生成：强制重新抠图覆盖蒙版，微调参数保留
            s._run_process(sid, params, export=True)
            self.assertEqual(s._sessions[sid]["status"], "exported", s._sessions[sid]["error"])
            self.assertTrue(s._ensure_arrays(sid))
            self.assertFalse(np.array_equal(s._sessions[sid]["matte_rgba"][:, :, 3], edited_alpha))
            self.assertFalse(s._sessions[sid]["matting_info"].get("edited_manually"))
            self.assertEqual(s.get_session(sid)["override_2048"]["dx"], 10)

            # 后端入队参数透传
            self.assertEqual(s.enqueue_batch([sid], params=params, export=True, rematte=False), 1)
            job = s._queue.queue[0] if s._queue.qsize() else None
            if job is not None:
                self.assertFalse(job["rematte"])


class TestQueueDedupe(unittest.TestCase):
    def test_same_content_is_not_added_twice_and_folder_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            s = SessionStore(workspace_dir=ws)
            raw = _png_bytes(_sprite())
            a = s.add_uploaded_bytes("张飞.png", raw, folder="第一批\\武将")
            self.assertFalse(a["duplicate"])
            self.assertEqual(a["src_folder"], "第一批/武将")
            b = s.add_uploaded_bytes("张飞_副本.png", raw, folder="别的文件夹")  # 改名也认得出
            self.assertTrue(b["duplicate"])
            self.assertEqual(b["sid"], a["sid"])
            self.assertEqual(len(s.list_sessions()), 1)
            self.assertEqual(len(list((ws / "sources").iterdir())), 1, "重复的图不应再存一份副本")

            folder = Path(td) / "input"
            folder.mkdir()
            (folder / "a.png").write_bytes(raw)  # 与已上传的同内容
            other = _sprite()
            other[50:60, 70:90] = [10, 20, 30, 255]
            (folder / "b.png").write_bytes(_png_bytes(other))
            added, skipped, done = s.scan_folder(folder)
            self.assertEqual((len(added), skipped, done), (1, 1, 0))
            self.assertEqual(added[0]["src_folder"], "input")
            self.assertEqual(s.scan_folder(folder), ([], 2, 0))

            # 文件夹与指纹随工作区保存 / 恢复
            s2 = SessionStore(workspace_dir=ws)
            s2.restore_workspace()
            folders = sorted(x["src_folder"] for x in s2.list_sessions())
            self.assertEqual(folders, ["input", "第一批/武将"])
            self.assertTrue(s2.add_uploaded_bytes("again.png", raw)["duplicate"])

    def test_remove_duplicates_keeps_most_progressed_and_legacy_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            s = SessionStore(workspace_dir=ws)
            raw = _png_bytes(_sprite())
            first = s.add_uploaded_bytes("x.png", raw)["sid"]
            s.rematte_sync(first, {"alpha_mode": "skip"})
            # 模拟 2.1 之前的清单：没有指纹，同一张图被加了两次
            m = json.loads((ws / "sessions.json").read_text(encoding="utf-8"))
            dup = dict(m["sessions"][0])
            dup.update({"sid": "abcdef123456", "status": "pending", "matte_cache": None, "stem": "x_2"})
            src = Path(s._sessions[first]["src_path"])
            copy = src.with_name("dup_" + src.name)
            copy.write_bytes(raw)
            dup["src_path"] = "ws:sources/" + copy.name
            m["sessions"].insert(0, dup)  # 重复项排在前面，也不能把有进度的那份删掉
            for item in m["sessions"]:
                item.pop("src_sha1", None)
            (ws / "sessions.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")

            s2 = SessionStore(workspace_dir=ws)
            self.assertEqual(s2.restore_workspace(), 2)
            self.assertEqual(s2.remove_duplicates(), ["abcdef123456"])
            left = s2.list_sessions()
            self.assertEqual([x["sid"] for x in left], [first])
            self.assertTrue(left[0]["has_matte"])
            self.assertFalse(copy.exists())

class TestOutputIndex(unittest.TestCase):
    def test_exported_image_is_recognised_after_queue_cleared(self) -> None:
        from unittest import mock

        from src.core.output_index import INDEX_NAME, lookup

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "output"
            ws = Path(td) / "ws"
            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s = SessionStore(workspace_dir=ws)
                raw = _png_bytes(_sprite())
                sid = s.add_uploaded_bytes("赵云.png", raw)["sid"]
                s.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(sid)
                entries = json.loads((out / INDEX_NAME).read_text(encoding="utf-8"))["entries"]
                self.assertEqual(list(entries.values())[0]["stem"], "赵云")

                # 清空队列后换个名字、换个文件夹再拖进来：认得出，不进队列，也不存副本
                s.clear_all()
                again = s.add_uploaded_bytes("改了名的.png", raw, folder="另一个文件夹")
                self.assertTrue(again["already_done"])
                self.assertIsNone(again["sid"])
                self.assertEqual(s.list_sessions(), [])
                self.assertEqual(list((ws / "sources").iterdir()), [])
                folder = Path(td) / "in"
                folder.mkdir()
                (folder / "x.png").write_bytes(raw)
                self.assertEqual(s.scan_folder(folder), ([], 0, 1))

                # 用户手动删掉 output 里的成品：视为未完成，可以重新加入、重新生成
                (out / "赵云_2048.bmp").unlink()
                self.assertFalse(lookup(out, entries and list(entries)[0])["complete"])
                back = s.add_uploaded_bytes("赵云.png", raw)
                self.assertFalse(back["already_done"])
                self.assertEqual(back["stem"], "赵云", "不应再生成 _2")
                self.assertEqual(back["status"], "pending")

    def test_deleted_outputs_reset_status_and_restore_backfills_index(self) -> None:
        from unittest import mock

        from src.core.output_index import INDEX_NAME

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "output"
            ws = Path(td) / "ws"
            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s = SessionStore(workspace_dir=ws)
                sid = s.add_uploaded_bytes("a.png", _png_bytes(_sprite()))["sid"]
                s.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(sid)
                # 模拟升级前导出的会话：output 里没有索引
                (out / INDEX_NAME).unlink()
                s2 = SessionStore(workspace_dir=ws)
                s2.restore_workspace()
                self.assertTrue((out / INDEX_NAME).is_file(), "恢复时应把队列里已导出的图补登进索引")
                self.assertEqual(s2.get_session(sid)["status"], "exported")
                (out / "a_512.bmp").unlink()
                self.assertEqual(s2.list_sessions()[0]["status"], "ready")

    def test_rework_force_add_keeps_stem_and_restores_tuning(self) -> None:
        from unittest import mock

        from src.app.api_routes import handle_write
        from src.core.output_index import INDEX_NAME, lookup

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "output"
            ws = Path(td) / "ws"
            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s = SessionStore(workspace_dir=ws)
                raw = _png_bytes(_sprite())
                sid = s.add_uploaded_bytes("赵云.png", raw)["sid"]
                s.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out)})
                s.recompute_sync(
                    sid,
                    {
                        "override_512": {"dx": 6, "dy": -4, "scale": 1.15},
                        "override_1024": {"dx": -3, "dy": 5, "scale": 0.95, "fade_start": 720},
                        "override_2048": {"dx": 8, "dy": -6, "scale": 1.05},
                        "b1_override": np.float32(310.0),
                        "b2_override": np.float64(615.0),
                        "params": {"bg_preset": "sunset", "output_dir": str(out)},
                    },
                )
                s.export_sync(sid)

                entries = json.loads((out / INDEX_NAME).read_text(encoding="utf-8"))["entries"]
                entry = list(entries.values())[0]
                self.assertEqual(entry["stem"], "赵云")
                self.assertEqual(entry["tuning"]["override_2048"]["dx"], 8)
                self.assertEqual(entry["tuning"]["b1_override"], 310.0)
                self.assertEqual(entry["tuning"]["params"], {"bg_preset": "sunset"})
                self.assertNotIn("output_dir", entry["tuning"]["params"])

                # 模拟升级前旧索引缺少 tuning：恢复工作区时自动补齐
                old_doc = json.loads((out / INDEX_NAME).read_text(encoding="utf-8"))
                for v in old_doc["entries"].values():
                    v.pop("tuning", None)
                (out / INDEX_NAME).write_text(json.dumps(old_doc, ensure_ascii=False), encoding="utf-8")
                s_backfill = SessionStore(workspace_dir=ws)
                s_backfill.restore_workspace()
                self.assertEqual(
                    lookup(out, s_backfill.list_sessions()[0]["src_sha1"])["tuning"]["params"],
                    {"bg_preset": "sunset"},
                )

                # 清空队列后，默认拦截；force=True 放行返工，沿用原 stem 并自动回填微调
                s.clear_all()
                blocked = s.add_uploaded_bytes("改名赵云.png", raw)
                self.assertTrue(blocked["already_done"])
                rework = s.add_uploaded_bytes("改名赵云.png", raw, folder="返工批次", force=True)
                self.assertFalse(rework["already_done"])
                self.assertFalse(rework["duplicate"])
                self.assertTrue(rework["tuning_restored"])
                self.assertEqual(rework["stem"], "赵云", "返工须沿用原成品名覆盖，不生成新名字或 _2")
                self.assertEqual(rework["override_512"], {"dx": 6, "dy": -4, "scale": 1.15})
                self.assertEqual(rework["override_1024"]["fade_start"], 720)
                self.assertEqual(rework["override_2048"], {"dx": 8, "dy": -6, "scale": 1.05})
                self.assertEqual(rework["b1_override"], 310.0)
                self.assertEqual(rework["b2_override"], 615.0)
                self.assertEqual(rework["params"].get("bg_preset"), "sunset")

                # 已在队列中时即便 force=True 也仍去重
                dup = s.add_uploaded_bytes("再拖一次.png", raw, force=True)
                self.assertTrue(dup["duplicate"])
                self.assertEqual(dup["sid"], rework["sid"])

                # 返工重新导出：仍精准覆盖原三件套，不产生多余文件
                s.rematte_sync(rework["sid"], {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(rework["sid"])
                bmps = sorted(p.name for p in out.glob("*.bmp"))
                self.assertEqual(bmps, ["赵云_1024.bmp", "赵云_2048.bmp", "赵云_512.bmp"])

                # API 路由透传 force 参数（upload + scan-input）
                s.clear_all()
                folder = Path(td) / "in"
                folder.mkdir()
                (folder / "renamed.png").write_bytes(raw)

                def _call(method: str, path: str, query: dict[str, list[str]], body: bytes) -> dict:
                    buf = io.BytesIO()
                    h = mock.Mock()
                    h.wfile = buf
                    handle_write(h, method, path, query, body, s, lambda: None, lambda **_: None)
                    return json.loads(buf.getvalue().decode("utf-8"))

                r1 = _call("POST", "/api/sessions/scan-input", {}, json.dumps({"folder": str(folder)}).encode("utf-8"))
                self.assertEqual((r1["count"], r1["skipped_done"]), (0, 1))
                r2 = _call(
                    "POST",
                    "/api/sessions/scan-input",
                    {},
                    json.dumps({"folder": str(folder), "force": True}).encode("utf-8"),
                )
                self.assertEqual((r2["count"], r2["skipped_done"], r2["tuning_restored"]), (1, 0, 1))
                self.assertEqual(r2["added"][0]["stem"], "赵云")

                s.clear_all()
                r3 = _call("POST", "/api/sessions/upload", {"name": ["u.png"], "force": ["1"]}, raw)
                self.assertFalse(r3["already_done"])
                self.assertTrue(r3["tuning_restored"])
                self.assertEqual(r3["session"]["stem"], "赵云")

    def test_same_name_new_image_avoids_overwriting_existing_output(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "output"
            ws = Path(td) / "ws"
            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s = SessionStore(workspace_dir=ws)
                arr_a = _sprite()
                raw_a = _png_bytes(arr_a)
                sid_a = s.add_uploaded_bytes("赵云.png", raw_a)["sid"]
                s.rematte_sync(sid_a, {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(sid_a)
                orig_512 = (out / "赵云_512.bmp").read_bytes()

                # 清空队列后，换批加入不同内容（不同 SHA-1）的同名新图赵云.png -> 必须分配 赵云_2 不覆写旧成品
                s.clear_all()
                arr_b = _sprite()
                arr_b[60:120, 80:140] = [20, 200, 220, 255]
                raw_b = _png_bytes(arr_b)
                rec_b = s.add_uploaded_bytes("赵云.png", raw_b)
                self.assertEqual(rec_b["stem"], "赵云_2")
                s.rematte_sync(rec_b["sid"], {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(rec_b["sid"])
                self.assertEqual((out / "赵云_512.bmp").read_bytes(), orig_512, "旧成品绝不得被同名新图静默覆盖")
                self.assertTrue((out / "赵云_2_512.bmp").is_file())

                # 原图 A 点「仍加入返工」（force=True）仍沿用原成品名 赵云 覆盖原成品，不变成 赵云_3
                rework_a = s.add_uploaded_bytes("任意名.png", raw_a, force=True)
                self.assertEqual(rework_a["stem"], "赵云")

    def test_recursive_scan_groups_batched_manifest_and_index_cache(self) -> None:
        from unittest import mock
        from src.core import output_index
        from src.core.pipeline import collect_images

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "input"
            out = Path(td) / "output"
            ws = Path(td) / "ws"
            (root / "魏国" / "五子良将").mkdir(parents=True)
            (root / ".hidden").mkdir(parents=True)

            imgs = []
            for idx, rel in enumerate(["root.png", "魏国/曹操.png", "魏国/五子良将/张辽.png", ".hidden/skip.png", ".dot.png"]):
                arr = _sprite()
                arr[50 + idx, 70] = [10 + idx, 20, 30, 255]
                p = root / rel
                p.write_bytes(_png_bytes(arr))
                imgs.append(p)

            collected = collect_images(root)
            self.assertEqual(
                [p.relative_to(root).as_posix() for p in collected],
                ["root.png", "魏国/五子良将/张辽.png", "魏国/曹操.png"],
            )

            with mock.patch.object(SessionStore, "_default_out_dir", staticmethod(lambda: out)):
                s = SessionStore(workspace_dir=ws)
                with mock.patch.object(s, "_save_manifest", wraps=s._save_manifest) as spy_save:
                    added, dup, done = s.scan_folder(root)
                self.assertEqual((len(added), dup, done), (3, 0, 0))
                self.assertEqual(spy_save.call_count, 1, "批量扫描只应在循环结束后保存一次 sessions.json")
                folders = {r["name"]: r["src_folder"] for r in added}
                self.assertEqual(
                    folders,
                    {
                        "root.png": "input",
                        "曹操.png": "input/魏国",
                        "张辽.png": "input/魏国/五子良将",
                    },
                )

                # output_index._load 缓存命中测试：连续多次 lookup 不重复读盘解析 JSON
                output_index._INDEX_CACHE.clear()
                sid = added[0]["sid"]
                s.rematte_sync(sid, {"alpha_mode": "skip", "output_dir": str(out)})
                s.export_sync(sid)
                output_index._INDEX_CACHE.clear()
                orig_read_text = Path.read_text
                reads = [0]

                def counting_read_text(self_path: Path, *a, **kw):
                    if self_path.name == output_index.INDEX_NAME:
                        reads[0] += 1
                    return orig_read_text(self_path, *a, **kw)

                sha = s.get_session(sid)["src_sha1"]
                with mock.patch.object(Path, "read_text", counting_read_text):
                    for _ in range(10):
                        res = output_index.lookup(out, sha)
                        self.assertTrue(res and res["complete"])
                self.assertEqual(reads[0], 1, "同一份索引文件未变时应命中内存缓存只读盘 1 次")


class TestOutputLibrary(unittest.TestCase):
    def test_list_load_and_thumb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for stem in ("张飞_v2", "half"):
                save_bmp32(d / f"{stem}_512.bmp", np.full((512, 512, 4), [200, 10, 10, 255], np.uint8))
                save_bmp32(d / f"{stem}_1024.bmp", np.full((1024, 1024, 4), [10, 200, 10, 255], np.uint8))
            save_bmp32(d / "张飞_v2_2048.bmp", np.full((1024, 2048, 4), [10, 10, 200, 255], np.uint8))
            (d / "note_512.txt").write_text("x", encoding="utf-8")

            sets = {s["stem"]: s for s in list_output_sets(d)}
            self.assertEqual(set(sets), {"张飞_v2", "half"})
            self.assertTrue(sets["张飞_v2"]["complete"])
            self.assertFalse(sets["half"]["complete"])

            arr = load_output_set("张飞_v2", d)
            self.assertEqual(arr["out_2048"].shape, (1024, 2048, 4))
            self.assertEqual(tuple(arr["out_512"][0, 0]), (200, 10, 10, 255))
            with self.assertRaises(FileNotFoundError):
                load_output_set("half", d)
            with self.assertRaises(ValueError):
                load_output_set("..\\..\\x", d)
            self.assertTrue(render_output_thumb("张飞_v2", d).startswith(b"\xff\xd8"))


class TestBatchImportRestore(unittest.TestCase):
    def test_batch_import_partial_failure_and_batch_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_path = game_root / "0002" / "ScreenLayout.rdb"
            orig = rdb_path.read_bytes()
            imgs = (
                np.full((512, 512, 4), [220, 40, 30, 255], np.uint8),
                np.full((1024, 1024, 4), [15, 200, 120, 255], np.uint8),
                np.full((1024, 2048, 4), [240, 180, 20, 255], np.uint8),
            )

            def bad_loader():
                raise KeyError("素材已失效")

            res = import_portrait_sets(
                str(game_root),
                [("2004", lambda: imgs), ("0007b", lambda: imgs), ("0001", lambda: imgs), ("0001b", bad_loader)],
                skip_process_check=True,
            )
            self.assertEqual(res["imported"], 2)
            self.assertEqual(res["failed"], 2)
            by_id = {r["face_id"]: r for r in res["results"]}
            self.assertTrue(by_id["2004"]["ok"] and by_id["0001"]["ok"])
            self.assertFalse(by_id["0007b"]["ok"])
            self.assertEqual(by_id["0001b"]["error"], "素材已失效")
            self.assertEqual([r["face_id"] for r in res["results"]], ["2004", "0007b", "0001", "0001b"])
            replaced = {s["id"] for s in list_portrait_slots(str(game_root)) if s["replaced"]}
            self.assertEqual(replaced, {"2004", "0001"})

            with self.assertRaises(ValueError):
                import_portrait_sets(str(game_root), [("2004", lambda: imgs), ("2004", lambda: imgs)], skip_process_check=True)

            rr = restore_portrait_sets(str(game_root), ["2004", "0001"], skip_process_check=True)
            self.assertEqual(rr["restored"], 2)
            self.assertEqual(get_importer_status(str(game_root))["counts"]["replaced"], 0)
            self.assertEqual(rdb_path.read_bytes(), orig)


if __name__ == "__main__":
    unittest.main()
