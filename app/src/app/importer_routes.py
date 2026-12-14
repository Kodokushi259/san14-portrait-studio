# -*- coding: utf-8 -*-
"""内置《三国志14》呼吸立绘导入器 HTTP 路由处理。"""
from __future__ import annotations

import ctypes
import json
import sys
from typing import Any

from src.app.diagnostics import get_logger
from src.app.output_library import list_output_sets, load_output_set, output_dir, render_output_thumb
from src.app.session_store import SessionStore
from src.config_store import load_settings, save_settings
from src.importer.rdb_writer import (
    get_rdb_write_progress,
    import_external_pristine_backup,
    import_portrait_set,
    import_portrait_sets,
    rebase_pristine_backup,
    recover_backup_from_gaps,
    restore_all_portraits,
    restore_portrait_set,
    restore_portrait_sets,
)
from src.importer.san14_rdb import (
    detect_game_dirs,
    get_importer_status,
    list_portrait_slots,
    render_slot_thumbnail,
    resolve_rdb_dir,
)

MAX_BATCH_ITEMS = 300


def _pick_folder_win32(title: str = "请选择《三国志14》游戏根目录或 0002 文件夹") -> str:
    """调用原生 Win32 SHBrowseForFolderW 选择文件夹（支持路径输入框粘贴并自动置顶防遮挡）。"""
    if sys.platform != "win32":
        return ""
    ole32 = ctypes.windll.ole32
    shell32 = ctypes.windll.shell32
    user32 = ctypes.windll.user32

    BIF_RETURNONLYFSDIRS = 0x00000001
    BIF_EDITBOX = 0x00000010
    BIF_NEWDIALOGSTYLE = 0x00000040
    BFFM_INITIALIZED = 1
    HWND_TOPMOST = ctypes.c_void_p(-1)
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_SHOWWINDOW = 0x0040

    BROWSE_CALLBACK = ctypes.WINFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_ssize_t,
        ctypes.c_ssize_t,
    )

    class BROWSEINFOW(ctypes.Structure):
        _fields_ = [
            ("hwndOwner", ctypes.c_void_p),
            ("pidlRoot", ctypes.c_void_p),
            ("pszDisplayName", ctypes.c_wchar_p),
            ("lpszTitle", ctypes.c_wchar_p),
            ("ulFlags", ctypes.c_uint32),
            ("lpfn", ctypes.c_void_p),
            ("lParam", ctypes.c_ssize_t),
            ("iImage", ctypes.c_int32),
        ]

    shell32.SHBrowseForFolderW.restype = ctypes.c_void_p
    shell32.SHBrowseForFolderW.argtypes = [ctypes.POINTER(BROWSEINFOW)]
    shell32.SHGetPathFromIDListW.restype = ctypes.c_int
    shell32.SHGetPathFromIDListW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.SetWindowPos.restype = ctypes.c_int
    user32.SetWindowPos.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    user32.SetForegroundWindow.restype = ctypes.c_int
    user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]

    @BROWSE_CALLBACK
    def _browse_callback(hwnd: int, umsg: int, _lparam: int, _lpdata: int) -> int:
        if umsg == BFFM_INITIALIZED and hwnd:
            try:
                user32.SetWindowPos(
                    ctypes.c_void_p(hwnd),
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
                )
                user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
            except Exception:
                pass
        return 0

    co_hr = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    try:
        disp = ctypes.create_unicode_buffer(260)
        bi = BROWSEINFOW()
        try:
            bi.hwndOwner = user32.GetForegroundWindow()
        except Exception:
            bi.hwndOwner = None
        bi.pszDisplayName = ctypes.cast(disp, ctypes.c_wchar_p)
        bi.lpszTitle = title
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_EDITBOX | BIF_NEWDIALOGSTYLE
        bi.lpfn = ctypes.cast(_browse_callback, ctypes.c_void_p)
        pidl = shell32.SHBrowseForFolderW(ctypes.byref(bi))
        if not pidl:
            return ""
        try:
            out_buf = ctypes.create_unicode_buffer(1024)
            if shell32.SHGetPathFromIDListW(pidl, out_buf):
                return out_buf.value
            return ""
        finally:
            ole32.CoTaskMemFree(pidl)
    finally:
        if co_hr in (0, 1):
            ole32.CoUninitialize()


def _pick_rdb_file_win32(title: str = "请选择原版或 MOD 初始 ScreenLayout.rdb 文件") -> str:
    """调用原生 Win32 GetOpenFileNameW 选择原版 ScreenLayout.rdb（OFN_NOCHANGEDIR 防止改写工作目录）。"""
    if sys.platform != "win32":
        return ""
    comdlg32 = ctypes.windll.comdlg32
    user32 = ctypes.windll.user32

    OFN_FILEMUSTEXIST = 0x00001000
    OFN_PATHMUSTEXIST = 0x00000800
    OFN_NOCHANGEDIR = 0x00000008
    OFN_HIDEREADONLY = 0x00000004

    class OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", ctypes.c_uint32),
            ("hwndOwner", ctypes.c_void_p),
            ("hInstance", ctypes.c_void_p),
            ("lpstrFilter", ctypes.c_wchar_p),
            ("lpstrCustomFilter", ctypes.c_wchar_p),
            ("nMaxCustFilter", ctypes.c_uint32),
            ("nFilterIndex", ctypes.c_uint32),
            ("lpstrFile", ctypes.c_wchar_p),
            ("nMaxFile", ctypes.c_uint32),
            ("lpstrFileTitle", ctypes.c_wchar_p),
            ("nMaxFileTitle", ctypes.c_uint32),
            ("lpstrInitialDir", ctypes.c_wchar_p),
            ("lpstrTitle", ctypes.c_wchar_p),
            ("Flags", ctypes.c_uint32),
            ("nFileOffset", ctypes.c_uint16),
            ("nFileExtension", ctypes.c_uint16),
            ("lpstrDefExt", ctypes.c_wchar_p),
            ("lCustData", ctypes.c_ssize_t),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", ctypes.c_wchar_p),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", ctypes.c_uint32),
            ("FlagsEx", ctypes.c_uint32),
        ]

    comdlg32.GetOpenFileNameW.argtypes = [ctypes.POINTER(OPENFILENAMEW)]
    comdlg32.GetOpenFileNameW.restype = ctypes.c_int
    user32.GetForegroundWindow.restype = ctypes.c_void_p

    buf = ctypes.create_unicode_buffer(2048)
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    try:
        ofn.hwndOwner = user32.GetForegroundWindow()
    except Exception:
        ofn.hwndOwner = None
    ofn.lpstrFilter = "ScreenLayout 索引 (*.rdb;*.bak)\0*.rdb;*.bak\0所有文件 (*.*)\0*.*\0\0"
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(buf, ctypes.c_wchar_p)
    ofn.nMaxFile = len(buf)
    ofn.lpstrTitle = title
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY
    if comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
        return buf.value
    return ""


def _effective_game_dir() -> str:
    """返回已保存且有效的 game_dir；未保存时仅当检测到唯一安装目录才自动连接保存，多目录时不静默锁死。"""
    saved = str(load_settings().get("game_dir") or "").strip()
    if saved and resolve_rdb_dir(saved) is not None:
        return saved
    detected = detect_game_dirs(extra_hint=saved)
    if len(detected) == 1:
        if not saved:
            try:
                save_settings({"game_dir": detected[0]})
            except Exception:
                pass
        return detected[0]
    if len(detected) > 1:
        return ""
    return saved


def handle_importer_get(
    handler: Any,
    path: str,
    query: dict[str, list[str]],
    send_json: Any,
) -> bool:
    if path == "/api/importer/status":
        gdir = _effective_game_dir()
        send_json(handler, 200, get_importer_status(gdir))
        return True

    if path == "/api/importer/progress":
        send_json(handler, 200, get_rdb_write_progress())
        return True

    if path == "/api/importer/slots":
        gdir = _effective_game_dir()
        try:
            slots = list_portrait_slots(gdir)
            send_json(handler, 200, {"slots": slots, "game_dir": gdir})
        except Exception as e:
            send_json(handler, 400, {"error": str(e), "slots": []})
        return True

    if path == "/api/importer/output-sets":
        d = output_dir()
        send_json(handler, 200, {"sets": list_output_sets(d), "output_dir": str(d)})
        return True

    if path == "/api/importer/output-thumb":
        stem = query.get("stem", [""])[0]
        try:
            jpg = render_output_thumb(stem)
        except Exception as e:
            send_json(handler, 404, {"error": str(e)})
            return True
        handler.send_response(200)
        handler.send_header("Content-Type", "image/jpeg")
        handler.send_header("Content-Length", str(len(jpg)))
        handler.send_header("Cache-Control", "private, max-age=3600" if query.get("v") else "no-store")
        handler.end_headers()
        handler.wfile.write(jpg)
        return True

    parts = [p for p in path.split("/") if p]
    if len(parts) == 4 and parts[:3] == ["api", "importer", "thumb"]:
        face_id = parts[3]
        gdir = _effective_game_dir()
        try:
            jpg = render_slot_thumbnail(gdir, face_id, size=160)
        except Exception as e:
            send_json(handler, 404, {"error": str(e)})
            return True
        handler.send_response(200)
        handler.send_header("Content-Type", "image/jpeg")
        handler.send_header("Content-Length", str(len(jpg)))
        cache_hdr = "private, max-age=3600" if query.get("v") else "no-store"
        handler.send_header("Cache-Control", cache_hdr)
        handler.end_headers()
        handler.wfile.write(jpg)
        return True

    return False


def handle_importer_write(
    handler: Any,
    method: str,
    path: str,
    raw_body: bytes,
    store: SessionStore,
    send_json: Any,
) -> bool:
    if method != "POST" or not path.startswith("/api/importer/"):
        return False

    body = json.loads(raw_body.decode("utf-8") or "{}") if raw_body else {}

    if path == "/api/importer/set-game-dir":
        cand = str(body.get("path") or "").strip()
        rdb_dir = resolve_rdb_dir(cand)
        if rdb_dir is None:
            send_json(handler, 400, {"error": "该路径下未找到 ScreenLayout.rdb（请选择《三国志14》根目录或 0002 目录）"})
            return True
        game_root = str(rdb_dir.parent if rdb_dir.name == "0002" else rdb_dir)
        save_settings({"game_dir": game_root})
        get_logger().info("已配置游戏目录: %s", game_root)
        send_json(handler, 200, get_importer_status(game_root))
        return True

    if path == "/api/importer/browse-game-dir":
        picked = _pick_folder_win32()
        if not picked:
            send_json(handler, 200, {"cancelled": True})
            return True
        rdb_dir = resolve_rdb_dir(picked)
        if rdb_dir is None:
            send_json(handler, 400, {"error": f"所选目录未找到 ScreenLayout.rdb: {picked}", "picked": picked})
            return True
        game_root = str(rdb_dir.parent if rdb_dir.name == "0002" else rdb_dir)
        save_settings({"game_dir": game_root})
        get_logger().info("通过目录选择配置游戏目录: %s", game_root)
        send_json(handler, 200, {"cancelled": False, "status": get_importer_status(game_root)})
        return True

    if path == "/api/importer/apply":
        sid = str(body.get("sid") or "").strip()
        face_id = str(body.get("face_id") or "").strip()
        allow_without_backup = bool(body.get("allow_without_backup", False))
        if not sid or not face_id:
            send_json(handler, 400, {"error": "缺少 sid 或 face_id 参数"})
            return True
        gdir = _effective_game_dir()
        try:
            rnd, disp_name = store.get_rendered_arrays(sid)
            res = import_portrait_set(
                gdir,
                face_id,
                rnd["out_512"],
                rnd["out_1024"],
                rnd["out_2048"],
                allow_without_backup=allow_without_backup,
                history_meta={face_id: {"label": disp_name, "kind": "queue", "key": sid}},
            )
            get_logger().info(
                "已将 %s 导入游戏槽位 face_%s (bin%d, %.2fs, %.1f KB)",
                disp_name, face_id, res["bin_id"], res["elapsed_s"], res["bytes_written"] / 1024.0,
            )
            slots = list_portrait_slots(gdir)
            slot_item = next((s for s in slots if s["id"] == face_id), None)
            send_json(handler, 200, {**res, "slot": slot_item, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("导入游戏槽位 face_%s 失败: %s", face_id, e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/restore":
        face_id = str(body.get("face_id") or "").strip()
        if not face_id:
            send_json(handler, 400, {"error": "缺少 face_id 参数"})
            return True
        gdir = _effective_game_dir()
        try:
            res = restore_portrait_set(gdir, face_id)
            get_logger().info("已还原游戏槽位 face_%s 至原版", face_id)
            slots = list_portrait_slots(gdir)
            slot_item = next((s for s in slots if s["id"] == face_id), None)
            send_json(handler, 200, {**res, "slot": slot_item, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("还原游戏槽位 face_%s 失败: %s", face_id, e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/apply-batch":
        _handle_apply_batch(handler, body, store, send_json)
        return True

    if path == "/api/importer/restore-batch":
        face_ids = [str(f).strip() for f in (body.get("face_ids") or []) if str(f).strip()]
        if not face_ids or len(face_ids) > MAX_BATCH_ITEMS:
            send_json(handler, 400, {"error": f"请选择 1~{MAX_BATCH_ITEMS} 个要还原的槽位"})
            return True
        gdir = _effective_game_dir()
        try:
            res = restore_portrait_sets(gdir, face_ids)
            get_logger().info("批量还原 %d/%d 个槽位至原版", res["restored"], len(face_ids))
            send_json(handler, 200, {**res, **_slots_payload(gdir, face_ids)})
        except Exception as e:
            get_logger().warning("批量还原失败: %s", e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/restore-all":
        clean_bins = bool(body.get("clean_tool_bins", True))
        gdir = _effective_game_dir()
        try:
            res = restore_all_portraits(gdir, clean_tool_bins=clean_bins)
            get_logger().info("已一键还原全部游戏立绘至原版 (清理=%s)", res.get("removed_bins"))
            send_json(handler, 200, {**res, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("一键还原全部立绘失败: %s", e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/rebase-backup":
        gdir = _effective_game_dir()
        try:
            res = rebase_pristine_backup(gdir)
            get_logger().info("已以当前状态重立基准备份 (基线包=%s)", res.get("frozen_bins"))
            send_json(handler, 200, {**res, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("重立基准备份失败: %s", e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/import-backup":
        src_path = str(body.get("path") or "").strip()
        if not src_path:
            send_json(handler, 400, {"error": "缺少原版索引文件路径 path"})
            return True
        gdir = _effective_game_dir()
        try:
            res = import_external_pristine_backup(gdir, src_path)
            get_logger().info("已导入外部原版索引备份: %s", res.get("source"))
            send_json(handler, 200, {**res, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("导入外部原版索引失败: %s", e)
            send_json(handler, 400, {"error": str(e)})
        return True

    if path == "/api/importer/browse-backup-rdb":
        picked = _pick_rdb_file_win32()
        if not picked:
            send_json(handler, 200, {"cancelled": True})
            return True
        gdir = _effective_game_dir()
        try:
            res = import_external_pristine_backup(gdir, picked)
            get_logger().info("已通过文件选择导入原版索引备份: %s", res.get("source"))
            send_json(handler, 200, {"cancelled": False, **res, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("所选原版索引校验未通过: %s", e)
            send_json(handler, 400, {"error": str(e), "picked": picked})
        return True

    if path == "/api/importer/recover-backup":
        gdir = _effective_game_dir()
        try:
            res = recover_backup_from_gaps(gdir)
            get_logger().info(
                "自动空洞找回完成 (mode=%s, recovered=%d, ambiguous=%d)",
                res.get("backup_mode"),
                len(res.get("recovered_slots") or []),
                len(res.get("ambiguous_slots") or {}),
            )
            send_json(handler, 200, {**res, "status": get_importer_status(gdir)})
        except Exception as e:
            get_logger().warning("自动空洞找回失败: %s", e)
            send_json(handler, 400, {"error": str(e)})
        return True

    return False


def _slots_payload(gdir: str, face_ids: list[str]) -> dict[str, Any]:
    """写入 / 还原后返回受影响槽位的最新状态与连接状态，供前端局部刷新。"""
    wanted = set(face_ids)
    try:
        slots = [s for s in list_portrait_slots(gdir) if s["id"] in wanted]
    except Exception:
        slots = []
    return {"slots": slots, "status": get_importer_status(gdir)}


def _handle_apply_batch(handler: Any, body: dict[str, Any], store: SessionStore, send_json: Any) -> None:
    """批量写入：每项 {face_id, sid} 取队列素材，或 {face_id, output_stem} 取 output 里的成品 BMP。"""
    raw_items = body.get("items") or []
    allow_without_backup = bool(body.get("allow_without_backup", False))
    if not isinstance(raw_items, list) or not raw_items or len(raw_items) > MAX_BATCH_ITEMS:
        send_json(handler, 400, {"error": f"请选择 1~{MAX_BATCH_ITEMS} 组「素材 → 槽位」"})
        return
    items = []
    labels: dict[str, str] = {}
    history_meta: dict[str, dict[str, Any]] = {}
    for it in raw_items:
        if not isinstance(it, dict):
            send_json(handler, 400, {"error": "items 格式错误"})
            return
        face_id = str(it.get("face_id") or "").strip()
        sid = str(it.get("sid") or "").strip()
        stem = str(it.get("output_stem") or "").strip()
        if not face_id or bool(sid) == bool(stem):
            send_json(handler, 400, {"error": "每一项需要 face_id，以及 sid 或 output_stem 二选一"})
            return
        if sid:
            sess_info = store.get_session(sid) or {}
            init_label = str(sess_info.get("name") or sid)
            history_meta[face_id] = {"label": init_label, "kind": "queue", "key": sid}

            def _load_session(sid: str = sid, face_id: str = face_id) -> tuple[Any, Any, Any]:
                rnd, disp_name = store.get_rendered_arrays(sid)
                if disp_name:
                    history_meta[face_id]["label"] = disp_name
                return rnd["out_512"], rnd["out_1024"], rnd["out_2048"]

            items.append((face_id, _load_session))
            labels[face_id] = init_label
        else:
            history_meta[face_id] = {"label": stem, "kind": "output", "key": stem}

            def _load_output(stem: str = stem) -> tuple[Any, Any, Any]:
                arr = load_output_set(stem)
                return arr["out_512"], arr["out_1024"], arr["out_2048"]

            items.append((face_id, _load_output))
            labels[face_id] = f"output:{stem}"

    gdir = _effective_game_dir()
    try:
        res = import_portrait_sets(
            gdir,
            items,
            allow_without_backup=allow_without_backup,
            history_meta=history_meta,
        )
    except Exception as e:
        get_logger().warning("批量导入游戏失败: %s", e)
        send_json(handler, 400, {"error": str(e)})
        return
    for r in res["results"]:
        if r["ok"]:
            get_logger().info("已将 %s 导入槽位 face_%s (bin%d)", labels[r["face_id"]], r["face_id"], r["bin_id"])
        else:
            get_logger().warning("导入槽位 face_%s 失败: %s", r["face_id"], r["error"])
    send_json(handler, 200, {**res, **_slots_payload(gdir, [f for f, _ in items])})
