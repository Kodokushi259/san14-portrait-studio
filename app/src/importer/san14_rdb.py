# -*- coding: utf-8 -*-
"""《三国志14》ScreenLayout.rdb 呼吸立绘查询、归属判定、状态检测与缩略图解码层。"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image

from src.importer.backup_recovery import (  # noqa: F401
    BackupState,
    find_consistent_toolbak,
    is_backup_consistent,
    is_mod_install,
    resolve_backup_state,
)
from src.importer.bc3_codec import decode_g1t_first
from src.importer.rdb_core import (  # noqa: F401
    _B_ANCHOR,
    _BAK_OK_CACHE,
    _INDEX_CACHE,
    _MOD32,
    _P_A,
    _P_CTR,
    _P_UNI,
    _POW31,
    _RDB_LOCK,
    _STD_ANCHOR,
    BIN_HEAD_HASH_BYTES,
    FLAG_ZLIB,
    IDRK_MAGIC,
    MAX_BIN_BYTES,
    ORIG_BAK_NAME,
    PARTIAL_BAK_NAME,
    PREV_BAK_NAME,
    RDB_MAGIC,
    SLOT_HISTORY_NAME,
    STALE_BAK_NAME,
    TOOL_BIN_MAX,
    TOOL_BIN_MIN,
    TOOL_BINS_NAME,
    TYPE_G1T,
    ZLIB_CHUNK_SIZE,
    RdbIndex,
    _bin_head_fingerprint,
    _bin_path,
    _calc_ktid,
    _file_sig,
    _is_standard_triplet_sizes,
    _load_cached_index,
    _load_tool_bins_manifest,
    _pack_idrk_record,
    _read_idrk_record,
    face_id_to_ktids,
    format_loc_str,
    iter_standard_portrait_triplets,
    parse_loc_str,
)

_THUMB_LOCK = threading.Lock()
_THUMB_CACHE: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
_THUMB_CACHE_MAX = 512

_SAN14_EXE_NAMES = frozenset({
    "san14.exe",
    "san14_sc.exe",
    "san14_tc.exe",
    "san14_en.exe",
    "san14_ko.exe",
    "san14pk.exe",
    "san14pk_sc.exe",
    "san14pk_tc.exe",
    "san14pk_en.exe",
    "san14pk_ko.exe",
    "san14ce.exe",
    "san14ce_sc.exe",
    "san14ce_tc.exe",
    "san14ce_en.exe",
    "san14ce_ko.exe",
    "san14launcher.exe",
    "san14_launcher.exe",
    "san14pk_launcher.exe",
    "san14ce_launcher.exe",
    "s14facetool.exe",
})


def _is_san14_exe_name(exe_name: str) -> bool:
    """精确匹配《三国志14》主程序/启动器/官方头像工具，避免误拦 San14Editor.exe 等第三方工具。"""
    return exe_name.strip().lower() in _SAN14_EXE_NAMES


def _grid_label_for_new(num: int) -> str:
    """为 2000..2156 新武将槽位生成兼容旧工具习惯的 A1B1..A32B2 网格坐标。"""
    if 2000 <= num <= 2156:
        idx = num - 2000
        return f"A{idx // 5 + 1}B{idx % 5 + 1}"
    return ""


def _classify_face(num: int, is_b: bool) -> str:
    if is_b or 0 <= num <= 999:
        return "hist"
    if 1000 <= num <= 1999:
        return "ancient"
    if 2000 <= num <= 2999:
        return "new"
    return "generic"


def is_san14_running() -> tuple[bool, str]:
    """检测《三国志14》主程序或官方头像工具是否正在运行（Win32 Toolhelp 快照，无黑框）。"""
    if sys.platform != "win32":
        return False, ""
    try:
        TH32CS_SNAPPROCESS = 0x00000002

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_uint32),
                ("cntUsage", ctypes.c_uint32),
                ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_void_p),
                ("th32ModuleID", ctypes.c_uint32),
                ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32),
                ("pcPriClassBase", ctypes.c_int32),
                ("dwFlags", ctypes.c_uint32),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == ctypes.c_void_p(-1).value:
            return False, ""
        try:
            pe = PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            if k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(pe)):
                while True:
                    if _is_san14_exe_name(pe.szExeFile):
                        return True, pe.szExeFile
                    if not k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(pe)):
                        break
        finally:
            k32.CloseHandle(ctypes.c_void_p(snap))
    except Exception:
        return False, ""
    return False, ""


def resolve_rdb_dir(path_str: str) -> Path | None:
    """把用户输入的游戏根目录、0002 目录或 ScreenLayout.rdb 路径统一解析为含 ScreenLayout.rdb 的目录。"""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip().strip('"'))
    if p.is_file() and p.name.lower() == "screenlayout.rdb":
        return p.parent
    if p.is_dir():
        if (p / "ScreenLayout.rdb").is_file():
            return p
        if (p / "0002" / "ScreenLayout.rdb").is_file():
            return p / "0002"
    return None


def _display_game_root(rdb_dir: Path) -> str:
    return str(rdb_dir.parent if rdb_dir.name == "0002" else rdb_dir)


def detect_game_dirs(extra_hint: str = "") -> list[str]:
    """自动扫描本机 Steam 常见库目录与各盘符常见《三国志14》安装路径。"""
    candidates: list[Path] = []
    if extra_hint:
        candidates.append(Path(extra_hint))

    steam_roots: list[Path] = []
    if sys.platform == "win32":
        try:
            import winreg

            for hive, sub in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
            ):
                try:
                    with winreg.OpenKey(hive, sub) as k:
                        val, _ = winreg.QueryValueEx(k, "SteamPath")
                        if val:
                            steam_roots.append(Path(val))
                except OSError:
                    pass
        except Exception:
            pass

    lib_roots: list[Path] = list(steam_roots)
    for sr in steam_roots:
        vdf = sr / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            try:
                txt = vdf.read_text(encoding="utf-8", errors="ignore")
                for m in re.finditer(r'"path"\s+"([^"]+)"', txt):
                    lib_roots.append(Path(m.group(1).replace("\\\\", "\\")))
            except OSError:
                pass

    game_names = (
        "Romance_of_the_Three_Kingdoms_14",
        "SAN14",
        "SAN14PK",
        "SAN14CE",
        "三国志14",
        "三国志14威力加强版",
    )
    for lr in lib_roots:
        for gn in game_names:
            candidates.append(lr / "steamapps" / "common" / gn)

    for drive in ("C", "D", "E", "F", "G", "H"):
        root = Path(f"{drive}:\\")
        if not root.exists():
            continue
        for gn in game_names:
            candidates.append(root / gn)
            candidates.append(root / "Games" / gn)
            candidates.append(root / "Steam" / "steamapps" / "common" / gn)
            candidates.append(root / "SteamLibrary" / "steamapps" / "common" / gn)
            candidates.append(root / "Program Files (x86)" / "Steam" / "steamapps" / "common" / gn)

    found: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        rdb_dir = resolve_rdb_dir(str(c))
        if rdb_dir is not None:
            disp = _display_game_root(rdb_dir)
            key = disp.lower()
            if key not in seen:
                seen.add(key)
                found.append(disp)
    return found


def _orig_bak_referenced_bins(rdb_dir: Path) -> set[int]:
    """读取 orig.bak 自身引用的 bin 编号，防止无 bin_meta 的旧目录将 MOD 基线包误判为工具包。"""
    orig_bak = rdb_dir / ORIG_BAK_NAME
    if not orig_bak.is_file():
        return set()
    try:
        return _load_cached_index(orig_bak).referenced_bins()
    except Exception:
        return set()


def _verify_bin_head(bp: Path, meta_entry: dict[str, Any]) -> bool:
    head_len = int(meta_entry["head_len"])
    expected_sha1 = str(meta_entry["head_sha1"]).lower()
    try:
        with open(bp, "rb") as f:
            head = f.read(head_len)
    except OSError:
        return False
    return len(head) == head_len and hashlib.sha1(head).hexdigest().lower() == expected_sha1


def tool_owned_bins(rdb_dir: Path) -> frozenset[int]:
    """本工具写过的增量包编号。校验 bin_meta 头部 SHA-1，防止被外部 MOD 撞号替换的 bin 混入工具包。"""
    has_manifest, cand_bins, bin_meta = _load_tool_bins_manifest(rdb_dir)
    if has_manifest:
        orig_refs: set[int] | None = None
        verified: set[int] = set()
        for bnum in cand_bins:
            meta_entry = bin_meta.get(str(bnum))
            bp = _bin_path(rdb_dir, bnum)
            if meta_entry is not None:
                if bp.is_file() and not _verify_bin_head(bp, meta_entry):
                    continue
                verified.add(bnum)
            else:
                if orig_refs is None:
                    orig_refs = _orig_bak_referenced_bins(rdb_dir)
                if bnum in orig_refs:
                    continue
                verified.add(bnum)
        return frozenset(verified)

    has_traces = (
        (rdb_dir / ORIG_BAK_NAME).is_file()
        or (rdb_dir / PREV_BAK_NAME).is_file()
        or (rdb_dir / PARTIAL_BAK_NAME).is_file()
        or (rdb_dir / STALE_BAK_NAME).is_file()
        or any(rdb_dir.glob("ScreenLayout.rdb.*.s14toolbak"))
    )
    owned: set[int] = set()
    if has_traces:
        orig_refs = _orig_bak_referenced_bins(rdb_dir)
        for bnum in range(TOOL_BIN_MIN, TOOL_BIN_MAX + 1):
            if not _bin_path(rdb_dir, bnum).is_file():
                break
            if bnum in orig_refs:
                continue
            owned.add(bnum)
    return frozenset(owned)


def load_slot_history(rdb_dir: Path) -> dict[str, dict[str, Any]]:
    """读取槽位写入历史映射；文件不存在或损坏时静默返回空字典，绝不阻断主流程。"""
    p = rdb_dir / SLOT_HISTORY_NAME
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}
        return {str(k): dict(v) for k, v in doc.items() if isinstance(v, dict)}
    except (OSError, ValueError, TypeError):
        return {}


def tool_bins_total_bytes(rdb_dir: Path, tool_bins: frozenset[int]) -> int:
    total = 0
    for bnum in tool_bins:
        bp = _bin_path(rdb_dir, bnum)
        try:
            if bp.is_file():
                total += int(bp.stat().st_size)
        except OSError:
            pass
    return total


def _discover_slots(
    index: RdbIndex,
    tool_bins: frozenset[int],
    missing_ktids: frozenset[int] = frozenset(),
) -> list[dict[str, Any]]:
    """扫描 RdbIndex 中存在的全部标准三件套呼吸立绘槽位（常规 0000..9999 + b 差分）。"""
    tex_map = index.tex_by_ktid
    slots: list[dict[str, Any]] = []
    for face_id, num, is_b, kc, ku, ka in iter_standard_portrait_triplets(index):
        ec = tex_map[kc]
        eu = tex_map[ku]
        ea = tex_map[ka]
        bc, _, _ = parse_loc_str(ec["loc"])
        bu, _, _ = parse_loc_str(eu["loc"])
        ba, _, _ = parse_loc_str(ea["loc"])
        replaced_bins = [b for b in (bc, bu, ba) if b in tool_bins]
        replaced = len(replaced_bins) > 0
        has_missing = replaced and (kc in missing_ktids or ku in missing_ktids or ka in missing_ktids)
        slots.append({
            "id": face_id,
            "num": num,
            "is_b": is_b,
            "group": _classify_face(num, is_b),
            "grid_label": _grid_label_for_new(num) if not is_b else "",
            "replaced": replaced,
            "replaced_partial": 0 < len(replaced_bins) < 3,
            "can_restore": replaced and not has_missing,
            "legacy_unrestorable": has_missing,
            "bin_id": replaced_bins[0] if replaced_bins else 0,
            "multi_tex_512": ec["file_size"] != 262200,
            "loc_sig": f"{ec['loc']}|{ea['loc']}",
        })
    return slots


def _has_usable_backup(rdb_dir: Path, index: RdbIndex, tool_bins: frozenset[int]) -> bool:
    return resolve_backup_state(rdb_dir, index, tool_bins).can_write


def list_portrait_slots(game_path: str) -> list[dict[str, Any]]:
    rdb_dir = resolve_rdb_dir(game_path)
    if rdb_dir is None:
        raise FileNotFoundError("未找到有效的 ScreenLayout.rdb，请选择《三国志14》安装目录")
    with _RDB_LOCK:
        index = _load_cached_index(rdb_dir / "ScreenLayout.rdb")
        tool_bins = tool_owned_bins(rdb_dir)
        bstate = resolve_backup_state(rdb_dir, index, tool_bins)
        return _discover_slots(index, tool_bins, missing_ktids=bstate.missing_ktids)


def _format_backup_warning(
    bstate: BackupState,
    mod_install: bool,
    unrestorable: list[str],
) -> str:
    if bstate.is_full:
        return ""
    if bstate.mode == "partial":
        preview = "、".join(f"face_{fid}" for fid in unrestorable[:5])
        if len(unrestorable) > 5:
            preview += f" 等 {len(unrestorable)} 个"
        return (
            f"已自动兼容旧版本目录，可正常导入新立绘并还原新槽位；"
            f"其中 {len(unrestorable)} 个早期旧版替换槽位（{preview}）缺少原版记录，暂不支持单槽还原。"
            f"如需补回还原能力，可点右侧「自动找回原版记录」或「指定原版索引…」。"
        )
    if mod_install:
        return (
            "未找到与当前 MOD 版本一致的原版索引备份，为防止写坏游戏已暂锁写入。"
            "可点「自动找回原版记录」或「指定原版索引…」（选择 MOD 原版 0002\\ScreenLayout.rdb），"
            "或在确认当前 MOD 正常后点「以当前状态重立基准备份」（切勿在 Steam 验证完整性，否则会覆盖 MOD）。"
        )
    return (
        "未找到与当前游戏版本一致的原版索引备份（游戏可能已更新或原版备份已丢失），为防止写坏游戏已暂锁写入。"
        "可点「自动找回原版记录」或「指定原版索引…」，也可先验证游戏完整性，"
        "或在确认当前游戏正常后点「以当前状态重立基准备份」。"
    )


def get_importer_status(game_path: str) -> dict[str, Any]:
    """返回当前游戏目录连接状态、进程锁、原版备份/旧版兼容状态、增量包体量、槽位历史与各分组槽位统计。"""
    running, proc_name = is_san14_running()
    detected = detect_game_dirs(extra_hint=game_path)
    multi_dirs = len(detected) > 1
    rdb_dir = resolve_rdb_dir(game_path)
    if rdb_dir is None:
        return {
            "valid": False,
            "game_dir": game_path or "",
            "rdb_path": "",
            "detected_dirs": detected,
            "multi_dirs_detected": multi_dirs,
            "game_running": running,
            "game_process": proc_name,
            "has_backup": False,
            "backup_mode": "missing",
            "backup_source": "",
            "backup_warning": "",
            "is_mod_install": False,
            "unrestorable_slots": [],
            "replaced_slots": [],
            "recoverable_slots_count": 0,
            "tool_bins_bytes": 0,
            "slot_history": {},
            "counts": {"total": 0, "replaced": 0, "new": 0, "hist": 0, "ancient": 0, "generic": 0},
        }
    with _RDB_LOCK:
        rdb_path = rdb_dir / "ScreenLayout.rdb"
        index = _load_cached_index(rdb_path)
        tool_bins = tool_owned_bins(rdb_dir)
        bstate = resolve_backup_state(rdb_dir, index, tool_bins)
        mod_install = is_mod_install(index, tool_bins)
        slots = _discover_slots(index, tool_bins, missing_ktids=bstate.missing_ktids)
        bins_bytes = tool_bins_total_bytes(rdb_dir, tool_bins)
        history = load_slot_history(rdb_dir)

    counts = {"total": len(slots), "replaced": 0, "new": 0, "hist": 0, "ancient": 0, "generic": 0}
    replaced_slots: list[str] = []
    unrestorable_slots: list[str] = []
    recoverable_count = 0
    for s in slots:
        counts[s["group"]] = counts.get(s["group"], 0) + 1
        if s["replaced"]:
            counts["replaced"] += 1
            replaced_slots.append(s["id"])
            if s["can_restore"]:
                recoverable_count += 1
            else:
                unrestorable_slots.append(s["id"])

    backup_mode = "full" if bstate.is_full else bstate.mode
    backup_warning = _format_backup_warning(bstate, mod_install, unrestorable_slots)
    return {
        "valid": True,
        "game_dir": _display_game_root(rdb_dir),
        "rdb_path": str(rdb_path),
        "detected_dirs": detected,
        "multi_dirs_detected": multi_dirs,
        "game_running": running,
        "game_process": proc_name,
        "has_backup": bstate.can_write,
        "backup_mode": backup_mode,
        "backup_source": bstate.source,
        "backup_warning": backup_warning,
        "is_mod_install": mod_install,
        "unrestorable_slots": unrestorable_slots,
        "replaced_slots": replaced_slots,
        "recoverable_slots_count": recoverable_count,
        "tool_bins_bytes": bins_bytes,
        "slot_history": history,
        "counts": counts,
    }


def render_slot_thumbnail(game_path: str, face_id: str, size: int = 160) -> bytes:
    """实时从游戏 RDB 解码指定槽位的 512 小头像，生成 JPEG 缩略图（含内存 LRU 缓存）。"""
    rdb_dir = resolve_rdb_dir(game_path)
    if rdb_dir is None:
        raise FileNotFoundError("游戏目录未配置")
    k_ctr, _, _ = face_id_to_ktids(face_id)
    with _RDB_LOCK:
        index = _load_cached_index(rdb_dir / "ScreenLayout.rdb")
        entry = index.tex_by_ktid.get(k_ctr)
        if entry is None:
            raise KeyError(f"未找到槽位 {face_id}")
        loc = entry["loc"]

    cache_key = (str(rdb_dir).lower(), face_id, loc)
    with _THUMB_LOCK:
        cached = _THUMB_CACHE.get(cache_key)
        if cached is not None:
            _THUMB_CACHE.move_to_end(cache_key)
            return cached

    _, g1t = _read_idrk_record(rdb_dir, loc)
    rgba = decode_g1t_first(g1t)
    # 512 小头像有效区为 x in [0..483]，裁掉右侧 28px 透明黑边后缩放为方图展示更美观
    rgb = rgba[:, : min(484, rgba.shape[1]), :3]
    im = Image.fromarray(rgb, "RGB")
    im = im.resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    jpeg_bytes = buf.getvalue()

    with _THUMB_LOCK:
        _THUMB_CACHE[cache_key] = jpeg_bytes
        _THUMB_CACHE.move_to_end(cache_key)
        while len(_THUMB_CACHE) > _THUMB_CACHE_MAX:
            _THUMB_CACHE.popitem(last=False)
    return jpeg_bytes
