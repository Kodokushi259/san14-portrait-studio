# -*- coding: utf-8 -*-
"""《三国志14》非工具 bin 未引用空洞扫描器（严格唯一 count == 1 原版指针找回）。"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from src.importer.backup_recovery import (
    _list_non_tool_bin_files,
    ensure_tool_bins_manifest_meta,
    materialize_backup_state,
    resolve_backup_state,
    retire_stale_backup,
    write_backup_file_atomic,
)
from src.importer.bc3_codec import parse_g1t
from src.importer.rdb_core import (
    _INDEX_CACHE,
    IDRK_MAGIC,
    ORIG_BAK_NAME,
    PARTIAL_BAK_NAME,
    TYPE_G1T,
    RdbIndex,
    _read_idrk_record,
    format_loc_str,
    iter_standard_portrait_triplets,
    parse_loc_str,
)

_GAP_SCAN_CHUNK = 1024 * 1024  # 1MB 顺序缓冲扫描块，加速跳过非 IDRK 填充
_ROLE_DIMS = (
    ("512", 512, 512),
    ("1024", 1024, 1024),
    ("2048", 2048, 1024),
)


def _unreferenced_gaps(live_ranges: list[tuple[int, int]], file_size: int) -> list[tuple[int, int]]:
    if file_size < 48:
        return []
    if not live_ranges:
        return [(0, file_size)]
    ranges = sorted(live_ranges)
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for off, end in ranges:
        if off > cursor and off - cursor >= 48:
            gaps.append((cursor, off))
        if end > cursor:
            cursor = end
    if file_size > cursor and file_size - cursor >= 48:
        gaps.append((cursor, file_size))
    return gaps


def _find_magic_in_range(fh: Any, start: int, end: int) -> int:
    """在 [start, end) 区间内用 1MB 块顺序搜索下一个 IDRK0000 魔数偏移，找不到返回 -1。"""
    pos = start
    while pos + 8 <= end:
        to_read = min(_GAP_SCAN_CHUNK, end - pos)
        fh.seek(pos)
        buf = fh.read(to_read)
        if len(buf) < 8:
            return -1
        idx = buf.find(IDRK_MAGIC)
        if idx >= 0:
            return pos + idx
        if pos + len(buf) >= end:
            return -1
        pos += len(buf) - 7  # 留 7 字节重叠，防止魔数跨块边界被漏掉
    return -1


def scan_unique_gap_pointers(
    rdb_dir: Path,
    cur_index: RdbIndex,
    tool_bins: frozenset[int],
    missing_ktids: frozenset[int] | set[int],
) -> dict[str, Any]:
    """严格唯一空洞找回：扫描全部非工具 bin 未引用空洞，仅当某槽位全部缺失 KTID 均全局唯一（count == 1）时采纳。"""
    target_set = set(missing_ktids)
    if not target_set:
        return {
            "recovered_slots": [],
            "recovered_entries": {},
            "ambiguous_slots": {},
            "not_found_slots": [],
            "scanned_bins": [],
        }

    # 建立 target KTID -> (face_id, exp_w, exp_h, expected_entry_type) 映射
    slot_triplets: dict[str, tuple[int, int, int]] = {}
    ktid_meta: dict[int, tuple[str, int, int, int]] = {}
    for fid, _num, _is_b, kc, ku, ka in iter_standard_portrait_triplets(cur_index):
        if kc in target_set or ku in target_set or ka in target_set:
            slot_triplets[fid] = (kc, ku, ka)
            for k, (_lab, ew, eh) in zip((kc, ku, ka), _ROLE_DIMS):
                if k in target_set:
                    ce = cur_index.tex_by_ktid.get(k)
                    if ce is not None:
                        ktid_meta[k] = (fid, ew, eh, int(ce["entry_type"]))

    scan_targets = set(ktid_meta.keys())
    if not scan_targets:
        return {
            "recovered_slots": [],
            "recovered_entries": {},
            "ambiguous_slots": {},
            "not_found_slots": [],
            "scanned_bins": [],
        }

    # 收集当前索引在各 bin 的活跃区间
    live_by_bin: dict[int, list[tuple[int, int]]] = {}
    for e in cur_index.entries:
        b, off, sz = parse_loc_str(e["loc"])
        if b >= 0 and sz > 0:
            live_by_bin.setdefault(b, []).append((off, off + sz))

    raw_cands: dict[int, list[tuple[int, int, int, int]]] = {k: [] for k in scan_targets}
    scanned_bins: list[int] = []

    for bnum, bp in _list_non_tool_bin_files(rdb_dir, tool_bins):
        try:
            fsize = bp.stat().st_size
        except OSError:
            continue
        gaps = _unreferenced_gaps(live_by_bin.get(bnum, []), fsize)
        scanned_bins.append(bnum)
        if not gaps:
            continue
        try:
            with open(bp, "rb") as fh:
                for g_start, g_end in gaps:
                    pos = g_start
                    while pos + 48 <= g_end:
                        fh.seek(pos)
                        hdr = fh.read(48)
                        if len(hdr) < 48:
                            break
                        if hdr[:8] != IDRK_MAGIC:
                            nxt = _find_magic_in_range(fh, pos + 1, g_end)
                            if nxt < 0:
                                break
                            pos = nxt
                            continue
                        es, ss, fs = struct.unpack_from("<QQQ", hdr, 8)
                        et, fktid, tktid, _fl = struct.unpack_from("<IIII", hdr, 32)
                        if es < 48 or es > (g_end - pos) or ss > es - 48:
                            nxt = _find_magic_in_range(fh, pos + 8, g_end)
                            if nxt < 0:
                                break
                            pos = nxt
                            continue
                        if fktid in scan_targets and tktid == TYPE_G1T and et == ktid_meta[fktid][3]:
                            raw_cands[fktid].append((bnum, pos, int(es), int(fs)))
                        # 不强行做 4 字节向上取整：MOD 追加包可能紧邻拼接无填充；若有对齐填充则下轮经 _find_magic_in_range 跳过
                        pos += int(es)
        except OSError:
            continue

    # 对候选记录解码验证 G1T 尺寸与完整性，严格过滤无效伪命中
    valid_cands: dict[int, list[tuple[str, int]]] = {}
    for k, cands in raw_cands.items():
        _fid, ew, eh, _et = ktid_meta[k]
        ok_list: list[tuple[str, int]] = []
        for bnum, off, es, fs in cands:
            loc = format_loc_str(bnum, off, es)
            try:
                _hdr_prefix, g1t = _read_idrk_record(rdb_dir, loc)
                if len(g1t) != fs:
                    continue
                info = parse_g1t(g1t)
                tex0 = info["textures"][0]
                if (tex0["width"], tex0["height"]) != (ew, eh):
                    continue
                ok_list.append((loc, fs))
            except Exception:
                continue
        valid_cands[k] = ok_list

    # 按槽位原子判定：仅当该槽位全部缺失 KTID 均 count == 1 时才采纳
    recovered_slots: list[str] = []
    recovered_entries: dict[int, tuple[str, int]] = {}
    ambiguous_slots: dict[str, int] = {}
    not_found_slots: list[str] = []

    for fid, (kc, ku, ka) in slot_triplets.items():
        slot_missing = [k for k in (kc, ku, ka) if k in scan_targets]
        counts = [len(valid_cands.get(k, [])) for k in slot_missing]
        if all(c == 1 for c in counts):
            recovered_slots.append(fid)
            for k in slot_missing:
                recovered_entries[k] = valid_cands[k][0]
        elif any(c >= 2 for c in counts):
            ambiguous_slots[fid] = max(counts)
        else:
            not_found_slots.append(fid)

    return {
        "recovered_slots": recovered_slots,
        "recovered_entries": recovered_entries,
        "ambiguous_slots": ambiguous_slots,
        "not_found_slots": not_found_slots,
        "scanned_bins": scanned_bins,
    }


def run_gap_backup_recovery(
    rdb_dir: Path,
    cur_index: RdbIndex,
    tool_bins: frozenset[int],
) -> dict[str, Any]:
    """执行严格唯一空洞找回并在安全前提下升级为 orig.bak 或更新 partial.bak。"""
    bstate = resolve_backup_state(rdb_dir, cur_index, tool_bins)
    if bstate.is_full:
        materialize_backup_state(rdb_dir, tool_bins, bstate)
        ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
        return {
            "ok": True,
            "backup_mode": "full",
            "already_full": True,
            "upgraded_to_full": False,
            "recovered_slots": [],
            "ambiguous_slots": {},
            "not_found_slots": [],
        }

    if bstate.mode == "partial" and bstate.baseline_index is not None:
        base_index = bstate.baseline_index.clone()
        missing_ktids = set(bstate.missing_ktids)
        allow_partial_save = True
    else:
        base_index = cur_index.clone()
        missing_ktids = {
            k for k, e in cur_index.tex_by_ktid.items() if parse_loc_str(e["loc"])[0] in tool_bins
        }
        allow_partial_save = False

    scan = scan_unique_gap_pointers(rdb_dir, cur_index, tool_bins, missing_ktids)
    for k, (loc, fs) in scan["recovered_entries"].items():
        base_index.set_entry_loc(k, loc, new_file_size=fs)

    still_missing = {
        k for k, e in base_index.tex_by_ktid.items() if parse_loc_str(e["loc"])[0] in tool_bins
    }
    orig_bak = rdb_dir / ORIG_BAK_NAME
    partial_bak = rdb_dir / PARTIAL_BAK_NAME

    if not still_missing:
        retire_stale_backup(orig_bak)
        write_backup_file_atomic(orig_bak, base_index.serialize())
        if partial_bak.is_file():
            partial_bak.unlink(missing_ok=True)
            _INDEX_CACHE.pop(str(partial_bak).lower(), None)
        ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
        return {
            "ok": True,
            "backup_mode": "full",
            "already_full": False,
            "upgraded_to_full": True,
            "recovered_slots": scan["recovered_slots"],
            "ambiguous_slots": {},
            "not_found_slots": [],
        }

    if allow_partial_save and (scan["recovered_slots"] or bstate.needs_materialize or not partial_bak.is_file()):
        write_backup_file_atomic(partial_bak, base_index.serialize())
        ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
        return {
            "ok": True,
            "backup_mode": "partial",
            "already_full": False,
            "upgraded_to_full": False,
            "recovered_slots": scan["recovered_slots"],
            "ambiguous_slots": scan["ambiguous_slots"],
            "not_found_slots": scan["not_found_slots"],
        }

    return {
        "ok": False,
        "backup_mode": bstate.mode,
        "already_full": False,
        "upgraded_to_full": False,
        "recovered_slots": scan["recovered_slots"],
        "ambiguous_slots": scan["ambiguous_slots"],
        "not_found_slots": scan["not_found_slots"],
    }
