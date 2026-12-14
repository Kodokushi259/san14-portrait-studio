# -*- coding: utf-8 -*-
"""《三国志14》原版索引备份校验、旧版快照抢救、局部基线与严格唯一空洞找回引擎。"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.importer.rdb_core import (
    _BAK_OK_CACHE,
    _INDEX_CACHE,
    IDRK_MAGIC,
    ORIG_BAK_NAME,
    PARTIAL_BAK_NAME,
    PREV_BAK_NAME,
    RDB_MAGIC,
    STALE_BAK_NAME,
    TOOL_BIN_MAX,
    TOOL_BIN_MIN,
    TOOL_BINS_NAME,
    TYPE_G1T,
    RdbIndex,
    _bin_head_fingerprint,
    _bin_path,
    _file_sig,
    _load_cached_index,
    _load_tool_bins_manifest,
    iter_standard_portrait_triplets,
    parse_loc_str,
)

_BIN_FILE_RE = re.compile(r"^ScreenLayout\.rdb\.bin(\d*)$", re.IGNORECASE)


@dataclass(frozen=True)
class BackupState:
    """目录当前备份与兼容接管状态快照（只读解析结果，不可就地修改 baseline_index）。"""

    mode: str  # "pristine" | "full" | "partial" | "stale" | "missing"
    can_write: bool
    source: str  # "pristine" | "orig.bak" | "orig.stale.bak" | "prev.bak" | "toolbak" | "partial.bak" | "legacy_prev" | ""
    source_path: Path | None
    baseline_index: RdbIndex | None
    needs_materialize: bool
    missing_ktids: frozenset[int]
    rescued_ktids: frozenset[int]
    detail: str = ""

    @property
    def is_full(self) -> bool:
        return self.mode in ("pristine", "full")


def write_backup_file_atomic(target: Path, payload: bytes) -> None:
    """原子落盘备份/基线文件并刷新相关缓存。"""
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    _INDEX_CACHE.pop(str(target).lower(), None)
    _BAK_OK_CACHE.pop(str(target.parent).lower(), None)


def retire_stale_backup(orig_bak: Path) -> None:
    """把与当前游戏版本不一致的旧原版备份改名留档，而非直接覆盖删除。"""
    if orig_bak.is_file():
        os.replace(orig_bak, orig_bak.with_name(STALE_BAK_NAME))


def save_tool_bins(rdb_dir: Path, bins: set[int], bin_meta: dict[str, dict[str, Any]] | None = None) -> None:
    """原子写出工具增量包清单及前 4KB SHA-1 元数据（100% 向后兼容旧 tool_bins 字段）。"""
    sorted_bins = sorted(bins)
    allowed_keys = {str(b) for b in sorted_bins}
    clean_meta = {
        k: {"head_sha1": str(v["head_sha1"]), "head_len": int(v["head_len"])}
        for k, v in (bin_meta or {}).items()
        if k in allowed_keys and isinstance(v, dict) and v.get("head_sha1") and int(v.get("head_len", 0)) > 0
    }
    payload: dict[str, Any] = {"tool_bins": sorted_bins}
    if clean_meta:
        payload["bin_meta"] = clean_meta
    tmp = rdb_dir / (TOOL_BINS_NAME + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, rdb_dir / TOOL_BINS_NAME)


def ensure_tool_bins_manifest_meta(rdb_dir: Path, tool_bins: set[int] | frozenset[int]) -> None:
    """恢复或接管旧目录成功后补写带 bin_meta 的 bins.json，避免后续仍靠连续编号推断工具包。"""
    if not tool_bins:
        return
    has_manifest, cur_bins, cur_meta = _load_tool_bins_manifest(rdb_dir)
    merged_bins = set(cur_bins) | set(tool_bins)
    merged_meta = {k: dict(v) for k, v in cur_meta.items()}
    changed = (not has_manifest) or (merged_bins != cur_bins)
    for bnum in sorted(merged_bins):
        key = str(bnum)
        if key not in merged_meta:
            bp = _bin_path(rdb_dir, bnum)
            if bp.is_file():
                fp = _bin_head_fingerprint(bp)
                if fp is not None:
                    merged_meta[key] = {"head_sha1": fp[0], "head_len": fp[1]}
                    changed = True
    if changed:
        save_tool_bins(rdb_dir, merged_bins, merged_meta)


def materialize_backup_state(
    rdb_dir: Path,
    tool_bins: frozenset[int],
    bstate: BackupState,
) -> Path | None:
    """在写盘覆盖 prev.bak 之前，将解析出的完整/局部备份状态原子落盘为 orig.bak 或 partial.bak。"""
    if not bstate.can_write:
        return None
    rdb_path = rdb_dir / "ScreenLayout.rdb"
    orig_bak = rdb_dir / ORIG_BAK_NAME
    partial_bak = rdb_dir / PARTIAL_BAK_NAME

    if bstate.mode == "pristine":
        if not orig_bak.is_file() or orig_bak.read_bytes() != rdb_path.read_bytes():
            retire_stale_backup(orig_bak)
            shutil.copy2(rdb_path, orig_bak)
            _INDEX_CACHE.pop(str(orig_bak).lower(), None)
        if partial_bak.is_file():
            partial_bak.unlink(missing_ok=True)
            _INDEX_CACHE.pop(str(partial_bak).lower(), None)
        _BAK_OK_CACHE.pop(str(rdb_dir).lower(), None)
        return orig_bak

    if bstate.mode == "full":
        if bstate.needs_materialize or not orig_bak.is_file():
            if (
                bstate.source_path is not None
                and bstate.source_path.is_file()
                and bstate.source in ("orig.stale.bak", "prev.bak", "toolbak")
            ):
                # 先读入内存再归档旧 orig.bak，防止 source_path 恰好是 orig.stale.bak 时被自身覆盖
                payload = bstate.source_path.read_bytes()
            elif bstate.baseline_index is not None:
                payload = bstate.baseline_index.serialize()
            else:
                return None
            retire_stale_backup(orig_bak)
            write_backup_file_atomic(orig_bak, payload)
            if partial_bak.is_file():
                partial_bak.unlink(missing_ok=True)
                _INDEX_CACHE.pop(str(partial_bak).lower(), None)
            ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
        return orig_bak

    if bstate.mode == "partial":
        if bstate.needs_materialize or not partial_bak.is_file():
            if bstate.baseline_index is None:
                return None
            write_backup_file_atomic(partial_bak, bstate.baseline_index.serialize())
            ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
        return partial_bak

    return None


def is_mod_install(cur: RdbIndex, tool_bins: frozenset[int]) -> bool:
    """判断当前索引是否引用了 bin80..bin99 中不属于本工具的包（如曲海金戈 bin90–98）。"""
    foreign = cur.referenced_bins() - set(tool_bins)
    return any(TOOL_BIN_MIN <= b <= TOOL_BIN_MAX for b in foreign)


def verify_single_pointer(
    rdb_dir: Path,
    entry: dict[str, Any],
    fh_cache: dict[int, tuple[Any, int]] | None = None,
) -> tuple[bool, str]:
    """L3 防御性核对：验证目标 bin 偏移处的 48 字节 IDRK 记录头 6 项字段与索引条目完全一致。"""
    bnum, off, psize = parse_loc_str(entry["loc"])
    if bnum < 0 or off < 0 or psize < 48:
        return False, f"无效指针格式: {entry['loc']}"

    opened_local = None
    try:
        if fh_cache is not None and bnum in fh_cache:
            fh, fsize = fh_cache[bnum]
        else:
            bp = _bin_path(rdb_dir, bnum)
            if not bp.is_file():
                return False, f"缺少数据包 {bp.name}"
            fsize = bp.stat().st_size
            fh = open(bp, "rb")
            if fh_cache is not None:
                fh_cache[bnum] = (fh, fsize)
            else:
                opened_local = fh

        if off + psize > fsize:
            return False, f"bin{bnum}@{off:#x} 超出文件长度 ({fsize})"
        fh.seek(off)
        hdr = fh.read(48)
        if len(hdr) < 48 or hdr[:8] != IDRK_MAGIC:
            return False, f"bin{bnum}@{off:#x} 缺少 IDRK0000 魔数"
        es, _ss, fs = struct.unpack_from("<QQQ", hdr, 8)
        et, fktid, tktid, _fl = struct.unpack_from("<IIII", hdr, 32)
        if es != psize:
            return False, f"bin{bnum}@{off:#x} 记录长度不符 ({es} != {psize})"
        if fs != entry["file_size"]:
            return False, f"bin{bnum}@{off:#x} file_size 不符 ({fs} != {entry['file_size']})"
        if fktid != entry["file_ktid"]:
            return False, f"bin{bnum}@{off:#x} KTID 不符 ({fktid:#010x} != {entry['file_ktid']:#010x})"
        if tktid != entry["type_ktid"]:
            return False, f"bin{bnum}@{off:#x} 资源类型不符 ({tktid:#010x} != {entry['type_ktid']:#010x})"
        if entry["type_ktid"] == TYPE_G1T and tktid != TYPE_G1T:
            return False, f"bin{bnum}@{off:#x} 非 G1T 纹理类型"
        if et != entry["entry_type"]:
            return False, f"bin{bnum}@{off:#x} entry_type 不符 ({et} != {entry['entry_type']})"
        return True, ""
    except OSError as e:
        return False, f"读取数据包 bin{bnum} 失败: {e}"
    finally:
        if opened_local is not None:
            try:
                opened_local.close()
            except OSError:
                pass


def verify_restore_pointers(
    rdb_dir: Path,
    cur: RdbIndex,
    bak: RdbIndex,
    tool_bins: frozenset[int],
) -> tuple[bool, str]:
    """对备份里所有将来可能还原到的指针做 48 字节 IDRK 记录头核对。"""
    fh_cache: dict[int, tuple[Any, int]] = {}
    try:
        for c, b in zip(cur.entries, bak.entries):
            c_bin = parse_loc_str(c["loc"])[0]
            b_bin = parse_loc_str(b["loc"])[0]
            if c_bin not in tool_bins:
                continue
            if b_bin in tool_bins:
                continue
            ok, reason = verify_single_pointer(rdb_dir, b, fh_cache)
            if not ok:
                return False, reason
        return True, ""
    finally:
        for fh, _ in fh_cache.values():
            try:
                fh.close()
            except OSError:
                pass


def is_backup_consistent(cur: RdbIndex, bak: RdbIndex, tool_bins: frozenset[int]) -> bool:
    """判断原版备份是否与当前游戏版本一致：不引用工具包、条目序列相同，且所有非工具条目逐字节相同。"""
    if bak.uses_bins(tool_bins):
        return False
    if cur.header_bytes != bak.header_bytes or len(cur.entries) != len(bak.entries):
        return False
    for c, b in zip(cur.entries, bak.entries):
        if (c["file_ktid"], c["type_ktid"], c["entry_type"]) != (b["file_ktid"], b["type_ktid"], b["entry_type"]):
            return False
        if parse_loc_str(c["loc"])[0] in tool_bins:
            continue
        if c["loc"] != b["loc"] or c["file_size"] != b["file_size"] or c["prefix"] != b["prefix"]:
            return False
    return True


def explain_backup_mismatch(cur: RdbIndex, bak: RdbIndex, tool_bins: frozenset[int]) -> str:
    """为不通过校验的候选索引返回可读原因（用于 L2 外部索引导入提示）。"""
    if bak.uses_bins(tool_bins):
        return "所选索引仍包含本工具的替换记录，请选择未修改过的原版或 MOD 初始 ScreenLayout.rdb。"
    if cur.header_bytes != bak.header_bytes:
        return "索引文件头与当前游戏不一致，不是同一游戏版本或同一 MOD。"
    if len(cur.entries) != len(bak.entries):
        return f"索引条目总数不同（当前 {len(cur.entries)} 条，所选 {len(bak.entries)} 条），不是同一游戏版本或同一 MOD。"
    id_diff = 0
    non_tool_diff = 0
    for c, b in zip(cur.entries, bak.entries):
        if (c["file_ktid"], c["type_ktid"], c["entry_type"]) != (b["file_ktid"], b["type_ktid"], b["entry_type"]):
            id_diff += 1
            continue
        if parse_loc_str(c["loc"])[0] in tool_bins:
            continue
        if c["loc"] != b["loc"] or c["file_size"] != b["file_size"] or c["prefix"] != b["prefix"]:
            non_tool_diff += 1
    if id_diff > 0:
        return f"有 {id_diff} 条资源条目编号与当前游戏不一致，不是同一游戏版本。"
    if non_tool_diff > 0:
        return f"有 {non_tool_diff} 条非工具条目与当前游戏不同，不是同一游戏版本或同一 MOD 的原版索引。"
    return ""


def is_snapshot_version_consistent(cur: RdbIndex, snap: RdbIndex, tool_bins: frozenset[int]) -> bool:
    """判断一份历史快照（允许含部分工具包指针，如 prev.bak / partial.bak）是否与当前游戏同版本。"""
    if cur.header_bytes != snap.header_bytes or len(cur.entries) != len(snap.entries):
        return False
    for c, s in zip(cur.entries, snap.entries):
        if (c["file_ktid"], c["type_ktid"], c["entry_type"]) != (s["file_ktid"], s["type_ktid"], s["entry_type"]):
            return False
        if parse_loc_str(c["loc"])[0] in tool_bins or parse_loc_str(s["loc"])[0] in tool_bins:
            continue
        if c["loc"] != s["loc"] or c["file_size"] != s["file_size"] or c["prefix"] != s["prefix"]:
            return False
    return True


def _iter_full_backup_candidates(rdb_dir: Path) -> list[tuple[str, Path]]:
    """L1 全量原版备份候选顺序：orig.bak -> orig.stale.bak -> prev.bak -> *.s14toolbak。"""
    out: list[tuple[str, Path]] = []
    for label, name in (
        ("orig.bak", ORIG_BAK_NAME),
        ("orig.stale.bak", STALE_BAK_NAME),
        ("prev.bak", PREV_BAK_NAME),
    ):
        p = rdb_dir / name
        if p.is_file():
            out.append((label, p))
    for p in sorted(rdb_dir.glob("ScreenLayout.rdb.*.s14toolbak")):
        if p.is_file():
            out.append(("toolbak", p))
    return out


def _iter_harvest_snapshots(rdb_dir: Path) -> list[tuple[str, Path]]:
    """条目级增量抢救快照顺序：最早的 .s14toolbak -> orig.stale.bak -> prev.bak。"""
    out: list[tuple[str, Path]] = []
    for p in sorted(rdb_dir.glob("ScreenLayout.rdb.*.s14toolbak")):
        if p.is_file():
            out.append(("toolbak", p))
    for label, name in (("orig.stale.bak", STALE_BAK_NAME), ("prev.bak", PREV_BAK_NAME)):
        p = rdb_dir / name
        if p.is_file():
            out.append((label, p))
    return out


def find_consistent_toolbak(rdb_dir: Path, cur_index: RdbIndex, tool_bins: frozenset[int]) -> Path | None:
    """在旧外部工具留下的 .s14toolbak 中找最早一份纯净、版本一致且记录头合法的索引。"""
    for bak_path in sorted(rdb_dir.glob("ScreenLayout.rdb.*.s14toolbak")):
        try:
            bak = _load_cached_index(bak_path)
            if is_backup_consistent(cur_index, bak, tool_bins) and verify_restore_pointers(
                rdb_dir, cur_index, bak, tool_bins
            )[0]:
                return bak_path
        except Exception:
            continue
    return None


def _backup_cache_sig(rdb_dir: Path, tool_bins: frozenset[int]) -> tuple[Any, ...]:
    toolbaks = tuple(
        (p.name, _file_sig(p))
        for p in sorted(rdb_dir.glob("ScreenLayout.rdb.*.s14toolbak"))
    )
    bin_sigs = tuple(
        (bnum, _file_sig(bp))
        for bnum, bp in _list_non_tool_bin_files(rdb_dir, tool_bins)
    )
    return (
        _file_sig(rdb_dir / "ScreenLayout.rdb"),
        _file_sig(rdb_dir / ORIG_BAK_NAME),
        _file_sig(rdb_dir / STALE_BAK_NAME),
        _file_sig(rdb_dir / PREV_BAK_NAME),
        _file_sig(rdb_dir / PARTIAL_BAK_NAME),
        toolbaks,
        bin_sigs,
        tuple(sorted(tool_bins)),
    )


def _tool_ktids_in_index(index: RdbIndex, tool_bins: frozenset[int]) -> set[int]:
    if not tool_bins:
        return set()
    return {
        k for k, e in index.tex_by_ktid.items()
        if parse_loc_str(e["loc"])[0] in tool_bins
    }


def _harvest_from_snapshots(
    rdb_dir: Path,
    cur_index: RdbIndex,
    base_index: RdbIndex,
    tool_bins: frozenset[int],
) -> tuple[RdbIndex, set[int], bool, bool]:
    """从同版本历史快照（prev.bak / orig.stale.bak / *.s14toolbak）按条目抢救原版指针。

    返回 (merged_index, rescued_ktids, had_consistent_snapshot, mutated)。
    """
    missing = _tool_ktids_in_index(base_index, tool_bins)
    rescued: set[int] = set()
    had_consistent = False
    merged = base_index
    mutated = False
    fh_cache: dict[int, tuple[Any, int]] = {}
    try:
        for _label, snap_path in _iter_harvest_snapshots(rdb_dir):
            try:
                snap = _load_cached_index(snap_path)
            except Exception:
                continue
            if not is_snapshot_version_consistent(cur_index, snap, tool_bins):
                continue
            had_consistent = True
            if not missing:
                continue
            for k in list(missing):
                se = snap.tex_by_ktid.get(k)
                if se is None:
                    continue
                if parse_loc_str(se["loc"])[0] in tool_bins:
                    continue
                ok, _ = verify_single_pointer(rdb_dir, se, fh_cache)
                if not ok:
                    continue
                if not mutated:
                    merged = base_index.clone()
                    mutated = True
                merged.set_entry_loc(k, se["loc"], new_file_size=se["file_size"])
                missing.discard(k)
                rescued.add(k)
    finally:
        for fh, _ in fh_cache.values():
            try:
                fh.close()
            except OSError:
                pass
    return merged, rescued, had_consistent, mutated


def resolve_backup_state(rdb_dir: Path, cur_index: RdbIndex, tool_bins: frozenset[int]) -> BackupState:
    """只读解析当前目录的完整/局部/失效备份状态（带签名缓存，绝不在 GET 阶段改写磁盘）。"""
    sig = _backup_cache_sig(rdb_dir, tool_bins)
    key = str(rdb_dir).lower()
    cached = _BAK_OK_CACHE.get(key)
    if cached is not None and cached[0] == sig and isinstance(cached[1], BackupState):
        return cached[1]

    state = _resolve_backup_state_uncached(rdb_dir, cur_index, tool_bins)
    _BAK_OK_CACHE[key] = (sig, state)
    return state


def _resolve_backup_state_uncached(rdb_dir: Path, cur_index: RdbIndex, tool_bins: frozenset[int]) -> BackupState:
    rdb_path = rdb_dir / "ScreenLayout.rdb"
    orig_bak = rdb_dir / ORIG_BAK_NAME
    partial_bak = rdb_dir / PARTIAL_BAK_NAME

    # 0. 当前索引本身不含任何工具包引用 -> 纯净状态
    if not cur_index.uses_bins(tool_bins):
        orig_same = False
        if orig_bak.is_file():
            try:
                orig_same = orig_bak.read_bytes() == rdb_path.read_bytes()
            except OSError:
                orig_same = False
        return BackupState(
            mode="pristine",
            can_write=True,
            source="pristine",
            source_path=rdb_path,
            baseline_index=cur_index,
            needs_materialize=(not orig_same) or partial_bak.is_file(),
            missing_ktids=frozenset(),
            rescued_ktids=frozenset(),
        )

    all_tool_ktids = frozenset(_tool_ktids_in_index(cur_index, tool_bins))

    # 1. L1 + L3：检查全部全量原版候选（orig.bak -> orig.stale.bak -> prev.bak -> *.s14toolbak）
    stale_reason = ""
    for src_label, cand_path in _iter_full_backup_candidates(rdb_dir):
        try:
            bak = _load_cached_index(cand_path)
        except Exception as e:
            if src_label == "orig.bak":
                stale_reason = f"原版备份损坏: {e}"
            continue
        if not is_backup_consistent(cur_index, bak, tool_bins):
            if src_label == "orig.bak":
                stale_reason = explain_backup_mismatch(cur_index, bak, tool_bins)
            continue
        hdr_ok, hdr_reason = verify_restore_pointers(rdb_dir, cur_index, bak, tool_bins)
        if not hdr_ok:
            if src_label == "orig.bak":
                stale_reason = f"原版备份指针记录头校验失败（{hdr_reason}）"
            continue
        return BackupState(
            mode="full",
            can_write=True,
            source=src_label,
            source_path=cand_path,
            baseline_index=bak,
            needs_materialize=(src_label != "orig.bak") or partial_bak.is_file(),
            missing_ktids=frozenset(),
            rescued_ktids=frozenset(),
        )

    # 2. orig.bak 存在但未通过第 1 步（过期或损坏，且无其他完整纯净候选）-> 硬锁防误写
    if orig_bak.is_file():
        return BackupState(
            mode="stale",
            can_write=False,
            source="",
            source_path=None,
            baseline_index=None,
            needs_materialize=False,
            missing_ktids=all_tool_ktids,
            rescued_ktids=frozenset(),
            detail=stale_reason or "原版索引备份与当前游戏版本不一致",
        )

    # 3. 已落盘的局部基线 partial.bak（先前兼容接管后的状态）
    if partial_bak.is_file():
        try:
            p_idx = _load_cached_index(partial_bak)
        except Exception as e:
            return BackupState(
                mode="stale",
                can_write=False,
                source="",
                source_path=None,
                baseline_index=None,
                needs_materialize=False,
                missing_ktids=all_tool_ktids,
                rescued_ktids=frozenset(),
                detail=f"局部基线文件损坏: {e}",
            )
        if not is_snapshot_version_consistent(cur_index, p_idx, tool_bins):
            return BackupState(
                mode="stale",
                can_write=False,
                source="",
                source_path=None,
                baseline_index=None,
                needs_materialize=False,
                missing_ktids=all_tool_ktids,
                rescued_ktids=frozenset(),
                detail="局部基线与当前游戏/MOD 版本不一致",
            )
        hdr_ok, hdr_reason = verify_restore_pointers(rdb_dir, cur_index, p_idx, tool_bins)
        if not hdr_ok:
            return BackupState(
                mode="stale",
                can_write=False,
                source="",
                source_path=None,
                baseline_index=None,
                needs_materialize=False,
                missing_ktids=all_tool_ktids,
                rescued_ktids=frozenset(),
                detail=f"局部基线指针校验失败（{hdr_reason}）",
            )
        # 若当前索引里有比 partial.bak 更新的非工具条目（例如外部还原了某槽），补回并标记需刷新
        overlay_mutated = False
        base_idx = p_idx
        for k, ce in cur_index.tex_by_ktid.items():
            if parse_loc_str(ce["loc"])[0] in tool_bins:
                continue
            pe = base_idx.tex_by_ktid.get(k)
            if pe is not None and parse_loc_str(pe["loc"])[0] in tool_bins:
                if not overlay_mutated:
                    base_idx = base_idx.clone()
                    overlay_mutated = True
                base_idx.set_entry_loc(k, ce["loc"], new_file_size=ce["file_size"])
        merged, rescued, _had_snap, harvest_mut = _harvest_from_snapshots(rdb_dir, cur_index, base_idx, tool_bins)
        rem_missing = frozenset(_tool_ktids_in_index(merged, tool_bins))
        if not rem_missing:
            return BackupState(
                mode="full",
                can_write=True,
                source="partial.bak",
                source_path=partial_bak,
                baseline_index=merged,
                needs_materialize=True,
                missing_ktids=frozenset(),
                rescued_ktids=frozenset(rescued),
            )
        return BackupState(
            mode="partial",
            can_write=True,
            source="partial.bak",
            source_path=partial_bak,
            baseline_index=merged,
            needs_materialize=(overlay_mutated or harvest_mut),
            missing_ktids=rem_missing,
            rescued_ktids=frozenset(rescued),
        )

    # 4. 既无 orig.bak 也无 partial.bak：尝试识别 v2.0.1 / v2.1.0 遗留目录（靠同版本 prev.bak / *.s14toolbak）
    merged, rescued, had_consistent, _harvest_mut = _harvest_from_snapshots(rdb_dir, cur_index, cur_index, tool_bins)
    if not had_consistent:
        return BackupState(
            mode="missing",
            can_write=False,
            source="",
            source_path=None,
            baseline_index=None,
            needs_materialize=False,
            missing_ktids=all_tool_ktids,
            rescued_ktids=frozenset(),
            detail="未找到原版索引备份或同版本历史快照",
        )

    rem_missing = frozenset(_tool_ktids_in_index(merged, tool_bins))
    if not rem_missing:
        return BackupState(
            mode="full",
            can_write=True,
            source="legacy_prev",
            source_path=None,
            baseline_index=merged,
            needs_materialize=True,
            missing_ktids=frozenset(),
            rescued_ktids=frozenset(rescued),
        )
    return BackupState(
        mode="partial",
        can_write=True,
        source="legacy_prev",
        source_path=None,
        baseline_index=merged,
        needs_materialize=True,
        missing_ktids=rem_missing,
        rescued_ktids=frozenset(rescued),
    )


def unrestorable_slot_ids(cur_index: RdbIndex, missing_ktids: frozenset[int]) -> list[str]:
    """把缺失原版指针的 KTID 集合映射为有序标准立绘槽位编号列表。"""
    if not missing_ktids:
        return []
    out: list[str] = []
    for fid, _num, _is_b, kc, ku, ka in iter_standard_portrait_triplets(cur_index):
        if kc in missing_ktids or ku in missing_ktids or ka in missing_ktids:
            out.append(fid)
    return out


def resolve_external_rdb_file(path_str: str) -> Path | None:
    """将用户指定的文件夹或具体文件解析为合法的 RDB 索引文件（兼容文件夹 / ScreenLayout.rdb / .bak）。"""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip().strip('"'))
    if p.is_file():
        try:
            with open(p, "rb") as f:
                if f.read(8) == RDB_MAGIC:
                    return p
        except OSError:
            return None
        return None
    if p.is_dir():
        for cand in (p / "ScreenLayout.rdb", p / "0002" / "ScreenLayout.rdb"):
            if cand.is_file():
                return cand
    return None


def validate_external_backup(
    rdb_dir: Path,
    cur_index: RdbIndex,
    tool_bins: frozenset[int],
    src_file: Path,
) -> tuple[bool, str, RdbIndex | None]:
    """校验用户手动提供的外部原版 ScreenLayout.rdb（L2 + L3）。"""
    try:
        bak = RdbIndex.load(src_file)
    except Exception as e:
        return False, f"无法解析所选索引文件：{e}", None
    if not is_backup_consistent(cur_index, bak, tool_bins):
        return False, explain_backup_mismatch(cur_index, bak, tool_bins), None
    hdr_ok, hdr_reason = verify_restore_pointers(rdb_dir, cur_index, bak, tool_bins)
    if not hdr_ok:
        return False, f"所选索引指向的数据包位置与当前游戏不符（{hdr_reason}），请确认选择了同一游戏/MOD 版本的原版索引。", None
    return True, "", bak


def _list_non_tool_bin_files(rdb_dir: Path, tool_bins: frozenset[int]) -> list[tuple[int, Path]]:
    out: list[tuple[int, Path]] = []
    try:
        for p in rdb_dir.iterdir():
            if not p.is_file():
                continue
            m = _BIN_FILE_RE.fullmatch(p.name)
            if not m:
                continue
            bnum = int(m.group(1)) if m.group(1) else 0
            if bnum in tool_bins:
                continue
            out.append((bnum, p))
    except OSError:
        return []
    out.sort(key=lambda t: t[0])
    return out


def apply_external_backup_file(
    rdb_dir: Path,
    cur_index: RdbIndex,
    tool_bins: frozenset[int],
    src_file: Path,
) -> dict[str, Any]:
    """校验并落盘用户指定的外部原版 ScreenLayout.rdb 为 orig.bak（不通过时不改动磁盘）。"""
    ok, reason, _bak = validate_external_backup(rdb_dir, cur_index, tool_bins, src_file)
    if not ok:
        raise ValueError(reason)
    payload = src_file.read_bytes()
    orig_bak = rdb_dir / ORIG_BAK_NAME
    retire_stale_backup(orig_bak)
    write_backup_file_atomic(orig_bak, payload)
    partial_bak = rdb_dir / PARTIAL_BAK_NAME
    if partial_bak.is_file():
        partial_bak.unlink(missing_ok=True)
        _INDEX_CACHE.pop(str(partial_bak).lower(), None)
    ensure_tool_bins_manifest_meta(rdb_dir, tool_bins)
    return {"ok": True, "source": str(src_file), "backup_mode": "full"}
