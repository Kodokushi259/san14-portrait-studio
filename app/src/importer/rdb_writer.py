# -*- coding: utf-8 -*-
"""《三国志14》ScreenLayout.rdb 写入侧：原版备份管理、增量导入、还原与重立基准（读取/索引解析见 san14_rdb）。"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from src.importer.backup_recovery import (
    apply_external_backup_file,
    is_mod_install,
    materialize_backup_state,
    resolve_backup_state,
    resolve_external_rdb_file,
    retire_stale_backup,
    save_tool_bins,
    unrestorable_slot_ids,
    verify_restore_pointers,
    verify_single_pointer,
)
from src.importer.bc3_codec import G1T_FMT_BC3, parse_g1t, replace_g1t_texture
from src.importer.gap_scanner import run_gap_backup_recovery
from src.importer.san14_rdb import (
    _BAK_OK_CACHE,
    _INDEX_CACHE,
    _RDB_LOCK,
    MAX_BIN_BYTES,
    ORIG_BAK_NAME,
    PARTIAL_BAK_NAME,
    PREV_BAK_NAME,
    SLOT_HISTORY_NAME,
    STALE_BAK_NAME,
    TOOL_BIN_MAX,
    TOOL_BIN_MIN,
    TOOL_BINS_NAME,
    RdbIndex,
    _bin_head_fingerprint,
    _bin_path,
    _load_tool_bins_manifest,
    _pack_idrk_record,
    _read_idrk_record,
    face_id_to_ktids,
    find_consistent_toolbak,
    is_backup_consistent,
    is_san14_running,
    iter_standard_portrait_triplets,
    load_slot_history,
    parse_loc_str,
    resolve_rdb_dir,
    tool_owned_bins,
)

_WRITE_PROBE_NAME = ".san14v2_write_probe"
_PROBE_LOCK = threading.Lock()

# 磁盘剩余空间预检：单套三件套压缩体量估算 + 64 MB 安全余量
ESTIMATED_SET_BYTES = 4 * 1024 * 1024
MIN_FREE_SPACE_MARGIN_BYTES = 64 * 1024 * 1024

_WRITE_STATE_LOCK = threading.Lock()
_ACTIVE_RDB_WRITES = 0
_WRITE_PROGRESS: dict[str, Any] = {
    "busy": False,
    "action": "",
    "done": 0,
    "total": 0,
    "current_face": "",
}


def has_active_rdb_writes() -> bool:
    """是否存在正在进行中的 RDB 写盘操作（供服务看门狗防中途强杀使用）。"""
    with _WRITE_STATE_LOCK:
        return _ACTIVE_RDB_WRITES > 0


def get_rdb_write_progress() -> dict[str, Any]:
    """返回当前写盘操作的线程安全实时进度快照。"""
    with _WRITE_STATE_LOCK:
        return dict(_WRITE_PROGRESS)


@contextmanager
def _track_rdb_write(action: str, total: int = 0) -> Iterator[None]:
    global _ACTIVE_RDB_WRITES
    with _WRITE_STATE_LOCK:
        _ACTIVE_RDB_WRITES += 1
        if _ACTIVE_RDB_WRITES == 1:
            _WRITE_PROGRESS.update({
                "busy": True,
                "action": str(action),
                "done": 0,
                "total": int(total),
                "current_face": "",
            })
    try:
        yield
    finally:
        with _WRITE_STATE_LOCK:
            _ACTIVE_RDB_WRITES = max(0, _ACTIVE_RDB_WRITES - 1)
            if _ACTIVE_RDB_WRITES == 0:
                _WRITE_PROGRESS.update({
                    "busy": False,
                    "action": "",
                    "done": 0,
                    "total": 0,
                    "current_face": "",
                })


def _update_write_progress(
    *,
    action: str | None = None,
    done: int | None = None,
    total: int | None = None,
    current_face: str | None = None,
) -> None:
    with _WRITE_STATE_LOCK:
        if action is not None:
            _WRITE_PROGRESS["action"] = str(action)
        if done is not None:
            _WRITE_PROGRESS["done"] = int(done)
        if total is not None:
            _WRITE_PROGRESS["total"] = int(total)
        if current_face is not None:
            _WRITE_PROGRESS["current_face"] = str(current_face)


def _probe_dir_writable(rdb_dir: Path) -> None:
    """通过实际创建并删除临时探针文件校验真实写权限（避免 Windows os.access 忽略 UAC/ACL）。"""
    probe = rdb_dir / _WRITE_PROBE_NAME
    with _PROBE_LOCK:
        created = False
        try:
            with open(probe, "wb") as f:
                f.write(b"ok")
            created = True
        except OSError as e:
            raise PermissionError(
                f"游戏目录无写权限（如游戏安装在 Program Files 等受 UAC 保护路径，"
                f"请先关闭本工具并右键「启动工具.bat」选择「以管理员身份运行」，或检查目录安全权限）：{rdb_dir} ({e})"
            ) from e
        finally:
            if created:
                try:
                    probe.unlink(missing_ok=True)
                except OSError:
                    pass


def _check_disk_space(rdb_dir: Path, estimated_payload_bytes: int) -> None:
    """预检目标磁盘剩余空间（本次预估写入字节 + 至少 64 MB 安全余量），空间不足立即拦截。"""
    rdb_path = rdb_dir / "ScreenLayout.rdb"
    rdb_size = rdb_path.stat().st_size if rdb_path.is_file() else 0
    need = max(0, int(estimated_payload_bytes)) + rdb_size * 2 + MIN_FREE_SPACE_MARGIN_BYTES
    free = int(shutil.disk_usage(rdb_dir).free)
    if free < need:
        need_mb = need / (1024 * 1024)
        free_mb = free / (1024 * 1024)
        raise OSError(
            f"游戏所在磁盘剩余空间不足（当前可用 {free_mb:.1f} MB，本次写入含安全余量至少需 {need_mb:.1f} MB），"
            f"已中止导入以避免写坏数据包；请清理磁盘空间后重试。"
        )


_retire_stale_backup = retire_stale_backup
_save_tool_bins = save_tool_bins


def _find_or_create_pristine_backup(rdb_dir: Path, cur_index: RdbIndex, tool_bins: frozenset[int]) -> Path | None:
    """定位或创建与当前游戏版本一致的纯净/局部基准备份（兼容 L1 历史快照与旧版兼容接管）。"""
    bstate = resolve_backup_state(rdb_dir, cur_index, tool_bins)
    return materialize_backup_state(rdb_dir, tool_bins, bstate)


def _backup_block_message(index: RdbIndex, tool_bins: frozenset[int], action: str) -> str:
    if is_mod_install(index, tool_bins):
        return (
            f"未找到与当前 MOD 版本一致的原版索引备份，为防止把游戏锁死到无法还原已拒绝{action}！"
            "请先点击「自动找回原版记录」或「指定原版索引…」（选择 MOD 原版 ScreenLayout.rdb），"
            "或在确认当前 MOD 状态正常后点击「以当前状态重立基准备份」再试。"
        )
    return (
        f"未找到与当前游戏版本一致的原版索引备份（游戏可能已更新或原版备份已丢失），"
        f"为防止把游戏锁死到无法还原已拒绝{action}！请先点击「自动找回原版记录」或「指定原版索引…」，"
        f"也可验证游戏完整性，或在确认当前游戏正常后点击「以当前状态重立基准备份」再试。"
    )


def _restore_manifest_bytes(rdb_dir: Path, orig_bytes: bytes | None) -> None:
    manifest = rdb_dir / TOOL_BINS_NAME
    if orig_bytes is None:
        manifest.unlink(missing_ok=True)
        return
    tmp = rdb_dir / (TOOL_BINS_NAME + ".tmp")
    tmp.write_bytes(orig_bytes)
    os.replace(tmp, manifest)


def _rollback_bin_file(rdb_dir: Path, bin_num: int, initial_size: int | None) -> None:
    """把未提交写入的 bin 文件精确截断回写入前长度；若原本不存在则删除。"""
    bp = _bin_path(rdb_dir, bin_num)
    if not bp.exists():
        return
    if initial_size is None:
        try:
            bp.unlink()
            return
        except OSError:
            initial_size = 0
    with open(bp, "r+b") as fb:
        fb.truncate(initial_size)
        fb.flush()
        os.fsync(fb.fileno())


def _write_slot_history(rdb_dir: Path, history: dict[str, dict[str, Any]]) -> None:
    """原子更新槽位写入历史文件；任何 I/O 失败静默忽略，绝不阻断主写入或主还原。"""
    try:
        tmp = rdb_dir / (SLOT_HISTORY_NAME + ".tmp")
        tmp.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, rdb_dir / SLOT_HISTORY_NAME)
    except Exception:
        pass


def record_slot_history(rdb_dir: Path, entries: dict[str, dict[str, Any]]) -> None:
    if not entries:
        return
    try:
        history = load_slot_history(rdb_dir)
        now = int(time.time())
        for face_id, info in entries.items():
            if not isinstance(info, dict):
                continue
            history[str(face_id)] = {
                "label": str(info.get("label") or ""),
                "kind": str(info.get("kind") or ""),
                "key": str(info.get("key") or ""),
                "updated_at": int(info.get("updated_at") or now),
            }
        _write_slot_history(rdb_dir, history)
    except Exception:
        pass


def remove_slot_history(rdb_dir: Path, face_ids: list[str]) -> None:
    if not face_ids:
        return
    try:
        history = load_slot_history(rdb_dir)
        changed = False
        for fid in face_ids:
            if str(fid) in history:
                history.pop(str(fid), None)
                changed = True
        if changed:
            _write_slot_history(rdb_dir, history)
    except Exception:
        pass


def clear_slot_history(rdb_dir: Path) -> None:
    _write_slot_history(rdb_dir, {})


def _choose_writable_bin(rdb_dir: Path, need_bytes: int, tool_bins: set[int], foreign: set[int]) -> int:
    """优先续写本工具已有的增量包；否则只新建尚不存在、也未被索引引用的编号，绝不往 MOD 自带的包里追加。"""
    for bnum in sorted(tool_bins - foreign):
        bp = _bin_path(rdb_dir, bnum)
        if not bp.exists() or bp.stat().st_size + need_bytes <= MAX_BIN_BYTES:
            return bnum
    for bnum in range(TOOL_BIN_MIN, TOOL_BIN_MAX + 1):
        if bnum not in tool_bins and bnum not in foreign and not _bin_path(rdb_dir, bnum).exists():
            return bnum
    raise RuntimeError("bin80–bin99 中已没有可用的空闲增量包编号（部分可能被 MOD 占用），请先执行「恢复全部原版」清理")


def _atomic_write_rdb(rdb_dir: Path, payload: bytes) -> None:
    rdb_path = rdb_dir / "ScreenLayout.rdb"
    prev_bak = rdb_dir / PREV_BAK_NAME
    if rdb_path.is_file():
        shutil.copy2(rdb_path, prev_bak)
    tmp = rdb_dir / "ScreenLayout.rdb.tmp"
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, rdb_path)
    _INDEX_CACHE.pop(str(rdb_path).lower(), None)
    _BAK_OK_CACHE.pop(str(rdb_dir).lower(), None)


def _err_text(e: BaseException) -> str:
    return str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)


TripletLoader = Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]]
_EXPECTED = (("512", 512, 512), ("1024", 1024, 1024), ("2048", 2048, 1024))


def _check_writable(game_path: str, skip_process_check: bool, action: str) -> Path:
    if not skip_process_check:
        running, proc = is_san14_running()
        if running:
            raise RuntimeError(f"检测到游戏进程 {proc} 正在运行，请先完全关闭游戏后再{action}！")
    rdb_dir = resolve_rdb_dir(game_path)
    if rdb_dir is None:
        raise FileNotFoundError("未找到有效的 ScreenLayout.rdb，请先选择《三国志14》安装目录")
    _probe_dir_writable(rdb_dir)
    return rdb_dir


def _load_slot_records(
    rdb_dir: Path, index: RdbIndex, face_id: str
) -> list[tuple[str, int, dict[str, Any], bytes, bytes, dict[str, Any]]]:
    """读取并严格校验槽位三条原记录的 G1T 结构（拦截 0007b 等非标准结构）。"""
    k_ctr, k_uni, k_a = face_id_to_ktids(face_id)
    records = []
    for (label, exp_w, exp_h), k in zip(_EXPECTED, (k_ctr, k_uni, k_a)):
        if k not in index.tex_by_ktid:
            raise KeyError(f"当前游戏版本 ScreenLayout.rdb 中缺少 {face_id} 的 {label} 纹理")
    for (label, exp_w, exp_h), k in zip(_EXPECTED, (k_ctr, k_uni, k_a)):
        entry = index.tex_by_ktid[k]
        orig_hdr, orig_g1t = _read_idrk_record(rdb_dir, entry["loc"])
        info = parse_g1t(orig_g1t)
        tex0 = info["textures"][0]
        if (tex0["width"], tex0["height"]) != (exp_w, exp_h):
            raise ValueError(
                f"槽位 {face_id} 的游戏底层 {label} 纹理为非标准尺寸 {tex0['width']}x{tex0['height']}"
                f"（预期 {exp_w}x{exp_h}），已安全拦截以防写坏贴图"
            )
        records.append((label, k, entry, orig_hdr, orig_g1t, info))
    return records


def _pack_slot(
    records: list[tuple[str, int, dict[str, Any], bytes, bytes, dict[str, Any]]],
    images: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> list[tuple[int, bytes, int]]:
    """把三件套编码为 BC3 G1T 并打包成 IDRK 记录（0001/0003 双子纹理 ctr 同步更新 1024 副本）。"""
    rgba_1024 = images[1]
    for (label, exp_w, exp_h), img in zip(_EXPECTED, images):
        if img.ndim != 3 or img.shape[2] != 4 or (img.shape[1], img.shape[0]) != (exp_w, exp_h):
            raise ValueError(f"{label} 成品尺寸为 {img.shape[1]}x{img.shape[0]}，应为 {exp_w}x{exp_h} RGBA")
    packed: list[tuple[int, bytes, int]] = []
    for (label, k, entry, orig_hdr, orig_g1t, info), img in zip(records, images):
        new_g1t = replace_g1t_texture(orig_g1t, img, tex_index=0)
        if label == "512" and info["num_tex"] >= 2:
            t1 = info["textures"][1]
            if (
                (t1["width"], t1["height"]) == (rgba_1024.shape[1], rgba_1024.shape[0])
                and t1["fmt"] == G1T_FMT_BC3
                and t1["mip_count"] <= 1
            ):
                new_g1t = replace_g1t_texture(new_g1t, rgba_1024, tex_index=1)
        packed.append((k, _pack_idrk_record(orig_hdr, new_g1t, k, entry["entry_type"]), len(new_g1t)))
    return packed


def _import_sets_impl(
    game_path: str,
    items: list[tuple[str, TripletLoader]],
    skip_process_check: bool,
    allow_without_backup: bool = False,
    history_meta: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, BaseException]]:
    t0 = time.perf_counter()
    with _track_rdb_write("import", total=len(items)):
        rdb_dir = _check_writable(game_path, skip_process_check, "导入")
        face_ids = [str(f) for f, _ in items]
        dup = sorted({f for f in face_ids if face_ids.count(f) > 1})
        if dup:
            raise ValueError(f"同一批次里槽位重复: {', '.join(dup)}")

        results: dict[str, dict[str, Any]] = {}
        errors: dict[str, BaseException] = {}
        with _RDB_LOCK:
            _update_write_progress(action="import", done=0, total=len(items), current_face="")
            index = RdbIndex.load(rdb_dir / "ScreenLayout.rdb")
            tool_bins = set(tool_owned_bins(rdb_dir))
            _, _, loaded_meta = _load_tool_bins_manifest(rdb_dir)
            bin_meta: dict[str, dict[str, Any]] = {
                str(b): dict(loaded_meta[str(b)]) for b in tool_bins if str(b) in loaded_meta
            }
            foreign = index.referenced_bins() - tool_bins
            prepared = []
            for face_id, loader in items:
                try:
                    face_id_to_ktids(face_id)
                    prepared.append((face_id, loader, _load_slot_records(rdb_dir, index, face_id)))
                except Exception as e:
                    errors[face_id] = e

            if prepared:
                _check_disk_space(rdb_dir, len(prepared) * ESTIMATED_SET_BYTES)
                frozen_tool_bins = frozenset(tool_bins)
                bstate = resolve_backup_state(rdb_dir, index, frozen_tool_bins)
                if not bstate.can_write and not allow_without_backup:
                    raise RuntimeError(_backup_block_message(index, frozen_tool_bins, "写入"))
                if bstate.can_write:
                    materialize_backup_state(rdb_dir, frozen_tool_bins, bstate)
                    # 重新载入可能已补齐的 bin_meta，避免后续保存清单时丢失已补写的头部指纹
                    _, _, reloaded_meta = _load_tool_bins_manifest(rdb_dir)
                    bin_meta = {
                        str(b): dict(reloaded_meta[str(b)]) for b in tool_bins if str(b) in reloaded_meta
                    }

            manifest_path = rdb_dir / TOOL_BINS_NAME
            orig_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
            batch_bin_initial: dict[int, int | None] = {}

            processed = len(errors)
            _update_write_progress(done=processed)

            for face_id, loader, records in prepared:
                _update_write_progress(current_face=face_id)
                bin_num: int | None = None
                size_before_set: int | None = None
                prev_tool_bins = set(tool_bins)
                prev_bin_meta = {k: dict(v) for k, v in bin_meta.items()}
                prev_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
                wrote_bin = False
                try:
                    packed = _pack_slot(records, loader())
                    total = sum(len(x[1]) for x in packed)
                    _check_disk_space(rdb_dir, total)
                    bin_num = _choose_writable_bin(rdb_dir, total, tool_bins, foreign)
                    bp = _bin_path(rdb_dir, bin_num)
                    size_before_set = bp.stat().st_size if bp.exists() else None
                    if bin_num not in batch_bin_initial:
                        batch_bin_initial[bin_num] = size_before_set

                    # 先登记归属再写包：中途崩溃也不会留下认不出主人的增量包
                    if bin_num not in tool_bins or not manifest_path.is_file():
                        tool_bins.add(bin_num)
                        _save_tool_bins(rdb_dir, tool_bins, bin_meta)
                    bin_hex = f"{bin_num:x}"
                    new_locs: list[tuple[int, str, int]] = []
                    # 只追加到本工具的增量包（不触碰官方与 MOD 的包），三条都落盘后才改索引，避免半套替换
                    with open(bp, "ab") as fb:
                        wrote_bin = True
                        for k, idrk_blob, new_fs in packed:
                            off = fb.tell()
                            fb.write(idrk_blob)
                            new_locs.append((k, f"{off:x}@{len(idrk_blob):x}#{bin_hex}", new_fs))
                        fb.flush()
                        os.fsync(fb.fileno())
                    if size_before_set in (None, 0) or str(bin_num) not in bin_meta:
                        fp = _bin_head_fingerprint(bp)
                        if fp is not None:
                            bin_meta[str(bin_num)] = {"head_sha1": fp[0], "head_len": fp[1]}
                            _save_tool_bins(rdb_dir, tool_bins, bin_meta)
                    for k, loc, new_fs in new_locs:
                        index.set_entry_loc(k, loc, new_file_size=new_fs)
                    results[face_id] = {"face_id": face_id, "ok": True, "bin_id": bin_num, "bytes_written": total}
                except Exception as e:
                    if wrote_bin and bin_num is not None:
                        try:
                            _rollback_bin_file(rdb_dir, bin_num, size_before_set)
                        except Exception:
                            pass
                    if bin_num is not None and size_before_set is None:
                        tool_bins.clear()
                        tool_bins.update(prev_tool_bins)
                        bin_meta.clear()
                        bin_meta.update(prev_bin_meta)
                        try:
                            _restore_manifest_bytes(rdb_dir, prev_manifest_bytes)
                        except Exception:
                            pass
                    errors[face_id] = e
                finally:
                    processed += 1
                    _update_write_progress(done=processed, current_face=face_id)

            if results:
                try:
                    _atomic_write_rdb(rdb_dir, index.serialize())
                except BaseException:
                    for bnum, init_sz in batch_bin_initial.items():
                        try:
                            _rollback_bin_file(rdb_dir, bnum, init_sz)
                        except Exception:
                            pass
                    try:
                        _restore_manifest_bytes(rdb_dir, orig_manifest_bytes)
                    except Exception:
                        pass
                    raise
                if history_meta:
                    ok_history = {fid: history_meta[fid] for fid in results if fid in history_meta}
                    record_slot_history(rdb_dir, ok_history)

        ordered = []
        for f in face_ids:
            if f in results:
                ordered.append(results[f])
            else:
                ordered.append({"face_id": f, "ok": False, "error": _err_text(errors[f]) if f in errors else "未知错误"})
        summary = {
            "ok": not errors,
            "imported": len(results),
            "failed": len(errors),
            "results": ordered,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return summary, errors


def import_portrait_sets(
    game_path: str,
    items: list[tuple[str, TripletLoader]],
    *,
    skip_process_check: bool = False,
    allow_without_backup: bool = False,
    history_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """批量导入：items 为 [(face_id, loader)]，loader 返回 (512, 1024, 2048) RGBA。

    逐套编码并追加到本工具的增量包，最后只原子改写一次 ScreenLayout.rdb；单套失败不影响其它套。
    """
    summary, _ = _import_sets_impl(
        game_path,
        items,
        skip_process_check,
        allow_without_backup=allow_without_backup,
        history_meta=history_meta,
    )
    return summary


def import_portrait_set(
    game_path: str,
    face_id: str,
    rgba_512: np.ndarray,
    rgba_1024: np.ndarray,
    rgba_2048: np.ndarray,
    *,
    skip_process_check: bool = False,
    allow_without_backup: bool = False,
    history_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """将 512/1024/2048 三件套 RGBA 编码为 BC3 G1T，增量写入本工具的增量包并原子更新索引。"""
    summary, errors = _import_sets_impl(
        game_path,
        [(face_id, lambda: (rgba_512, rgba_1024, rgba_2048))],
        skip_process_check,
        allow_without_backup=allow_without_backup,
        history_meta=history_meta,
    )
    if face_id in errors:
        raise errors[face_id]
    r = summary["results"][0]
    return {
        "ok": True,
        "face_id": face_id,
        "bin_id": r["bin_id"],
        "bytes_written": r["bytes_written"],
        "elapsed_s": summary["elapsed_s"],
    }


def restore_portrait_sets(
    game_path: str,
    face_ids: list[str],
    *,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """批量将多个槽位的 3 张纹理指针恢复至原版纯净备份状态（只改写一次索引）。"""
    ids = list(dict.fromkeys(str(f) for f in face_ids))
    with _track_rdb_write("restore", total=len(ids)):
        rdb_dir = _check_writable(game_path, skip_process_check, "还原")
        results = []
        restored_ids: list[str] = []
        with _RDB_LOCK:
            _update_write_progress(action="restore", done=0, total=len(ids), current_face="")
            index = RdbIndex.load(rdb_dir / "ScreenLayout.rdb")
            tool_bins = tool_owned_bins(rdb_dir)
            bstate = resolve_backup_state(rdb_dir, index, tool_bins)
            if not bstate.can_write or bstate.baseline_index is None:
                raise FileNotFoundError(_backup_block_message(index, tool_bins, "还原"))
            materialize_backup_state(rdb_dir, tool_bins, bstate)
            orig_index = bstate.baseline_index
            changed = 0
            for idx_i, face_id in enumerate(ids, start=1):
                _update_write_progress(current_face=face_id)
                try:
                    ktids = face_id_to_ktids(face_id)
                    origs = []
                    for k in ktids:
                        oe = orig_index.tex_by_ktid.get(k)
                        if oe is None:
                            raise KeyError(f"原版备份中缺少纹理 {k:#010x}")
                        if parse_loc_str(oe["loc"])[0] in tool_bins:
                            raise RuntimeError(
                                f"槽位 face_{face_id} 为旧版遗留替换，缺少原版指针，暂无法还原；"
                                "请先点「自动找回原版记录」或「指定原版索引…」补齐"
                            )
                        hdr_ok, hdr_reason = verify_single_pointer(rdb_dir, oe)
                        if not hdr_ok:
                            raise ValueError(f"槽位 face_{face_id} 原版指针校验失败（{hdr_reason}）")
                        origs.append((k, oe))
                    for k, oe in origs:
                        index.set_entry_loc(k, oe["loc"], new_file_size=oe["file_size"])
                    changed += 1
                    restored_ids.append(face_id)
                    results.append({"face_id": face_id, "ok": True})
                except Exception as e:
                    results.append({"face_id": face_id, "ok": False, "error": _err_text(e)})
                finally:
                    _update_write_progress(done=idx_i, current_face=face_id)
            if changed:
                _atomic_write_rdb(rdb_dir, index.serialize())
                remove_slot_history(rdb_dir, restored_ids)
        return {
            "ok": changed == len(ids),
            "restored": changed,
            "failed": len(ids) - changed,
            "results": results,
        }


def restore_portrait_set(
    game_path: str,
    face_id: str,
    *,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """将单个立绘槽位的 3 张纹理指针恢复至原版纯净备份状态。"""
    res = restore_portrait_sets(game_path, [face_id], skip_process_check=skip_process_check)
    r = res["results"][0]
    if not r["ok"]:
        raise KeyError(r["error"])
    return {"ok": True, "face_id": face_id}


def restore_all_portraits(
    game_path: str,
    *,
    clean_tool_bins: bool = True,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """一键将整个 ScreenLayout.rdb 恢复为首次修改前的纯净状态，并清理本工具写入的增量包（MOD 自带的包一律保留）。"""
    with _track_rdb_write("restore_all", total=1):
        rdb_dir = _check_writable(game_path, skip_process_check, "还原")
        removed_bins: list[str] = []
        with _RDB_LOCK:
            _update_write_progress(action="restore_all", done=0, total=1, current_face="")
            index = RdbIndex.load(rdb_dir / "ScreenLayout.rdb")
            tool_bins = tool_owned_bins(rdb_dir)
            bstate = resolve_backup_state(rdb_dir, index, tool_bins)
            if not bstate.can_write or bstate.baseline_index is None:
                raise FileNotFoundError(_backup_block_message(index, tool_bins, "还原"))
            bak_path = materialize_backup_state(rdb_dir, tool_bins, bstate)
            if bak_path is None or not bak_path.is_file():
                raise FileNotFoundError(_backup_block_message(index, tool_bins, "还原"))
            _, _, loaded_meta = _load_tool_bins_manifest(rdb_dir)
            baseline = RdbIndex.load(bak_path)
            hdr_ok, hdr_reason = verify_restore_pointers(rdb_dir, index, baseline, tool_bins)
            if not hdr_ok:
                raise ValueError(f"原版索引指针记录头校验失败（{hdr_reason}），已拒绝还原以防游戏卡死")

            restored_slot_ids: list[str] = []
            for fid, _num, _is_b, kc, ku, ka in iter_standard_portrait_triplets(index):
                in_cur = any(parse_loc_str(index.tex_by_ktid[k]["loc"])[0] in tool_bins for k in (kc, ku, ka))
                in_base = any(
                    k in baseline.tex_by_ktid and parse_loc_str(baseline.tex_by_ktid[k]["loc"])[0] in tool_bins
                    for k in (kc, ku, ka)
                )
                if in_cur and not in_base:
                    restored_slot_ids.append(fid)

            _atomic_write_rdb(rdb_dir, bak_path.read_bytes())
            if clean_tool_bins:
                # 还原后的索引仍在引用的包不归本工具（清单过期、MOD 自带或局部遗留），绝不删除
                still_used = baseline.referenced_bins()
                remaining: set[int] = set()
                for bnum in sorted(tool_bins - still_used):
                    bp = _bin_path(rdb_dir, bnum)
                    if bp.is_file():
                        try:
                            bp.unlink()
                            removed_bins.append(bp.name)
                        except OSError:
                            remaining.add(bnum)
                for bnum in sorted(tool_bins & still_used):
                    remaining.add(bnum)
                _save_tool_bins(rdb_dir, remaining, loaded_meta)

            is_partial = bstate.mode == "partial"
            remaining_legacy = unrestorable_slot_ids(baseline, bstate.missing_ktids) if is_partial else []
            if is_partial:
                remove_slot_history(rdb_dir, restored_slot_ids)
            else:
                clear_slot_history(rdb_dir)
            _update_write_progress(done=1, current_face="")
        return {
            "ok": True,
            "partial": is_partial,
            "restored_count": len(restored_slot_ids),
            "remaining_legacy_slots": remaining_legacy,
            "removed_bins": removed_bins,
        }


def rebase_pristine_backup(
    game_path: str,
    *,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """以当前 ScreenLayout.rdb 重立纯净基准备份（面向非 Steam / MOD 整合包玩家的安全出口）。

    将失效的旧 orig.bak 留档为 orig.stale.bak，复制当前 ScreenLayout.rdb 作为新的 orig.bak，
    并把当前索引仍在引用的所有 bin 编号移出工具包清单视作基线，后续新导入会自动分配新空闲 bin。
    """
    with _track_rdb_write("rebase_backup", total=1):
        rdb_dir = _check_writable(game_path, skip_process_check, "重立基准备份")
        with _RDB_LOCK:
            _update_write_progress(action="rebase_backup", done=0, total=1, current_face="")
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            orig_bak = rdb_dir / ORIG_BAK_NAME
            index = RdbIndex.load(rdb_path)
            used_bins = index.referenced_bins()
            _, manifest_bins, loaded_meta = _load_tool_bins_manifest(rdb_dir)
            owned_now = set(tool_owned_bins(rdb_dir)) | manifest_bins

            _retire_stale_backup(orig_bak)
            shutil.copy2(rdb_path, orig_bak)
            partial_bak = rdb_dir / PARTIAL_BAK_NAME
            if partial_bak.is_file():
                partial_bak.unlink(missing_ok=True)
                _INDEX_CACHE.pop(str(partial_bak).lower(), None)

            remaining_bins = owned_now - used_bins
            remaining_meta = {str(b): loaded_meta[str(b)] for b in remaining_bins if str(b) in loaded_meta}
            _save_tool_bins(rdb_dir, remaining_bins, remaining_meta)
            clear_slot_history(rdb_dir)
            _BAK_OK_CACHE.pop(str(rdb_dir).lower(), None)
            _INDEX_CACHE.pop(str(orig_bak).lower(), None)
            _update_write_progress(done=1, current_face="")

        return {
            "ok": True,
            "frozen_bins": sorted(b for b in used_bins if TOOL_BIN_MIN <= b <= TOOL_BIN_MAX),
            "remaining_tool_bins": sorted(remaining_bins),
        }


def import_external_pristine_backup(
    game_path: str,
    source_path: str,
    *,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """L2：校验并导入用户指定的原版或 MOD 初始 ScreenLayout.rdb 作为 orig.bak，不通过时不改任何文件。"""
    with _track_rdb_write("import_backup", total=1):
        rdb_dir = _check_writable(game_path, skip_process_check, "指定原版索引")
        src_file = resolve_external_rdb_file(source_path)
        if src_file is None:
            raise FileNotFoundError("未找到有效的原版 ScreenLayout.rdb 文件，请选择原版或 MOD 的 0002 目录或 ScreenLayout.rdb 文件")
        with _RDB_LOCK:
            _update_write_progress(action="import_backup", done=0, total=1, current_face="")
            index = RdbIndex.load(rdb_dir / "ScreenLayout.rdb")
            res = apply_external_backup_file(rdb_dir, index, tool_owned_bins(rdb_dir), src_file)
            _update_write_progress(done=1, current_face="")
        return res


def recover_backup_from_gaps(
    game_path: str,
    *,
    skip_process_check: bool = False,
) -> dict[str, Any]:
    """扫描非工具 bin 空洞，按严格唯一（count == 1）原则自动补回缺失的原版指针。"""
    with _track_rdb_write("recover_backup", total=1):
        rdb_dir = _check_writable(game_path, skip_process_check, "自动找回原版记录")
        with _RDB_LOCK:
            _update_write_progress(action="recover_backup", done=0, total=1, current_face="")
            index = RdbIndex.load(rdb_dir / "ScreenLayout.rdb")
            res = run_gap_backup_recovery(rdb_dir, index, tool_owned_bins(rdb_dir))
            _update_write_progress(done=1, current_face="")
        return res
