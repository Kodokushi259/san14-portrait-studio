# -*- coding: utf-8 -*-
"""内置《三国志14》BC3/G1T 编解码器与 ScreenLayout.rdb 增量导入/还原引擎单测。"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import struct
import tempfile
import unittest
import zlib
from collections import namedtuple
from pathlib import Path
from unittest import mock

import numpy as np

from src.app.importer_routes import _effective_game_dir, handle_importer_get, handle_importer_write
from src.app.output_library import load_output_set
from src.core.bmp_io import save_bmp32
from src.importer.bc3_codec import (
    G1T_FMT_BC3,
    G1T_MAGIC,
    decode_bc3,
    decode_g1t_first,
    encode_bc3,
    parse_g1t,
    replace_g1t_texture,
)
from src.importer.rdb_writer import (
    get_rdb_write_progress,
    has_active_rdb_writes,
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
    BIN_HEAD_HASH_BYTES,
    IDRK_MAGIC,
    ORIG_BAK_NAME,
    PARTIAL_BAK_NAME,
    PREV_BAK_NAME,
    RDB_MAGIC,
    SLOT_HISTORY_NAME,
    STALE_BAK_NAME,
    TOOL_BINS_NAME,
    TYPE_G1T,
    RdbIndex,
    _bin_head_fingerprint,
    _bin_path,
    _is_san14_exe_name,
    _pack_idrk_record,
    _read_idrk_record,
    face_id_to_ktids,
    get_importer_status,
    is_san14_running,
    list_portrait_slots,
    parse_loc_str,
    render_slot_thumbnail,
    tool_owned_bins,
)


def _make_fake_g1t(
    w: int,
    h: int,
    rgba: np.ndarray,
    extra_tex: tuple[int, int] | list[tuple[int, int]] | None = None,
) -> bytes:
    """构造与《三国志14》完全一致的 GT1G0600 (0x5b BC3) 单纹理或多纹理容器。"""
    dims = [(w, h, encode_bc3(rgba))]
    if extra_tex is not None:
        extras = [extra_tex] if isinstance(extra_tex, tuple) else list(extra_tex)
        for ew, eh in extras:
            dims.append((ew, eh, b"\x55" * (ew * eh)))
    num_tex = len(dims)
    table_off = 28 + 4 * num_tex
    rel_offs: list[int] = []
    tex_blobs = bytearray()
    cur = 4 * num_tex
    for tw, th, pix in dims:
        rel_offs.append(cur)
        dim_byte = ((th.bit_length() - 1) << 4) | (tw.bit_length() - 1)
        thdr = bytes([0x10, G1T_FMT_BC3, dim_byte, 0x00, 0x11, 0x10, 0x21, 0x10]) + struct.pack("<III", 12, 0, 1)
        tex_blobs.extend(thdr)
        tex_blobs.extend(pix)
        cur += len(thdr) + len(pix)
    total_size = table_off + 4 * num_tex + len(tex_blobs)
    hdr = struct.pack("<8sIIIIII", G1T_MAGIC, total_size, table_off, num_tex, 10, 0, 0)
    if num_tex > 1:
        hdr += b"\x00" * (4 * (num_tex - 1))
    tbl = struct.pack(f"<{num_tex}I", *rel_offs)
    return hdr + tbl + bytes(tex_blobs)


def _build_synthetic_rdb(root: Path) -> Path:
    """在临时目录构造包含 2004（新武将）与 0001（双子纹理史实）与 0001b（差分）的合法 RDB + bin0。"""
    rdb_dir = root / "0002"
    rdb_dir.mkdir(parents=True, exist_ok=True)
    bin0_path = rdb_dir / "ScreenLayout.rdb.bin"
    entries_meta: list[tuple[int, int, str]] = []
    param_tail = b"\x95\x25\xf1\xa8" + b"\x02\x00\x00\x00" + b"\x05\x00\x00\x00" + b"\x01\x00\x00\x00" + b"\x64\x6c\x9d\xd6" * 6

    orig_512 = np.full((512, 512, 4), [40, 80, 140, 255], dtype=np.uint8)
    orig_1024 = np.full((1024, 1024, 4), [30, 110, 90, 200], dtype=np.uint8)
    orig_2048 = np.full((1024, 2048, 4), [120, 60, 50, 255], dtype=np.uint8)

    with open(bin0_path, "wb") as fb:
        for fid, is_multi in (("2004", False), ("0001", True), ("0001b", False)):
            kc, ku, ka = face_id_to_ktids(fid)
            specs = [
                (kc, _make_fake_g1t(512, 512, orig_512, extra_tex=(1024, 1024) if is_multi else None)),
                (ku, _make_fake_g1t(1024, 1024, orig_1024)),
                (ka, _make_fake_g1t(2048, 1024, orig_2048)),
            ]
            for ktid, g1t in specs:
                fake_orig_hdr = struct.pack("<8sQQQIIII", IDRK_MAGIC, 88, 0, len(g1t), 8, ktid, TYPE_G1T, 0x100000) + param_tail
                rec = _pack_idrk_record(fake_orig_hdr, g1t, ktid, 8)
                off = fb.tell()
                fb.write(rec)
                entries_meta.append((ktid, len(g1t), f"{off:x}@{len(rec):x}"))

        # 额外加入一个类似实机 0007b 的非标准结构槽位（ctr=1024x1024, a=1024x1024x3）以验证自动过滤与拦截
        kc7, ku7, ka7 = face_id_to_ktids("0007b")
        nonstd_specs = [
            (kc7, _make_fake_g1t(1024, 1024, orig_1024)),
            (ku7, _make_fake_g1t(1024, 1024, orig_1024)),
            (ka7, _make_fake_g1t(1024, 1024, orig_1024, extra_tex=[(1024, 1024), (1024, 1024)])),
        ]
        for ktid, g1t in nonstd_specs:
            fake_orig_hdr = struct.pack("<8sQQQIIII", IDRK_MAGIC, 88, 0, len(g1t), 8, ktid, TYPE_G1T, 0x100000) + param_tail
            rec = _pack_idrk_record(fake_orig_hdr, g1t, ktid, 8)
            off = fb.tell()
            fb.write(rec)
            entries_meta.append((ktid, len(g1t), f"{off:x}@{len(rec):x}"))

    out = bytearray(struct.pack("<8sIIII", RDB_MAGIC, 32, 0xA, len(entries_meta), 0x8C759C7F) + b"data/\x00\x00\x00")
    for ktid, fs, loc in entries_meta:
        loc_b = loc.encode("ascii") + b"\x00"
        es = 48 + len(param_tail) + len(loc_b)
        out.extend(struct.pack("<8sQQQIIII", IDRK_MAGIC, es, len(loc_b), fs, 8, ktid, TYPE_G1T, 0x120000))
        out.extend(param_tail)
        out.extend(loc_b)
        if len(out) & 3:
            out.extend(b"\x00" * (4 - (len(out) & 3)))
    (rdb_dir / "ScreenLayout.rdb").write_bytes(bytes(out))
    return root


class TestBc3AndRdbImporter(unittest.TestCase):
    def test_bc3_encode_decode_quality_and_exact_edge_alpha(self) -> None:
        h, w = 128, 256
        yy, xx = np.mgrid[0:h, 0:w]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = (xx * 255 // (w - 1)).astype(np.uint8)
        rgba[:, :, 1] = (yy * 255 // (h - 1)).astype(np.uint8)
        rgba[:, :, 2] = ((255 - rgba[:, :, 0]) // 2 + 64).astype(np.uint8)
        # 左区全透明(0)、中间平滑过渡、右区全不透明(255) —— 专门检验 6 级+0/255 Alpha 模式
        alpha = np.clip((xx.astype(np.int32) - 48) * 2, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = alpha

        enc = encode_bc3(rgba)
        self.assertEqual(len(enc), w * h)
        dec = decode_bc3(enc, w, h)
        self.assertEqual(dec.shape, rgba.shape)

        mse_rgb = float(np.mean((rgba[:, :, :3].astype(np.float64) - dec[:, :, :3].astype(np.float64)) ** 2))
        mse_a = float(np.mean((rgba[:, :, 3].astype(np.float64) - dec[:, :, 3].astype(np.float64)) ** 2))
        psnr_rgb = 10.0 * np.log10(255.0 * 255.0 / max(mse_rgb, 1e-9))
        psnr_a = 10.0 * np.log10(255.0 * 255.0 / max(mse_a, 1e-9))
        self.assertGreater(psnr_rgb, 38.0)
        self.assertGreater(psnr_a, 45.0)
        # 严格校验全透明区保持 0、全不透明区保持 255
        self.assertEqual(int(dec[:, :44, 3].max()), 0)
        self.assertEqual(int(dec[:, 184:, 3].min()), 255)

    def test_packed_idrk_record_ends_with_zero_length_chunk(self) -> None:
        """游戏按 [u32 len][zlib] 循环读块直至 len==0；缺少终止块会读入下一条记录而卡死。"""
        g1t = bytes(range(256)) * 200  # 51200 字节 -> 4 个 16KB 分块
        hdr = struct.pack("<8sQQQIIII", IDRK_MAGIC, 88, 0, len(g1t), 8, 0x1234, TYPE_G1T, 0x100000) + b"\x00" * 40
        rec = _pack_idrk_record(hdr, g1t, 0x1234, 8)
        es, ss, fs = struct.unpack_from("<QQQ", rec, 8)
        self.assertEqual(es, len(rec))
        self.assertEqual(fs, len(g1t))
        self.assertEqual(rec[-4:], b"\x00\x00\x00\x00")
        p, n_chunks = es - ss, 0
        while True:
            clen = struct.unpack_from("<I", rec, p)[0]
            p += 4
            if clen == 0:
                break
            p += clen
            n_chunks += 1
        self.assertEqual(p, es)
        self.assertEqual(n_chunks, 4)

    def test_synthetic_rdb_import_restore_and_multitex_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_path = game_root / "0002" / "ScreenLayout.rdb"
            orig_rdb_bytes = rdb_path.read_bytes()

            # 1) 索引无损往返一致
            idx0 = RdbIndex.load(rdb_path)
            self.assertEqual(idx0.serialize(), orig_rdb_bytes)

            # 2) 扫描 3 个槽位（2004 新武将、0001 双子纹理史实、0001b 差分）
            st0 = get_importer_status(str(game_root))
            self.assertTrue(st0["valid"])
            self.assertEqual(st0["counts"]["total"], 3)
            self.assertEqual(st0["counts"]["replaced"], 0)
            slots0 = list_portrait_slots(str(game_root))
            by_id = {s["id"]: s for s in slots0}
            self.assertEqual(by_id["2004"]["grid_label"], "A1B5")
            self.assertTrue(by_id["0001"]["multi_tex_512"])
            self.assertTrue(by_id["0001b"]["is_b"])

            # 3) 缩略图解码正常
            jpg = render_slot_thumbnail(str(game_root), "2004", size=96)
            self.assertTrue(jpg.startswith(b"\xff\xd8"))

            # 4) 替换 2004 与 0001（多子纹理），验证写入 bin80 且 0001 的第 2 子纹理 1024 副本同步更新
            new_512 = np.full((512, 512, 4), [220, 40, 30, 255], dtype=np.uint8)
            new_1024 = np.full((1024, 1024, 4), [15, 200, 120, 255], dtype=np.uint8)
            new_2048 = np.full((1024, 2048, 4), [240, 180, 20, 255], dtype=np.uint8)

            # 4a) 尝试直接写入非标准结构槽位 0007b 必须安全拦截，且不得创建 bin80
            with self.assertRaises(ValueError):
                import_portrait_set(str(game_root), "0007b", new_512, new_1024, new_2048, skip_process_check=True)
            self.assertFalse((game_root / "0002" / "ScreenLayout.rdb.bin80").exists())

            res_2004 = import_portrait_set(str(game_root), "2004", new_512, new_1024, new_2048, skip_process_check=True)
            self.assertTrue(res_2004["ok"])
            self.assertEqual(res_2004["bin_id"], 80)
            self.assertTrue((game_root / "0002" / ORIG_BAK_NAME).is_file())
            self.assertTrue((game_root / "0002" / "ScreenLayout.rdb.bin80").is_file())

            res_0001 = import_portrait_set(str(game_root), "0001", new_512, new_1024, new_2048, skip_process_check=True)
            self.assertTrue(res_0001["ok"])
            idx1 = RdbIndex.load(rdb_path)
            kc_0001, _, _ = face_id_to_ktids("0001")
            _, g1t_0001 = _read_idrk_record(game_root / "0002", idx1.tex_by_ktid[kc_0001]["loc"])
            info_0001 = parse_g1t(g1t_0001)
            self.assertEqual(info_0001["num_tex"], 2)
            t1 = info_0001["textures"][1]
            dec_0001_t1 = decode_bc3(g1t_0001[t1["pixel_off"] : t1["pixel_off"] + t1["pixel_len"]], 1024, 1024)
            self.assertGreater(int(dec_0001_t1[:, :, 1].mean()), 180)
            dec_0001 = decode_g1t_first(g1t_0001)
            self.assertGreater(int(dec_0001[:, :, 0].mean()), 200)

            # 5) 单槽还原 2004 -> 仅剩 0001 处于已替换
            restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            st_mid = get_importer_status(str(game_root))
            self.assertEqual(st_mid["counts"]["replaced"], 1)

            # 6) 一键全部还原 -> ScreenLayout.rdb 字节级回到原版且 bin80 已清理
            r_all = restore_all_portraits(str(game_root), clean_tool_bins=True, skip_process_check=True)
            self.assertTrue(r_all["ok"])
            self.assertIn("ScreenLayout.rdb.bin80", r_all["removed_bins"])
            self.assertEqual(rdb_path.read_bytes(), orig_rdb_bytes)
            self.assertFalse((game_root / "0002" / "ScreenLayout.rdb.bin80").exists())

    def test_stale_backup_after_game_update_is_refreshed_or_rejected(self) -> None:
        """游戏更新后官方 bin 偏移变化：纯净索引须刷新备份；带工具条目时不一致的旧备份须拒绝还原。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            px = lambda c: np.full((c[0], c[1], 4), [200, 50, 50, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            stale_bytes = (rdb_dir / ORIG_BAK_NAME).read_bytes()

            # 模拟游戏更新：索引恢复纯净，但 0001b 的 512 纹理在官方 bin 中搬到了新偏移
            upd = RdbIndex.load(rdb_dir / ORIG_BAK_NAME)
            k_moved, _, _ = face_id_to_ktids("0001b")
            e = upd.tex_by_ktid[k_moved]
            bnum, off, psz = parse_loc_str(e["loc"])
            with open(_bin_path(rdb_dir, bnum), "rb+") as f:
                f.seek(off)
                blob = f.read(psz)
                f.seek(0, 2)
                new_off = f.tell()
                f.write(blob)
            upd.set_entry_loc(k_moved, f"{new_off:x}@{psz:x}")
            updated_bytes = upd.serialize()
            rdb_path.write_bytes(updated_bytes)

            # a) 再次导入：旧备份应被改名留档，新备份与更新后的纯净索引一致
            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), updated_bytes)
            self.assertEqual((rdb_dir / STALE_BAK_NAME).read_bytes(), stale_bytes)
            self.assertTrue(get_importer_status(str(game_root))["has_backup"])
            restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            self.assertEqual(rdb_path.read_bytes(), updated_bytes)

            # b) 带工具条目且只有过期备份：必须拒绝还原，且不改动当前索引
            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            (rdb_dir / ORIG_BAK_NAME).write_bytes(stale_bytes)
            (rdb_dir / PREV_BAK_NAME).unlink(missing_ok=True)
            before = rdb_path.read_bytes()
            self.assertFalse(get_importer_status(str(game_root))["has_backup"])
            with self.assertRaises(FileNotFoundError):
                restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            with self.assertRaises(FileNotFoundError):
                restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(rdb_path.read_bytes(), before)
            self.assertTrue((rdb_dir / "ScreenLayout.rdb.bin80").exists())

    def test_mod_bins_are_baseline_not_tool_owned(self) -> None:
        """MOD（如曲海金戈）自带 bin90 替换立绘：不得算作已替换，导入走新包，一键还原回到 MOD 原样且保留 bin90。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            px = lambda c: np.full((c[0], c[1], 4), [90, 160, 60, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            # 模拟 MOD：把 0001b 三张纹理搬进 MOD 自带的 bin90
            mod = RdbIndex.load(rdb_path)
            with open(_bin_path(rdb_dir, 90), "wb") as fm:
                for k in face_id_to_ktids("0001b"):
                    e = mod.tex_by_ktid[k]
                    bnum, off, psz = parse_loc_str(e["loc"])
                    with open(_bin_path(rdb_dir, bnum), "rb") as fs:
                        fs.seek(off)
                        blob = fs.read(psz)
                    mod_off = fm.tell()
                    fm.write(blob)
                    mod.set_entry_loc(k, f"{mod_off:x}@{psz:x}#5a")
            mod_bytes = mod.serialize()
            rdb_path.write_bytes(mod_bytes)
            bin90_bytes = _bin_path(rdb_dir, 90).read_bytes()

            st = get_importer_status(str(game_root))
            self.assertEqual(st["counts"]["replaced"], 0)
            self.assertTrue(st["has_backup"])

            res = import_portrait_set(str(game_root), "0001b", *imgs, skip_process_check=True)
            self.assertEqual(res["bin_id"], 80)
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), mod_bytes)
            self.assertEqual(json.loads((rdb_dir / TOOL_BINS_NAME).read_text(encoding="utf-8"))["tool_bins"], [80])
            st = get_importer_status(str(game_root))
            self.assertEqual(st["counts"]["replaced"], 1)
            self.assertTrue(st["has_backup"])

            # 单槽还原回到 MOD 的 bin90 指针，而不是官方 bin0
            restore_portrait_set(str(game_root), "0001b", skip_process_check=True)
            self.assertEqual(rdb_path.read_bytes(), mod_bytes)

            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            r_all = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(r_all["removed_bins"], ["ScreenLayout.rdb.bin80"])
            self.assertEqual(rdb_path.read_bytes(), mod_bytes)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)

            # 防线 1：旧格式清单无 bin_meta 误登记 MOD 的 bin90 -> 自动按 orig.bak 排除，绝不误标已替换或删除
            (rdb_dir / TOOL_BINS_NAME).write_text(json.dumps({"tool_bins": [80, 90]}), encoding="utf-8")
            self.assertNotIn(90, tool_owned_bins(rdb_dir))
            self.assertEqual(get_importer_status(str(game_root))["counts"]["replaced"], 0)
            restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)

            # 防线 2：即便连 bin_meta 都被改坏匹配 bin90 头部指纹，仍触发备份一致性拦截拒绝还原且绝不删除 bin90
            fp90 = _bin_head_fingerprint(_bin_path(rdb_dir, 90))
            assert fp90 is not None
            (rdb_dir / TOOL_BINS_NAME).write_text(
                json.dumps({"tool_bins": [80, 90], "bin_meta": {"90": {"head_sha1": fp90[0], "head_len": fp90[1]}}}),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)

    def test_legacy_install_without_manifest_infers_bin80(self) -> None:
        """v2.0.1 没有归属清单：有工具备份痕迹时 bin80 仍算本工具的包；全新 MOD 目录里的 bin80 不算。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            orig_bytes = (rdb_dir / "ScreenLayout.rdb").read_bytes()
            px = lambda c: np.full((c[0], c[1], 4), [10, 20, 200, 255], dtype=np.uint8)  # noqa: E731
            import_portrait_set(str(game_root), "2004", px((512, 512)), px((1024, 1024)), px((1024, 2048)), skip_process_check=True)
            (rdb_dir / TOOL_BINS_NAME).unlink()
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset({80}))
            self.assertEqual(get_importer_status(str(game_root))["counts"]["replaced"], 1)
            r_all = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertIn("ScreenLayout.rdb.bin80", r_all["removed_bins"])
            self.assertEqual((rdb_dir / "ScreenLayout.rdb").read_bytes(), orig_bytes)

            for p in rdb_dir.glob("ScreenLayout.rdb.san14v2*"):
                p.unlink()
            _bin_path(rdb_dir, 80).write_bytes(b"mod data")
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset())

    def test_ktid_formula_matches_known_san14_slots(self) -> None:
        self.assertEqual(face_id_to_ktids("2000"), (0x205C617C, 0x74793385, 0x980D852D))
        self.assertEqual(face_id_to_ktids("2004"), (0x063A97F8, 0x2BDB9D01, 0x02908F31))
        self.assertEqual(face_id_to_ktids("2156"), (0x4139E91A, 0xCAEE0CA3, 0xEBB191CF))
        self.assertEqual(face_id_to_ktids("0001b"), (0x199E6C1B, 0xCD8A8AE4, 0xC1202AAE))

    def test_backup_missing_or_stale_blocks_import_by_default_and_allows_override(self) -> None:
        """当前索引已引用工具包且原版备份丢失/过期时，默认拒绝写入；仅显式 allow_without_backup=True 放行。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            px = lambda c: np.full((c[0], c[1], 4), [180, 70, 40, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            (rdb_dir / ORIG_BAK_NAME).unlink()
            (rdb_dir / PREV_BAK_NAME).unlink()

            st = get_importer_status(str(game_root))
            self.assertTrue(st["valid"])
            self.assertFalse(st["has_backup"])
            self.assertEqual(st["backup_mode"], "missing")
            self.assertIn("重立基准备份", st["backup_warning"])

            before_rdb = rdb_path.read_bytes()
            before_bin80 = _bin_path(rdb_dir, 80).read_bytes()

            with self.assertRaises(RuntimeError) as ctx:
                import_portrait_set(str(game_root), "0001", *imgs, skip_process_check=True)
            self.assertIn("拒绝写入", str(ctx.exception))
            self.assertEqual(rdb_path.read_bytes(), before_rdb)
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), before_bin80)

            # 通过 HTTP 路由校验 apply-batch 默认拒写、显式 allow_without_backup=True 放行
            out_dir = Path(td) / "out"
            save_bmp32(out_dir / "hero_512.bmp", imgs[0])
            save_bmp32(out_dir / "hero_1024.bmp", imgs[1])
            save_bmp32(out_dir / "hero_2048.bmp", imgs[2])

            def _post_batch(allow: bool | None = None) -> tuple[int, dict]:
                captured: list[tuple[int, dict]] = []
                payload: dict = {"items": [{"face_id": "0001", "output_stem": "hero"}]}
                if allow is not None:
                    payload["allow_without_backup"] = allow
                with (
                    mock.patch("src.app.importer_routes._effective_game_dir", return_value=str(game_root)),
                    mock.patch("src.app.importer_routes.load_output_set", side_effect=lambda s: load_output_set(s, out_dir)),
                    mock.patch("src.importer.rdb_writer.is_san14_running", return_value=(False, "")),
                ):
                    handle_importer_write(
                        mock.Mock(),
                        "POST",
                        "/api/importer/apply-batch",
                        json.dumps(payload).encode("utf-8"),
                        mock.Mock(),
                        lambda _h, code, data: captured.append((code, data)),
                    )
                return captured[0]

            code_deny, data_deny = _post_batch(None)
            self.assertEqual(code_deny, 400)
            self.assertIn("拒绝写入", data_deny["error"])

            code_ok, data_ok = _post_batch(True)
            self.assertEqual(code_ok, 200)
            self.assertEqual(data_ok["imported"], 1)

    def test_rebase_pristine_backup_recovers_and_isolates_old_bins(self) -> None:
        """备份失效后重立基准：旧 orig.bak 留档、当前引用的 bin80 冻结为基线、后续写入走 bin81 且可安全还原。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [200, 40, 40, 255]), px((1024, 1024), [40, 200, 40, 255]), px((1024, 2048), [40, 40, 200, 255]))
            imgs2 = (px((512, 512), [20, 180, 220, 255]), px((1024, 1024), [220, 180, 20, 255]), px((1024, 2048), [180, 20, 220, 255]))

            import_portrait_set(
                str(game_root),
                "2004",
                *imgs1,
                skip_process_check=True,
                history_meta={"2004": {"label": "赵云", "kind": "output", "key": "赵云"}},
            )
            stale_bak_bytes = (rdb_dir / ORIG_BAK_NAME).read_bytes()
            # 模拟外部改动破坏旧原版备份一致性，且无其他纯净快照
            broken_bak = RdbIndex.load(rdb_dir / ORIG_BAK_NAME)
            k_1b, _, _ = face_id_to_ktids("0001b")
            broken_bak.set_entry_loc(k_1b, "dead@beef")
            (rdb_dir / ORIG_BAK_NAME).write_bytes(broken_bak.serialize())
            (rdb_dir / PREV_BAK_NAME).unlink(missing_ok=True)
            broken_bytes = (rdb_dir / ORIG_BAK_NAME).read_bytes()
            self.assertFalse(get_importer_status(str(game_root))["has_backup"])

            rebased_rdb_bytes = rdb_path.read_bytes()
            bin80_bytes = _bin_path(rdb_dir, 80).read_bytes()

            # 通过 HTTP 路由触发 POST /api/importer/rebase-backup
            captured: list[tuple[int, dict]] = []
            with (
                mock.patch("src.app.importer_routes._effective_game_dir", return_value=str(game_root)),
                mock.patch("src.importer.rdb_writer.is_san14_running", return_value=(False, "")),
            ):
                handle_importer_write(
                    mock.Mock(),
                    "POST",
                    "/api/importer/rebase-backup",
                    b"{}",
                    mock.Mock(),
                    lambda _h, code, data: captured.append((code, data)),
                )
            self.assertEqual(captured[0][0], 200)
            res = captured[0][1]
            self.assertTrue(res["ok"])
            self.assertIn(80, res["frozen_bins"])
            self.assertEqual((rdb_dir / STALE_BAK_NAME).read_bytes(), broken_bytes)
            self.assertNotEqual(stale_bak_bytes, rebased_rdb_bytes)
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), rebased_rdb_bytes)

            st = res["status"]
            self.assertTrue(st["has_backup"])
            self.assertEqual(st["backup_warning"], "")
            self.assertEqual(st["counts"]["replaced"], 0)
            self.assertEqual(st["tool_bins_bytes"], 0)
            self.assertEqual(st["slot_history"], {})
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset())

            # 重立基准后继续导入 0001：必须自动分配新空闲 bin81，不触碰被冻结为基线的 bin80
            r2 = import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            self.assertEqual(r2["bin_id"], 81)
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), bin80_bytes)
            self.assertEqual(get_importer_status(str(game_root))["counts"]["replaced"], 1)

            # 一键还原：回到本次重立基准时的状态，删除 bin81，完好保留 bin80
            ra = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(ra["removed_bins"], ["ScreenLayout.rdb.bin81"])
            self.assertEqual(rdb_path.read_bytes(), rebased_rdb_bytes)
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), bin80_bytes)

    def test_write_progress_and_active_flag_during_import_and_restore(self) -> None:
        """写入/还原/重立基准期间准确暴露活跃写盘状态与实时进度，结束后（含异常）必归零。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            px = lambda c: np.full((c[0], c[1], 4), [100, 120, 140, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))
            observed: list[tuple[bool, dict, dict]] = []

            def _loader(tag: str):
                def _fn():
                    got: list[dict] = []
                    handle_importer_get(mock.Mock(), "/api/importer/progress", {}, lambda _h, _c, d: got.append(d))
                    observed.append((has_active_rdb_writes(), get_rdb_write_progress(), got[0]))
                    return imgs

                return _fn

            self.assertFalse(has_active_rdb_writes())
            self.assertFalse(get_rdb_write_progress()["busy"])

            res = import_portrait_sets(
                str(game_root),
                [("2004", _loader("2004")), ("0001", _loader("0001"))],
                skip_process_check=True,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(observed), 2)
            self.assertTrue(observed[0][0] and observed[0][1]["busy"] and observed[0][1]["action"] == "import")
            self.assertEqual(observed[0][1]["total"], 2)
            self.assertEqual(observed[0][1]["done"], 0)
            self.assertEqual(observed[0][1]["current_face"], "2004")
            self.assertEqual(observed[0][2], observed[0][1])
            self.assertEqual(observed[1][1]["done"], 1)
            self.assertEqual(observed[1][1]["current_face"], "0001")

            self.assertFalse(has_active_rdb_writes())
            self.assertEqual(get_rdb_write_progress(), {"busy": False, "action": "", "done": 0, "total": 0, "current_face": ""})

            # 即使操作抛异常，try/finally 也必须清理活跃状态
            with self.assertRaises(FileNotFoundError):
                restore_portrait_sets(str(Path(td) / "nonexistent"), ["2004"], skip_process_check=True)
            self.assertFalse(has_active_rdb_writes())
            self.assertFalse(get_rdb_write_progress()["busy"])

            rebase_pristine_backup(str(game_root), skip_process_check=True)
            self.assertFalse(has_active_rdb_writes())

    def test_mod_hijacked_bin80_detected_by_head_sha1_and_avoided(self) -> None:
        """bin80 记录前 4KB SHA-1；若被外部 MOD 替换为不同内容，tool_owned_bins 必须排除并避让到 bin81。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            px = lambda c: np.full((c[0], c[1], 4), [150, 90, 210, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            manifest = json.loads((rdb_dir / TOOL_BINS_NAME).read_text(encoding="utf-8"))
            self.assertIn("bin_meta", manifest)
            meta80 = manifest["bin_meta"]["80"]
            self.assertEqual(meta80["head_len"], BIN_HEAD_HASH_BYTES)
            head_sha1_first = meta80["head_sha1"]

            # 追加写入第二套，前 4KB SHA-1 保持完全不变
            import_portrait_set(str(game_root), "0001", *imgs, skip_process_check=True)
            manifest2 = json.loads((rdb_dir / TOOL_BINS_NAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest2["bin_meta"]["80"]["head_sha1"], head_sha1_first)
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset({80}))

            # 模拟外部 MOD 覆盖 ScreenLayout.rdb 与 bin80（撞号 bin80，前 4KB 已完全不是本工具所写）
            restore_all_portraits(str(game_root), clean_tool_bins=False, skip_process_check=True)
            # 先恢复 bins.json 让清单里仍声称 80 是工具包且保留原 head_sha1
            (rdb_dir / TOOL_BINS_NAME).write_text(json.dumps(manifest2), encoding="utf-8")
            mod_idx = RdbIndex.load(rdb_path)
            with open(_bin_path(rdb_dir, 80), "wb") as fm:
                # 写入不同于原工具包的头部前缀（合法 IDRK 记录放在后面偏移）
                fm.write(b"MOD_CUSTOM_BIN80_HEADER_" * 200)
                for k in face_id_to_ktids("0001b"):
                    e = mod_idx.tex_by_ktid[k]
                    bnum, off, psz = parse_loc_str(e["loc"])
                    with open(_bin_path(rdb_dir, bnum), "rb") as fs:
                        fs.seek(off)
                        blob = fs.read(psz)
                    moff = fm.tell()
                    fm.write(blob)
                    mod_idx.set_entry_loc(k, f"{moff:x}@{psz:x}#50")
            mod_rdb_bytes = mod_idx.serialize()
            rdb_path.write_bytes(mod_rdb_bytes)
            mod_bin80_bytes = _bin_path(rdb_dir, 80).read_bytes()

            # SHA-1 不符：bin80 必须被踢出 tool_owned_bins，MOD 的 0001b 不得标为「已替换」
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset())
            st = get_importer_status(str(game_root))
            self.assertEqual(st["counts"]["replaced"], 0)
            self.assertEqual(st["tool_bins_bytes"], 0)
            self.assertTrue(st["has_backup"])

            # 此时本工具写入新立绘，必须避让 MOD 的 bin80 改用 bin81，且 bin80 一字节不变
            res = import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            self.assertEqual(res["bin_id"], 81)
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), mod_bin80_bytes)
            self.assertEqual(tool_owned_bins(rdb_dir), frozenset({81}))

            # 全部还原只删 bin81，完好保留 MOD 的 bin80
            r_all = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(r_all["removed_bins"], ["ScreenLayout.rdb.bin81"])
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), mod_bin80_bytes)
            self.assertEqual(rdb_path.read_bytes(), mod_rdb_bytes)

            # 老版本无 bins.json 但有 orig.bak 痕迹且 orig.bak 引用了 MOD 的 bin80：同样排除 80
            (rdb_dir / TOOL_BINS_NAME).unlink()
            self.assertTrue((rdb_dir / ORIG_BAK_NAME).is_file())
            self.assertNotIn(80, tool_owned_bins(rdb_dir))

    def test_slot_history_record_remove_clear_and_failure_tolerance(self) -> None:
        """写入记录历史、单槽/批量还原移除对应项、全部还原清空；损坏或写入失败不阻断主流程。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            out_dir = Path(td) / "out"
            px = lambda c: np.full((c[0], c[1], 4), [70, 150, 230, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))
            save_bmp32(out_dir / "关羽_512.bmp", imgs[0])
            save_bmp32(out_dir / "关羽_1024.bmp", imgs[1])
            save_bmp32(out_dir / "关羽_2048.bmp", imgs[2])

            fake_store = mock.Mock()
            fake_store.get_session.return_value = {"name": "吕布.png"}
            fake_store.get_rendered_arrays.return_value = (
                {"out_512": imgs[0], "out_1024": imgs[1], "out_2048": imgs[2]},
                "吕布.png",
            )

            captured: list[tuple[int, dict]] = []
            payload = {
                "items": [
                    {"face_id": "2004", "sid": "sid_lvbu"},
                    {"face_id": "0001", "output_stem": "关羽"},
                ]
            }
            with (
                mock.patch("src.app.importer_routes._effective_game_dir", return_value=str(game_root)),
                mock.patch("src.app.importer_routes.load_output_set", side_effect=lambda s: load_output_set(s, out_dir)),
                mock.patch("src.importer.rdb_writer.is_san14_running", return_value=(False, "")),
            ):
                handle_importer_write(
                    mock.Mock(),
                    "POST",
                    "/api/importer/apply-batch",
                    json.dumps(payload).encode("utf-8"),
                    fake_store,
                    lambda _h, code, data: captured.append((code, data)),
                )
            self.assertEqual(captured[0][0], 200)
            hist = captured[0][1]["status"]["slot_history"]
            self.assertEqual(hist["2004"]["label"], "吕布.png")
            self.assertEqual(hist["2004"]["kind"], "queue")
            self.assertEqual(hist["2004"]["key"], "sid_lvbu")
            self.assertIsInstance(hist["2004"]["updated_at"], int)
            self.assertEqual(hist["0001"]["label"], "关羽")
            self.assertEqual(hist["0001"]["kind"], "output")
            self.assertEqual(hist["0001"]["key"], "关羽")
            self.assertGreater(captured[0][1]["status"]["tool_bins_bytes"], 0)

            # 单槽还原 2004：仅移除 2004，保留 0001
            restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            hist_mid = get_importer_status(str(game_root))["slot_history"]
            self.assertNotIn("2004", hist_mid)
            self.assertIn("0001", hist_mid)

            # 全部还原：清空历史
            restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual(get_importer_status(str(game_root))["slot_history"], {})

            # 损坏的历史 JSON 不阻断读取与主写入；写历史抛异常不阻断主写入
            (rdb_dir / SLOT_HISTORY_NAME).write_text("{bad json", encoding="utf-8")
            self.assertEqual(get_importer_status(str(game_root))["slot_history"], {})
            with mock.patch("src.importer.rdb_writer._write_slot_history", side_effect=OSError("disk readonly")):
                ok_res = import_portrait_set(
                    str(game_root),
                    "2004",
                    *imgs,
                    skip_process_check=True,
                    history_meta={"2004": {"label": "张飞", "kind": "output", "key": "张飞"}},
                )
            self.assertTrue(ok_res["ok"])

    def test_multi_dir_detection_does_not_lock_first_dir(self) -> None:
        """未保存 game_dir 且检测到多套游戏目录时不静默锁死 detected[0]，仅 1 套时才自动保存。"""
        with tempfile.TemporaryDirectory() as td:
            d1 = _build_synthetic_rdb(Path(td) / "GameVanilla")
            d2 = _build_synthetic_rdb(Path(td) / "GameMod")

            with (
                mock.patch("src.app.importer_routes.load_settings", return_value={}),
                mock.patch("src.app.importer_routes.detect_game_dirs", return_value=[str(d1), str(d2)]),
                mock.patch("src.app.importer_routes.save_settings") as m_save,
            ):
                self.assertEqual(_effective_game_dir(), "")
                m_save.assert_not_called()

            with mock.patch("src.importer.san14_rdb.detect_game_dirs", return_value=[str(d1), str(d2)]):
                st_multi = get_importer_status("")
                self.assertFalse(st_multi["valid"])
                self.assertTrue(st_multi["multi_dirs_detected"])
                self.assertEqual(len(st_multi["detected_dirs"]), 2)

            with (
                mock.patch("src.app.importer_routes.load_settings", return_value={}),
                mock.patch("src.app.importer_routes.detect_game_dirs", return_value=[str(d1)]),
                mock.patch("src.app.importer_routes.save_settings") as m_save_one,
            ):
                self.assertEqual(_effective_game_dir(), str(d1))
                m_save_one.assert_called_once_with({"game_dir": str(d1)})

    def test_real_write_probe_rejects_unwritable_dir_with_uac_hint(self) -> None:
        """真实写权限探针失败时抛含 UAC / 管理员指引的 PermissionError；正常写入后不残留探针文件。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            px = lambda c: np.full((c[0], c[1], 4), [60, 120, 180, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            # 用同名目录占据 .san14v2_write_probe，确保 Windows 下必然触发真实打开失败
            blocker = rdb_dir / ".san14v2_write_probe"
            blocker.mkdir()
            with self.assertRaises(PermissionError) as ctx:
                import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            msg = str(ctx.exception)
            self.assertIn("Program Files", msg)
            self.assertIn("启动工具.bat", msg)
            self.assertIn("管理员", msg)
            blocker.rmdir()

            import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            self.assertFalse((rdb_dir / ".san14v2_write_probe").exists())

    def test_process_detection_narrowed_does_not_block_san14editor(self) -> None:
        """进程检测仅精确匹配官方游戏/启动器/头像工具，绝不误拦 San14Editor.exe 等第三方工具。"""
        self.assertFalse(_is_san14_exe_name("San14Editor.exe"))
        self.assertFalse(_is_san14_exe_name("san14_mod_tool.exe"))
        self.assertFalse(_is_san14_exe_name("san14viewer.exe"))
        self.assertTrue(_is_san14_exe_name("SAN14PK_SC.exe"))
        self.assertTrue(_is_san14_exe_name("san14launcher.exe"))
        self.assertTrue(_is_san14_exe_name("san14pk_launcher.exe"))
        self.assertTrue(_is_san14_exe_name("san14ce_launcher.exe"))
        self.assertTrue(_is_san14_exe_name("S14FaceTool.exe"))

        def _run_with_procs(names: list[str]) -> tuple[bool, str]:
            idx = {"i": 0}

            class _FakeK32:
                def __init__(self) -> None:
                    self.CreateToolhelp32Snapshot = mock.Mock(return_value=1234)
                    self.CloseHandle = mock.Mock(return_value=1)

                def Process32FirstW(self, _snap, pe_ref) -> int:
                    if not names:
                        return 0
                    pe_ref._obj.szExeFile = names[0]
                    idx["i"] = 1
                    return 1

                def Process32NextW(self, _snap, pe_ref) -> int:
                    if idx["i"] >= len(names):
                        return 0
                    pe_ref._obj.szExeFile = names[idx["i"]]
                    idx["i"] += 1
                    return 1

            with (
                mock.patch("src.importer.san14_rdb.sys.platform", "win32"),
                mock.patch("src.importer.san14_rdb.ctypes.WinDLL", return_value=_FakeK32()),
            ):
                return is_san14_running()

        self.assertEqual(_run_with_procs(["explorer.exe", "San14Editor.exe", "san14_helper.exe"]), (False, ""))
        self.assertEqual(_run_with_procs(["San14Editor.exe", "SAN14PK_SC.exe"]), (True, "SAN14PK_SC.exe"))

    def test_disk_space_precheck_blocks_before_touching_files(self) -> None:
        """剩余空间不足（低于本批预估 + 64MB 安全余量）直接抛清晰中文异常且不触碰任何文件。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            orig_rdb = rdb_path.read_bytes()
            px = lambda c: np.full((c[0], c[1], 4), [90, 90, 90, 255], dtype=np.uint8)  # noqa: E731
            imgs = (px((512, 512)), px((1024, 1024)), px((1024, 2048)))

            Usage = namedtuple("Usage", ["total", "used", "free"])
            low_usage = Usage(100 * 1024 * 1024, 90 * 1024 * 1024, 10 * 1024 * 1024)
            with mock.patch("src.importer.rdb_writer.shutil.disk_usage", return_value=low_usage):
                with self.assertRaises(OSError) as ctx:
                    import_portrait_set(str(game_root), "2004", *imgs, skip_process_check=True)
            self.assertIn("剩余空间不足", str(ctx.exception))
            self.assertEqual(rdb_path.read_bytes(), orig_rdb)
            self.assertFalse((rdb_dir / ORIG_BAK_NAME).exists())
            self.assertFalse((rdb_dir / TOOL_BINS_NAME).exists())
            self.assertFalse(_bin_path(rdb_dir, 80).exists())

    def test_failed_write_truncates_bin_and_restores_manifest(self) -> None:
        """单套写盘失败或最终原子写 RDB 失败时，精确 truncate 回滚未提交 bin 字节（新建的删掉并恢复 bins.json）。"""
        with tempfile.TemporaryDirectory() as td:
            game_root = _build_synthetic_rdb(Path(td))
            rdb_dir = game_root / "0002"
            rdb_path = rdb_dir / "ScreenLayout.rdb"
            orig_rdb = rdb_path.read_bytes()
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [210, 30, 30, 255]), px((1024, 1024), [30, 210, 30, 255]), px((1024, 2048), [30, 30, 210, 255]))
            imgs2 = (px((512, 512), [10, 190, 240, 255]), px((1024, 1024), [240, 190, 10, 255]), px((1024, 2048), [190, 10, 240, 255]))

            # 1) 首次新建 bin80 后最终 _atomic_write_rdb 失败 -> 删除新建 bin80 并清理 bins.json
            with mock.patch("src.importer.rdb_writer._atomic_write_rdb", side_effect=OSError("模拟索引写入失败")):
                with self.assertRaises(OSError):
                    import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            self.assertFalse(_bin_path(rdb_dir, 80).exists())
            self.assertFalse((rdb_dir / TOOL_BINS_NAME).exists())
            self.assertEqual(rdb_path.read_bytes(), orig_rdb)

            # 2) 先成功写入 2004，随后追加 0001 时 _atomic_write_rdb 失败 -> bin80 精确 truncate 回原大小且原内容无损
            import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            bin80_after_first = _bin_path(rdb_dir, 80).read_bytes()
            manifest_after_first = (rdb_dir / TOOL_BINS_NAME).read_bytes()
            rdb_after_first = rdb_path.read_bytes()

            with mock.patch("src.importer.rdb_writer._atomic_write_rdb", side_effect=OSError("模拟二次索引失败")):
                with self.assertRaises(OSError):
                    import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            self.assertEqual(_bin_path(rdb_dir, 80).read_bytes(), bin80_after_first)
            self.assertEqual((rdb_dir / TOOL_BINS_NAME).read_bytes(), manifest_after_first)
            self.assertEqual(rdb_path.read_bytes(), rdb_after_first)

            # 3) 批量中第 2 套写入 bin80 第 2 条记录中途抛错 -> 仅第 2 套的半截字节被 truncate 回滚，第 1 套正常提交
            real_open = open
            bin80_path = _bin_path(rdb_dir, 80)
            open_count = {"n": 0}

            class _FailOnSecondWrite:
                def __init__(self, f):
                    self._f = f
                    self._writes = 0

                def tell(self):
                    return self._f.tell()

                def write(self, data):
                    self._writes += 1
                    if self._writes == 2:
                        self._f.write(data[:64])
                        raise OSError("模拟中途磁盘故障")
                    return self._f.write(data)

                def flush(self):
                    return self._f.flush()

                def fileno(self):
                    return self._f.fileno()

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    self._f.close()
                    return False

            def _flaky_open(path, mode="r", *args, **kwargs):
                f = real_open(path, mode, *args, **kwargs)
                if mode == "ab" and Path(path) == bin80_path:
                    open_count["n"] += 1
                    if open_count["n"] == 2:
                        return _FailOnSecondWrite(f)
                return f

            with mock.patch("builtins.open", side_effect=_flaky_open):
                batch_res = import_portrait_sets(
                    str(game_root),
                    [("0001", lambda: imgs2), ("0001b", lambda: imgs1)],
                    skip_process_check=True,
                )
            self.assertEqual(batch_res["imported"], 1)
            self.assertEqual(batch_res["failed"], 1)
            size_expected = len(bin80_after_first) + batch_res["results"][0]["bytes_written"]
            self.assertEqual(_bin_path(rdb_dir, 80).stat().st_size, size_expected)
            # 确认第 1 套 0001 完整可读、第 2 套 0001b 仍指向原版
            slots = {s["id"]: s for s in list_portrait_slots(str(game_root))}
            self.assertTrue(slots["0001"]["replaced"])
            self.assertFalse(slots["0001b"]["replaced"])

    def _make_mod_game(self, root_dir: Path) -> tuple[Path, Path, bytes, bytes]:
        """构造含 MOD 自带 bin90（覆盖 0001b）的模拟目录，返回 (game_root, rdb_dir, mod_rdb_bytes, bin90_bytes)。"""
        game_root = _build_synthetic_rdb(root_dir)
        rdb_dir = game_root / "0002"
        rdb_path = rdb_dir / "ScreenLayout.rdb"
        mod = RdbIndex.load(rdb_path)
        with open(_bin_path(rdb_dir, 90), "wb") as fm:
            for k in face_id_to_ktids("0001b"):
                e = mod.tex_by_ktid[k]
                bnum, off, psz = parse_loc_str(e["loc"])
                with open(_bin_path(rdb_dir, bnum), "rb") as fs:
                    fs.seek(off)
                    blob = fs.read(psz)
                mod_off = fm.tell()
                fm.write(blob)
                mod.set_entry_loc(k, f"{mod_off:x}@{psz:x}#5a")
        mod_rdb = mod.serialize()
        rdb_path.write_bytes(mod_rdb)
        return game_root, rdb_dir, mod_rdb, _bin_path(rdb_dir, 90).read_bytes()

    def test_legacy_v201_mod_single_write_unlocks_via_prev_bak_and_backfills_meta(self) -> None:
        """v2.0.1 + MOD 单次导入遗留（无 orig.bak/bins.json，prev.bak 即纯净 MOD 索引）：零操作解锁并满血还原。"""
        with tempfile.TemporaryDirectory() as td:
            game_root, rdb_dir, mod_rdb, bin90_bytes = self._make_mod_game(Path(td))
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [210, 40, 40, 255]), px((1024, 1024), [40, 210, 40, 255]), px((1024, 2048), [40, 40, 210, 255]))
            imgs2 = (px((512, 512), [30, 180, 220, 255]), px((1024, 1024), [220, 180, 30, 255]), px((1024, 2048), [180, 30, 220, 255]))

            import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            # 抹掉 orig.bak 与 bins.json，精确复刻 v2.0.1 在 MOD 上导入 1 次后的现场
            (rdb_dir / ORIG_BAK_NAME).unlink()
            (rdb_dir / TOOL_BINS_NAME).unlink()
            self.assertEqual((rdb_dir / PREV_BAK_NAME).read_bytes(), mod_rdb)

            st = get_importer_status(str(game_root))
            self.assertTrue(st["has_backup"])
            self.assertEqual(st["backup_mode"], "full")
            self.assertEqual(st["backup_source"], "prev.bak")
            self.assertTrue(st["is_mod_install"])
            self.assertEqual(st["backup_warning"], "")
            self.assertEqual(st["unrestorable_slots"], [])

            # 继续导入 0001：自动将 prev.bak 晋升为 orig.bak 并补写带 bin_meta 的 bins.json
            import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), mod_rdb)
            manifest = json.loads((rdb_dir / TOOL_BINS_NAME).read_text(encoding="utf-8"))
            self.assertIn("80", manifest.get("bin_meta", {}))

            # 单槽还原 + 一键还原：完全回到 MOD 原字节，bin90 不动，bin80 清理
            restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            ra = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertFalse(ra["partial"])
            self.assertIn("ScreenLayout.rdb.bin80", ra["removed_bins"])
            self.assertEqual((rdb_dir / "ScreenLayout.rdb").read_bytes(), mod_rdb)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)

    def test_legacy_v201_mod_multi_write_seamless_partial_and_prev_rescue(self) -> None:
        """v2.0.1 + MOD 多次导入遗留（无 orig.bak）：零锁死直接可导新图，抢救 prev.bak 末批且不破坏性冻结 bin80。"""
        with tempfile.TemporaryDirectory() as td:
            game_root, rdb_dir, mod_rdb, bin90_bytes = self._make_mod_game(Path(td))
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [200, 50, 50, 255]), px((1024, 1024), [50, 200, 50, 255]), px((1024, 2048), [50, 50, 200, 255]))
            imgs2 = (px((512, 512), [40, 170, 220, 255]), px((1024, 1024), [220, 170, 40, 255]), px((1024, 2048), [170, 40, 220, 255]))
            imgs3 = (px((512, 512), [90, 210, 120, 255]), px((1024, 1024), [120, 90, 210, 255]), px((1024, 2048), [210, 120, 90, 255]))

            import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            # 抹掉 orig.bak 和 bins.json：精确模拟 v2.0.1 + MOD 导入 2 次（prev.bak 含 2004->bin80 与 0001->原版）
            (rdb_dir / ORIG_BAK_NAME).unlink()
            (rdb_dir / TOOL_BINS_NAME).unlink()

            st = get_importer_status(str(game_root))
            self.assertTrue(st["has_backup"])
            self.assertEqual(st["backup_mode"], "partial")
            self.assertEqual(st["unrestorable_slots"], ["2004"])
            self.assertEqual(st["recoverable_slots_count"], 1)
            self.assertTrue(st["is_mod_install"])

            slots = {s["id"]: s for s in list_portrait_slots(str(game_root))}
            self.assertTrue(slots["0001"]["can_restore"])
            self.assertFalse(slots["0001"]["legacy_unrestorable"])
            self.assertFalse(slots["2004"]["can_restore"])
            self.assertTrue(slots["2004"]["legacy_unrestorable"])

            # 零阻断直接导入新槽 0001b：落盘 partial.bak 保住 prev.bak 抢救的 0001，并补写 bin_meta
            import_portrait_set(str(game_root), "0001b", *imgs3, skip_process_check=True)
            self.assertTrue((rdb_dir / PARTIAL_BAK_NAME).is_file())
            self.assertFalse((rdb_dir / ORIG_BAK_NAME).is_file())
            manifest = json.loads((rdb_dir / TOOL_BINS_NAME).read_text(encoding="utf-8"))
            self.assertIn("80", manifest.get("bin_meta", {}))

            # 0001（从 prev.bak 救回）与 0001b（新导）都可正常还原；2004 明确拒绝还原且不损坏索引
            restore_portrait_set(str(game_root), "0001", skip_process_check=True)
            with self.assertRaises(KeyError):
                restore_portrait_set(str(game_root), "2004", skip_process_check=True)

            # 局部模式下恢复全部可还原槽位：0001b 还原回 MOD 原样，保留 2004 与 bin80、bin90 完好
            ra = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertTrue(ra["partial"])
            self.assertEqual(ra["remaining_legacy_slots"], ["2004"])
            self.assertEqual(ra["removed_bins"], [])
            self.assertTrue(_bin_path(rdb_dir, 80).is_file())
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)
            slots_after = {s["id"]: s for s in list_portrait_slots(str(game_root))}
            self.assertFalse(slots_after["0001"]["replaced"])
            self.assertFalse(slots_after["0001b"]["replaced"])
            self.assertTrue(slots_after["2004"]["replaced"])
            self.assertTrue(slots_after["2004"]["legacy_unrestorable"])

    def test_strict_unique_gap_recovery_upgrades_partial_to_full_and_skips_ambiguous(self) -> None:
        """严格唯一空洞找回：全局唯一（count==1）自动满血晋升 orig.bak；多副本冲突（count>=2）绝不瞎猜。"""
        with tempfile.TemporaryDirectory() as td:
            # 1) 唯一场景：2004 在非工具包 bin0 中全局唯一 -> 自动补齐完整 orig.bak 并支持彻底清理 bin80
            game_root, rdb_dir, mod_rdb, bin90_bytes = self._make_mod_game(Path(td) / "uniq")
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [220, 60, 60, 255]), px((1024, 1024), [60, 220, 60, 255]), px((1024, 2048), [60, 60, 220, 255]))
            imgs2 = (px((512, 512), [60, 180, 240, 255]), px((1024, 1024), [240, 180, 60, 255]), px((1024, 2048), [180, 60, 240, 255]))

            import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            (rdb_dir / ORIG_BAK_NAME).unlink()

            captured: list[tuple[int, dict]] = []
            with (
                mock.patch("src.app.importer_routes._effective_game_dir", return_value=str(game_root)),
                mock.patch("src.importer.rdb_writer.is_san14_running", return_value=(False, "")),
            ):
                handle_importer_write(
                    mock.Mock(),
                    "POST",
                    "/api/importer/recover-backup",
                    b"{}",
                    mock.Mock(),
                    lambda _h, code, data: captured.append((code, data)),
                )
            self.assertEqual(captured[0][0], 200)
            res = captured[0][1]
            self.assertTrue(res["ok"])
            self.assertTrue(res["upgraded_to_full"])
            self.assertEqual(res["recovered_slots"], ["2004"])
            self.assertEqual(res["status"]["backup_mode"], "full")
            self.assertTrue((rdb_dir / ORIG_BAK_NAME).is_file())
            self.assertFalse((rdb_dir / PARTIAL_BAK_NAME).is_file())

            ra = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertFalse(ra["partial"])
            self.assertIn("ScreenLayout.rdb.bin80", ra["removed_bins"])
            self.assertEqual((rdb_dir / "ScreenLayout.rdb").read_bytes(), mod_rdb)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)

            # 2) 多副本歧义场景：0001b 同时在 bin0 与 MOD bin90 各有一份 -> 拒绝自动瞎猜 0001b，但正常找回唯一的 2004
            game_root2, rdb_dir2, _mod2, _b90_2 = self._make_mod_game(Path(td) / "ambig")
            import_portrait_set(str(game_root2), "2004", *imgs1, skip_process_check=True)
            import_portrait_set(str(game_root2), "0001b", *imgs2, skip_process_check=True)
            import_portrait_set(str(game_root2), "0001", *imgs1, skip_process_check=True)
            (rdb_dir2 / ORIG_BAK_NAME).unlink()

            rec2 = recover_backup_from_gaps(str(game_root2), skip_process_check=True)
            self.assertTrue(rec2["ok"])
            self.assertFalse(rec2["upgraded_to_full"])
            self.assertEqual(rec2["backup_mode"], "partial")
            self.assertEqual(rec2["recovered_slots"], ["2004"])
            self.assertEqual(rec2["ambiguous_slots"], {"0001b": 2})
            st2 = get_importer_status(str(game_root2))
            self.assertEqual(st2["unrestorable_slots"], ["0001b"])
            self.assertEqual(st2["recoverable_slots_count"], 2)  # 0001(prev.bak) + 2004(gap)

    def test_external_backup_import_and_l3_header_and_stale_bak_promotion(self) -> None:
        """L2 外部原版索引校验与拒写保护 + L3 记录头错位拦截 + L1 orig.stale.bak 无自覆盖晋升。"""
        with tempfile.TemporaryDirectory() as td:
            game_root, rdb_dir, mod_rdb, bin90_bytes = self._make_mod_game(Path(td) / "ext")
            px = lambda c, v: np.full((c[0], c[1], 4), v, dtype=np.uint8)  # noqa: E731
            imgs1 = (px((512, 512), [205, 45, 45, 255]), px((1024, 1024), [45, 205, 45, 255]), px((1024, 2048), [45, 45, 205, 255]))
            imgs2 = (px((512, 512), [45, 195, 225, 255]), px((1024, 1024), [225, 195, 45, 255]), px((1024, 2048), [195, 45, 225, 255]))

            import_portrait_set(str(game_root), "2004", *imgs1, skip_process_check=True)
            import_portrait_set(str(game_root), "0001", *imgs2, skip_process_check=True)
            (rdb_dir / ORIG_BAK_NAME).unlink()
            (rdb_dir / PREV_BAK_NAME).unlink()
            self.assertEqual(get_importer_status(str(game_root))["backup_mode"], "missing")

            # A) 拒绝含 bin80 的外部索引，文件不动
            bad_dirty = Path(td) / "dirty.rdb"
            bad_dirty.write_bytes((rdb_dir / "ScreenLayout.rdb").read_bytes())
            with self.assertRaises(ValueError) as ctx1:
                import_external_pristine_backup(str(game_root), str(bad_dirty), skip_process_check=True)
            self.assertIn("替换记录", str(ctx1.exception))
            self.assertFalse((rdb_dir / ORIG_BAK_NAME).exists())

            # B) 拒绝非工具条目不一致的外部索引（报告差异条数），文件不动
            bad_mismatch = Path(td) / "mismatch.rdb"
            mm = RdbIndex.load(bad_dirty)
            # 先把 2004/0001 还原成 MOD 指针，再故意改坏非工具条目 0001b
            mod_idx = RdbIndex.load(Path(td) / "ext" / "0002" / "ScreenLayout.rdb")
            mod_orig_file = Path(td) / "mod_orig" / "0002" / "ScreenLayout.rdb"
            mod_orig_file.parent.mkdir(parents=True, exist_ok=True)
            mod_orig_file.write_bytes(mod_rdb)
            mm_idx = RdbIndex.load(mod_orig_file)
            k_1b, _, _ = face_id_to_ktids("0001b")
            mm_idx.set_entry_loc(k_1b, "dead@beef")
            bad_mismatch.write_bytes(mm_idx.serialize())
            with self.assertRaises(ValueError) as ctx2:
                import_external_pristine_backup(str(game_root), str(bad_mismatch), skip_process_check=True)
            self.assertIn("1 条非工具条目", str(ctx2.exception))
            self.assertFalse((rdb_dir / ORIG_BAK_NAME).exists())

            # C) 通过 HTTP /api/importer/import-backup 传入文件夹路径，校验通过并晋升完整 orig.bak
            captured: list[tuple[int, dict]] = []
            with (
                mock.patch("src.app.importer_routes._effective_game_dir", return_value=str(game_root)),
                mock.patch("src.importer.rdb_writer.is_san14_running", return_value=(False, "")),
            ):
                handle_importer_write(
                    mock.Mock(),
                    "POST",
                    "/api/importer/import-backup",
                    json.dumps({"path": str(mod_orig_file.parent.parent)}).encode("utf-8"),
                    mock.Mock(),
                    lambda _h, code, data: captured.append((code, data)),
                )
            self.assertEqual(captured[0][0], 200)
            self.assertEqual(captured[0][1]["status"]["backup_mode"], "full")
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), mod_rdb)

            # D) L1 orig.stale.bak 晋升测试（原 orig.bak 被破坏，但 orig.stale.bak 是合法原版 -> 不得自覆盖）
            (rdb_dir / STALE_BAK_NAME).write_bytes(mod_rdb)
            (rdb_dir / ORIG_BAK_NAME).write_bytes(bad_mismatch.read_bytes())
            st_stale = get_importer_status(str(game_root))
            self.assertTrue(st_stale["has_backup"])
            self.assertEqual(st_stale["backup_source"], "orig.stale.bak")
            restore_portrait_set(str(game_root), "2004", skip_process_check=True)
            self.assertEqual((rdb_dir / ORIG_BAK_NAME).read_bytes(), mod_rdb)

            # E) L3 记录头核对：篡改 bin0 中 0001 指向的 IDRK 头 KTID -> 必须拒绝该备份
            k_0001, _, _ = face_id_to_ktids("0001")
            b0, off0, _sz0 = parse_loc_str(RdbIndex.load(rdb_dir / ORIG_BAK_NAME).tex_by_ktid[k_0001]["loc"])
            bin0_path = _bin_path(rdb_dir, b0)
            orig_bin0 = bytearray(bin0_path.read_bytes())
            tampered_bin0 = bytearray(orig_bin0)
            struct.pack_into("<I", tampered_bin0, off0 + 36, 0xDEADBEEF)
            bin0_path.write_bytes(bytes(tampered_bin0))
            # 清理缓存后状态必须拒认
            st_bad_hdr = get_importer_status(str(game_root))
            self.assertFalse(st_bad_hdr["has_backup"])
            self.assertEqual(st_bad_hdr["backup_mode"], "stale")
            self.assertTrue(st_bad_hdr["is_mod_install"])
            self.assertIn("切勿在 Steam 验证完整性", st_bad_hdr["backup_warning"])

            # 恢复 bin0 后一键还原回到 MOD 原字节
            bin0_path.write_bytes(bytes(orig_bin0))
            ra = restore_all_portraits(str(game_root), skip_process_check=True)
            self.assertEqual((rdb_dir / "ScreenLayout.rdb").read_bytes(), mod_rdb)
            self.assertEqual(_bin_path(rdb_dir, 90).read_bytes(), bin90_bytes)
            self.assertIn("ScreenLayout.rdb.bin80", ra["removed_bins"])
            del mod_idx, mm


if __name__ == "__main__":
    unittest.main()
