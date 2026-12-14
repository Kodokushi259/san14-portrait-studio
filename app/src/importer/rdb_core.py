# -*- coding: utf-8 -*-
"""《三国志14》ScreenLayout.rdb 底层格式、KTID 映射、IDRK 记录读写与缓存层。"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import threading
import zlib
from pathlib import Path
from typing import Any

RDB_MAGIC = b"_DRK0000"
IDRK_MAGIC = b"IDRK0000"
TYPE_G1T = 0xAFBEC60C
FLAG_ZLIB = 0x00100000
# 新增量包只在 bin80..bin99 里挑空闲编号；MOD（如曲海金戈）可能自带 bin90+，归属一律以 TOOL_BINS_NAME 清单为准
TOOL_BIN_MIN = 80
TOOL_BIN_MAX = 99
MAX_BIN_BYTES = 1800 * 1024 * 1024  # 单 bin 文件超过 1.8GB 自动滚动到下一个编号
ZLIB_CHUNK_SIZE = 16384  # 16KB，与原版及游戏引擎完全一致

ORIG_BAK_NAME = "ScreenLayout.rdb.san14v2.orig.bak"
PREV_BAK_NAME = "ScreenLayout.rdb.san14v2.prev.bak"
STALE_BAK_NAME = "ScreenLayout.rdb.san14v2.orig.stale.bak"
PARTIAL_BAK_NAME = "ScreenLayout.rdb.san14v2.partial.bak"
TOOL_BINS_NAME = "ScreenLayout.rdb.san14v2.bins.json"
SLOT_HISTORY_NAME = "ScreenLayout.rdb.san14v2.history.json"
BIN_HEAD_HASH_BYTES = 4096

# 已在《三国志14》实机 ScreenLayout.rdb 100% 校验的闭式 KTID 锚点（匹配全部 1470 常规 + 19 b 差分）
_MOD32 = 1 << 32
_STD_ANCHOR = ("0003", 0x82402CD7, 0xFEEFCEA0, 0x59256272)
_B_ANCHOR = ("0001", 0x199E6C1B, 0xCD8A8AE4, 0xC1202AAE)
_P_CTR, _P_UNI, _P_A = 45, 51, 44
_POW31 = {e: pow(31, e, _MOD32) for e in range(40, 54)}

_RDB_LOCK = threading.RLock()
_INDEX_CACHE: dict[str, tuple[tuple[int, int], "RdbIndex"]] = {}
_BAK_OK_CACHE: dict[str, tuple[tuple[Any, ...], Any]] = {}


def _calc_ktid(base_ktid: int, base_digits: str, target_digits: str, p_ones: int) -> int:
    h = base_ktid
    for i, (bd, td) in enumerate(zip(base_digits, target_digits)):
        if bd != td:
            h = (h + (ord(td) - ord(bd)) * _POW31[p_ones - (3 - i)]) & 0xFFFFFFFF
    return h


def face_id_to_ktids(face_id: str) -> tuple[int, int, int]:
    """将立绘编号（如 '2004'、'0036'、'0001b'）映射为 (512_ctr, 1024_unique, 2048_a) 三个 KTID。"""
    s = face_id.strip().lower()
    if s.startswith("face_"):
        s = s[5:]
    m = re.fullmatch(r"(\d{1,4})(b?)", s)
    if not m:
        raise ValueError(f"非法的立绘编号: {face_id}")
    digits = f"{int(m.group(1)):04d}"
    is_b = bool(m.group(2))
    base_d, kc0, ku0, ka0 = _B_ANCHOR if is_b else _STD_ANCHOR
    return (
        _calc_ktid(kc0, base_d, digits, _P_CTR),
        _calc_ktid(ku0, base_d, digits, _P_UNI),
        _calc_ktid(ka0, base_d, digits, _P_A),
    )


def parse_loc_str(loc: str) -> tuple[int, int, int]:
    """解析 RDB 外部指针串 '{off_hex}@{size_hex}[#{bin_hex}]' -> (bin_num, offset, packed_size)。"""
    if not loc or "@" not in loc:
        return (-1, 0, 0)
    off_s, rest = loc.split("@", 1)
    if "#" in rest:
        size_s, bin_s = rest.split("#", 1)
        bnum = int(bin_s, 16)
    else:
        size_s = rest
        bnum = 0
    return (bnum, int(off_s, 16), int(size_s, 16))


def format_loc_str(bin_num: int, offset: int, packed_size: int) -> str:
    """将 (bin_num, offset, packed_size) 格式化为 RDB 外部指针串。"""
    if bin_num == 0:
        return f"{offset:x}@{packed_size:x}"
    return f"{offset:x}@{packed_size:x}#{bin_num:x}"


def _bin_path(rdb_dir: Path, bin_num: int) -> Path:
    return rdb_dir / ("ScreenLayout.rdb.bin" if bin_num == 0 else f"ScreenLayout.rdb.bin{bin_num}")


def _file_sig(p: Path) -> tuple[int, int] | None:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _bin_head_fingerprint(bp: Path, max_bytes: int = BIN_HEAD_HASH_BYTES) -> tuple[str, int] | None:
    """计算增量包前 max_bytes 字节的 SHA-1 指纹（后续 ab 追加不会改变前 4KB）。"""
    try:
        with open(bp, "rb") as f:
            head = f.read(max_bytes)
    except OSError:
        return None
    if not head:
        return None
    return hashlib.sha1(head).hexdigest(), len(head)


def _load_tool_bins_manifest(rdb_dir: Path) -> tuple[bool, set[int], dict[str, dict[str, Any]]]:
    """读取 bins.json 清单（向后兼容旧 {"tool_bins": [80]} 结构），返回 (是否存在且有效, tool_bins, bin_meta)。"""
    manifest = rdb_dir / TOOL_BINS_NAME
    if not manifest.is_file():
        return False, set(), {}
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return False, set(), {}
        raw = doc.get("tool_bins", [])
        if not isinstance(raw, list):
            return False, set(), {}
        bins = {b for b in raw if isinstance(b, int) and not isinstance(b, bool) and TOOL_BIN_MIN <= b <= TOOL_BIN_MAX}
        raw_meta = doc.get("bin_meta")
        meta: dict[str, dict[str, Any]] = {}
        if isinstance(raw_meta, dict):
            for k, v in raw_meta.items():
                if isinstance(v, dict) and isinstance(v.get("head_sha1"), str) and isinstance(v.get("head_len"), int):
                    if v["head_sha1"] and v["head_len"] > 0:
                        meta[str(k)] = {"head_sha1": v["head_sha1"], "head_len": int(v["head_len"])}
        return True, bins, meta
    except (OSError, ValueError, AttributeError, TypeError):
        return False, set(), {}


def _is_standard_triplet_sizes(ctr_size: int, uni_size: int, a_size: int) -> bool:
    """过滤非标准三件套纹理结构（如 0007b 为 1024+1024+1024x3，而非 512+1024+2048）。"""
    ctr_ok = (262_144 < ctr_size < 270_000) or (1_310_720 < ctr_size < 1_320_000)
    uni_ok = 1_048_576 < uni_size < 1_060_000
    a_ok = 2_097_152 < a_size < 2_110_000
    return ctr_ok and uni_ok and a_ok


class RdbIndex:
    """ScreenLayout.rdb 索引解析与无损重序列化容器。"""

    def __init__(self, header_bytes: bytes, entries: list[dict[str, Any]]) -> None:
        self.header_bytes = header_bytes
        self.entries = entries
        self.tex_by_ktid: dict[int, dict[str, Any]] = {
            e["file_ktid"]: e for e in entries if e["type_ktid"] == TYPE_G1T
        }

    def clone(self) -> "RdbIndex":
        """深拷贝条目列表，避免就地改写污染 _INDEX_CACHE 中的只读缓存。"""
        return RdbIndex(self.header_bytes, [dict(e) for e in self.entries])

    @classmethod
    def load(cls, rdb_path: Path) -> "RdbIndex":
        data = rdb_path.read_bytes()
        if len(data) < 32 or data[:8] != RDB_MAGIC:
            raise ValueError(f"不是有效的 ScreenLayout.rdb 文件: {rdb_path}")
        hdr_size = struct.unpack_from("<I", data, 8)[0]
        header_bytes = data[:hdr_size]
        entries: list[dict[str, Any]] = []
        pos = hdr_size
        n = len(data)
        while pos + 48 <= n and data[pos : pos + 8] == IDRK_MAGIC:
            es, ss, fs = struct.unpack_from("<QQQ", data, pos + 8)
            et, fktid, tktid, fl = struct.unpack_from("<IIII", data, pos + 32)
            raw = data[pos : pos + es]
            prefix = raw[: es - ss]
            loc_bytes = raw[es - ss : es]
            loc = loc_bytes.rstrip(b"\x00").decode("ascii", errors="replace") if ss > 0 else ""
            entries.append({
                "entry_size": es,
                "string_size": ss,
                "file_size": fs,
                "entry_type": et,
                "file_ktid": fktid,
                "type_ktid": tktid,
                "flags": fl,
                "prefix": prefix,
                "loc_bytes": loc_bytes,
                "loc": loc,
            })
            pos += es
            rem = pos & 3
            if rem:
                pos += 4 - rem
        return cls(header_bytes, entries)

    def uses_bins(self, bins: set[int] | frozenset[int]) -> bool:
        return bool(bins) and any(parse_loc_str(e["loc"])[0] in bins for e in self.tex_by_ktid.values())

    def referenced_bins(self) -> set[int]:
        return {parse_loc_str(e["loc"])[0] for e in self.entries}

    def set_entry_loc(self, file_ktid: int, new_loc: str, new_file_size: int | None = None) -> None:
        e = self.tex_by_ktid.get(file_ktid)
        if e is None:
            raise KeyError(f"ScreenLayout.rdb 中未找到纹理 KTID: {file_ktid:#010x}")
        loc_bytes = new_loc.encode("ascii") + b"\x00"
        e["loc"] = new_loc
        e["loc_bytes"] = loc_bytes
        e["string_size"] = len(loc_bytes)
        e["entry_size"] = len(e["prefix"]) + len(loc_bytes)
        if new_file_size is not None:
            e["file_size"] = new_file_size

    def serialize(self) -> bytes:
        out = bytearray(self.header_bytes)
        for e in self.entries:
            es = len(e["prefix"]) + len(e["loc_bytes"])
            ss = len(e["loc_bytes"])
            fs = e["file_size"]
            # 重写 48 字节头部中的 es/ss/fs，保持 prefix[48:] 原样
            hdr = struct.pack(
                "<8sQQQIIII",
                IDRK_MAGIC,
                es,
                ss,
                fs,
                e["entry_type"],
                e["file_ktid"],
                e["type_ktid"],
                e["flags"],
            )
            out.extend(hdr)
            out.extend(e["prefix"][48:])
            out.extend(e["loc_bytes"])
            rem = len(out) & 3
            if rem:
                out.extend(b"\x00" * (4 - rem))
        return bytes(out)


def _load_cached_index(rdb_path: Path) -> RdbIndex:
    """按 (mtime_ns, size) 缓存只读 RdbIndex，并发拉取大量缩略图时免重复解析 1.5MB 索引。"""
    st = rdb_path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(rdb_path).lower()
    cached = _INDEX_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    idx = RdbIndex.load(rdb_path)
    _INDEX_CACHE[key] = (sig, idx)
    return idx


def _read_idrk_record(rdb_dir: Path, loc: str) -> tuple[bytes, bytes]:
    """从 .rdb.bin* 读取一条 IDRK0000 记录，返回 (header_and_params_prefix, decompressed_g1t)。"""
    bnum, off, psize = parse_loc_str(loc)
    bp = _bin_path(rdb_dir, bnum)
    if not bp.is_file():
        raise FileNotFoundError(f"缺少游戏数据包: {bp.name}")
    with open(bp, "rb") as f:
        f.seek(off)
        blob = f.read(psize)
    if len(blob) < 48 or blob[:8] != IDRK_MAGIC:
        raise ValueError(f"{bp.name}@{off:#x} 不是合法的 IDRK0000 记录")
    es, ss, fs = struct.unpack_from("<QQQ", blob, 8)
    fl = struct.unpack_from("<I", blob, 44)[0]
    hdr_end = es - ss
    hdr_prefix = blob[:hdr_end]
    payload = blob[hdr_end:es]
    if fl & FLAG_ZLIB:
        out = bytearray()
        p = 0
        plen = len(payload)
        while p + 4 <= plen and len(out) < fs:
            clen = struct.unpack_from("<I", payload, p)[0]
            p += 4
            if clen == 0 or p + clen > plen:
                break
            chunk = payload[p : p + clen]
            p += clen
            if chunk[:2] in (b"\x78\x9c", b"\x78\xda", b"\x78\x01", b"\x78\x5e"):
                out.extend(zlib.decompress(chunk))
            else:
                out.extend(chunk)
        return hdr_prefix, bytes(out)
    return hdr_prefix, payload


def _pack_idrk_record(orig_hdr_prefix: bytes, g1t_bytes: bytes, file_ktid: int, entry_type: int) -> bytes:
    """将新 G1T 数据按 16KB 分块 zlib 压缩，封装为与原版字节级一致的 IDRK0000 外部记录。"""
    comp = bytearray()
    total = len(g1t_bytes)
    for s in range(0, total, ZLIB_CHUNK_SIZE):
        chunk = zlib.compress(g1t_bytes[s : s + ZLIB_CHUNK_SIZE], level=6)
        comp.extend(struct.pack("<I", len(chunk)))
        comp.extend(chunk)
    # 原版与旧工具的分块流均以 4 字节 0 长度块结尾（计入 ss/es）；游戏引擎靠它停止读块，缺失会越界读到下一条记录导致卡死
    comp.extend(b"\x00\x00\x00\x00")

    params_tail = orig_hdr_prefix[48:]  # 原封不动沿用原条目 40 字节参数块（含 field48）
    ss = len(comp)
    es = 48 + len(params_tail) + ss
    hdr = struct.pack(
        "<8sQQQIIII",
        IDRK_MAGIC,
        es,
        ss,
        total,
        entry_type,
        file_ktid,
        TYPE_G1T,
        FLAG_ZLIB,
    )
    return hdr + params_tail + bytes(comp)


def iter_standard_portrait_triplets(index: RdbIndex) -> list[tuple[str, int, bool, int, int, int]]:
    """枚举 RdbIndex 中全部标准三件套立绘槽位 -> [(face_id, num, is_b, k_ctr, k_uni, k_a)]（有序）。"""
    tex_map = index.tex_by_ktid
    out: list[tuple[str, int, bool, int, int, int]] = []

    def _collect(anchor: tuple[str, int, int, int], is_b: bool) -> None:
        base_d, kc0, ku0, ka0 = anchor
        for n in range(10000):
            digits = f"{n:04d}"
            kc = _calc_ktid(kc0, base_d, digits, _P_CTR)
            ec = tex_map.get(kc)
            if ec is None:
                continue
            ku = _calc_ktid(ku0, base_d, digits, _P_UNI)
            ka = _calc_ktid(ka0, base_d, digits, _P_A)
            eu = tex_map.get(ku)
            ea = tex_map.get(ka)
            if eu is None or ea is None:
                continue
            if not _is_standard_triplet_sizes(ec["file_size"], eu["file_size"], ea["file_size"]):
                continue
            fid = f"{digits}b" if is_b else digits
            out.append((fid, n, is_b, kc, ku, ka))

    _collect(_STD_ANCHOR, False)
    _collect(_B_ANCHOR, True)
    out.sort(key=lambda t: (t[1], 1 if t[2] else 0))
    return out
