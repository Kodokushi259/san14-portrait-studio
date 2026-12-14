# -*- coding: utf-8 -*-
"""San14 32-bit BI_RGB bottom-up BGRA BMP 读写与字节契约校验。"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

BMP_OFFBITS = 54
BMP_XPELS = 2834
BMP_YPELS = 2834

EXPECTED_SIZES: dict[tuple[int, int], int] = {
    (512, 512): 1_048_632,
    (1024, 1024): 4_194_360,
    (2048, 1024): 8_388_664,
}


def encode_bmp32(rgba: np.ndarray) -> bytes:
    """将 RGBA uint8 图像编码为 San14 规范 32-bit BI_RGB bottom-up BMP 字节流。"""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"期望 RGBA 图像，实际形状: {rgba.shape}")
    h, w = rgba.shape[:2]
    bgra = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]][::-1])
    pixel_bytes = bgra.tobytes()
    img_size = w * h * 4
    bf_size = BMP_OFFBITS + img_size + 2
    header = struct.pack("<2sIHHI", b"BM", bf_size, 0, 0, BMP_OFFBITS)
    header += struct.pack(
        "<IiiHHIIiiII",
        40,
        w,
        h,
        1,
        32,
        0,
        img_size + 2,
        BMP_XPELS,
        BMP_YPELS,
        0,
        0,
    )
    if len(header) != BMP_OFFBITS:
        raise RuntimeError(f"BMP 头长度异常: {len(header)}")
    return header + pixel_bytes + b"\x00\x00"


def save_bmp32(path: str | Path, rgba: np.ndarray) -> int:
    """写出 32-bit BMP 并校验标准画布的精确字节数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = encode_bmp32(rgba)
    h, w = rgba.shape[:2]
    expected = EXPECTED_SIZES.get((w, h))
    if expected is not None and len(data) != expected:
        raise RuntimeError(f"BMP 字节数 {len(data)} != 期望 {expected} ({w}x{h})")
    # 先写同目录临时文件再原子替换，强退/断电时不会留下半截 BMP
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return len(data)


def _extract_bitfield_channel(pixels_u32: np.ndarray, mask: int) -> np.ndarray:
    """按 32-bit BI_BITFIELDS 位掩码提取单个 8-bit 通道；mask==0 时视为无 Alpha（全 255）。"""
    if mask == 0:
        return np.full(pixels_u32.shape, 255, dtype=np.uint8)
    shift = (mask & -mask).bit_length() - 1
    max_val = mask >> shift
    if max_val <= 0 or (max_val & (max_val + 1)) != 0:
        raise ValueError(f"非法的 BI_BITFIELDS 通道掩码: {mask:#010x}")
    raw = (pixels_u32 & np.uint32(mask)) >> np.uint32(shift)
    if max_val == 255:
        return raw.astype(np.uint8)
    return np.rint(raw.astype(np.float32) * (255.0 / max_val)).astype(np.uint8)


def _read_bitfields_masks(data: bytes, dib_size: int, pixoff: int) -> tuple[int, int, int, int]:
    """解析 32-bit BI_BITFIELDS 的 (R, G, B, A) 位掩码，兼容 V1/V3/V4/V5 常见 32-bit 导出格式。"""
    if dib_size >= 56:
        if len(data) < 70:
            raise ValueError("BI_BITFIELDS BMP 头长度不足，缺少 RGBA 掩码")
        r_mask, g_mask, b_mask, a_mask = struct.unpack_from("<4I", data, 54)
    elif dib_size == 40 and pixoff >= 70 and len(data) >= 70:
        r_mask, g_mask, b_mask, a_mask = struct.unpack_from("<4I", data, 54)
        if a_mask & (r_mask | g_mask | b_mask):
            a_mask = 0
    else:
        if len(data) < 66:
            raise ValueError("BI_BITFIELDS BMP 头长度不足，缺少 RGB 掩码")
        r_mask, g_mask, b_mask = struct.unpack_from("<3I", data, 54)
        a_mask = 0

    if not (r_mask and g_mask and b_mask):
        raise ValueError(f"BI_BITFIELDS 缺少有效 RGB 掩码: R={r_mask:#x} G={g_mask:#x} B={b_mask:#x}")
    if (r_mask & g_mask) or (r_mask & b_mask) or (g_mask & b_mask):
        raise ValueError(f"BI_BITFIELDS RGB 掩码重叠: R={r_mask:#x} G={g_mask:#x} B={b_mask:#x}")
    if a_mask and (a_mask & (r_mask | g_mask | b_mask)):
        raise ValueError(f"BI_BITFIELDS Alpha 掩码与 RGB 重叠: A={a_mask:#x}")
    return r_mask, g_mask, b_mask, a_mask


def read_bmp32(path: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    """读取 32-bit BI_RGB / BI_BITFIELDS BMP 为 top-down RGBA 数组并返回头信息。"""
    data = Path(path).read_bytes()
    if len(data) < BMP_OFFBITS or data[:2] != b"BM":
        raise ValueError(f"无效 BMP 文件: {path}")
    pixoff = struct.unpack_from("<I", data, 10)[0]
    dib_size = struct.unpack_from("<I", data, 14)[0]
    w, h = struct.unpack_from("<ii", data, 18)
    bpp = struct.unpack_from("<H", data, 28)[0]
    comp = struct.unpack_from("<I", data, 30)[0]
    if bpp != 32 or comp not in (0, 3):
        raise ValueError(f"仅支持 32bit BI_RGB / BI_BITFIELDS BMP (bpp={bpp}, comp={comp})")
    abs_h = abs(h)
    if w <= 0 or abs_h <= 0:
        raise ValueError(f"无效 BMP 尺寸: {w}x{h}")
    need = pixoff + w * abs_h * 4
    if len(data) < need:
        raise ValueError(f"BMP 数据不完整: {len(data)} < {need}")

    if comp == 0:
        arr = np.frombuffer(data, dtype=np.uint8, count=w * abs_h * 4, offset=pixoff).reshape(abs_h, w, 4)
        if h > 0:
            arr = arr[::-1]
        rgba = np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]])
    else:
        r_mask, g_mask, b_mask, a_mask = _read_bitfields_masks(data, dib_size, pixoff)
        pixels_u32 = np.frombuffer(data, dtype="<u4", count=w * abs_h, offset=pixoff).reshape(abs_h, w)
        if h > 0:
            pixels_u32 = pixels_u32[::-1]
        rgba = np.empty((abs_h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = _extract_bitfield_channel(pixels_u32, r_mask)
        rgba[:, :, 1] = _extract_bitfield_channel(pixels_u32, g_mask)
        rgba[:, :, 2] = _extract_bitfield_channel(pixels_u32, b_mask)
        rgba[:, :, 3] = _extract_bitfield_channel(pixels_u32, a_mask)

    meta = {"width": w, "height": abs_h, "bpp": bpp, "compression": comp, "offbits": pixoff, "filesize": len(data)}
    return rgba, meta
