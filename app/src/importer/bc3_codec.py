# -*- coding: utf-8 -*-
"""纯 NumPy 向量化 DXT5 (BC3) 编解码与 Koei Tecmo GT1G0600 (G1T) 纹理容器读写。"""
from __future__ import annotations

import struct
from typing import Any

import numpy as np

G1T_MAGIC = b"GT1G0600"
G1T_FMT_BC3 = 0x5B


def _rgb888_to_rgb565(rgb: np.ndarray) -> np.ndarray:
    """将 (..., 3) float/uint8 RGB 四舍五入量化为 uint16 RGB565。"""
    r = np.clip(np.rint(rgb[..., 0] * (31.0 / 255.0)), 0, 31).astype(np.uint16)
    g = np.clip(np.rint(rgb[..., 1] * (63.0 / 255.0)), 0, 63).astype(np.uint16)
    b = np.clip(np.rint(rgb[..., 2] * (31.0 / 255.0)), 0, 31).astype(np.uint16)
    return (r << 11) | (g << 5) | b


def _rgb565_to_rgb888(c565: np.ndarray) -> np.ndarray:
    """将 (...) uint16 RGB565 展开为 (..., 3) int32 RGB888。"""
    r5 = ((c565 >> 11) & 0x1F).astype(np.int32)
    g6 = ((c565 >> 5) & 0x3F).astype(np.int32)
    b5 = (c565 & 0x1F).astype(np.int32)
    r = (r5 << 3) | (r5 >> 2)
    g = (g6 << 2) | (g6 >> 4)
    b = (b5 << 3) | (b5 >> 2)
    return np.stack([r, g, b], axis=-1)


def _match_color_indices(rgb: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """为每个块计算最优 2-bit DXT1 四色调色板索引及块总平方误差。"""
    p0 = _rgb565_to_rgb888(c0)
    p1 = _rgb565_to_rgb888(c1)
    p2 = (2 * p0 + p1) // 3
    p3 = (p0 + 2 * p1) // 3
    pal = np.stack([p0, p1, p2, p3], axis=1)  # (N, 4, 3)

    # 广播计算 (N, 16, 4) 距离：拆开逐项累加以控峰值内存
    pix = rgb.astype(np.int32)  # (N, 16, 3)
    best_err = np.full((pix.shape[0], 16), 1 << 30, dtype=np.int32)
    best_idx = np.zeros((pix.shape[0], 16), dtype=np.uint8)
    for k in range(4):
        d = pix - pal[:, k : k + 1, :]
        err = d[:, :, 0] * d[:, :, 0] + d[:, :, 1] * d[:, :, 1] + d[:, :, 2] * d[:, :, 2]
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_idx = np.where(better, np.uint8(k), best_idx)
    return best_idx, best_err.sum(axis=1, dtype=np.int64)


def _encode_alpha_blocks(alpha: np.ndarray) -> np.ndarray:
    """编码 (N, 16) uint8 Alpha 为 (N, 8) uint8 BC3 Alpha 块（自动择优 8 级 / 6 级+0/255 模式）。"""
    n = alpha.shape[0]
    a = alpha.astype(np.int32)
    a_max = a.max(axis=1)
    a_min = a.min(axis=1)

    # 1) 标准 8 级模式（a0 > a1）
    best_err8 = np.full((n, 16), 1 << 20, dtype=np.int32)
    best_idx8 = np.zeros((n, 16), dtype=np.uint8)
    pal8 = [
        a_max,
        a_min,
        (6 * a_max + 1 * a_min) // 7,
        (5 * a_max + 2 * a_min) // 7,
        (4 * a_max + 3 * a_min) // 7,
        (3 * a_max + 4 * a_min) // 7,
        (2 * a_max + 5 * a_min) // 7,
        (1 * a_max + 6 * a_min) // 7,
    ]
    for k, pv in enumerate(pal8):
        diff = a - pv[:, None]
        err = diff * diff
        better = err < best_err8
        best_err8 = np.where(better, err, best_err8)
        best_idx8 = np.where(better, np.uint8(k), best_idx8)
    tot_err8 = best_err8.sum(axis=1)

    out_a0 = a_max.astype(np.uint8)
    out_a1 = a_min.astype(np.uint8)
    out_idx = best_idx8
    solid = a_max == a_min
    out_idx[solid] = 0

    # 2) 6 级 + 精确 0/255 模式（a0 <= a1）：仅对同时含极值(0或255)与中间值的边缘块评测
    interior = (a > 0) & (a < 255)
    has_int = interior.any(axis=1)
    has_ext = ((a == 0) | (a == 255)).any(axis=1)
    cand_mask = has_int & has_ext
    if cand_mask.any():
        ac = a[cand_mask]
        ic = interior[cand_mask]
        b0 = np.where(ic, ac, 255).min(axis=1)
        b1 = np.where(ic, ac, 0).max(axis=1)
        m = ac.shape[0]
        best_err6 = np.full((m, 16), 1 << 20, dtype=np.int32)
        best_idx6 = np.zeros((m, 16), dtype=np.uint8)
        pal6 = [
            b0,
            b1,
            (4 * b0 + 1 * b1) // 5,
            (3 * b0 + 2 * b1) // 5,
            (2 * b0 + 3 * b1) // 5,
            (1 * b0 + 4 * b1) // 5,
            np.zeros(m, dtype=np.int32),
            np.full(m, 255, dtype=np.int32),
        ]
        for k, pv in enumerate(pal6):
            diff = ac - pv[:, None]
            err = diff * diff
            better = err < best_err6
            best_err6 = np.where(better, err, best_err6)
            best_idx6 = np.where(better, np.uint8(k), best_idx6)
        tot_err6 = best_err6.sum(axis=1)
        cand_indices = np.flatnonzero(cand_mask)
        win = tot_err6 < tot_err8[cand_indices]
        if win.any():
            win_global = cand_indices[win]
            out_a0[win_global] = b0[win].astype(np.uint8)
            out_a1[win_global] = b1[win].astype(np.uint8)
            out_idx[win_global] = best_idx6[win]

    # 打包 16 个 3-bit 索引到 6 字节 little-endian
    idx64 = out_idx.astype(np.uint64)
    packed = np.zeros(n, dtype=np.uint64)
    for i in range(16):
        packed |= idx64[:, i] << np.uint64(3 * i)

    out = np.empty((n, 8), dtype=np.uint8)
    out[:, 0] = out_a0
    out[:, 1] = out_a1
    for b in range(6):
        out[:, 2 + b] = ((packed >> np.uint64(8 * b)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def _encode_color_blocks(rgb: np.ndarray) -> np.ndarray:
    """编码 (N, 16, 3) uint8 RGB 为 (N, 8) uint8 DXT1 四色块（含协方差选轴 + 最小二乘端点精修）。"""
    n = rgb.shape[0]
    pix = rgb.astype(np.float32)
    c_min = pix.min(axis=1)
    c_max = pix.max(axis=1)

    # 1/16 内缩包围盒 + 协方差判定 R/B 与 G 轴方向（防对角线反相产生绿/紫偏色）
    inset = (c_max - c_min) * (1.0 / 16.0)
    lo = np.clip(c_min + inset, 0.0, 255.0)
    hi = np.clip(c_max - inset, 0.0, 255.0)

    centered = pix - pix.mean(axis=1, keepdims=True)
    cov_rg = (centered[:, :, 0] * centered[:, :, 1]).sum(axis=1)
    cov_bg = (centered[:, :, 2] * centered[:, :, 1]).sum(axis=1)
    end0 = hi.copy()
    end1 = lo.copy()
    flip_r = cov_rg < 0
    flip_b = cov_bg < 0
    end0[flip_r, 0], end1[flip_r, 0] = lo[flip_r, 0], hi[flip_r, 0]
    end0[flip_b, 2], end1[flip_b, 2] = lo[flip_b, 2], hi[flip_b, 2]

    c0 = _rgb888_to_rgb565(end0)
    c1 = _rgb888_to_rgb565(end1)
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)

    idx, err = _match_color_indices(rgb, c0, c1)

    # 一步向量化最小二乘端点精修（类似 stb_dxt RefineBlock）
    w_lut = np.array([0.0, 3.0, 1.0, 2.0], dtype=np.float32)
    w = w_lut[idx]  # (N, 16), 范围 0..3
    v = 3.0 - w
    aa = (v * v).sum(axis=1)
    bb = (w * w).sum(axis=1)
    ab = (v * w).sum(axis=1)
    det = aa * bb - ab * ab
    valid = (det > 1e-3) & (c0 != c1)
    if valid.any():
        rhs0 = (v[valid, :, None] * pix[valid]).sum(axis=1)  # (M, 3)
        rhs1 = (w[valid, :, None] * pix[valid]).sum(axis=1)  # (M, 3)
        inv_det = (3.0 / det[valid])[:, None]
        new0 = np.clip((bb[valid, None] * rhs0 - ab[valid, None] * rhs1) * inv_det, 0.0, 255.0)
        new1 = np.clip((-ab[valid, None] * rhs0 + aa[valid, None] * rhs1) * inv_det, 0.0, 255.0)
        nc0 = _rgb888_to_rgb565(new0)
        nc1 = _rgb888_to_rgb565(new1)
        nswap = nc0 < nc1
        nc0, nc1 = np.where(nswap, nc1, nc0), np.where(nswap, nc0, nc1)
        nidx, nerr = _match_color_indices(rgb[valid], nc0, nc1)
        v_indices = np.flatnonzero(valid)
        better = nerr < err[v_indices]
        if better.any():
            bi = v_indices[better]
            c0[bi] = nc0[better]
            c1[bi] = nc1[better]
            idx[bi] = nidx[better]

    idx[c0 == c1] = 0

    # 打包 16 个 2-bit 索引到 4 字节 little-endian
    idx32 = idx.astype(np.uint32)
    packed = np.zeros(n, dtype=np.uint32)
    for i in range(16):
        packed |= idx32[:, i] << np.uint32(2 * i)

    out = np.empty((n, 8), dtype=np.uint8)
    out[:, 0] = (c0 & 0xFF).astype(np.uint8)
    out[:, 1] = ((c0 >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = (c1 & 0xFF).astype(np.uint8)
    out[:, 3] = ((c1 >> 8) & 0xFF).astype(np.uint8)
    out[:, 4] = (packed & 0xFF).astype(np.uint8)
    out[:, 5] = ((packed >> 8) & 0xFF).astype(np.uint8)
    out[:, 6] = ((packed >> 16) & 0xFF).astype(np.uint8)
    out[:, 7] = ((packed >> 24) & 0xFF).astype(np.uint8)
    return out


def encode_bc3(rgba: np.ndarray) -> bytes:
    """将 (H, W, 4) uint8 RGBA 图像压缩为原始 BC3 / DXT5 字节流。"""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"BC3 编码需要 (H, W, 4) RGBA 数组，实际: {arr.shape}")
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0 or (h % 4) != 0 or (w % 4) != 0:
        raise ValueError(f"BC3 编码要求宽高均为 4 的倍数，实际: {w}x{h}")

    bh, bw = h // 4, w // 4
    blocks = arr.reshape(bh, 4, bw, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * bw, 16, 4)
    out = np.empty((bh * bw, 16), dtype=np.uint8)
    # 分批处理防止极大纹理瞬时内存过高
    step = 65536
    for s in range(0, blocks.shape[0], step):
        e = min(s + step, blocks.shape[0])
        sub = blocks[s:e]
        out[s:e, :8] = _encode_alpha_blocks(sub[:, :, 3])
        out[s:e, 8:] = _encode_color_blocks(sub[:, :, :3])
    return out.tobytes()


def decode_bc3(data: bytes, width: int, height: int) -> np.ndarray:
    """将原始 BC3 / DXT5 字节流解码为 (height, width, 4) uint8 RGBA。"""
    if width <= 0 or height <= 0 or (width % 4) != 0 or (height % 4) != 0:
        raise ValueError(f"BC3 解码要求宽高均为 4 的倍数，实际: {width}x{height}")
    bh, bw = height // 4, width // 4
    n = bh * bw
    need = n * 16
    if len(data) < need:
        raise ValueError(f"BC3 数据不足: 需要 {need} 字节，实际 {len(data)} 字节")

    raw = np.frombuffer(data, dtype=np.uint8, count=need).reshape(n, 16)

    # 1) Alpha 解码
    a0 = raw[:, 0].astype(np.int32)
    a1 = raw[:, 1].astype(np.int32)
    pal_a = np.empty((n, 8), dtype=np.uint8)
    pal_a[:, 0] = raw[:, 0]
    pal_a[:, 1] = raw[:, 1]
    m8 = a0 > a1
    pal_a[:, 2] = np.where(m8, (6 * a0 + 1 * a1) // 7, (4 * a0 + 1 * a1) // 5).astype(np.uint8)
    pal_a[:, 3] = np.where(m8, (5 * a0 + 2 * a1) // 7, (3 * a0 + 2 * a1) // 5).astype(np.uint8)
    pal_a[:, 4] = np.where(m8, (4 * a0 + 3 * a1) // 7, (2 * a0 + 3 * a1) // 5).astype(np.uint8)
    pal_a[:, 5] = np.where(m8, (3 * a0 + 4 * a1) // 7, (1 * a0 + 4 * a1) // 5).astype(np.uint8)
    pal_a[:, 6] = np.where(m8, (2 * a0 + 5 * a1) // 7, 0).astype(np.uint8)
    pal_a[:, 7] = np.where(m8, (1 * a0 + 6 * a1) // 7, 255).astype(np.uint8)

    abits = np.zeros(n, dtype=np.uint64)
    for b in range(6):
        abits |= raw[:, 2 + b].astype(np.uint64) << np.uint64(8 * b)
    a_idx = np.empty((n, 16), dtype=np.int32)
    for i in range(16):
        a_idx[:, i] = ((abits >> np.uint64(3 * i)) & np.uint64(7)).astype(np.int32)
    alpha = np.take_along_axis(pal_a, a_idx, axis=1)

    # 2) Color 解码
    c0 = raw[:, 8].astype(np.uint16) | (raw[:, 9].astype(np.uint16) << np.uint16(8))
    c1 = raw[:, 10].astype(np.uint16) | (raw[:, 11].astype(np.uint16) << np.uint16(8))
    p0 = _rgb565_to_rgb888(c0)
    p1 = _rgb565_to_rgb888(c1)
    p2 = (2 * p0 + p1) // 3
    p3 = (p0 + 2 * p1) // 3
    pal_c = np.stack([p0, p1, p2, p3], axis=1).astype(np.uint8)  # (N, 4, 3)

    cbits = (
        raw[:, 12].astype(np.uint32)
        | (raw[:, 13].astype(np.uint32) << np.uint32(8))
        | (raw[:, 14].astype(np.uint32) << np.uint32(16))
        | (raw[:, 15].astype(np.uint32) << np.uint32(24))
    )
    c_idx = np.empty((n, 16), dtype=np.int32)
    for i in range(16):
        c_idx[:, i] = ((cbits >> np.uint32(2 * i)) & np.uint32(3)).astype(np.int32)
    rows = np.arange(n, dtype=np.int32)[:, None]
    rgb = pal_c[rows, c_idx]  # (N, 16, 3)

    out = np.empty((n, 16, 4), dtype=np.uint8)
    out[:, :, :3] = rgb
    out[:, :, 3] = alpha
    return out.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(height, width, 4)


def parse_g1t(data: bytes) -> dict[str, Any]:
    """解析 Koei Tecmo GT1G0600 纹理容器，返回各子纹理的尺寸、格式与像素偏移。"""
    if len(data) < 36 or data[:8] != G1T_MAGIC:
        raise ValueError("不是有效的 GT1G0600 纹理数据")
    total_size, table_off, num_tex, platform = struct.unpack_from("<IIII", data, 8)
    if num_tex <= 0 or num_tex > 64:
        raise ValueError(f"G1T 子纹理数量异常: {num_tex}")
    rel_offs = struct.unpack_from(f"<{num_tex}I", data, table_off)
    textures: list[dict[str, Any]] = []
    for i, rel in enumerate(rel_offs):
        hdr_pos = table_off + rel
        mip_sys, fmt, dim_byte = data[hdr_pos], data[hdr_pos + 1], data[hdr_pos + 2]
        mip_count = (mip_sys >> 4) & 0xF
        w = 1 << (dim_byte & 0xF)
        h = 1 << ((dim_byte >> 4) & 0xF)
        ext_flag = data[hdr_pos + 7]
        hdr_len = 8
        if ext_flag & 0x10:
            ext_sz = struct.unpack_from("<I", data, hdr_pos + 8)[0]
            hdr_len += ext_sz
        pixel_off = hdr_pos + hdr_len
        next_off = (table_off + rel_offs[i + 1]) if (i + 1 < num_tex) else len(data)
        textures.append({
            "index": i,
            "fmt": fmt,
            "mip_count": mip_count,
            "width": w,
            "height": h,
            "hdr_pos": hdr_pos,
            "pixel_off": pixel_off,
            "pixel_len": next_off - pixel_off,
        })
    return {
        "total_size": total_size,
        "table_off": table_off,
        "num_tex": num_tex,
        "platform": platform,
        "textures": textures,
    }


def decode_g1t_first(data: bytes) -> np.ndarray:
    """解码 G1T 中的第 0 张子纹理为 RGBA 数组（用于预览游戏原图缩略图）。"""
    info = parse_g1t(data)
    t0 = info["textures"][0]
    if t0["fmt"] != G1T_FMT_BC3:
        raise ValueError(f"暂不支持非 BC3(0x5b) G1T 纹理格式: {t0['fmt']:#x}")
    w, h = t0["width"], t0["height"]
    pix = data[t0["pixel_off"] : t0["pixel_off"] + w * h]
    return decode_bc3(pix, w, h)


def replace_g1t_texture(orig_g1t: bytes, rgba: np.ndarray, tex_index: int = 0) -> bytes:
    """沿用原版 G1T 头与多子纹理结构，仅以新 BC3 像素替换指定子纹理（自动校验尺寸与格式）。"""
    info = parse_g1t(orig_g1t)
    if not (0 <= tex_index < info["num_tex"]):
        raise ValueError(f"子纹理索引越界: {tex_index} / {info['num_tex']}")
    t = info["textures"][tex_index]
    if t["fmt"] != G1T_FMT_BC3:
        raise ValueError(f"目标纹理格式不是 BC3(0x5b)，实际为 {t['fmt']:#x}，已安全拒绝写入")
    if t["mip_count"] > 1:
        raise ValueError(f"目标纹理含多级 Mipmap ({t['mip_count']})，已安全拒绝写入")
    h, w = rgba.shape[:2]
    if (w, h) != (t["width"], t["height"]):
        raise ValueError(f"尺寸不匹配：目标纹理为 {t['width']}×{t['height']}，当前图为 {w}×{h}")
    encoded = encode_bc3(rgba)
    if len(encoded) != t["pixel_len"]:
        raise ValueError(f"BC3 负载长度异常: {len(encoded)} != {t['pixel_len']}")
    buf = bytearray(orig_g1t)
    buf[t["pixel_off"] : t["pixel_off"] + len(encoded)] = encoded
    return bytes(buf)
