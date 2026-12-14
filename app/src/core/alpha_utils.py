# -*- coding: utf-8 -*-
"""纯 NumPy + OpenCV Alpha 处理工具：核心前景多尺度高斯延展去污、内向羽化、底部渐隐与透明判定。"""
from __future__ import annotations

import cv2
import numpy as np

ALPHA_TH = 8


def _multi_sigma_bleed(
    values: np.ndarray,
    weights: np.ndarray,
    sigmas: tuple[float, ...],
    fallback_nearest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """多尺度归一化高斯颜色扩散，仅在极端孤立区域可选退回最近像素填充。"""
    acc = values * weights[:, :, None]
    out = np.zeros_like(values)
    filled = np.zeros(weights.shape, dtype=bool)
    for sigma in sigmas:
        num = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)
        den = cv2.GaussianBlur(weights, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)
        m = (~filled) & (den > 1e-4)
        if m.any():
            out[m] = num[m] / den[m, None]
            filled |= m
        if filled.all():
            break

    if fallback_nearest and not filled.all() and filled.any():
        _, labels = cv2.distanceTransformWithLabels(
            (~filled).astype(np.uint8),
            cv2.DIST_L2,
            cv2.DIST_MASK_PRECISE,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        lut = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
        lut[labels[filled]] = out[filled]
        out[~filled] = lut[labels[~filled]]
        filled[:] = True
    return out, filled


def decon_and_clear_rgb(
    rgba: np.ndarray,
    alpha_th: int = 1,
    keep_th: int = 246,
    fade_start: int | None = None,
    unmix_fg: bool = False,
    fill_black_only: bool = False,
    right_clear: int | None = None,
) -> np.ndarray:
    """严格内核心采样 + 多尺度高斯前景延展去污 + 透明区 RGB/Alpha 同步归零。"""
    out = rgba.copy()
    th = max(1, int(alpha_th))
    if th > 1:
        out[out[:, :, 3] < th] = 0
    else:
        out[out[:, :, 3] < 1, :3] = 0

    al = out[:, :, 3]
    a_f = al.astype(np.float32) / 255.0
    rgb_f = out[:, :, :3].astype(np.float32)

    # 仅从纯前景核心采样（对 alpha>=242 腐蚀 1px 避开外沿反走样脏边，同时保留 1~2px 独立细发丝/飘带）
    solid_raw = al >= 242
    if not unmix_fg:
        solid_raw &= rgb_f.sum(axis=2) > 3.0

    core = np.zeros(al.shape, dtype=bool)
    thin_solid = np.zeros(al.shape, dtype=bool)
    if solid_raw.any():
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        core = cv2.erode(solid_raw.astype(np.uint8), k3, iterations=1) > 0
        core_dil = cv2.dilate(core.astype(np.uint8), k3, iterations=1) > 0
        thin_solid = solid_raw & (~core_dil)
        w_fg = (core | thin_solid).astype(np.float32)
    else:
        w_fg = np.clip((a_f - 0.70) / 0.25, 0.0, 1.0)
        if not unmix_fg:
            w_fg *= (rgb_f.sum(axis=2) > 3.0).astype(np.float32)

    if not (w_fg > 1e-4).any():
        w_fg = ((al >= th) & (rgb_f.sum(axis=2) > 3.0)).astype(np.float32)
    if not (w_fg > 1e-4).any():
        out[al < th] = 0
        if right_clear is not None and int(right_clear) < out.shape[1]:
            out[:, int(right_clear) :, :] = 0
        return out

    bleed, _ = _multi_sigma_bleed(rgb_f, w_fg, (1.5, 3.5, 8.0, 20.0), fallback_nearest=True)
    is_black_halo = (al >= th) & (rgb_f.sum(axis=2) <= 3.0) & (bleed.sum(axis=2) > 9.0)

    if fill_black_only:
        fix_band = is_black_halo
        mix_keep = np.zeros_like(a_f)
    elif unmix_fg:
        band_hi = max(int(keep_th), 246)
        band_lo = 190.0
        rim_1px = solid_raw & (~core) & (~thin_solid)
        fix_band = ((al >= th) & (al < band_hi)) | rim_1px
        if fade_start is not None:
            fix_band[int(fade_start) :] = False
            fix_band |= is_black_halo
        if right_clear is not None and int(right_clear) < out.shape[1]:
            fix_band[:, max(0, int(right_clear) - 16) :] = False
            fix_band |= is_black_halo
        t = np.clip((al.astype(np.float32) - band_lo) / max(1.0, float(band_hi) - band_lo), 0.0, 1.0)
        mix_keep = t * np.sqrt(t)
        mix_keep[rim_1px] = np.minimum(mix_keep[rim_1px], 0.45)
        mix_keep[is_black_halo] = 0.0
    else:
        band_hi = 220
        band_lo = 140.0
        fix_band = (al >= th) & (al < band_hi)
        if fade_start is not None:
            fix_band[int(fade_start) :] = False
            fix_band |= is_black_halo
        if right_clear is not None and int(right_clear) < out.shape[1]:
            fix_band[:, max(0, int(right_clear) - 16) :] = False
            fix_band |= is_black_halo
        mix_keep = np.clip((al.astype(np.float32) - band_lo) / max(1.0, float(band_hi) - band_lo), 0.0, 1.0)
        mix_keep[is_black_halo] = 0.0

    if fix_band.any():
        blended = mix_keep[:, :, None] * rgb_f + (1.0 - mix_keep[:, :, None]) * bleed
        out_rgb = out[:, :, :3].copy()
        out_rgb[fix_band] = np.clip(np.round(blended[fix_band]), 0, 255).astype(np.uint8)
        out[:, :, :3] = out_rgb

    out[al < th] = 0
    if right_clear is not None and int(right_clear) < out.shape[1]:
        out[:, int(right_clear) :, :] = 0
    return out


def feather_alpha(
    rgba: np.ndarray,
    radius: float,
    right_clear: int | None = None,
) -> np.ndarray:
    """对 Alpha 做内向高斯羽化（BORDER_CONSTANT=0 柔化贴边，min(a, blur) 杜绝向纯背景外扩脏边）。"""
    out = rgba.copy()
    a = out[:, :, 3].astype(np.float32)
    if radius > 0 and (a > ALPHA_TH).any():
        sigma = max(float(radius) / 2.0, 0.5)
        blurred = cv2.GaussianBlur(
            a,
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_CONSTANT,
        )
        feathered = np.minimum(a, blurred)
        feathered[feathered < 1.0] = 0.0
        out[:, :, 3] = np.clip(np.round(feathered), 0.0, 255.0).astype(np.uint8)

    if right_clear is not None and int(right_clear) < out.shape[1]:
        rc = int(right_clear)
        fade_w = min(16, rc)
        if fade_w > 0:
            x = np.arange(out.shape[1], dtype=np.float32)
            t = np.clip((float(rc) - x) / float(fade_w), 0.0, 1.0)
            coef = t * t * (3.0 - 2.0 * t)
            out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * coef[None, :], 0.0, 255.0).astype(np.uint8)
        out[:, rc:, :] = 0
    return out


# 官方 1024 立绘的底部渐隐是一张固定的水平渐变（120 套原版逐行完全一致、与 x 无关）：
# y≈694 起淡、到画布底 1024 归零，系数 = 1 - t^1.55（拟合最大误差 1.6%，在 BC3 量化误差内）
FADE_START_OFFICIAL = 694
FADE_END_OFFICIAL = 1024
FADE_POWER = 1.55


def bottom_fade(
    rgba: np.ndarray,
    start: float = FADE_START_OFFICIAL,
    end: float = FADE_END_OFFICIAL,
    power: float = FADE_POWER,
) -> np.ndarray:
    """对立绘下半部施加官方同款透明渐隐（开头缓、越往下越快），适配 1024 实机显示区下缘融合。"""
    out = rgba.copy()
    h = out.shape[0]
    if end <= start:
        return out
    ys = np.arange(h, dtype=np.float32)
    t = np.clip((ys - float(start)) / float(end - start), 0.0, 1.0)
    coef = 1.0 - np.power(t, float(power))
    a = out[:, :, 3].astype(np.float32) * coef[:, None]
    out[:, :, 3] = np.clip(a, 0.0, 255.0).astype(np.uint8)
    return out


def detect_existing_alpha(rgba: np.ndarray, file_has_alpha: bool = True) -> tuple[bool, str, dict[str, float]]:
    """综合判定输入素材是否已带有效透明抠图通道（兼容满幅抠图与外框透明角）。"""
    if not file_has_alpha:
        return False, "源文件格式无透明通道", {"frac_trans": 0.0, "frac_solid": 1.0, "frac_semi": 0.0, "border_trans": 0.0}

    a = rgba[:, :, 3]
    frac_trans = float((a <= 16).mean())
    frac_solid = float((a >= 240).mean())
    frac_semi = float(((a > 16) & (a < 240)).mean())

    b = min(4, max(1, min(a.shape[0], a.shape[1]) // 8))
    border_mask = np.zeros_like(a, dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True
    border_trans = float((a[border_mask] <= 16).mean())

    stats = {
        "frac_trans": round(frac_trans, 4),
        "frac_solid": round(frac_solid, 4),
        "frac_semi": round(frac_semi, 4),
        "border_trans": round(border_trans, 4),
    }
    if frac_solid < 0.01:
        return False, "实心前景占比过低(<1%)，不视为有效前景", stats
    if frac_trans >= 0.005:
        return True, f"检测到透明背景({frac_trans*100:.1f}%)", stats
    if border_trans >= 0.05:
        return True, f"检测到外框透明角边({border_trans*100:.1f}%)", stats
    if frac_trans >= 0.001 and frac_semi >= 0.001:
        return True, "检测到羽化抠图边缘", stats
    return False, "Alpha 几乎全不透明，视为待抠原图", stats
