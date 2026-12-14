# -*- coding: utf-8 -*-
"""512x512 行军/头像图纯内存重排导出（x>=484 柔边清零）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.core.align import TF_OX, TF_OY, TF_S, TGT_CX512, TGT_CY512
from src.core.alpha_utils import decon_and_clear_rgb, feather_alpha
from src.core.bg_presets import BG_PRESET_BLACK, BG_PRESET_FALLBACK_TRANSPARENT, composite_fg_over_bg, generate_bg_preset

WIN = int(round(512 / TF_S))
CANVAS = 512
RIGHT_KEEP = 484


def _warp_premul_rgba(src_rgba: np.ndarray, m: np.ndarray, dsize: tuple[int, int], scale: float) -> np.ndarray:
    """在预乘 Alpha 空间执行仿射变换，避免透明区黑边或原背景色渗入前景边缘。"""
    a_src = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    premul = np.concatenate(
        [src_rgba[:, :, :3].astype(np.float32) * a_src, src_rgba[:, :, 3:4].astype(np.float32)],
        axis=2,
    )
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    warped = cv2.warpAffine(
        premul,
        m,
        dsize,
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    wa = np.clip(warped[:, :, 3], 0.0, 255.0)
    wrgb = np.zeros((dsize[1], dsize[0], 3), dtype=np.float32)
    nz = wa > 1e-3
    wrgb[nz] = np.clip(warped[nz, :3] / (wa[nz, None] / 255.0), 0.0, 255.0)
    out = np.empty((dsize[1], dsize[0], 4), dtype=np.uint8)
    out[:, :, :3] = np.round(wrgb).astype(np.uint8)
    out[:, :, 3] = np.round(wa).astype(np.uint8)
    return out


def render_512(
    m512_rgba: np.ndarray,
    aligned_matte: np.ndarray,
    feather_radius: float = 2.0,
    override_512: dict[str, Any] | None = None,
    keep_bg: bool = True,
    bg_preset: str | None = None,
) -> np.ndarray:
    """从 1600x2704 规范画布裁剪（或按用户微调位移缩放）并生成 512x512 RGBA。

    按《三国志14》官方原版贴图规范：
    - bg_preset=="orig"（或默认有原图背景）：x∈[0..483] 的 RGB 保留对齐后的完整原图背景；
    - bg_preset 为内置古风预设（如 ink_cyan / ember_gold 等）：在羽化前把去污前景平滑合成到
      对应程序化《三国志14》氛围底图上（保留 x∈[0..483] 完整实底 + Alpha 透明抠图遮罩）；
    - bg_preset=="black"（或关闭 keep_bg）：退回透明区 RGB 清零路径。x>=484 始终全零。
    """
    mode = (bg_preset or "").strip().lower()
    if mode == BG_PRESET_BLACK or (not mode and not keep_bg):
        eff_mode = BG_PRESET_BLACK
    elif mode in ("", "orig", "auto"):
        if m512_rgba is not aligned_matte:
            eff_mode = "orig"
        elif mode == "auto":
            eff_mode = BG_PRESET_FALLBACK_TRANSPARENT
        else:
            eff_mode = BG_PRESET_BLACK
    else:
        eff_mode = mode

    use_orig_bg = eff_mode == "orig"
    src_rgba = aligned_matte
    ov = override_512 or {}
    dx = float(ov.get("dx", 0.0) or 0.0)
    dy = float(ov.get("dy", 0.0) or 0.0)
    scale_mult = float(np.clip(float(ov.get("scale", 1.0) or 1.0), 0.35, 3.0))

    bg_512: np.ndarray | None = None
    if abs(dx) > 1e-3 or abs(dy) > 1e-3 or abs(scale_mult - 1.0) > 1e-4:
        s_eff = TF_S * scale_mult
        m = np.array(
            [
                [s_eff, 0.0, TGT_CX512 + dx - scale_mult * (TF_OX * TF_S + TGT_CX512)],
                [0.0, s_eff, TGT_CY512 + dy - scale_mult * (TF_OY * TF_S + TGT_CY512)],
            ],
            dtype=np.float32,
        )
        out = _warp_premul_rgba(src_rgba, m, (CANVAS, CANVAS), s_eff)
        if use_orig_bg:
            interp = cv2.INTER_AREA if s_eff < 1.0 else cv2.INTER_LINEAR
            bg_512 = cv2.warpAffine(
                m512_rgba[:, :, :3],
                m,
                (CANVAS, CANVAS),
                flags=interp,
                borderMode=cv2.BORDER_REPLICATE,
            )
    else:
        x0, y0 = int(round(TF_OX)), int(round(TF_OY))
        crop = src_rgba[y0 : y0 + WIN, x0 : x0 + WIN]
        if crop.shape[0] != WIN or crop.shape[1] != WIN:
            pad = np.zeros((WIN, WIN, 4), dtype=np.uint8)
            pad[: crop.shape[0], : crop.shape[1]] = crop
            crop = pad
        out = np.array(Image.fromarray(crop, "RGBA").resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.uint8)
        if use_orig_bg:
            bg_crop = m512_rgba[y0 : y0 + WIN, x0 : x0 + WIN, :3]
            if bg_crop.shape[0] != WIN or bg_crop.shape[1] != WIN:
                bpad = np.zeros((WIN, WIN, 3), dtype=np.uint8)
                bpad[: bg_crop.shape[0], : bg_crop.shape[1]] = bg_crop
                if bg_crop.shape[0] > 0 and bg_crop.shape[0] < WIN:
                    bpad[bg_crop.shape[0] :, : bg_crop.shape[1]] = bg_crop[-1:, :, :]
                if bg_crop.shape[1] > 0 and bg_crop.shape[1] < WIN:
                    bpad[:, bg_crop.shape[1] :] = bpad[:, bg_crop.shape[1] - 1 : bg_crop.shape[1]]
                bg_crop = bpad
            bg_512 = np.array(Image.fromarray(bg_crop, "RGB").resize((CANVAS, CANVAS), Image.LANCZOS), dtype=np.uint8)

    # 预设底图在 feather_alpha（含 x>=468 右缘衰减）之前合成，确保方框实底右缘满幅不发虚
    preset_rgb: np.ndarray | None = None
    if eff_mode not in ("orig", BG_PRESET_BLACK):
        fg_clean = decon_and_clear_rgb(out[:, :RIGHT_KEEP], alpha_th=1, unmix_fg=False)
        backdrop = generate_bg_preset(eff_mode, RIGHT_KEEP, CANVAS, portrait_tall=False)
        preset_rgb = composite_fg_over_bg(fg_clean, backdrop)

    out = feather_alpha(out, radius=feather_radius, right_clear=RIGHT_KEEP)
    if bg_512 is not None:
        out[:, :RIGHT_KEEP, :3] = bg_512[:, :RIGHT_KEEP]
        out[:, RIGHT_KEEP:, :] = 0
        return out
    if preset_rgb is not None:
        out[:, :RIGHT_KEEP, :3] = preset_rgb
        out[:, RIGHT_KEEP:, :] = 0
        return out
    out = decon_and_clear_rgb(out, alpha_th=4, unmix_fg=False, right_clear=RIGHT_KEEP)
    return out
