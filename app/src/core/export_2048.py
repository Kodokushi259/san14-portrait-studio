# -*- coding: utf-8 -*-
"""2048x1024 呼吸立绘纯内存精确直切（合并原 refit_2048 + breathe_refit）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.core.alpha_utils import ALPHA_TH, decon_and_clear_rgb, feather_alpha
from src.core.bg_presets import BG_PRESET_BLACK, BG_PRESET_FALLBACK_TRANSPARENT, composite_fg_over_bg, generate_bg_preset
from src.core.detect_pose import compute_adaptive_split
from src.core.model_manager import ModelManager
from src.core.split_masks import build_segment_weights

OUT_W, OUT_H = 2048, 1024
BLOCK_W, BLOCK_H = 640, 904
BLOCK_X0 = (-2, 635, 1272)
TILE_ACTIVE_W = BLOCK_X0[-1] + BLOCK_W  # 1912（与官方 2048x1024 有效宽 x∈[0..1911] 一致）
TGT_W = 620
TGT_BOTTOM = 899
TOP_MARGIN = 10
SEG_OF_TILE = ("upper", "lower", "head")


OV_SCALE_MIN, OV_SCALE_MAX = 0.4, 2.5
# 手动缩放锚点：单块有效区中心（与前端 2048 预览画布的变换原点一致）
OV_ANCHOR_X = BLOCK_W / 2.0
OV_ANCHOR_Y = (TOP_MARGIN + TGT_BOTTOM) / 2.0


def _parse_override_2048(ov: dict[str, Any] | None) -> tuple[float, float, float]:
    ov = ov or {}
    dx = float(ov.get("dx", 0.0) or 0.0)
    dy = float(ov.get("dy", 0.0) or 0.0)
    mult = float(ov.get("scale", 1.0) or 1.0)
    if not all(np.isfinite(v) for v in (dx, dy, mult)):
        raise ValueError("2048 微调参数必须是有限数值")
    return dx, dy, float(np.clip(mult, OV_SCALE_MIN, OV_SCALE_MAX))


def _build_unit_with_geom(
    matte_rgba: np.ndarray,
    override_2048: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int, int, float, dict[str, int]]:
    """将抠图 RGBA 规范放置到单块 (1024, 640, 4) 基准画布，并返回精确几何映射参数。

    override_2048 = {dx, dy, scale}：以单块有效区中心为锚点，在自动构图基础上平移与缩放。
    """
    a = matte_rgba[:, :, 3]
    ys, xs = np.where(a > ALPHA_TH)
    if not len(ys):
        raise RuntimeError("Alpha 内容为空，无法生成 2048 呼吸图")
    l, t, r, b = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cw, ch = r - l + 1, b - t + 1

    usable_h = TGT_BOTTOM - TOP_MARGIN
    s_w = TGT_W / float(cw)
    scale = (usable_h / float(ch)) if (ch * s_w > usable_h) else s_w
    nw0, nh0 = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    lo, hi = TOP_MARGIN, TGT_BOTTOM + 1
    py_f = float(np.clip(round(lo + (hi - lo - nh0) / 2.0), lo, hi - nh0))
    px_f = float(round(BLOCK_W / 2.0 - nw0 / 2.0))

    dx, dy, mult = _parse_override_2048(override_2048)
    manual = abs(dx) > 1e-3 or abs(dy) > 1e-3 or abs(mult - 1.0) > 1e-4
    if manual:
        px_f = OV_ANCHOR_X + dx - (OV_ANCHOR_X - px_f) * mult
        py_f = OV_ANCHOR_Y + dy - (OV_ANCHOR_Y - py_f) * mult
        scale *= mult

    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    px, py = int(round(px_f)), int(round(py_f))

    crop = matte_rgba[t:b + 1, l:r + 1]
    resized = np.array(Image.fromarray(crop, "RGBA").resize((nw, nh), Image.LANCZOS), dtype=np.uint8)
    resized = decon_and_clear_rgb(resized, alpha_th=1, unmix_fg=False)

    unit = np.zeros((OUT_H, BLOCK_W, 4), dtype=np.uint8)
    sx0, sy0 = max(0, -px), max(0, -py)
    dx0, dy0 = max(0, px), max(0, py)
    w = min(nw - sx0, BLOCK_W - dx0)
    h = min(nh - sy0, OUT_H - dy0)
    if w > 0 and h > 0:
        unit[dy0:dy0 + h, dx0:dx0 + w] = resized[sy0:sy0 + h, sx0:sx0 + w]
    if manual:
        unit[TGT_BOTTOM + 1 :] = 0  # 手动下移/放大时也不得越过官方 y<=899 有效区

    uys = np.where(unit[:, :, 3].max(axis=1) > ALPHA_TH)[0]
    if not len(uys):
        if manual:
            raise ValueError("2048 画布内已无有效人物内容，请归零或调回位移")
        raise RuntimeError("2048 基准画布内容为空")
    geom = {"l": l, "t": t, "cw": cw, "ch": ch, "nw": nw, "nh": nh, "px": px, "py": py}
    return unit, int(uys[0]), int(uys[-1]), float(scale), geom


def build_unit_canvas(
    matte_rgba: np.ndarray,
    override_2048: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int, int, float]:
    """将抠图 RGBA 规范放置到单块 (1024, 640, 4) 基准画布，返回 (unit_rgba, top, bottom, scale)。"""
    unit, top, bottom, scale, _ = _build_unit_with_geom(matte_rgba, override_2048)
    return unit, top, bottom, scale


def _warp_unit_bg_rgb(src_rgb: np.ndarray, geom: dict[str, int]) -> np.ndarray:
    """按 PIL resize 的精确半像素对齐矩阵，将完整原图（含背景）映射到单块 640x1024 画布。"""
    sx_scale = geom["nw"] / float(geom["cw"])
    sy_scale = geom["nh"] / float(geom["ch"])
    tx = geom["px"] + (0.5 - geom["l"]) * sx_scale - 0.5
    ty = geom["py"] + (0.5 - geom["t"]) * sy_scale - 0.5
    m = np.array([[sx_scale, 0.0, tx], [0.0, sy_scale, ty]], dtype=np.float32)
    flags = cv2.INTER_AREA if min(sx_scale, sy_scale) < 1.0 else cv2.INTER_LANCZOS4
    bg = cv2.warpAffine(
        src_rgb[:, :, :3],
        m,
        (BLOCK_W, OUT_H),
        flags=flags,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # 底部 y>899 为官方贴图留空黑边区
    bg[TGT_BOTTOM + 1 :, :, :] = 0
    return bg


def render_2048(
    matte_rgba: np.ndarray,
    feather_radius: float = 4.0,
    b1_override: float | None = None,
    b2_override: float | None = None,
    pose_model_id: str | None = None,
    manager: ModelManager | None = None,
    src_rgb: np.ndarray | None = None,
    keep_bg: bool = True,
    bg_preset: str | None = None,
    override_2048: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """全内存直接生成 2048x1024 呼吸三段图，返回 (out_2048_rgba, unit_640x1024_rgba, info)。

    按《三国志14》官方原版 2048 贴图规范：
    - bg_preset=="orig"（默认且有原图背景）：三块有效区 (x∈[0..1911], y∈[0..899]) 的 RGB 保留原图与背景；
    - bg_preset 为内置古风预设（含无背景透明 PNG 自动兜底青烟古墨）：三块有效区 RGB 合成预设氛围底图；
    - bg_preset=="black"（或关闭 keep_bg）：透明区 RGB 清零。
    """
    unit, top, bottom, scale, geom = _build_unit_with_geom(matte_rgba, override_2048)
    split = compute_adaptive_split(
        unit,
        top=top,
        bottom=bottom,
        b1_override=b1_override,
        b2_override=b2_override,
        pose_model_id=pose_model_id,
        manager=manager,
    )
    weights = build_segment_weights(unit, split)

    unit_alpha = unit[:, :, 3].astype(np.float32)
    seg_alphas = {
        k: np.clip(np.round(unit_alpha * weights[k]), 0, 255).astype(np.uint8)
        for k in ("head", "upper", "lower")
    }

    has_src = src_rgb is not None and src_rgb.shape[:2] == matte_rgba.shape[:2]
    mode = (bg_preset or "").strip().lower()
    if mode == BG_PRESET_BLACK or (not mode and not keep_bg):
        eff_mode = BG_PRESET_BLACK
    elif mode in ("", "orig", "auto"):
        if has_src:
            eff_mode = "orig"
        elif mode == "auto":
            eff_mode = BG_PRESET_FALLBACK_TRANSPARENT
        else:
            eff_mode = BG_PRESET_BLACK
    else:
        eff_mode = mode

    use_filled_bg = eff_mode != BG_PRESET_BLACK
    if eff_mode == "orig" and has_src and src_rgb is not None:
        unit_rgb = _warp_unit_bg_rgb(src_rgb, geom)
    elif use_filled_bg:
        unit_rgb = np.zeros((OUT_H, BLOCK_W, 3), dtype=np.uint8)
        backdrop = generate_bg_preset(eff_mode, BLOCK_W, TGT_BOTTOM + 1, portrait_tall=True)
        unit_rgb[: TGT_BOTTOM + 1] = composite_fg_over_bg(unit[: TGT_BOTTOM + 1], backdrop)
    else:
        unit_rgb = unit[:, :, :3]

    canvas = np.zeros((OUT_H, OUT_W, 4), dtype=np.uint8)
    for tile_idx, x0 in enumerate(BLOCK_X0):
        seg = SEG_OF_TILE[tile_idx]
        tile_rgba = np.empty((OUT_H, BLOCK_W, 4), dtype=np.uint8)
        tile_rgba[:, :, :3] = unit_rgb
        tile_rgba[:, :, 3] = seg_alphas[seg]
        sx0 = max(0, -x0)
        dx0 = max(0, x0)
        w = min(BLOCK_W - sx0, OUT_W - dx0)
        if w > 0:
            canvas[:, dx0:dx0 + w] = tile_rgba[:, sx0:sx0 + w]

    canvas = feather_alpha(canvas, radius=feather_radius)
    if use_filled_bg:
        canvas[TGT_BOTTOM + 1 :, :, :] = 0
        canvas[:, TILE_ACTIVE_W:, :] = 0
    else:
        canvas = decon_and_clear_rgb(canvas, alpha_th=1, unmix_fg=False, fill_black_only=True)

    def _span(mask: np.ndarray) -> list[int | None]:
        yy = np.where(mask.max(axis=1) > 0)[0]
        return [int(yy[0]), int(yy[-1])] if len(yy) else [None, None]

    spans = {k: _span(seg_alphas[k]) for k in ("head", "upper", "lower")}
    if spans["lower"][0] is None:
        raise RuntimeError("2048 下身段为空，切分失败")

    info = {
        "scale": round(scale, 4),
        "content": [top, bottom],
        **{k: v for k, v in split.items() if k != "pose_kps"},
        "split_mode": weights["mode"],
        "spans": spans,
    }
    return canvas, unit, info
