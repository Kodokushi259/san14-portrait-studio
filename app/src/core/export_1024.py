# -*- coding: utf-8 -*-
"""1024x1024 普通立绘纯内存重排导出（矩形3锚定 + 可控底部渐隐 + 羽化）。"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.core.alpha_utils import (
    ALPHA_TH,
    FADE_END_OFFICIAL,
    FADE_START_OFFICIAL,
    bottom_fade,
    decon_and_clear_rgb,
    feather_alpha,
)
from src.core.detect_face import detect_face_yolo
from src.core.model_manager import ModelManager

CANVAS = 1024
Y_TARGET_DEFAULT = 80
CORE_RATIO_DEFAULT = 0.20
FACE_W_FRAC_DEFAULT = 0.18
FACE_CY_TARGET_DEFAULT = 328
TASK_HEIGHT_FRAC_DEFAULT = 0.66

RECT_L, RECT_T, RECT_R, RECT_B = 239, 80, 785, 850
RECT_H = RECT_B - RECT_T + 1
FILL_MIN = 0.78


def _content_median_cx(mask: np.ndarray, top: int, bot: int, min_row_px: int = 2, upper_frac: float = 0.60) -> float | None:
    sub = mask[top:bot + 1, :]
    if not sub.any():
        return None
    y_lim = max(1, int(round(sub.shape[0] * upper_frac)))
    sub = sub[:y_lim, :]
    valid = np.where(sub.sum(axis=1) >= min_row_px)[0]
    if valid.size == 0:
        return None
    mids = []
    for ri in valid:
        xs = np.where(sub[ri])[0]
        if xs.size:
            mids.append((float(xs.min()) + float(xs.max())) / 2.0)
    return float(np.median(np.asarray(mids, dtype=np.float64))) if mids else None


def render_1024(
    matte_rgba: np.ndarray,
    enable_bottom_fade: bool = True,
    fade_start: float = FADE_START_OFFICIAL,
    fade_end: float = FADE_END_OFFICIAL,
    feather_radius: float = 1.0,
    face_override: dict[str, float] | None = None,
    override_1024: dict[str, Any] | None = None,
    manager: ModelManager | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从原生抠图 RGBA 重排生成 1024x1024 成品。"""
    a = matte_rgba[:, :, 3]
    mask = a > ALPHA_TH
    ys, xs = np.where(mask)
    if not len(ys):
        raise RuntimeError("Alpha 内容为空，无法生成 1024 立绘")
    l, t, r, b = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    cw, ch = r - l + 1, b - t + 1

    if face_override and all(k in face_override for k in ("cx", "cy", "box")):
        face = {"cx": float(face_override["cx"]), "cy": float(face_override["cy"]), "w": float(face_override["box"])}
    else:
        face = detect_face_yolo(matte_rgba[:, :, :3], alpha=a, manager=manager)

    if face is not None and face["w"] > 0:
        scale = float(np.clip((CANVAS * FACE_W_FRAC_DEFAULT) / max(1e-6, float(face["w"])), 0.05, 5.0))
        base_x = _content_median_cx(mask, t, b)
        if base_x is None:
            base_x = (l + r) / 2.0
        py = int(round(FACE_CY_TARGET_DEFAULT - (face["cy"] - t) * scale))
        px = int(round(CANVAS / 2.0 - (base_x - l) * scale))
        core_cx = base_x
        mode = "face"
    else:
        colcnt = mask.sum(axis=0)
        thr = max(1, int(round(int(colcnt.max()) * CORE_RATIO_DEFAULT)))
        core_cols = np.where(colcnt >= thr)[0]
        core_l, core_r = (int(core_cols.min()), int(core_cols.max())) if core_cols.size else (l, r)
        scale = float(np.clip((TASK_HEIGHT_FRAC_DEFAULT * CANVAS) / float(ch), 0.05, 5.0))
        py = Y_TARGET_DEFAULT
        core_cx = (core_l + core_r) / 2.0
        px = int(round(CANVAS / 2.0 - (core_cx - l) * scale))
        mode = "fallback"

    small_fill = False
    if (ch * scale) < RECT_H * FILL_MIN:
        s_cover = RECT_H / float(ch)
        if s_cover > scale:
            scale = s_cover
            small_fill = True
            py = RECT_T
            px = int(round(CANVAS / 2.0 - (core_cx - l) * scale))

    ov = override_1024 or {}
    dx = float(ov.get("dx", 0.0) or 0.0)
    dy = float(ov.get("dy", 0.0) or 0.0)
    scale_mult = float(np.clip(float(ov.get("scale", 1.0) or 1.0), 0.35, 3.0))
    if abs(dx) > 1e-3 or abs(dy) > 1e-3 or abs(scale_mult - 1.0) > 1e-4:
        anchor_x = CANVAS / 2.0
        anchor_y = (RECT_T + RECT_B) / 2.0
        px = int(round(anchor_x + dx - (anchor_x - px) * scale_mult))
        py = int(round(anchor_y + dy - (anchor_y - py) * scale_mult))
        scale = float(np.clip(scale * scale_mult, 0.05, 8.0))
        mode = f"{mode}+manual"

    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    crop = matte_rgba[t:b + 1, l:r + 1]
    resized = np.array(Image.fromarray(crop, "RGBA").resize((nw, nh), Image.LANCZOS), dtype=np.uint8)

    canvas = np.zeros((CANVAS, CANVAS, 4), dtype=np.uint8)
    sx0, sy0 = max(0, -px), max(0, -py)
    dx0, dy0 = max(0, px), max(0, py)
    w = min(nw - sx0, CANVAS - dx0)
    h = min(nh - sy0, CANVAS - dy0)
    if w > 0 and h > 0:
        canvas[dy0:dy0 + h, dx0:dx0 + w] = resized[sy0:sy0 + h, sx0:sx0 + w]

    if not (canvas[:, :, 3] > ALPHA_TH).any():
        raise ValueError("1024 画布内已无有效人物内容，请重置或调回位移")

    eff_fade = bool(ov["bottom_fade"]) if "bottom_fade" in ov and ov["bottom_fade"] is not None else enable_bottom_fade
    eff_fade_start = float(ov["fade_start"]) if ov.get("fade_start") is not None else float(fade_start)
    eff_fade_end = float(ov["fade_end"]) if ov.get("fade_end") is not None else float(fade_end)
    eff_fade_start = float(np.clip(eff_fade_start, 0.0, float(CANVAS - 20)))
    eff_fade_end = float(np.clip(eff_fade_end, eff_fade_start + 20.0, float(CANVAS)))

    used_fade_start: int | None = None
    if eff_fade:
        canvas = bottom_fade(canvas, start=eff_fade_start, end=eff_fade_end)
        used_fade_start = int(eff_fade_start)

    canvas = feather_alpha(canvas, radius=feather_radius)
    canvas = decon_and_clear_rgb(canvas, alpha_th=1, unmix_fg=False, fade_start=used_fade_start)
    info = {
        "mode": mode,
        "small_fill": small_fill,
        "scale": round(float(scale), 4),
        "paste_xy": [px, py],
        "resized_wh": [nw, nh],
        "bottom_fade": eff_fade,
        "fade_start": round(eff_fade_start, 1),
        "fade_end": round(eff_fade_end, 1),
    }
    return canvas, info
