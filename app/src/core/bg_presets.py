# -*- coding: utf-8 -*-
"""《三国志14》风格程序化氛围背景生成与合成（纯 NumPy + OpenCV，零外部素材依赖）。"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

BG_PRESET_AUTO = "auto"
BG_PRESET_BLACK = "black"
BG_PRESET_FALLBACK_TRANSPARENT = "ink_cyan"

# 保持稳定顺序，供配置校验、CLI、API 与前端下拉共用
BG_PRESET_IDS: tuple[str, ...] = (
    "auto",
    "ink_cyan",
    "ember_gold",
    "twilight_mist",
    "jade_night",
    "parchment",
    "black",
)

# 程序化古风氛围底色板（RGB，高光中心 / 中景云烟 / 四角暗晕 / 云雾偏移色 / 柔光微粒）
_PALETTES: dict[str, dict[str, Any]] = {
    "ink_cyan": {
        "seed": 1401,
        "center": (162.0, 168.0, 150.0),
        "mid": (102.0, 112.0, 102.0),
        "edge": (46.0, 54.0, 52.0),
        "cloud_tint": (22.0, 24.0, 18.0),
        "cloud_strength": 0.24,
        "bottom_darken": 0.16,
        "sparks": 10,
        "spark_color": (245.0, 238.0, 210.0),
        "spark_alpha": 0.42,
        "grain": 2.4,
    },
    "ember_gold": {
        "seed": 1402,
        "center": (196.0, 168.0, 124.0),
        "mid": (122.0, 88.0, 62.0),
        "edge": (48.0, 30.0, 24.0),
        "cloud_tint": (36.0, 20.0, 8.0),
        "cloud_strength": 0.28,
        "bottom_darken": 0.20,
        "sparks": 22,
        "spark_color": (255.0, 224.0, 152.0),
        "spark_alpha": 0.78,
        "grain": 2.6,
    },
    "twilight_mist": {
        "seed": 1403,
        "center": (182.0, 154.0, 150.0),
        "mid": (112.0, 88.0, 102.0),
        "edge": (44.0, 34.0, 48.0),
        "cloud_tint": (28.0, 18.0, 26.0),
        "cloud_strength": 0.27,
        "bottom_darken": 0.18,
        "sparks": 18,
        "spark_color": (252.0, 236.0, 205.0),
        "spark_alpha": 0.62,
        "grain": 2.4,
    },
    "jade_night": {
        "seed": 1404,
        "center": (94.0, 124.0, 134.0),
        "mid": (46.0, 66.0, 78.0),
        "edge": (18.0, 26.0, 36.0),
        "cloud_tint": (16.0, 26.0, 30.0),
        "cloud_strength": 0.26,
        "bottom_darken": 0.22,
        "sparks": 14,
        "spark_color": (214.0, 240.0, 248.0),
        "spark_alpha": 0.50,
        "grain": 2.2,
    },
    "parchment": {
        "seed": 1405,
        "center": (214.0, 198.0, 170.0),
        "mid": (176.0, 156.0, 126.0),
        "edge": (106.0, 88.0, 66.0),
        "cloud_tint": (18.0, 14.0, 10.0),
        "cloud_strength": 0.18,
        "bottom_darken": 0.12,
        "sparks": 0,
        "spark_color": (255.0, 245.0, 220.0),
        "spark_alpha": 0.0,
        "grain": 3.4,
    },
}


def normalize_bg_preset(preset: str | None, keep_bg_rgb: bool | None = None) -> str:
    """规范化背景预设名称；兼容旧版 keep_bg_rgb=False 映射为 pure black。"""
    if isinstance(preset, str):
        p = preset.strip().lower()
        if p in BG_PRESET_IDS:
            return p
    if keep_bg_rgb is False:
        return BG_PRESET_BLACK
    return BG_PRESET_AUTO


def resolve_effective_bg_mode(
    preset: str | None,
    has_orig_bg: bool,
    keep_bg_rgb: bool | None = None,
) -> str:
    """结合原图是否有背景，解析本次实际生效的背景模式。

    返回值：
    - "orig": 保留原图背景（仅当 preset=="auto" 且原图确实有背景时）
    - "black": 透明区 RGB 清零
    - 其他值（如 "ink_cyan" / "ember_gold" ...）: 使用对应内置程序化氛围底图
    """
    norm = normalize_bg_preset(preset, keep_bg_rgb=keep_bg_rgb)
    if norm == BG_PRESET_BLACK:
        return BG_PRESET_BLACK
    if norm == BG_PRESET_AUTO:
        return "orig" if has_orig_bg else BG_PRESET_FALLBACK_TRANSPARENT
    return norm if norm in _PALETTES else BG_PRESET_FALLBACK_TRANSPARENT


def _fbm_noise(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """多尺度双三次平滑值噪声（fBm），呈现油画云烟与水墨晕染层次。"""
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0
    for grid, weight in ((4, 0.45), (8, 0.30), (16, 0.16), (32, 0.09)):
        gh = max(3, int(round(grid * (h / max(1.0, float(w))))))
        gw = max(3, grid)
        base = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * weight
        weight_sum += weight
    acc /= max(1e-6, weight_sum)
    # 轻微高斯柔化消除任何高阶插值振铃
    sigma = max(2.0, min(h, w) * 0.012)
    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)
    lo, hi = float(acc.min()), float(acc.max())
    if hi - lo > 1e-5:
        acc = (acc - lo) / (hi - lo)
    return acc


def _add_bokeh_sparks(
    canvas: np.ndarray,
    rng: np.random.Generator,
    count: int,
    color: tuple[float, float, float],
    max_alpha: float,
) -> None:
    """在画布中上与两侧叠加柔焦星火/微尘光斑（避开画面正中人脸焦点）。"""
    if count <= 0 or max_alpha <= 0:
        return
    h, w = canvas.shape[:2]
    scale = min(h, w) / 512.0
    spark_layer = np.zeros((h, w), dtype=np.float32)
    glow_layer = np.zeros((h, w), dtype=np.float32)

    placed = 0
    attempts = 0
    while placed < count and attempts < count * 6:
        attempts += 1
        x = float(rng.uniform(0.05, 0.95) * w)
        y = float(rng.uniform(0.06, 0.78) * h)
        # 略微避开人脸正中核心区，让星火自然散落在两侧与背景中
        dx = (x / w - 0.48) / 0.22
        dy = (y / h - 0.34) / 0.22
        if dx * dx + dy * dy < 0.65 and rng.random() < 0.75:
            continue
        r_core = max(1.2, float(rng.uniform(1.4, 3.8)) * scale)
        intensity = float(rng.uniform(0.45, 1.0)) * max_alpha
        ix, iy = int(round(x)), int(round(y))
        cv2.circle(spark_layer, (ix, iy), max(1, int(round(r_core))), intensity, -1, lineType=cv2.LINE_AA)
        cv2.circle(glow_layer, (ix, iy), max(2, int(round(r_core * 2.6))), intensity * 0.48, -1, lineType=cv2.LINE_AA)
        placed += 1

    sig_core = max(1.0, 1.6 * scale)
    sig_glow = max(3.5, 6.5 * scale)
    spark_layer = cv2.GaussianBlur(spark_layer, (0, 0), sigmaX=sig_core, sigmaY=sig_core)
    glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=sig_glow, sigmaY=sig_glow)
    total = np.clip(spark_layer + glow_layer, 0.0, 1.0)
    col = np.array(color, dtype=np.float32)[None, None, :]
    # 柔和滤色（Screen-like）叠加，光斑亮而不死白
    canvas[:] = canvas * (1.0 - total[:, :, None] * 0.75) + col * total[:, :, None]


@lru_cache(maxsize=32)
def generate_bg_preset(preset: str, width: int, height: int, portrait_tall: bool = False) -> np.ndarray:
    """按尺寸生成并缓存一张《三国志14》风格程序化氛围背景 RGB (H, W, 3) uint8。"""
    key = preset if preset in _PALETTES else BG_PRESET_FALLBACK_TRANSPARENT
    pal = _PALETTES[key]
    w, h = max(16, int(width)), max(16, int(height))
    rng = np.random.default_rng(int(pal["seed"]) + (77 if portrait_tall else 0))

    # 1. 不对称径向主光晕（中心偏上略偏左，贴合头像/半身立绘自然布光）
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(1.0, float(w - 1))
    ny = yy / max(1.0, float(h - 1))
    cx = 0.48
    cy = 0.30 if portrait_tall else 0.36
    rx = 0.72
    ry = 0.68 if portrait_tall else 0.72
    dist = np.sqrt(((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2)

    t1 = np.clip(dist / 0.85, 0.0, 1.0)
    t1 = t1 * t1 * (3.0 - 2.0 * t1)
    t2 = np.clip((dist - 0.55) / 0.95, 0.0, 1.0)
    t2 = t2 * t2 * (3.0 - 2.0 * t2)

    c_center = np.array(pal["center"], dtype=np.float32)[None, None, :]
    c_mid = np.array(pal["mid"], dtype=np.float32)[None, None, :]
    c_edge = np.array(pal["edge"], dtype=np.float32)[None, None, :]

    img = c_center * (1.0 - t1[:, :, None]) + c_mid * t1[:, :, None]
    img = img * (1.0 - t2[:, :, None]) + c_edge * t2[:, :, None]

    # 2. 多尺度油画云烟 / 水墨肌理叠加
    cloud = _fbm_noise(h, w, rng)
    cloud_delta = (cloud - 0.5) * 2.0
    ctint = np.array(pal["cloud_tint"], dtype=np.float32)[None, None, :]
    img += cloud_delta[:, :, None] * ctint + (cloud_delta[:, :, None] * float(pal["cloud_strength"]) * 42.0)

    # 3. 底部轻微压暗增强画卷纵深与人物托底感
    bot_t = np.clip((ny - 0.55) / 0.45, 0.0, 1.0)
    bot_mul = 1.0 - (bot_t * bot_t) * float(pal["bottom_darken"])
    img *= bot_mul[:, :, None]

    # 4. 宣纸细微纤维纹理（仅 parchment 增强横竖纤维感）
    if key == "parchment":
        fiber_x = rng.normal(0.0, 1.0, (h, 1)).astype(np.float32)
        fiber_y = rng.normal(0.0, 1.0, (1, w)).astype(np.float32)
        img += (fiber_x * 1.4 + fiber_y * 0.9)[:, :, None]

    # 5. 柔焦星火/微尘光斑
    _add_bokeh_sparks(
        img,
        rng,
        count=int(pal["sparks"]),
        color=pal["spark_color"],
        max_alpha=float(pal["spark_alpha"]),
    )

    # 6. 极细腻画布颗粒防 BC3/8bit 色带断层
    grain = rng.normal(0.0, float(pal["grain"]), (h, w, 1)).astype(np.float32)
    img += grain

    return np.clip(np.round(img), 0.0, 255.0).astype(np.uint8)


def composite_fg_over_bg(fg_rgba: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """将去污前景 RGBA 按源覆盖公式平滑合成到背景 RGB 上，返回 (H, W, 3) uint8。"""
    a = fg_rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg = fg_rgba[:, :, :3].astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    out = fg * a + bg * (1.0 - a)
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)
