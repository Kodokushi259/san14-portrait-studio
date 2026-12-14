# -*- coding: utf-8 -*-
"""2048 呼吸三段（头 / 上身 / 下身）二维权重图：参照官方原版手绘分层。

官方 2048 贴图（对 150 套原版统计）的分层规律：
- 头部层只含头（头发 / 帽子 / 发带），下沿是下巴下方的圆弧软边，羽化约 33px；
- 举过颈线的手、长枪、鱼竿等归上身层，随身体一起动；上身层在脸后面是空的；
- 腰部可见接缝（上身层淡出处）约在肩到髋 78% 处，上身淡出约 42px，下身层在接缝上方约 55px 处已实心垫底。

头部区域用分水岭在 alpha 前景上竞争：种子一是脸部核心（RTMO 鼻 / 眼 / 耳），
种子二是颈线下方一条横带加上肩→肘→腕的手臂胶囊。没有可靠脸部关键点时退回水平切。
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

FACE_KP = (0, 1, 2, 3, 4)  # 鼻、左右眼、左右耳
FACE_SCORE_MIN = 0.35
ARM_SCORE_MIN = 0.40
ARM_CHAINS = ((5, 7, 9), (6, 8, 10))  # 肩 -> 肘 -> 腕
FG_TH = 8


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _row_ramp(height: int, y0: float, y1: float) -> np.ndarray:
    """逐行权重：y<=y0 为 0，y>=y1 为 1，中间 smoothstep。"""
    y = np.arange(height, dtype=np.float32)
    if y1 <= y0:
        return (y >= y0).astype(np.float32)
    return _smoothstep((y - y0) / float(y1 - y0)).astype(np.float32)


def _head_region_pose(
    alpha: np.ndarray,
    kps: list[list[float]] | None,
    cand_bottom: int,
    d_ns: float,
) -> np.ndarray | None:
    """分水岭求头部区域（布尔图）；脸部关键点不足时返回 None。"""
    if not kps or len(kps) < 11:
        return None
    k = np.asarray(kps, dtype=np.float32)
    face = [i for i in FACE_KP if k[i, 2] >= FACE_SCORE_MIN]
    if 0 not in face or len(face) < 3:
        return None
    h, w = alpha.shape
    cx = float(np.mean(k[face, 0]))
    cy = float(np.mean(k[face, 1]))
    if not (0 <= cx < w and 0 <= cy < cand_bottom):
        return None
    d = max(20.0, float(d_ns))

    fg = alpha > FG_TH
    cand = np.zeros_like(fg)
    cand[:cand_bottom] = fg[:cand_bottom]
    band_lo, band_hi = cand_bottom, min(h, cand_bottom + 6)

    markers = np.zeros((h, w), dtype=np.int32)
    # 种子二：颈线下方横带 + 手臂胶囊（先画，脸部种子后画以优先）
    markers[band_lo:band_hi][fg[band_lo:band_hi]] = 2
    arm = np.zeros((h, w), dtype=np.uint8)
    thick = max(6, int(round(0.28 * d)))
    for chain in ARM_CHAINS:
        pts = [(int(round(k[i, 0])), int(round(k[i, 1]))) for i in chain if k[i, 2] >= ARM_SCORE_MIN]
        if len(pts) < 2:
            continue
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(arm, p, q, 1, thickness=thick)
        cv2.circle(arm, pts[-1], max(6, int(round(0.30 * d))), 1, thickness=-1)
    keep_away = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(keep_away, (int(round(cx)), int(round(cy))), (int(round(0.75 * d)), int(round(0.85 * d))), 0, 0, 360, 1, -1)
    arm_seed = (arm > 0) & cand & (keep_away == 0)
    markers[arm_seed] = 2

    core = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(core, (int(round(cx)), int(round(cy))), (max(4, int(round(0.35 * d))), max(4, int(round(0.45 * d)))), 0, 0, 360, 1, -1)
    core_seed = (core > 0) & cand
    if not core_seed.any():
        return None
    markers[core_seed] = 1

    # 前景先淹（0），背景最后淹（255）：标签只沿人物内部连通扩张，不会隔空跳到别的部件
    img = np.where(fg, 0, 255).astype(np.uint8)
    cv2.watershed(cv2.merge([img, img, img]), markers)
    head = (markers == 1) & cand
    # 去掉与脸部核心不连通的碎块（隔着背景被分到头部的武器尖 / 飘带末梢）
    n, lab = cv2.connectedComponents(head.astype(np.uint8), connectivity=8)
    if n > 2:
        core_labels = set(np.unique(lab[core_seed]).tolist()) - {0}
        head = np.isin(lab, list(core_labels))
    return head if head.any() else None


def build_segment_weights(unit_rgba: np.ndarray, split: dict[str, Any]) -> dict[str, Any]:
    """返回 head / upper / lower 三张 (1024, 640) float32 权重图与 mode（"pose" 或 "line"）。

    合成顺序为 下身 → 上身 → 头；任一像素至少有一层权重为 1，静止时不会出现透明空洞。
    """
    alpha = unit_rgba[:, :, 3]
    h, w = alpha.shape
    b1, b2 = float(split["B1"]), float(split["B2"])
    head_fade = float(split["head_fade"])
    cand_bottom = int(np.clip(round(b1 + split["ext_head_down"]), 1, h - 1))

    head_mask = _head_region_pose(alpha, split.get("pose_kps"), cand_bottom, float(split.get("d_ns") or 0.0))
    mode = "pose"
    if head_mask is None:
        mode = "line"
        head_mask = np.zeros((h, w), dtype=bool)
        head_mask[: int(round(b1 + split["ext_head_down"] - head_fade))] = True

    # 头部层：区域内为 1，向外按距离羽化 head_fade；上身层：只在头与身体相接处向里 head_fade 后挖空
    # （距离按“非头部的人物前景”算，头发外轮廓贴着背景处上身层直接为空，头动时不会留下发丝残影）
    fg = alpha > FG_TH
    outside = (~head_mask).astype(np.uint8)
    dist_out = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    body = fg & ~head_mask
    dist_in = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    w_head = np.where(head_mask, 1.0, 1.0 - _smoothstep(dist_out / head_fade)).astype(np.float32)
    w_up_top = np.where(head_mask, 1.0 - _smoothstep(dist_in / head_fade), 1.0).astype(np.float32)

    # 腰部：B2 为可见接缝中心；上身层在 B2±fade/2 淡出，下身层提前 lo_under 实心垫底
    up_fade = float(split["up_fade"])
    up_end = 1.0 - _row_ramp(h, b2 - up_fade / 2.0, b2 + up_fade / 2.0)
    lo_solid = b2 - up_fade / 2.0 - float(split["lo_under"])
    lo_start = max(b1 + head_fade, lo_solid - float(split["lo_ramp"]))
    lo_solid = max(lo_solid, lo_start + 1.0)
    w_lo_row = _row_ramp(h, lo_start, lo_solid)

    w_up = w_up_top * up_end[:, None]
    w_lo = np.repeat(w_lo_row[:, None], w, axis=1)
    return {"head": w_head, "upper": w_up.astype(np.float32), "lower": w_lo, "mode": mode}
