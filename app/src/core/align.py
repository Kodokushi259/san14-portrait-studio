# -*- coding: utf-8 -*-
"""规范画布对齐模块：将原图与蒙版按人脸/内容框对齐到 1600x2704（纯内存流转）。"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.core.alpha_utils import ALPHA_TH
from src.core.detect_face import detect_face_anchor
from src.core.model_manager import ModelManager

CANON_W, CANON_H = 1600, 2704
TF_S = 0.539
TF_OX, TF_OY = 325.0, 89.0
TGT_CX512, TGT_CY512, TGT_BOX512 = 241.5, 172.5, 192.0
SMAX_FLOOR = 0.15

TGT_CX = TF_OX + TGT_CX512 / TF_S
TGT_CY = TF_OY + TGT_CY512 / TF_S
TGT_BOX = TGT_BOX512 / TF_S


def _content_bbox(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(alpha > ALPHA_TH)
    if not len(ys):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def align_portrait(
    rgb: np.ndarray,
    matte_rgba: np.ndarray,
    face_override: dict[str, float] | None = None,
    manager: ModelManager | None = None,
    keep_bg: bool = True,
) -> dict[str, Any]:
    """将抠图 RGBA 与原图背景同步对齐到 1600x2704 规范画布。"""
    h, w = rgb.shape[:2]
    alpha = matte_rgba[:, :, 3]
    bbox = _content_bbox(alpha)

    det: dict[str, Any] | None = None
    if face_override and all(k in face_override for k in ("cx", "cy", "box")):
        det = {
            "cx": float(face_override["cx"]),
            "cy": float(face_override["cy"]),
            "box": float(face_override["box"]),
            "method": "manual",
            "conf": 1.0,
        }
    else:
        det = detect_face_anchor(rgb[:, :, :3], alpha=alpha, manager=manager)

    degraded = det is None
    if degraded:
        cl, ct, cr, cb = bbox if bbox is not None else (0, 0, w - 1, h - 1)
        pw, ph = max(1, cr - cl + 1), max(1, cb - ct + 1)
        scale = float(np.clip(min((CANON_H * 0.94) / ph, (CANON_W * 0.90) / pw), 0.01, 5.0))
        tx = TGT_CX - ((cl + cr) / 2.0) * scale
        ty = (CANON_H - ph * scale) / 2.0 - ct * scale
        method = "degraded_bbox"
        used_anchor = None
    else:
        ax, ay, fb = float(det["cx"]), float(det["cy"]), float(det["box"])
        scale = TGT_BOX / max(1.0, fb)
        method = str(det.get("method", "auto"))
        used_anchor = {"cx": round(ax, 1), "cy": round(ay, 1), "box": round(fb, 1)}

        if bbox is not None:
            cl, ct, cr, cb = bbox
            lim = []
            if ay - ct > 1:
                lim.append((TGT_CY - 2) / (ay - ct))
            if cb - ay > 1:
                lim.append((CANON_H - TGT_CY - 2) / (cb - ay))
            if ax - cl > 1:
                lim.append((TGT_CX - 2) / (ax - cl))
            if cr - ax > 1:
                lim.append((CANON_W - TGT_CX - 2) / (cr - ax))
            if lim:
                smax = min(lim)
                if smax < SMAX_FLOOR:
                    # 检测框极端异常时退回包围盒降级，避免出空图或米粒图
                    pw, ph = max(1, cr - cl + 1), max(1, cb - ct + 1)
                    scale = float(np.clip(min((CANON_H * 0.94) / ph, (CANON_W * 0.90) / pw), 0.01, 5.0))
                    tx = TGT_CX - ((cl + cr) / 2.0) * scale
                    ty = (CANON_H - ph * scale) / 2.0 - ct * scale
                    method = "degraded_guard"
                    degraded = True
                else:
                    if scale > smax:
                        scale = smax
                    tx = TGT_CX - ax * scale
                    ty = TGT_CY - ay * scale
            else:
                tx = TGT_CX - ax * scale
                ty = TGT_CY - ay * scale
        else:
            tx = TGT_CX - ax * scale
            ty = TGT_CY - ay * scale

    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    # 使用 Pillow RGBA 预乘缩放，避免 cv2.resize 把 alpha=0 的纯黑像素混入发丝/边缘
    scaled_matte = np.array(
        Image.fromarray(matte_rgba, "RGBA").resize((sw, sh), Image.LANCZOS),
        dtype=np.uint8,
    )

    x0, y0 = int(round(tx)), int(round(ty))
    cxs, cys = max(0, x0), max(0, y0)
    cxe, cye = min(CANON_W, x0 + sw), min(CANON_H, y0 + sh)

    canvas_matte = np.zeros((CANON_H, CANON_W, 4), dtype=np.uint8)
    if cxe > cxs and cye > cys:
        canvas_matte[cys:cye, cxs:cxe] = scaled_matte[cys - y0 : cye - y0, cxs - x0 : cxe - x0]

    if keep_bg:
        scaled_rgb = np.array(
            Image.fromarray(rgb[:, :, :3], "RGB").resize((sw, sh), Image.LANCZOS),
            dtype=np.uint8,
        )
        canvas_bg = np.zeros((CANON_H, CANON_W, 4), dtype=np.uint8)
        canvas_bg[:, :, 3] = 255
        if cxe > cxs and cye > cys:
            canvas_bg[cys:cye, cxs:cxe, :3] = scaled_rgb[cys - y0 : cye - y0, cxs - x0 : cxe - x0]
            # 边缘像素延展填充画布外框，避免 512 裁切或拖曳缩小时顶部/侧边出现黑条
            if cys > 0:
                canvas_bg[:cys, cxs:cxe, :3] = canvas_bg[cys : cys + 1, cxs:cxe, :3]
            if cye < CANON_H:
                canvas_bg[cye:, cxs:cxe, :3] = canvas_bg[cye - 1 : cye, cxs:cxe, :3]
            if cxs > 0:
                canvas_bg[:, :cxs, :3] = canvas_bg[:, cxs : cxs + 1, :3]
            if cxe < CANON_W:
                canvas_bg[:, cxe:, :3] = canvas_bg[:, cxe - 1 : cxe, :3]
        m512_canvas = canvas_bg
    else:
        m512_canvas = canvas_matte

    return {
        "m512_rgba": m512_canvas,
        "aligned_matte": canvas_matte,
        "has_bg": bool(keep_bg),
        "method": method,
        "degraded": degraded,
        "anchor": used_anchor,
        "scale": round(float(scale), 4),
    }
