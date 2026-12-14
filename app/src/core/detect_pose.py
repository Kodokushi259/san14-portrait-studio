# -*- coding: utf-8 -*-
"""人体姿态与呼吸切分线 B1/B2 检测（RTMO Body7 单阶段全图姿态 + 半身躯干估算 + 剪影兜底）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.core.alpha_utils import ALPHA_TH
from src.core.model_manager import ModelManager, get_model_manager
from src.matting.registry import resolve_pose_model
from src.paths import DETECT_MODELS_DIR

# COCO-17 关键点索引（RTMO Body7 输出格式）
NOSE, LS, RS, LELB, RELB, LHIP, RHIP = 0, 5, 6, 7, 8, 11, 12
DET_SCORE_MIN = 0.25
NOSE_SCORE_MIN = 0.35
SH_SCORE_MIN = 0.45
ELB_SCORE_MIN = 0.45
HIP_SCORE_MIN = 0.60
# B2 = 上身层淡出（可见腰部接缝）中心。对 150 套官方原版统计：接缝中位数在肩到髋 78% 处；
# 髋不在画内时在肩下 2.0 倍肩鼻距、肘下 0.7 倍肩鼻距；全无姿态时在 B1 到人物底部 69% 处
WAIST_TORSO_RATIO = 0.78
WAIST_BELOW_SH_DNS = 2.0
WAIST_BELOW_ELB_DNS = 0.7
FALLBACK_SEAM_FRAC = 0.69
# 头部候选区下沿 = B1 + 1.25 倍肩鼻距：分水岭边界落在下巴下方。对官方扫 0.95/1.25/1.55，
# 1.25 时头部层下沿与官方的中位误差最小（-0.11 倍肩鼻距），误把衣领划进头部的比例几乎不变
HEAD_CAND_BELOW_B1_DNS = 1.25


def _compose_neutral_gray(img: np.ndarray) -> np.ndarray:
    """将带透明通道的 RGBA 合成到中性灰底，避免纯黑透明背景吞掉深色衣摆/发丝轮廓。"""
    if img.ndim == 3 and img.shape[2] >= 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        return np.clip(rgb * a + 148.0 * (1.0 - a), 0.0, 255.0).astype(np.uint8)
    return img[:, :, :3]


def _detect_rtmo(
    img: np.ndarray,
    pose_model_id: str | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any] | None:
    """使用 RTMO Body7 (640x640 单阶段 ONNX) 检测主人物全身/半身关键点，无中心空间偏置。"""
    spec = resolve_pose_model(pose_model_id)
    if spec is None:
        return None
    model_path = DETECT_MODELS_DIR / spec["filename"]
    if not model_path.is_file():
        return None

    mgr = manager or get_model_manager()
    sess = mgr.get_detect_session(f"pose_{spec['id']}", model_path)

    rgb = _compose_neutral_gray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h0, w0 = bgr.shape[:2]
    if h0 <= 0 or w0 <= 0:
        return None

    # OpenMMLab BottomupResize 标准预处理：等比缩放至 640x640 左上对齐 + BGR 114 填充，不转 RGB
    r = min(640.0 / float(w0), 640.0 / float(h0))
    nw, nh = max(1, int(round(w0 * r))), max(1, int(round(h0 * r)))
    rs = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canv = np.full((640, 640, 3), 114, dtype=np.uint8)
    canv[:nh, :nw] = rs
    x = canv.transpose(2, 0, 1)[None].astype(np.float32)

    dets, kps = sess.run(None, {sess.get_inputs()[0].name: x})
    d = dets[0]
    if d.shape[0] == 0:
        return None

    scores = d[:, 4]
    areas = np.maximum(1.0, (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))
    best_idx = int(np.argmax(scores * np.sqrt(areas)))
    det_score = float(scores[best_idx])
    if det_score < DET_SCORE_MIN:
        return None

    kp = kps[0, best_idx].copy()
    kp[:, :2] /= r

    nose_y, nose_s = float(kp[NOSE, 1]), float(kp[NOSE, 2])
    sh_y = 0.5 * (float(kp[LS, 1]) + float(kp[RS, 1]))
    sh_s = min(float(kp[LS, 2]), float(kp[RS, 2]))
    elb_y = 0.5 * (float(kp[LELB, 1]) + float(kp[RELB, 1]))
    elb_s = min(float(kp[LELB, 2]), float(kp[RELB, 2]))
    hip_y = 0.5 * (float(kp[LHIP, 1]) + float(kp[RHIP, 1]))
    hip_s = min(float(kp[LHIP, 2]), float(kp[RHIP, 2]))

    return {
        "pose_model": spec["id"],
        "det_score": det_score,
        "kps": kp[:, :3].astype(float).tolist(),  # COCO-17 [x, y, score]（单块画布坐标）
        "nose_y": nose_y,
        "nose_score": nose_s,
        "shoulder_y": sh_y,
        "sh_score": sh_s,
        "elbow_y": elb_y,
        "elb_score": elb_s,
        "hip_y": hip_y,
        "hip_score": hip_s,
    }


def _silhouette_neck_y(alpha: np.ndarray, top: int, bottom: int) -> float | None:
    """剪影窄颈兜底：在人物顶部 12%~42% 区间搜索水平最窄行作为颈线参考。"""
    span = bottom - top
    if span < 80:
        return None
    y_lo = top + int(round(span * 0.12))
    y_hi = top + int(round(span * 0.42))
    widths = (alpha[y_lo : y_hi + 1] > ALPHA_TH).sum(axis=1)
    if widths.size == 0 or int(widths.max()) <= 0:
        return None
    min_idx = int(np.argmin(widths))
    if widths[min_idx] == 0:
        return None
    return float(y_lo + min_idx)


def _central_run_width(row_mask: np.ndarray, cx: int) -> float:
    """只统计穿过躯干中轴线 cx 的连续前景段宽度，排除左右分离的飘带/长发/武器干扰。"""
    w = int(row_mask.shape[0])
    if w == 0 or not row_mask.any():
        return 0.0
    c = int(np.clip(cx, 0, w - 1))
    if not row_mask[c]:
        xs = np.where(row_mask)[0]
        c = int(xs[int(np.argmin(np.abs(xs - c)))])
    l = c
    while l > 0 and row_mask[l - 1]:
        l -= 1
    r = c
    while r + 1 < w and row_mask[r + 1]:
        r += 1
    return float(r - l + 1)


def _silhouette_waist_y(alpha: np.ndarray, b1: float, top: int, bottom: int, w_min: float) -> float | None:
    """剪影收腰兜底：沿躯干中轴连续前景段在颈线下方平滑搜索显著收窄的腰围行。"""
    rem = bottom - b1
    if rem < max(120.0, w_min * 1.4):
        return None
    y_lo = int(round(b1 + rem * 0.26))
    y_hi = int(round(b1 + rem * 0.62))
    if y_hi <= y_lo + 12:
        return None

    ny0 = max(top, int(round(b1)) - 15)
    ny1 = min(bottom, int(round(b1)) + 25)
    nxs = np.where(alpha[ny0 : ny1 + 1] > ALPHA_TH)[1]
    cx = int(round(float(np.median(nxs)))) if nxs.size else alpha.shape[1] // 2

    mask_band = alpha[y_lo : y_hi + 1] > ALPHA_TH
    raw_w = np.array([_central_run_width(mask_band[i], cx) for i in range(mask_band.shape[0])], dtype=np.float32)
    if float(raw_w.max()) <= 0:
        return None

    k = 15
    smooth_w = np.convolve(raw_w, np.ones(k, dtype=np.float32) / float(k), mode="same")
    margin = min(7, len(smooth_w) // 4)
    inner = smooth_w[margin : len(smooth_w) - margin] if len(smooth_w) > 2 * margin + 4 else smooth_w
    if inner.size == 0:
        return None
    min_pos = int(np.argmin(inner)) + (margin if inner is not smooth_w else 0)
    min_w = float(smooth_w[min_pos])
    peak_w = float(np.percentile(smooth_w, 85))
    if peak_w <= 10.0 or min_w <= 4.0 or min_w > peak_w * 0.92:
        return None
    return float(y_lo + min_pos)


def compute_adaptive_split(
    unit_rgba: np.ndarray,
    top: int,
    bottom: int,
    b1_override: float | None = None,
    b2_override: float | None = None,
    pose_model_id: str | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any]:
    """计算 2048 呼吸切分线 B1(颈)/B2(腰) 与自适应延伸参数，杜绝半身像越界或空段。"""
    span = max(1, int(bottom) - int(top))
    scale_h = min(1.0, span / 880.0)

    # 过渡带宽度取官方中位数（满幅人物）：头部羽化 33px、上身淡出 42px、下身提前垫底 55px、下身淡入 49px
    ext_head_down = max(24, int(round(100.0 * scale_h)))
    head_fade = max(12, int(round(34.0 * scale_h)))
    up_fade = max(16, int(round(44.0 * scale_h)))
    lo_under = max(20, int(round(56.0 * scale_h)))
    lo_ramp = max(16, int(round(48.0 * scale_h)))
    w_min = max(40, int(round(150.0 * scale_h)))
    min_head = max(16, int(round(0.08 * span)))
    min_tail = max(20, int(round(0.10 * span)))

    pose = _detect_rtmo(unit_rgba, pose_model_id=pose_model_id, manager=manager)
    used_pose_model = pose.get("pose_model", "") if pose else ""
    source = "fallback_ratio"
    pose_note = ""

    if b1_override is not None:
        b1 = float(b1_override)
        source = "manual"
    elif (
        pose is not None
        and pose["nose_score"] >= NOSE_SCORE_MIN
        and pose["sh_score"] >= SH_SCORE_MIN
        and pose["shoulder_y"] > pose["nose_y"]
        and top < pose["shoulder_y"] < bottom
    ):
        b1 = pose["nose_y"] + 0.5 * (pose["shoulder_y"] - pose["nose_y"])
        source = "rtmo"
        pose_note = f"{used_pose_model} nose={pose['nose_y']:.1f} sh={pose['shoulder_y']:.1f}"
    else:
        neck = _silhouette_neck_y(unit_rgba[:, :, 3], top, bottom)
        if neck is not None:
            b1 = neck
            source = "silhouette_neck"
            pose_note = f"neck={neck:.1f}"
        else:
            b1 = top + 0.32 * span
            source = "fallback_ratio"

    max_b2 = float(bottom - min_tail)
    b2: float | None = None
    b2_source = "fallback_ratio"
    pose_sh_ok = pose is not None and pose["sh_score"] >= SH_SCORE_MIN and pose["shoulder_y"] > pose["nose_y"]
    d_ns = max(12.0, pose["shoulder_y"] - pose["nose_y"]) if pose_sh_ok else max(25.0, span * 0.14)

    if b2_override is not None:
        b2 = float(b2_override)
        b2_source = "manual"
    else:

        # 1) 优先：RTMO 高置信度髋部真正在画内（落肩到髋 82% 自然腰线）
        if (
            pose is not None
            and pose["hip_score"] >= HIP_SCORE_MIN
            and pose["sh_score"] >= SH_SCORE_MIN
            and pose["hip_y"] > pose["shoulder_y"] + 0.8 * d_ns
            and pose["hip_y"] <= float(bottom) + 25.0
        ):
            waist_est = pose["shoulder_y"] + WAIST_TORSO_RATIO * (pose["hip_y"] - pose["shoulder_y"])
            if (b1 + w_min) <= waist_est <= max_b2:
                b2 = waist_est
                b2_source = "rtmo_waist"
            elif (b1 + w_min) <= pose["hip_y"] <= max_b2:
                b2 = pose["hip_y"]
                b2_source = "rtmo_waist"

        # 2) 次选：无可靠髋点（半身/大胸像），用手肘 + 肩鼻距推算自然腰线
        if (
            b2 is None
            and pose is not None
            and pose["sh_score"] >= SH_SCORE_MIN
            and top < pose["shoulder_y"] < bottom
        ):
            waist_ns = pose["shoulder_y"] + WAIST_BELOW_SH_DNS * d_ns
            if (
                pose["elb_score"] >= ELB_SCORE_MIN
                and (pose["shoulder_y"] + 0.6 * d_ns) <= pose["elbow_y"] <= (pose["shoulder_y"] + 2.6 * d_ns)
            ):
                waist_est = 0.45 * waist_ns + 0.55 * (pose["elbow_y"] + WAIST_BELOW_ELB_DNS * d_ns)
            else:
                waist_est = waist_ns
            if (b1 + w_min) <= waist_est <= max_b2:
                b2 = waist_est
                b2_source = "rtmo_torso_est"

        # 3) 第三级：沿躯干中轴连续剪影寻找收腰
        if b2 is None:
            sil_w = _silhouette_waist_y(unit_rgba[:, :, 3], b1, top, bottom, w_min)
            if sil_w is not None and (b1 + w_min) <= sil_w <= max_b2:
                b2 = sil_w
                b2_source = "silhouette_waist"

        # 4) 最终兜底：自适应比例
        if b2 is None:
            b2 = b1 + (bottom - b1) * FALLBACK_SEAM_FRAC
            b2_source = "fallback_ratio"

    if max_b2 <= top + min_head + 1:
        b1 = float(top + span * 0.33)
        b2 = float(top + span * 0.66)
    else:
        b1 = float(np.clip(b1, top + min_head, max(top + min_head, max_b2 - w_min)))
        b2 = float(np.clip(b2, b1 + min(w_min, max(10.0, max_b2 - b1)), max_b2))
        if b2 <= b1:
            b2 = min(float(bottom - 1), b1 + max(10.0, (bottom - b1) * 0.5))

    # 有可靠脸部 + 肩部关键点时按肩鼻距放大头部候选区（供 split_masks 分水岭定头形），并给上身留出空间
    if pose_sh_ok and pose["nose_score"] >= NOSE_SCORE_MIN:
        ext_head_down = int(np.clip(round(HEAD_CAND_BELOW_B1_DNS * d_ns), 24, 220))
    ext_head_down = int(max(12, min(ext_head_down, b2 - up_fade / 2.0 - b1 - 8.0)))

    return {
        "B1": round(b1, 2),
        "B2": round(b2, 2),
        "source": source,
        "b2_source": b2_source,
        "pose_model": used_pose_model,
        "pose_note": pose_note,
        "ext_head_down": ext_head_down,
        "head_fade": head_fade,
        "up_fade": up_fade,
        "lo_under": lo_under,
        "lo_ramp": lo_ramp,
        "d_ns": round(float(d_ns), 2),
        "pose_kps": [[round(float(x), 1), round(float(y), 1), round(float(s), 3)] for x, y, s in pose["kps"]] if pose and pose.get("kps") else None,
        "w_min": w_min,
        "scale_h": round(scale_h, 3),
    }
