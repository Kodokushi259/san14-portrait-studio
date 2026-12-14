# -*- coding: utf-8 -*-
"""2048 三段二维分层（官方式头形遮罩）回归测试：举手 / 武器归上身、脸后上身挖空、静止合成无空洞。"""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.core.split_masks import build_segment_weights


def _figure() -> tuple[np.ndarray, list[list[float]]]:
    """640x1024 单块：头(圆) + 躯干 + 右臂从肩部举过头顶（手在头右上方，和头隔开）。"""
    a = np.zeros((1024, 640), np.uint8)
    cv2.circle(a, (300, 200), 70, 255, -1)  # 头
    cv2.rectangle(a, (275, 260), (325, 330), 255, -1)  # 脖子
    cv2.rectangle(a, (170, 320), (430, 899), 255, -1)  # 躯干
    cv2.line(a, (420, 340), (470, 230), 255, 40)  # 上臂
    cv2.line(a, (470, 230), (480, 90), 255, 34)  # 前臂举过头顶
    cv2.circle(a, (480, 80), 26, 255, -1)  # 手
    cv2.line(a, (480, 80), (500, 10), 255, 10)  # 手里的长枪
    rgba = np.zeros((1024, 640, 4), np.uint8)
    rgba[..., :3] = 160
    rgba[..., 3] = a
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps[0] = [300, 215, 0.9]  # 鼻
    kps[1], kps[2] = [280, 190, 0.9], [320, 190, 0.9]  # 眼
    kps[3], kps[4] = [250, 200, 0.8], [350, 200, 0.8]  # 耳
    kps[5], kps[6] = [200, 340, 0.9], [420, 340, 0.9]  # 肩
    kps[8] = [470, 230, 0.8]  # 右肘
    kps[10] = [480, 85, 0.8]  # 右腕
    return rgba, kps


def _split(kps: list[list[float]] | None) -> dict:
    d_ns = 125.0
    return {
        "B1": 215 + 0.5 * d_ns,
        "B2": 650.0,
        "ext_head_down": int(round(0.95 * d_ns)),
        "head_fade": 34,
        "up_fade": 44,
        "lo_under": 56,
        "lo_ramp": 48,
        "d_ns": d_ns,
        "pose_kps": kps,
    }


class TestSplitMasks(unittest.TestCase):
    def test_raised_arm_and_weapon_go_to_upper(self) -> None:
        rgba, kps = _figure()
        w = build_segment_weights(rgba, _split(kps))
        self.assertEqual(w["mode"], "pose")
        h, u, lo = w["head"], w["upper"], w["lower"]
        # 脸：头部层实心、上身层挖空（官方上身层在脸后为空）
        self.assertGreater(h[200, 300], 0.99)
        self.assertLess(u[200, 300], 0.01)
        # 举过头顶的手、前臂和长枪：归上身层
        for y, x in ((80, 480), (150, 476), (20, 497)):
            self.assertLess(h[y, x], 0.01, (y, x))
            self.assertGreater(u[y, x], 0.99, (y, x))
        # 肩膀在颈线候选区内也归上身
        self.assertLess(h[330, 190], 0.01)
        # 头顶外轮廓（贴背景、远离身体）处上身层为空，避免头动时留下发丝残影
        self.assertLess(u[135, 300], 0.01)
        # 腰部：B2 上方上身实心，下方下身实心
        self.assertGreater(u[600, 300], 0.99)
        self.assertGreater(lo[700, 300], 0.99)
        self.assertLess(u[700, 300], 0.01)

    def test_static_composite_has_no_holes(self) -> None:
        rgba, kps = _figure()
        for k in (kps, None):
            w = build_segment_weights(rgba, _split(k))
            h, u, lo = w["head"], w["upper"], w["lower"]
            comp = h + (1 - h) * (u + (1 - u) * lo)
            fg = rgba[..., 3] > 0
            self.assertGreaterEqual(float(comp[fg].min()), 0.999, w["mode"])

    def test_falls_back_to_horizontal_line_without_face_keypoints(self) -> None:
        rgba, kps = _figure()
        for bad in (None, [[0.0, 0.0, 0.0]] * 17):
            w = build_segment_weights(rgba, _split(bad))
            self.assertEqual(w["mode"], "line")
            # 水平切：同一行头部权重处处相同
            row = w["head"][100]
            self.assertTrue(np.allclose(row, row[0]))
            self.assertGreater(w["head"][80, 480], 0.99)  # 线模式下举过头的手仍在头部层（旧行为）


if __name__ == "__main__":
    unittest.main()
