# -*- coding: utf-8 -*-
"""2048 内存直切与半身像/极端高宽比自适应护栏回归测试。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.core.detect_pose import WAIST_TORSO_RATIO, compute_adaptive_split
from src.core.export_2048 import OUT_H, OUT_W, TGT_BOTTOM, build_unit_canvas, render_2048


class TestExport2048Math(unittest.TestCase):
    def test_override_2048_offset_and_scale(self) -> None:
        rgba = np.zeros((900, 600, 4), dtype=np.uint8)
        rgba[100:800, 150:450, :3] = [150, 120, 100]
        rgba[100:800, 150:450, 3] = 255

        def bbox(unit: np.ndarray) -> tuple[int, int, int, int]:
            ys, xs = np.where(unit[:, :, 3] > 0)
            return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

        base, _, _, s0 = build_unit_canvas(rgba)
        same, _, _, _ = build_unit_canvas(rgba, {"dx": 0, "dy": 0, "scale": 1.0})
        self.assertTrue(np.array_equal(base, same), "零微调必须与自动构图逐像素一致")

        moved, _, _, _ = build_unit_canvas(rgba, {"dx": -40, "dy": 60, "scale": 1.0})
        bx, by = bbox(base)[:2], bbox(moved)[:2]
        self.assertEqual((by[0] - bx[0], by[1] - bx[1]), (-40, 60))

        small, _, _, s_small = build_unit_canvas(rgba, {"dx": 0, "dy": 0, "scale": 0.5})
        self.assertAlmostEqual(s_small, s0 * 0.5, places=4)
        b0, b1 = bbox(base), bbox(small)
        self.assertLess(b1[2] - b1[0], (b0[2] - b0[0]) * 0.6)

        # 下移越界时不得写到官方 y>899 留空区
        low, _, bottom, _ = build_unit_canvas(rgba, {"dx": 0, "dy": 300, "scale": 1.0})
        self.assertLessEqual(bottom, TGT_BOTTOM)
        self.assertFalse(low[TGT_BOTTOM + 1 :, :, 3].any())

        out, unit, info = render_2048(rgba, feather_radius=4.0, override_2048={"dx": 0, "dy": 40, "scale": 0.9})
        self.assertEqual(out.shape, (OUT_H, OUT_W, 4))
        self.assertTrue(np.array_equal(unit, build_unit_canvas(rgba, {"dx": 0, "dy": 40, "scale": 0.9})[0]))

        with self.assertRaises(ValueError):
            build_unit_canvas(rgba, {"dx": 5000, "dy": 0, "scale": 1.0})

    def test_half_body_never_overflows_b2_or_empty_lower(self) -> None:
        rgba = np.zeros((900, 700, 4), dtype=np.uint8)
        rgba[60:520, 180:520, :3] = [140, 120, 110]
        rgba[60:520, 180:520, 3] = 255

        out_2048, unit, info = render_2048(rgba, feather_radius=4.0)
        self.assertEqual(out_2048.shape, (OUT_H, OUT_W, 4))
        self.assertEqual(unit.shape, (1024, 640, 4))

        top, bottom = info["content"]
        self.assertGreater(info["B1"], top)
        self.assertGreater(info["B2"], info["B1"])
        self.assertLess(info["B2"], bottom)

        for seg in ("head", "upper", "lower"):
            s0, s1 = info["spans"][seg]
            self.assertIsNotNone(s0, f"{seg} 段起始为空")
            self.assertIsNotNone(s1, f"{seg} 段结束为空")
            self.assertGreaterEqual(s1, s0)

    def test_short_sprite_adaptive_guard(self) -> None:
        unit = np.zeros((1024, 640, 4), dtype=np.uint8)
        unit[300:460, 220:420, :3] = 180
        unit[300:460, 220:420, 3] = 255
        split = compute_adaptive_split(unit, top=300, bottom=459)
        self.assertGreater(split["B1"], 300)
        self.assertGreater(split["B2"], split["B1"])
        self.assertLess(split["B2"], 459)
        self.assertLess(split["ext_head_down"], 100)

    def test_waist_alignment_torso_ratio_and_silhouette_narrowing(self) -> None:
        unit = np.zeros((1024, 640, 4), dtype=np.uint8)
        unit[100:200, 270:370] = [200, 180, 170, 255]
        unit[200:240, 295:345] = [200, 180, 170, 255]
        unit[240:370, 200:440] = [180, 140, 120, 255]
        unit[370:480, 265:375] = [180, 140, 120, 255]
        unit[480:820, 190:450] = [140, 110, 100, 255]
        # 左侧分离飘带（不与躯干相连）
        unit[350:550, 90:150] = [200, 90, 90, 255]

        # 1) 无姿态命中的中轴剪影收腰兜底
        with patch("src.core.detect_pose._detect_rtmo", return_value=None):
            sp_sil = compute_adaptive_split(unit, top=100, bottom=819)
        self.assertEqual(sp_sil["b2_source"], "silhouette_waist")
        self.assertGreaterEqual(sp_sil["B2"], 370)
        self.assertLessEqual(sp_sil["B2"], 485)

        # 2) RTMO 高置信度命中肩+髋：落自然腰 82% 处
        mock_full = {
            "pose_model": "rtmo_s_body7",
            "det_score": 0.98,
            "nose_y": 170.0,
            "nose_score": 0.96,
            "shoulder_y": 260.0,
            "sh_score": 0.99,
            "elbow_y": 410.0,
            "elb_score": 0.95,
            "hip_y": 500.0,
            "hip_score": 0.98,
        }
        with patch("src.core.detect_pose._detect_rtmo", return_value=mock_full):
            sp_pose = compute_adaptive_split(unit, top=100, bottom=819)
        self.assertEqual(sp_pose["b2_source"], "rtmo_waist")
        self.assertEqual(sp_pose["pose_model"], "rtmo_s_body7")
        expected_b2 = 260.0 + WAIST_TORSO_RATIO * (500.0 - 260.0)
        self.assertAlmostEqual(sp_pose["B2"], expected_b2, delta=0.1)

        # 3) 半身像髋部置信度不足 (hip_score < 0.60) 时改走手肘+肩鼻距推算自然腰线
        mock_half = {**mock_full, "hip_score": 0.20}
        with patch("src.core.detect_pose._detect_rtmo", return_value=mock_half):
            sp_half = compute_adaptive_split(unit, top=100, bottom=819)
        self.assertEqual(sp_half["b2_source"], "rtmo_torso_est")
        self.assertGreater(sp_half["B2"], 390.0)
        self.assertLess(sp_half["B2"], 480.0)

    def test_render_2048_preserves_orig_bg_rgb_across_three_tiles(self) -> None:
        from src.core.export_2048 import TGT_BOTTOM, TILE_ACTIVE_W

        src_rgb = np.full((900, 700, 3), [65, 135, 195], dtype=np.uint8)
        src_rgb[60:520, 180:520] = [200, 110, 90]
        matte = np.zeros((900, 700, 4), dtype=np.uint8)
        matte[60:520, 180:520] = [200, 110, 90, 255]

        out_bg, _, _ = render_2048(matte, feather_radius=4.0, src_rgb=src_rgb, keep_bg=True)
        # 底部与右侧留空区必须全零 (与官方 2048x1024 边界一致)
        self.assertTrue(np.all(out_bg[TGT_BOTTOM + 1 :, :, :] == 0))
        self.assertTrue(np.all(out_bg[:, TILE_ACTIVE_W:, :] == 0))
        # 三块有效区内 alpha==0 的背景像素必须保留原图背景色，不能全黑
        active = out_bg[: TGT_BOTTOM + 1, :TILE_ACTIVE_W]
        a0_rgb = active[:, :, :3][active[:, :, 3] == 0]
        self.assertGreater(len(a0_rgb), 100000)
        self.assertGreater(float((a0_rgb.max(axis=1) > 100).mean()), 0.95)
        # 且三块左上角 (背景区) 均为蓝色原背景而非纯黑
        for x_check in (10, 645, 1285):
            self.assertEqual(int(out_bg[15, x_check, 3]), 0)
            self.assertGreater(int(out_bg[15, x_check, 2]), 160)

        # 关闭 keep_bg 时退回透明区清零
        out_black, _, _ = render_2048(matte, feather_radius=4.0, src_rgb=src_rgb, keep_bg=False)
        self.assertTrue(np.all(out_black[:, :, :3][out_black[:, :, 3] == 0] == 0))

        # 指定内置古风预设（即使未传 src_rgb）也必须把三块有效区填满非黑氛围底
        out_ember, _, _ = render_2048(matte, feather_radius=4.0, src_rgb=None, bg_preset="ember_gold")
        self.assertTrue(np.all(out_ember[TGT_BOTTOM + 1 :, :, :] == 0))
        self.assertTrue(np.all(out_ember[:, TILE_ACTIVE_W:, :] == 0))
        act_e = out_ember[: TGT_BOTTOM + 1, :TILE_ACTIVE_W]
        a0_e = act_e[:, :, :3][act_e[:, :, 3] == 0]
        self.assertGreater(float((a0_e.max(axis=1) > 20).mean()), 0.95)
        # 烽火金霞偏暖红金：R 均值应明显大于 B 均值
        self.assertGreater(float(a0_e[:, 0].mean()), float(a0_e[:, 2].mean()) + 20.0)


if __name__ == "__main__":
    unittest.main()
