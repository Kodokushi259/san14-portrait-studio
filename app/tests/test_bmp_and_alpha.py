# -*- coding: utf-8 -*-
"""BMP 32bit 规格、OpenCV 去污 LUT、常值边界羽化与透明判定单元测试。"""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.app.output_library import load_output_set
from src.core.alpha_utils import bottom_fade, decon_and_clear_rgb, detect_existing_alpha, feather_alpha
from src.core.bmp_io import EXPECTED_SIZES, read_bmp32, save_bmp32
from src.paths import CACHE_DIR, DETECT_MODELS_DIR, load_cascade_memory


def _encode_bitfields_bmp32(
    rgba: np.ndarray,
    *,
    dib_size: int = 124,
    masks: tuple[int, int, int, int] = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000),
    top_down: bool = False,
    include_alpha_mask_v1: bool = False,
) -> bytes:
    """构造 32-bit BI_BITFIELDS (comp=3) BMP，覆盖 Photoshop V5/V4/V1 常见导出变体。"""
    h, w = rgba.shape[:2]
    r_m, g_m, b_m, a_m = masks

    def _shift(m: int) -> int:
        return (m & -m).bit_length() - 1 if m else 0

    rows = rgba if top_down else rgba[::-1]
    u32 = (
        (rows[:, :, 0].astype(np.uint32) << _shift(r_m))
        | (rows[:, :, 1].astype(np.uint32) << _shift(g_m))
        | (rows[:, :, 2].astype(np.uint32) << _shift(b_m))
    )
    if a_m:
        u32 = u32 | (rows[:, :, 3].astype(np.uint32) << _shift(a_m))
    pix = np.ascontiguousarray(u32.astype("<u4")).tobytes()

    if dib_size == 40:
        extra = struct.pack("<4I", r_m, g_m, b_m, a_m) if include_alpha_mask_v1 else struct.pack("<3I", r_m, g_m, b_m)
    else:
        assert dib_size >= 56
        extra = struct.pack("<4I", r_m, g_m, b_m, a_m) + b"\x00" * (dib_size - 56)

    offbits = 14 + 40 + len(extra)
    bf_hdr = struct.pack("<2sIHHI", b"BM", offbits + len(pix), 0, 0, offbits)
    dib_hdr = struct.pack("<IiiHHIIiiII", dib_size, w, -h if top_down else h, 1, 32, 3, len(pix), 2834, 2834, 0, 0)
    return bf_hdr + dib_hdr + extra + pix


class TestBmpAndAlpha(unittest.TestCase):
    def test_bmp32_roundtrip_and_exact_sizes(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for (w, h), exp_sz in EXPECTED_SIZES.items():
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[10:40, 20:60] = [12, 34, 56, 200]
            out = CACHE_DIR / f"_test_{w}x{h}.bmp"
            try:
                sz = save_bmp32(out, rgba)
                self.assertEqual(sz, exp_sz)
                loaded, meta = read_bmp32(out)
                self.assertEqual(meta["width"], w)
                self.assertEqual(meta["height"], h)
                self.assertEqual(meta["bpp"], 32)
                self.assertEqual(meta["compression"], 0)
                self.assertTrue(np.array_equal(loaded, rgba))
            finally:
                if out.exists():
                    out.unlink()

    def test_read_bmp32_bi_bitfields_photoshop_and_custom_masks(self) -> None:
        rgba = np.zeros((16, 20, 4), dtype=np.uint8)
        rgba[0:8, 0:10] = [210, 80, 35, 255]
        rgba[0:8, 10:20] = [30, 190, 120, 128]
        rgba[8:16, 0:10] = [15, 45, 230, 0]
        rgba[8:16, 10:20] = [250, 240, 10, 64]

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1) Photoshop 常见 32-bit V5 (dib=124, ARGB 掩码, bottom-up)
            p_v5 = d / "ps_v5.bmp"
            p_v5.write_bytes(_encode_bitfields_bmp32(rgba, dib_size=124))
            got_v5, meta_v5 = read_bmp32(p_v5)
            self.assertEqual(meta_v5["compression"], 3)
            self.assertTrue(np.array_equal(got_v5, rgba))

            # 2) 非标准通道顺序 RGBA 掩码 + top-down (h < 0, V4 dib=108)
            p_v4 = d / "custom_v4_topdown.bmp"
            p_v4.write_bytes(
                _encode_bitfields_bmp32(
                    rgba,
                    dib_size=108,
                    masks=(0xFF000000, 0x00FF0000, 0x0000FF00, 0x000000FF),
                    top_down=True,
                )
            )
            got_v4, meta_v4 = read_bmp32(p_v4)
            self.assertEqual((meta_v4["width"], meta_v4["height"], meta_v4["compression"]), (20, 16, 3))
            self.assertTrue(np.array_equal(got_v4, rgba))

            # 3) V1 (dib=40, 仅 3 RGB 掩码, 无 Alpha) -> Alpha 应填 255
            p_v1_rgb = d / "v1_rgb_only.bmp"
            p_v1_rgb.write_bytes(
                _encode_bitfields_bmp32(
                    rgba,
                    dib_size=40,
                    masks=(0x00FF0000, 0x0000FF00, 0x000000FF, 0),
                    include_alpha_mask_v1=False,
                )
            )
            got_rgb, _ = read_bmp32(p_v1_rgb)
            self.assertTrue(np.array_equal(got_rgb[:, :, :3], rgba[:, :, :3]))
            self.assertTrue(np.all(got_rgb[:, :, 3] == 255))

            # 4) V1 (dib=40, bfOffBits=70 含 4 掩码) -> 精确保留 Alpha
            p_v1_rgba = d / "v1_rgba.bmp"
            p_v1_rgba.write_bytes(_encode_bitfields_bmp32(rgba, dib_size=40, include_alpha_mask_v1=True))
            got_v1a, _ = read_bmp32(p_v1_rgba)
            self.assertTrue(np.array_equal(got_v1a, rgba))

            # 5) output_library 读取 Photoshop 导出的 BI_BITFIELDS 成品三件套
            out_dir = d / "out"
            out_dir.mkdir()
            for suffix, (w, h), col in (
                ("512", (512, 512), [200, 40, 50, 220]),
                ("1024", (1024, 1024), [40, 200, 60, 180]),
                ("2048", (2048, 1024), [50, 60, 210, 255]),
            ):
                img = np.full((h, w, 4), col, dtype=np.uint8)
                (out_dir / f"ps_hero_{suffix}.bmp").write_bytes(_encode_bitfields_bmp32(img, dib_size=124))
            loaded_set = load_output_set("ps_hero", out_dir)
            self.assertEqual(tuple(loaded_set["out_512"][0, 0]), (200, 40, 50, 220))
            self.assertEqual(tuple(loaded_set["out_1024"][0, 0]), (40, 200, 60, 180))
            self.assertEqual(tuple(loaded_set["out_2048"][0, 0]), (50, 60, 210, 255))

    def test_decon_and_clear_rgb_lut(self) -> None:
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        # 实心红块
        rgba[10:20, 10:20] = [200, 10, 20, 255]
        # 半透白边污染像素
        rgba[10:20, 9] = [255, 255, 255, 40]
        # 全透背景残留白底
        rgba[0:5, 0:5] = [255, 255, 255, 0]

        out = decon_and_clear_rgb(rgba, alpha_th=1, unmix_fg=True)
        # 全透区 RGB 必须归零
        self.assertTrue(np.all(out[0:5, 0:5, :3] == 0))
        # 半透白边污染应明显压低绿蓝残留（红通道显著高于蓝通道）
        self.assertGreater(int(out[15, 9, 0]), int(out[15, 9, 2]) + 80)

    def test_feather_then_decon_zero_mismatch(self) -> None:
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        rgba[16:48, 16:48] = [180, 140, 110, 255]
        rgba = feather_alpha(rgba, radius=3.0)
        out = decon_and_clear_rgb(rgba, alpha_th=1, unmix_fg=False)
        a = out[:, :, 3]
        rgb_sum = out[:, :, :3].sum(axis=2)
        self.assertEqual(int(((a > 0) & (rgb_sum == 0)).sum()), 0)
        self.assertEqual(int(((a == 0) & (rgb_sum > 0)).sum()), 0)

    def test_feather_alpha_constant_border_no_hard_edge(self) -> None:
        # 实心方块紧贴画布四边：BORDER_CONSTANT 必须让最外圈像素发生衰减（<255）
        rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
        out = feather_alpha(rgba, radius=4.0)
        self.assertLess(int(out[0, 32, 3]), 200)
        self.assertLess(int(out[63, 32, 3]), 200)
        self.assertLess(int(out[32, 0, 3]), 200)
        self.assertLess(int(out[32, 63, 3]), 200)
        self.assertEqual(int(out[32, 32, 3]), 255)

    def test_feather_512_right_clear(self) -> None:
        rgba = np.full((512, 512, 4), 255, dtype=np.uint8)
        out = feather_alpha(rgba, radius=2.0, right_clear=484)
        self.assertTrue(np.all(out[:, 484:, :] == 0))
        self.assertLess(int(out[256, 483, 3]), 100)

    def test_detect_existing_alpha_full_bleed(self) -> None:
        # 满幅已抠图：透明像素仅占 ~1%（四角）
        rgba = np.full((100, 100, 4), 255, dtype=np.uint8)
        rgba[:5, :5, 3] = 0
        rgba[:5, -5:, 3] = 0
        rgba[-5:, :5, 3] = 0
        ok, _, _ = detect_existing_alpha(rgba, file_has_alpha=True)
        self.assertTrue(ok)

        ok_jpg, _, _ = detect_existing_alpha(rgba, file_has_alpha=False)
        self.assertFalse(ok_jpg)

    def test_bottom_fade(self) -> None:
        rgba = np.full((1024, 16, 4), 255, dtype=np.uint8)
        out = bottom_fade(rgba, start=600, end=1000)
        self.assertEqual(int(out[599, 0, 3]), 255)
        self.assertEqual(int(out[1000, 0, 3]), 0)
        # 1 - t^1.55：中点 t=0.5 约 0.66，比线性 0.5 更“开头缓”
        self.assertGreater(int(out[800, 0, 3]), 160)
        self.assertLess(int(out[800, 0, 3]), 176)
        # 默认参数对齐官方 1024 实测逐行系数（BC3 量化下误差 < 2%）
        off = bottom_fade(rgba)
        for y, coef in ((700, 1.0), (764, 0.906), (860, 0.651), (956, 0.306), (1018, 0.043)):
            self.assertAlmostEqual(off[y, 0, 3] / 255.0, coef, delta=0.02, msg=str(y))

    def test_render_512_preserves_orig_bg_rgb_and_alpha_cutout(self) -> None:
        from src.core.align import align_portrait
        from src.core.export_512 import RIGHT_KEEP, render_512

        # 构造带彩色背景的原图 (天蓝背景 + 红色人物) 与已抠透明蒙版
        src_rgb = np.full((900, 640, 3), [70, 140, 210], dtype=np.uint8)
        src_rgb[120:760, 200:440] = [210, 80, 60]
        matte = np.zeros((900, 640, 4), dtype=np.uint8)
        matte[120:760, 200:440] = [210, 80, 60, 255]

        aligned = align_portrait(src_rgb, matte, face_override={"cx": 320.0, "cy": 240.0, "box": 160.0}, keep_bg=True)
        out_default = render_512(aligned["m512_rgba"], aligned["aligned_matte"], feather_radius=2.0, keep_bg=True)
        # x>=484 必须全零
        self.assertTrue(np.all(out_default[:, RIGHT_KEEP:, :] == 0))
        # 背景区 (alpha==0, x<484) RGB 必须保留原图蓝底，不能变纯黑
        bg_mask = (out_default[:, :RIGHT_KEEP, 3] == 0)
        self.assertTrue(bg_mask.any())
        bg_rgb = out_default[:, :RIGHT_KEEP, :3][bg_mask]
        self.assertGreater(float(bg_rgb[:, 2].mean()), 180.0)
        self.assertLess(float(bg_rgb[:, 0].mean()), 100.0)
        # 前景区 alpha==255 且为人物红
        fg_mask = (out_default[:, :RIGHT_KEEP, 3] >= 240)
        self.assertTrue(fg_mask.any())
        self.assertGreater(float(out_default[:, :RIGHT_KEEP, 0][fg_mask].mean()), 180.0)

        # 拖曳缩放 override_512 也必须保留背景且不出现黑边
        out_moved = render_512(
            aligned["m512_rgba"],
            aligned["aligned_matte"],
            feather_radius=2.0,
            override_512={"dx": 40.0, "dy": -30.0, "scale": 0.75},
            keep_bg=True,
        )
        self.assertTrue(np.all(out_moved[:, RIGHT_KEEP:, :] == 0))
        bg_moved = out_moved[:, :RIGHT_KEEP, :3][out_moved[:, :RIGHT_KEEP, 3] == 0]
        self.assertGreater(float(bg_moved[:, 2].mean()), 180.0)

        # 关闭 keep_bg 时退回透明区清零
        aligned_nobg = align_portrait(src_rgb, matte, face_override={"cx": 320.0, "cy": 240.0, "box": 160.0}, keep_bg=False)
        out_nobg = render_512(aligned_nobg["m512_rgba"], aligned_nobg["aligned_matte"], feather_radius=2.0, keep_bg=False)
        self.assertTrue(np.all(out_nobg[:, :RIGHT_KEEP, :3][out_nobg[:, :RIGHT_KEEP, 3] == 0] == 0))

        # 5 款程序化古风底图均可合成到 512 有效区，且保持透明抠图 Alpha 与右侧黑边
        for preset in ("ink_cyan", "ember_gold", "twilight_mist", "jade_night", "parchment"):
            out_p = render_512(
                aligned_nobg["m512_rgba"],
                aligned_nobg["aligned_matte"],
                feather_radius=2.0,
                bg_preset=preset,
            )
            self.assertTrue(np.all(out_p[:, RIGHT_KEEP:, :] == 0))
            bg_p = out_p[:, :RIGHT_KEEP, :3][out_p[:, :RIGHT_KEEP, 3] == 0]
            self.assertGreater(float((bg_p.max(axis=1) > 15).mean()), 0.95, f"预设 {preset} 背景过暗")

    def test_chinese_space_cascade_memory_load(self) -> None:
        xml_src = DETECT_MODELS_DIR / "lbpcascade_animeface.xml"
        if not xml_src.is_file():
            self.skipTest("仓库内置 animeface 级联 xml 不存在")
        cn_dir = CACHE_DIR / "中文 路径测试"
        cn_dir.mkdir(parents=True, exist_ok=True)
        dst = cn_dir / "anime_级联.xml"
        dst.write_bytes(xml_src.read_bytes())
        try:
            clf = load_cascade_memory(dst)
            self.assertFalse(clf.empty())
        finally:
            if dst.exists():
                dst.unlink()
            if cn_dir.exists():
                cn_dir.rmdir()


if __name__ == "__main__":
    unittest.main()
