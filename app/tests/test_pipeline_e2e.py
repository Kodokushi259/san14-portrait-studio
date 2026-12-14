# -*- coding: utf-8 -*-
"""端到端无 PS 离线出图、双模型切换缓存、中文路径与透明跳过测试。"""
from __future__ import annotations

import os
import shutil
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.core.bmp_io import EXPECTED_SIZES, read_bmp32
from src.core.model_manager import ModelManager, clear_gpu_probe
from src.core.pipeline import process_single_file
from src.matting.registry import list_models
from src.paths import CACHE_DIR, GPU_PROBE_FILE


class TestPipelineE2E(unittest.TestCase):
    def setUp(self) -> None:
        clear_gpu_probe()
        self.work_dir = CACHE_DIR / "中文 路径 E2E"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
        self.in_dir = self.work_dir / "输入 素材"
        self.out_dir = self.work_dir / "输出 成品"
        self.in_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        clear_gpu_probe()
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_existing_full_bleed_alpha_skips_matting(self) -> None:
        arr = np.full((512, 512, 4), 220, dtype=np.uint8)
        arr[:, :, 3] = 255
        arr[:20, :20, 3] = 0
        arr[:20, -20:, 3] = 0
        arr[-20:, :20, 3] = 0
        p = self.in_dir / "满幅_已抠图.png"
        Image.fromarray(arr, "RGBA").save(p)

        mgr = ModelManager()
        res = process_single_file(p, self.out_dir, params={"alpha_mode": "auto"}, manager=mgr)
        self.assertTrue(res["matting"]["skipped_matting"])
        self.assertFalse(res["matting"]["has_orig_bg"])
        for tag, (w, h) in (("512", (512, 512)), ("1024", (1024, 1024)), ("2048", (2048, 1024))):
            bp = Path(res["outputs"][tag])
            self.assertTrue(bp.is_file())
            self.assertEqual(bp.stat().st_size, EXPECTED_SIZES[(w, h)])
        # 原透明 PNG 在默认 auto 模式下自动补「青烟古墨」防游戏小头像黑底，且 1024 仍保持透明清零
        self.assertEqual(res["align"]["bg_mode"], "ink_cyan")
        rgba_512, _ = read_bmp32(res["outputs"]["512"])
        rgba_1024, _ = read_bmp32(res["outputs"]["1024"])
        rgba_2048, _ = read_bmp32(res["outputs"]["2048"])
        a0_512 = rgba_512[:, :484, 3] == 0
        if a0_512.any():
            self.assertGreater(float((rgba_512[:, :484, :3][a0_512].max(axis=1) > 20).mean()), 0.95)
        self.assertTrue(np.all(rgba_512[:, 484:, :] == 0))
        self.assertTrue(np.all(rgba_1024[:, :, :3][rgba_1024[:, :, 3] == 0] == 0))
        a0_2048 = rgba_2048[:900, :1912, 3] == 0
        self.assertGreater(float((rgba_2048[:900, :1912, :3][a0_2048].max(axis=1) > 20).mean()), 0.95)

        # 显式指定 bg_preset="black" 时透明区 RGB 必须清零
        res_black = process_single_file(p, self.out_dir, params={"alpha_mode": "auto", "bg_preset": "black"}, manager=mgr)
        self.assertEqual(res_black["align"]["bg_mode"], "black")
        rgba_512_blk, _ = read_bmp32(res_black["outputs"]["512"])
        self.assertTrue(np.all(rgba_512_blk[:, :, :3][rgba_512_blk[:, :, 3] == 0] == 0))

    def test_offline_onnx_real_sample_and_model_cache(self) -> None:
        installed = [m for m in list_models() if m["installed"]]
        if not installed:
            self.skipTest("未放入任何 ONNX 抠图模型")

        sample_env = os.environ.get("SAN14_TEST_SAMPLE", "").strip()
        sample = Path(sample_env) if sample_env else None
        if sample is None or not sample.is_file():
            arr = np.full((600, 400, 3), 25, dtype=np.uint8)
            arr[80:560, 120:280] = [210, 180, 160]
            src_p = self.in_dir / "测试人物 样本.png"
            Image.fromarray(arr, "RGB").save(src_p)
        else:
            src_p = self.in_dir / "中文 动漫立绘.png"
            shutil.copy2(sample, src_p)

        target_id = installed[0]["id"]
        mgr = ModelManager()
        res = process_single_file(
            src_p,
            self.out_dir,
            params={"matting_model": target_id, "alpha_mode": "auto"},
            manager=mgr,
        )
        self.assertFalse(res["matting"]["skipped_matting"])
        self.assertTrue(res["matting"]["has_orig_bg"])
        self.assertEqual(mgr.status()["loaded_matting"], target_id)
        for tag, (w, h) in (("512", (512, 512)), ("1024", (1024, 1024)), ("2048", (2048, 1024))):
            bp = Path(res["outputs"][tag])
            self.assertTrue(bp.is_file())
            self.assertEqual(bp.stat().st_size, EXPECTED_SIZES[(w, h)])
        # 带原图背景的输入：512/2048 在 alpha==0 有效区保留原背景 RGB，1024 仍清零
        rgba_512, _ = read_bmp32(res["outputs"]["512"])
        rgba_1024, _ = read_bmp32(res["outputs"]["1024"])
        rgba_2048, _ = read_bmp32(res["outputs"]["2048"])
        a0_512 = rgba_512[:, :484, 3] == 0
        if a0_512.any():
            self.assertGreater(float((rgba_512[:, :484, :3][a0_512].max(axis=1) > 10).mean()), 0.5)
        self.assertTrue(np.all(rgba_512[:, 484:, :] == 0))
        self.assertTrue(np.all(rgba_1024[:, :, :3][rgba_1024[:, :, 3] == 0] == 0))
        a0_2048 = rgba_2048[:900, :1912, 3] == 0
        self.assertGreater(float((rgba_2048[:900, :1912, :3][a0_2048].max(axis=1) > 10).mean()), 0.5)
        self.assertTrue(np.all(rgba_2048[900:, :, :] == 0))
        self.assertTrue(np.all(rgba_2048[:, 1912:, :] == 0))

    def test_device_mode_cpu_and_runtime_gpu_fallback(self) -> None:
        installed = [m for m in list_models() if m["installed"]]
        if not installed:
            self.skipTest("未放入任何 ONNX 抠图模型")

        from src.matting.runner import run_matting

        arr = np.full((320, 240, 3), 25, dtype=np.uint8)
        arr[40:280, 60:180] = [210, 180, 160]
        mgr = ModelManager()
        # 1) 强制 CPU 模式可正常加载与推理
        rgba_cpu, info_cpu = run_matting(arr, model_id=installed[0]["id"], manager=mgr, device_mode="cpu")
        self.assertEqual(rgba_cpu.shape, (320, 240, 4))
        self.assertEqual(info_cpu["provider"], "CPUExecutionProvider")

        # 2) 模拟 GPU 推理阶段抛出异常，验证自动无感回退 CPU 并成功出图
        class _BadGpuSession:
            def __init__(self, real_sess) -> None:
                self._real = real_sess

            def get_inputs(self):
                return self._real.get_inputs()

            def run(self, *args, **kwargs):
                raise RuntimeError("模拟 DirectML 显存溢出/驱动异常")

        real_cpu_sess = mgr.get_matting_session(installed[0]["id"], Path(installed[0]["path"]), device_mode="cpu")
        mgr._matting_sess = _BadGpuSession(real_cpu_sess)
        mgr._matting_provider = "DmlExecutionProvider"
        mgr._matting_key = (installed[0]["id"], "gpu:DmlExecutionProvider")
        rgba_fb, info_fb = run_matting(arr, model_id=installed[0]["id"], manager=mgr, device_mode="auto")
        self.assertEqual(rgba_fb.shape, (320, 240, 4))
        self.assertEqual(info_fb["provider"], "CPUExecutionProvider")
        self.assertIn("自动", info_fb["fallback_reason"])

        # 3) 验证 GPU 崩溃记忆熔断：残留 .gpu_probe 时新会话自动走 CPU 防止闪退死循环
        from src.core.model_manager import clear_gpu_probe

        GPU_PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
        GPU_PROBE_FILE.write_text("simulated_crash", encoding="utf-8")
        try:
            mgr_guard = ModelManager()
            _, info_guard = run_matting(arr, model_id=installed[0]["id"], manager=mgr_guard, device_mode="auto")
            self.assertEqual(info_guard["provider"], "CPUExecutionProvider")
            self.assertIn("上次显卡加速异常退出", info_guard["fallback_reason"])
        finally:
            clear_gpu_probe()


if __name__ == "__main__":
    unittest.main()
