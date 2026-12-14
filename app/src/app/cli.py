# -*- coding: utf-8 -*-
"""无 UI 静默批量转换命令行入口（供 一键转换.bat 或自动化脚本调用）。"""
from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.config_store import load_settings
from src.core.bg_presets import BG_PRESET_IDS
from src.core.pipeline import collect_images, process_single_file
from src.paths import INPUT_DIR, OUTPUT_DIR, ensure_runtime_dirs


def _open_folder(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        os.startfile(str(path))
    except Exception:
        try:
            subprocess.Popen(["explorer", str(path)])
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ensure_runtime_dirs()
    cfg = load_settings()

    ap = argparse.ArgumentParser(description="San14 呼吸立绘 v2.1.0 批量离线转换")
    ap.add_argument("folder", nargs="?", help="输入图片文件夹，默认使用 input\\")
    ap.add_argument("--in", dest="in_dir", default=None, help="指定输入文件夹")
    ap.add_argument("--out", dest="out_dir", default=None, help="指定输出文件夹")
    ap.add_argument("--model", default=None, help="抠图模型 ID (如 birefnet_lite_512_fp16 / ben2_fp16)")
    ap.add_argument("--pose-model", default=None, help="姿态切分模型 ID (如 rtmo_s_body7 / rtmo_m_body7)")
    ap.add_argument("--device", choices=("auto", "cpu", "gpu_only"), default=None, help="计算加速设备")
    ap.add_argument("--alpha-mode", choices=("auto", "skip", "force"), default=None, help="透明通道策略")
    ap.add_argument("--no-fade", action="store_true", help="关闭 1024 底部渐隐")
    ap.add_argument("--bg-preset", choices=BG_PRESET_IDS, default=None, help="512/2048 实底背景预设")
    ap.add_argument("--no-keep-bg", action="store_true", help="等同于 --bg-preset black（透明区 RGB 归零）")
    ap.add_argument("--no-open", action="store_true", help="完成后不自动弹出 output 文件夹")
    args = ap.parse_args(argv)

    in_dir = Path(args.folder or args.in_dir or cfg.get("input_dir") or INPUT_DIR).resolve()
    out_dir = Path(args.out_dir or cfg.get("output_dir") or OUTPUT_DIR).resolve()

    if not in_dir.is_dir():
        print(f"[ERROR] 输入目录不存在: {in_dir}", flush=True)
        return 2

    files = collect_images(in_dir)
    print("=" * 64, flush=True)
    print("  SAN14 呼吸立绘 v2.1.0 · 离线一键转换（无 PS 依赖）", flush=True)
    print(f"  输入目录: {in_dir}", flush=True)
    print(f"  输出目录: {out_dir}", flush=True)
    print(f"  待处理数: {len(files)}", flush=True)
    print("=" * 64, flush=True)

    if not files:
        print("[INFO] 输入目录中没有 .png/.jpg/.jpeg/.webp/.bmp 素材。", flush=True)
        return 0

    params = {}
    if args.model:
        params["matting_model"] = args.model
    if args.pose_model:
        params["pose_model"] = args.pose_model
    if args.device:
        params["device_mode"] = args.device
    if args.alpha_mode:
        params["alpha_mode"] = args.alpha_mode
    if args.no_fade:
        params["bottom_fade"] = False
    if args.bg_preset:
        params["bg_preset"] = args.bg_preset
    elif args.no_keep_bg:
        params["bg_preset"] = "black"

    ok: list[str] = []
    fail: list[tuple[str, str]] = []
    t0 = time.time()

    for idx, src in enumerate(files, 1):
        print(f"\n[{idx}/{len(files)}] {src.name}", flush=True)
        try:
            res = process_single_file(src, out_dir, params=params)
            m = res["matting"]
            i2048 = res["info_2048"]
            dev = m.get("device_label") or ("跳过抠图" if m.get("skipped_matting") else "CPU")
            print(
                f"  [OK] 抠图={m['model_id']} ({m['elapsed_s']}s, {dev}) | "
                f"对齐={res['align']['method']} | "
                f"切分=B1:{i2048['B1']}/B2:{i2048['B2']}({i2048['source']}) | "
                f"总耗时 {res['total_elapsed_s']}s",
                flush=True,
            )
            ok.append(src.name)
        except Exception as e:
            print(f"  [ERROR] 处理失败: {e}", flush=True)
            fail.append((src.name, str(e)))
        finally:
            gc.collect()

    print("\n" + "=" * 64, flush=True)
    print(f"[INFO] 汇总: 成功 {len(ok)} / 失败 {len(fail)} | 总耗时 {time.time()-t0:.1f}s", flush=True)
    print("=" * 64, flush=True)

    if ok and not args.no_open and cfg.get("auto_open_output", True):
        _open_folder(out_dir)

    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
